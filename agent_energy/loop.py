"""Simulated ReAct-style agent loop with prefix (KV) caching on or off.

Each call: append a synthetic tool observation of ``delta`` tokens, prefill,
then greedy-decode ``gen`` tokens and append them to the context.

cache on  -> the KV cache is kept across calls; only tokens not yet in the
             cache are prefilled.
cache off -> the KV cache is dropped after every call, so the whole context
             is prefilled again (what a stateless API call does).

Token ids are random (seeded), so no tokenizer is needed and the two modes see
exactly the same tool observations.
"""

from __future__ import annotations

import contextlib
import inspect
import time
from dataclasses import dataclass, field

import torch


def _last_logit_kwargs(model) -> dict:
    """Ask the model for last-position logits only.

    Without this, a cache-off prefill of a 23k-token context materialises
    23k x 152k fp16 logits (~7 GB) and spends extra LM-head FLOPs that a real
    server never runs, inflating cache-off energy.
    """
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return {name: 1}
    return {}


def no_math_attention(device):
    """Forbid SDPA's math kernel on CUDA, which materialises the full L x L
    attention matrix. If no fused kernel can run, fail loudly instead of
    silently measuring a memory-thrashing fallback."""
    if getattr(device, "type", str(device)) != "cuda":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # torch < 2.3
        return contextlib.nullcontext()
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


@dataclass
class TaskConfig:
    turns: int
    c0: int = 2000      # system prompt + task description
    delta: int = 500    # tool observation appended before each call
    gen: int = 32       # tokens generated per call
    seed: int = 0


@dataclass
class CallRecord:
    turn: int
    context_len: int
    prefill_tokens: int
    decode_steps: int
    prefill_j: float
    decode_j: float
    prefill_s: float
    decode_s: float


@dataclass
class TaskResult:
    cache: bool
    calls: list[CallRecord] = field(default_factory=list)
    generated: list[list[int]] = field(default_factory=list)

    @property
    def prefill_tokens(self) -> int:
        return sum(c.prefill_tokens for c in self.calls)

    @property
    def prefill_j(self) -> float:
        return sum(c.prefill_j for c in self.calls)

    @property
    def decode_j(self) -> float:
        return sum(c.decode_j for c in self.calls)

    @property
    def prefill_s(self) -> float:
        return sum(c.prefill_s for c in self.calls)

    @property
    def decode_s(self) -> float:
        return sum(c.decode_s for c in self.calls)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _random_ids(n: int, vocab: int, gen: torch.Generator) -> torch.Tensor:
    # skip the lowest ids, which are usually special tokens
    low = min(100, vocab // 4)
    return torch.randint(low, vocab, (n,), generator=gen)


def run_task(model, cfg: TaskConfig, cache: bool, meter, device: torch.device) -> TaskResult:
    """Fixed-length agent task (the original experiment)."""
    from agent_energy.workloads import synthetic
    wl = synthetic(cfg.turns, cfg.c0, cfg.delta, cfg.gen)
    return run_workload(model, wl, cache=cache, meter=meter, device=device, batch=1, seed=cfg.seed)


@torch.inference_mode()
def run_workload(model, wl, cache: bool, meter, device: torch.device, batch: int = 1, seed: int = 0) -> TaskResult:
    """Run `batch` agents in lockstep through workload `wl`.

    The agents share per-turn lengths (so no padding is needed) but get
    different random token ids. Energy and token counts in the result are for
    the whole batch; prefill_tokens per call is per agent.
    With batch == 1, `generated` holds one token list per turn; otherwise one
    list of per-agent token lists per turn.
    """
    vocab = model.config.vocab_size
    rng = torch.Generator().manual_seed(seed)

    def fresh(n: int) -> torch.Tensor:
        return torch.stack([_random_ids(n, vocab, rng) for _ in range(batch)])  # (batch, n)

    context = fresh(wl.c0)
    past = None
    cached_len = 0  # number of context tokens whose K/V are in `past`
    result = TaskResult(cache=cache)
    last_logit = _last_logit_kwargs(model)

    for t in range(1, wl.turns + 1):
        context = torch.cat([context, fresh(wl.deltas[t - 1])], dim=1)
        n_gen = wl.gens[t - 1]

        if not cache:
            past = None
            cached_len = 0
        new_ids = context[:, cached_len:].to(device)

        # ---- prefill ----
        _sync(device)
        meter.start()
        t0 = time.perf_counter()
        with no_math_attention(device):
            out = model(input_ids=new_ids, past_key_values=past, use_cache=True, **last_logit)
        _sync(device)
        prefill_s = time.perf_counter() - t0
        prefill_j = meter.stop()
        past = out.past_key_values
        tok = out.logits[:, -1].argmax(-1)  # (batch,)
        del out

        # ---- decode ----
        generated = []
        meter.start()
        t0 = time.perf_counter()
        for _ in range(n_gen):
            generated.append(tok)
            # feeding the token puts its K/V in the cache; the last step only
            # completes the cache so the next call starts from a full prefix
            out = model(input_ids=tok.view(batch, 1), past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = out.logits[:, -1].argmax(-1)
            del out
        _sync(device)
        decode_s = time.perf_counter() - t0
        decode_j = meter.stop()

        if generated:
            gen_ids = torch.stack(generated, dim=1).cpu().to(context.dtype)  # (batch, n_gen)
        else:
            gen_ids = torch.empty((batch, 0), dtype=context.dtype)
        result.calls.append(CallRecord(
            turn=t,
            context_len=int(context.shape[1]),
            prefill_tokens=int(new_ids.shape[1]),
            decode_steps=n_gen,
            prefill_j=prefill_j,
            decode_j=decode_j,
            prefill_s=prefill_s,
            decode_s=decode_s,
        ))
        result.generated.append(gen_ids[0].tolist() if batch == 1 else gen_ids.tolist())
        context = torch.cat([context, gen_ids], dim=1)
        cached_len = int(context.shape[1])

    return result
