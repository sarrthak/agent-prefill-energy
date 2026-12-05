"""Analytical token model for a simulated agent loop.

The harness in ``loop.py`` runs T model calls. Before call t (t = 1..T) a tool
observation of ``delta`` tokens is appended to the context, the model prefills,
then decodes ``gen`` tokens which are also appended to the context.

Context length at call t:   C0 + t*delta + (t-1)*gen

Prefill tokens processed
  cache off (recompute everything each call):
      sum_t (C0 + t*delta + (t-1)*gen) = T*C0 + delta*T(T+1)/2 + gen*T(T-1)/2
  cache on (reuse the KV cache of the shared prefix):
      call 1 processes C0 + delta, every later call only the new delta
      = C0 + T*delta

With gen = 0 these reduce to the formulas on the slides:
  T*C0 + delta*T(T+1)/2   vs   C0 + T*delta
"""

from __future__ import annotations


def context_len(t: int, c0: int, delta: int, gen: int = 0) -> int:
    """Context length (tokens) seen by call t, 1-indexed."""
    if t < 1:
        raise ValueError("t starts at 1")
    return c0 + t * delta + (t - 1) * gen


def per_call_prefill(turns: int, c0: int, delta: int, gen: int = 0, cache: bool = False) -> list[int]:
    """Prefill tokens processed at each call."""
    out = []
    for t in range(1, turns + 1):
        if cache:
            out.append(c0 + delta if t == 1 else delta)
        else:
            out.append(context_len(t, c0, delta, gen))
    return out


def prefill_tokens(turns: int, c0: int, delta: int, gen: int = 0, cache: bool = False) -> int:
    """Total prefill tokens over a task, closed form."""
    T = turns
    if cache:
        return c0 + T * delta
    return T * c0 + delta * T * (T + 1) // 2 + gen * T * (T - 1) // 2


def token_ratio(turns: int, c0: int, delta: int, gen: int = 0) -> float:
    """Predicted (cache off) / (cache on) prefill-token ratio."""
    return prefill_tokens(turns, c0, delta, gen, cache=False) / prefill_tokens(turns, c0, delta, gen, cache=True)


# --- compute model ----------------------------------------------------------
# Token counts ignore that attention work grows with context. A call that
# prefills n new tokens on top of a cached prefix of length a (context L = a + n)
# does, in a decoder with `layers` layers and attention width `attn_dim`
# (= heads * head_dim):
#   linear work    : 2 * linear_params * n
#   attention work : 4 * attn_dim * layers * sum_{p=a+1}^{L} p      (causal)
# Defaults are Qwen2.5-0.5B (24 layers, 14 x 64 heads, 494M params of which
# 151,936 x 896 are the tied embedding, which does no matmul work in prefill
# when only the last position's logits are computed).

QWEN25_05B = {"layers": 24, "attn_dim": 896, "linear_params": 494e6 - 151936 * 896}


def prefill_flops(n_new: int, context_len: int, layers: int = 24, attn_dim: int = 896,
                  linear_params: float = QWEN25_05B["linear_params"]) -> float:
    """Approximate FLOPs to prefill n_new tokens when the context ends at context_len."""
    if n_new < 0 or n_new > context_len:
        raise ValueError("need 0 <= n_new <= context_len")
    a, L = context_len - n_new, context_len
    causal_pairs = L * (L + 1) / 2 - a * (a + 1) / 2
    return 2 * linear_params * n_new + 4 * attn_dim * layers * causal_pairs
