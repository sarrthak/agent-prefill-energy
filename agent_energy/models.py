from __future__ import annotations

import torch

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def disable_sdpa_gqa() -> bool:
    """Make transformers expand K/V heads itself instead of passing enable_gqa to SDPA.

    With no attention mask (a fresh causal prefill, i.e. every cache-off call),
    transformers calls SDPA with enable_gqa=True. On PyTorch builds without the
    flash kernel (the Windows wheels) only the math kernel accepts that, and it
    materialises the full heads x L x L score matrix: ~15 GB at L = 23k. On an
    8 GB laptop GPU that spills into shared system memory (very slow, inflated
    energy) and then runs out of memory. Expanding K/V first lets the
    memory-efficient kernel run instead. Returns True if the patch applied.
    """
    try:
        from transformers.integrations import sdpa_attention
    except ImportError:
        return False
    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        return False
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


def load_model(name: str, dtype: str, device: torch.device):
    """Load a Hugging Face causal LM, or a tiny random model for name='tiny'."""
    disable_sdpa_gqa()
    if name == "tiny":
        return tiny_model().to(device)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=DTYPES[dtype], attn_implementation="sdpa"
    )
    return model.to(device).eval()


def tiny_model(seed: int = 0):
    """A 2-layer random Llama for testing the harness on CPU. Its energy means nothing."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
    )
    return LlamaForCausalLM(cfg).eval()
