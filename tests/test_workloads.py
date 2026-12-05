"""Agent workloads: lengths, sampling and the harness running them."""

import numpy as np
import pytest
import torch

from agent_energy.energy import NullMeter
from agent_energy.loop import run_workload
from agent_energy.models import tiny_model
from agent_energy.predict import per_call_prefill, prefill_tokens
from agent_energy.workloads import (PROFILES, Workload, available_profiles, build, from_lengths,
                                    load_lengths, synthetic)

DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def model():
    return tiny_model().to(DEVICE)


def test_synthetic_matches_closed_form():
    for gen in (0, 32):
        wl = synthetic(10, 2000, 500, gen)
        for cache in (False, True):
            assert wl.prefill_per_call(cache) == per_call_prefill(10, 2000, 500, gen, cache)
            assert wl.prefill_tokens(cache) == prefill_tokens(10, 2000, 500, gen, cache)


def test_context_lens_with_varying_turns():
    wl = Workload("x", 10, (3, 5, 7), (2, 0, 4))
    assert wl.context_lens() == [13, 20, 27]
    assert wl.prefill_per_call(True) == [13, 5, 7]
    assert wl.final_context == 10 + 15 + 6


def test_sampling_is_seeded_and_capped():
    lengths = np.array([[100, 10], [5000, 900], [300, 0]])
    a = from_lengths("p", lengths, turns=50, seed=1, max_delta=2048, max_gen=256)
    b = from_lengths("p", lengths, turns=50, seed=1, max_delta=2048, max_gen=256)
    c = from_lengths("p", lengths, turns=50, seed=2, max_delta=2048, max_gen=256)
    assert a == b and a != c
    assert max(a.deltas) <= 2048 and max(a.gens) <= 256 and min(a.gens) >= 1


def test_bundled_traces_load():
    for name in ("azure-code", "azure-conv", "burstgpt"):
        assert name in available_profiles()
        arr = load_lengths(__import__("agent_energy.workloads", fromlist=["DATA_DIR"]).DATA_DIR / PROFILES[name][0])
        assert arr.shape[1] == 2 and len(arr) > 1000
        wl = build(name, turns=10)
        assert wl.turns == 10 and wl.final_context < 32_768


@pytest.mark.parametrize("cache", [False, True])
def test_harness_prefills_what_the_workload_says(model, cache):
    wl = Workload("v", 16, (5, 9, 3, 12), (2, 0, 5, 1))
    res = run_workload(model, wl, cache=cache, meter=NullMeter(), device=DEVICE, seed=4)
    assert [c.prefill_tokens for c in res.calls] == wl.prefill_per_call(cache)
    assert [c.decode_steps for c in res.calls] == list(wl.gens)
    assert [c.context_len for c in res.calls] == wl.context_lens()


def test_batched_agents_cache_on_off_identical(model):
    wl = Workload("v", 20, (6, 4, 8), (3, 2, 4))
    on = run_workload(model, wl, cache=True, meter=NullMeter(), device=DEVICE, batch=3, seed=5)
    off = run_workload(model, wl, cache=False, meter=NullMeter(), device=DEVICE, batch=3, seed=5)
    assert on.generated == off.generated
    assert len(on.generated[0]) == 3 and len(on.generated[0][0]) == 3
