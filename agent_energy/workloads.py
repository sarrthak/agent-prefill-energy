"""Agent workloads: per-turn input and output lengths for the agent loop.

Fernandez et al. (ACL 2025) benchmark single LLM requests on classic NLP
datasets (IMDB, WMT-14, CNN/DailyMail, Wikitext-2) and production traces
(BurstGPT, Azure code and conversation). Here each of those becomes an
*agent*: a task of T calls in which every call appends a tool output whose
length is drawn from the workload's input-length distribution, prefills, and
generates a reply whose length is drawn from its output-length distribution.

    context before call t = c0 + sum_{i<=t} delta_i + sum_{i<t} gen_i

Only lengths matter for time and energy (the Azure trace documentation makes
the same point), so token ids stay seeded random numbers. Sampling is seeded,
so cache on/off and every repeat see the same lengths.

Length files are CSVs with columns ``input_tokens,output_tokens`` in data/.
The trace files ship with the repo; the dataset files are written by
``prepare_workloads.py`` with the model's own tokenizer.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# name -> (file, agent role, source)
PROFILES: dict[str, tuple[str, str, str]] = {
    "azure-code": ("azure_code.csv", "coding agent", "Azure LLM inference trace 2023, code (Patel et al., ISCA 2024)"),
    "azure-conv": ("azure_conv.csv", "chat agent", "Azure LLM inference trace 2023, conversation (Patel et al., ISCA 2024)"),
    "burstgpt": ("burstgpt_conv.csv", "assistant agent", "BurstGPT conversation log (Wang et al., 2024), 20k-row sample"),
    "imdb": ("imdb.csv", "router / classifier agent", "IMDB reviews; output = label"),
    "cnn-dailymail": ("cnn_dailymail.csv", "research / summarisation agent", "CNN/DailyMail 3.0.0 articles and highlights"),
    "wmt14": ("wmt14.csv", "translation agent", "WMT-14 de-en sentence pairs"),
    "wikitext2": ("wikitext2.csv", "writing agent", "Wikitext-2 consecutive paragraphs"),
}


@dataclass(frozen=True)
class Workload:
    name: str
    c0: int
    deltas: tuple[int, ...]
    gens: tuple[int, ...]
    role: str = ""
    source: str = ""

    def __post_init__(self):
        if len(self.deltas) != len(self.gens):
            raise ValueError("deltas and gens need one entry per turn")
        if self.c0 < 1 or any(d < 1 for d in self.deltas) or any(g < 0 for g in self.gens):
            raise ValueError("c0 and deltas must be >= 1, gens >= 0")

    @property
    def turns(self) -> int:
        return len(self.deltas)

    def context_lens(self) -> list[int]:
        """Context length at the prefill of each call."""
        out, L = [], self.c0
        for t, d in enumerate(self.deltas):
            L += d
            out.append(L)
            L += self.gens[t]
        return out

    def prefill_per_call(self, cache: bool) -> list[int]:
        if not cache:
            return self.context_lens()
        return [self.c0 + self.deltas[0]] + list(self.deltas[1:])

    def prefill_tokens(self, cache: bool) -> int:
        return sum(self.prefill_per_call(cache))

    @property
    def generated_tokens(self) -> int:
        return sum(self.gens)

    @property
    def final_context(self) -> int:
        return self.c0 + sum(self.deltas) + sum(self.gens)


def synthetic(turns: int, c0: int = 2000, delta: int = 500, gen: int = 32) -> Workload:
    """Fixed lengths every turn: the original experiment."""
    return Workload("synthetic", c0, (delta,) * turns, (gen,) * turns, "fixed-length agent",
                    f"fixed delta={delta}, gen={gen}")


def load_lengths(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    if arr.shape[1] != 2:
        raise ValueError(f"{path}: expected columns input_tokens,output_tokens")
    return arr


def from_lengths(name: str, lengths: np.ndarray, turns: int, c0: int = 2000, seed: int = 0,
                 max_delta: int = 2048, max_gen: int = 256, role: str = "", source: str = "") -> Workload:
    """Sample `turns` (input, output) rows; clip to the caps so tasks fit an 8 GB GPU."""
    lengths = lengths[(lengths[:, 0] > 0) & (lengths[:, 1] >= 0)]
    if len(lengths) == 0:
        raise ValueError(f"{name}: no usable rows")
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    rows = lengths[rng.integers(0, len(lengths), size=turns)]
    deltas = tuple(int(min(max(d, 1), max_delta)) for d in rows[:, 0])
    gens = tuple(int(min(max(g, 1), max_gen)) for g in rows[:, 1])
    return Workload(name, c0, deltas, gens, role, source)


def available_profiles(data_dir: Path = DATA_DIR) -> list[str]:
    return ["synthetic"] + [p for p, (f, _, _) in PROFILES.items() if (data_dir / f).exists()]


def build(name: str, turns: int, c0: int = 2000, seed: int = 0, max_delta: int = 2048, max_gen: int = 256,
          delta: int = 500, gen: int = 32, data_dir: Path = DATA_DIR) -> Workload:
    if name == "synthetic":
        return synthetic(turns, c0, delta, gen)
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; choose from synthetic, {', '.join(PROFILES)}")
    file, role, source = PROFILES[name]
    path = data_dir / file
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python prepare_workloads.py` first")
    return from_lengths(name, load_lengths(path), turns, c0, seed, max_delta, max_gen, role, source)
