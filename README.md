# Agent prefill energy: does prefix caching make it linear?

Final project for **Introduction to Computer Engineering, Fall 2026 (Indiana University)**. Author: Sarrthak Tripathi.

An AI agent calls the same model many times, and each call carries the whole conversation so far. Without prefix (KV) caching, every call recomputes that growing context, so prefill work grows **quadratically** with the number of turns. With caching, only the new tokens are processed, so it grows **linearly**. This repo measures whether **GPU energy** actually follows that token count on a laptop GPU.

It builds on Fernandez et al., *Energy Considerations of Large Language Model Inference and Efficiency Optimizations*, ACL 2025.

## The prediction being tested

A task has `T` model calls. Before each call a tool observation of `Δ` tokens is appended; each call then generates `g` tokens, which are appended too. `C0` is the initial prompt.

| | prefill tokens per task |
|---|---|
| cache off | `T·C0 + Δ·T(T+1)/2 + g·T(T−1)/2` |
| cache on  | `C0 + T·Δ` |

With `C0 = 2000`, `Δ = 500`, `g = 0` the predicted cache-off / cache-on token ratio is 3.9×, 6.8×, 12.1× and 22.3× at T = 5, 10, 20 and 40. The question is whether the **energy** ratio matches. Fixed per-call overheads on a small GPU could flatten it.

> These ratios come from an analytical model derived with an LLM (Claude). They are **predictions**, not measurements, until the runs below confirm or refute them.

## Setup

Needs an NVIDIA GPU with a recent driver and Python 3.10+.

```bash
# 1. PyTorch with CUDA: pick the command for your OS/CUDA at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. everything else
pip install -r requirements.txt
```

The default model is `Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB in float16), which fits an 8 GB laptop GPU with room for a 23k-token context. It downloads from Hugging Face on first run.

## Run

```bash
# 0. check the harness (CPU, tiny random model, ~10 s, no GPU or download)
pytest -q

# 1. baseline: energy per token should fall with batch size (Fernandez et al. trend)
python run_baseline.py --batch 1 4 16 --repeats 5

# 2. main experiment
python run_agent_energy.py --turns 5 10 20 40 --cache on off --repeats 5

# 3. plots and table (one folder per run file)
python plot_results.py                                   # -> results/plots_agent_runs/
python plot_results.py --runs results/agent_runs_gen0.csv  # -> results/plots_agent_runs_gen0/
```

`plot_results.py` takes the median over repeats, uses raw energy by default (idle subtraction needs idle power measured at true idle), lists tasks whose prefill throughput collapsed (memory spill) and leaves them out of the model fit. It also fits the two-term model, a fixed overhead per call plus prefill FLOPs at a constant rate, to every call.

If a run stops partway (crash, Ctrl+C), add `--resume` to the same command: it keeps the finished rows and runs only the missing jobs. Jobs that run out of GPU memory are skipped and listed at the end.

**Windows:** in NVIDIA Control Panel → Manage 3D settings → *CUDA - Sysmem Fallback Policy*, choose **Prefer No Sysmem Fallback**. Otherwise a job that overflows GPU memory silently spills into system RAM, runs many times slower and reports inflated energy instead of failing. Each row records `peak_mem_gb` and `prefill_tok_per_s`; prefill throughput that collapses at long contexts is the sign of a spill.

**Attention kernel:** for a fresh causal prefill (every cache-off call), transformers asks PyTorch's SDPA for grouped-query attention, which on builds without the flash kernel (the Windows wheels) only the math kernel supports. The math kernel builds the full L×L score matrix (~15 GB at 23k tokens). The harness therefore expands K/V heads itself so the memory-efficient kernel runs, and forbids the math kernel during prefill on CUDA, so a fallback fails loudly instead of skewing the energy.

Add `--smi-check` to step 2 to log an independent energy estimate from `nvidia-smi` alongside NVML. `--gen 0` reproduces the slide formula exactly.

## Agent benchmark: Fernandez et al.'s workloads as agents

Fernandez et al. (ACL 2025) measure single LLM requests on IMDB, WMT-14, CNN/DailyMail, Wikitext-2 and the BurstGPT and Azure traces. `run_agent_bench.py` turns each into a multi-turn agent: every turn appends a tool output whose length is sampled from the workload's input lengths, prefills, and generates a reply sampled from its output lengths (`agent_energy/workloads.py`). It then crosses profile × prefix cache (off/on) × concurrent agents (batch 1 and 4).

| profile | agent role | lengths from |
|---|---|---|
| `synthetic` | fixed-length agent | 500 tool / 32 reply tokens (the original experiment) |
| `azure-code` | coding agent | Azure 2023 code trace (bundled) |
| `azure-conv` | chat agent | Azure 2023 conversation trace (bundled) |
| `burstgpt` | assistant agent | BurstGPT conversation log (bundled sample) |
| `imdb` | router / classifier | IMDB reviews → 2-token label |
| `cnn-dailymail` | research / summariser | articles → highlights |
| `wmt14` | translator | German → English sentences |
| `wikitext2` | writer | paragraph → next paragraph |

```bash
pip install datasets
python prepare_workloads.py      # token lengths for the four datasets (streams ~2,000 examples each)
python run_agent_bench.py        # ~45 min on an RTX 4070 Laptop GPU; --quick for ~6 min
python plot_bench.py             # results/plots_agent_bench/: summary table, figures
```

Metering is tighter than in the first experiment: idle power is read before the model loads, and each task gets one energy window around the whole task, which avoids the counter's coarse updates on short calls. Lengths are capped (`--max-delta 2048`, `--max-gen 256`) so 10-turn tasks stay under the model's 32k context and an 8 GB GPU.

Outputs in `results/`:

| file | contents |
|---|---|
| `agent_runs.csv` | one row per task: prefill tokens (measured and predicted), energy (raw and idle-subtracted), time |
| `agent_runs_calls.csv` | one row per model call |
| `agent_runs.json` | model, GPU, driver-side meter mode, all arguments |
| `baseline.csv` | energy per generated token by batch size |
| `plots_<run>/ratios`, `energy_breakdown`, `prefill_time_fit`, `baseline` (`.png` and `.pdf`) | figures |
| `plots_<run>/paper_figure.pdf` | ratios + energy breakdown, sized for one column of a two-column paper |
| `plots_<run>/summary.csv`, `ratios.csv`, `fit.json` | medians, ratios and the fitted overhead and FLOP rate |

## How the measurement works

* **Agent loop** (`agent_energy/loop.py`): synthetic, seeded token ids, so no tokenizer is needed and both modes see identical tool observations. Cache on keeps the Hugging Face KV cache across calls; cache off drops it, like a stateless API call.
* **Energy** (`agent_energy/energy.py`): NVML's cumulative energy counter when the GPU exposes it; otherwise NVML power samples at 50 Hz, integrated. GPU board energy only.
* **Idle subtraction**: idle power is measured for 5 s before the sweep; `*_net` columns subtract `idle_W × duration`.
* **Order**: all (T, cache, repeat) jobs are shuffled so thermal drift does not favour one mode.

## Verification checks

1. **Token counts match the formula exactly.** Every row records `tokens_match`; `tests/test_loop.py` checks it for several settings.
2. **Caching does not change outputs.** With greedy decoding, cache on and cache off generate identical tokens (`test_cache_does_not_change_outputs`), so the modes do the same work and differ only in recomputation.
3. **Idle power subtracted**, raw values kept.
4. **NVML cross-checked** with `nvidia-smi` (`--smi-check`).
5. **Run-to-run spread** reported as error bars over repeats.

## Simplifications

Synthetic tool outputs (no real tools or network); fixed output length per call; batch size 1; GPU energy only (CPU, DRAM and tool-wait idle are excluded, so results are a lower bound); a 0.5B model on a laptop GPU, so compare **trends and ratios**, not absolute joules. Very short phases can fall below the energy counter's update interval; compare per-task totals over several repeats.

## Labelling of results

Every number in the accompanying slides is marked as **measured** (from this code), **paper-reported** (Fernandez, Kim, Luo et al.), or **LLM-predicted** (the analytical model above).

## Use of LLMs

Claude (Anthropic, Claude Opus 5.5) helped write the literature review, the analytical model, the slides and first drafts of this code. The author reviewed the code, defined the verification checks, and ran the experiments.
