"""Agent benchmark: Fernandez et al.'s workloads turned into multi-turn agents.

Each profile is an agent of T calls whose per-turn tool-output and reply
lengths are sampled from a real trace or dataset (agent_energy/workloads.py).
The sweep crosses profile x prefix cache (off/on) x concurrent agents (batch),
mirroring the paper's workload, serving-optimisation and batch-size axes.

    python run_agent_bench.py                       # all available profiles, batch 1 and 4, 3 repeats
    python run_agent_bench.py --quick               # 1 repeat, batch 1 only (~10 min)
    python run_agent_bench.py --profiles azure-code imdb --batch 1

Compared with run_agent_energy.py, metering is tighter: idle power is read
before the model loads, and every task also gets one energy window around the
whole task (task_window_j), which is not affected by the counter's coarse
updates on short calls.

CPU smoke test:
    python run_agent_bench.py --model tiny --device cpu --turns 3 --repeats 1 --batch 1 2 --max-delta 64 --max-gen 8 --c0 32
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch

from agent_energy.energy import NullMeter, NvmlMeter, TimeMeter
from agent_energy.loop import run_workload
from agent_energy.models import load_model
from agent_energy.workloads import available_profiles, build

FIELDS = [
    "profile", "batch", "cache", "repeat", "turns", "c0", "sum_delta", "sum_gen", "final_context",
    "prefill_tokens", "predicted_prefill_tokens", "tokens_match",
    "prefill_j", "decode_j", "task_j", "task_window_j", "prefill_s", "decode_s", "task_s",
    "idle_w", "task_window_j_net", "j_per_agent", "wh_per_agent", "j_per_output_token",
    "meter_mode", "peak_mem_gb",
]


def _is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.OutOfMemoryError) or "out of memory" in str(err).lower()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--profiles", nargs="+", default=None, help="default: every profile whose data file exists")
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--c0", type=int, default=2000)
    p.add_argument("--cache", nargs="+", choices=["on", "off"], default=["off", "on"])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4], help="agents run concurrently, in lockstep")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-delta", type=int, default=2048, help="cap per-turn tool output (fits 8 GB, < 32k context)")
    p.add_argument("--max-gen", type=int, default=256, help="cap per-turn reply")
    p.add_argument("--quick", action="store_true", help="1 repeat, batch 1")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--idle-seconds", type=float, default=10.0)
    p.add_argument("--settle-seconds", type=float, default=10.0, help="wait before reading idle power")
    p.add_argument("--meter", choices=["auto", "counter", "power"], default="auto")
    p.add_argument("--out", default="results/agent_bench.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.repeats, args.batch = 1, [1]
    return args


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA is not available.")

    profiles = args.profiles or available_profiles()
    # same sampled lengths for every mode, batch and repeat of a profile (paired comparison)
    workloads = {p: build(p, args.turns, args.c0, args.seed, args.max_delta, args.max_gen) for p in profiles}

    # on CPU (smoke tests only) a time-based proxy stands in for the energy meter
    phase_meter = NvmlMeter(args.gpu, args.meter) if device.type == "cuda" else TimeMeter()
    task_meter = NvmlMeter(args.gpu, args.meter) if device.type == "cuda" else TimeMeter()

    # idle power BEFORE loading anything, after letting the GPU settle
    if device.type == "cuda":
        print(f"settling {args.settle_seconds:.0f} s, then reading idle power for {args.idle_seconds:.0f} s ...")
        time.sleep(args.settle_seconds)
    idle_w = phase_meter.idle_power(args.idle_seconds)
    print(f"idle power: {idle_w:.2f} W (meter mode: {phase_meter.mode})")

    model = load_model(args.model, args.dtype, device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calls_path = out.with_name(out.stem + "_calls.csv")
    meta = {
        "model": args.model, "dtype": args.dtype, "device": str(device),
        "gpu_name": getattr(phase_meter, "device_name", None), "meter_mode": phase_meter.mode,
        "torch": torch.__version__, "idle_w": idle_w, "args": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workloads": {p: {"role": w.role, "source": w.source, "c0": w.c0, "deltas": list(w.deltas),
                          "gens": list(w.gens), "final_context": w.final_context} for p, w in workloads.items()},
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{'profile':<15}{'role':<32}{'tool tokens/turn':>18}{'reply tokens/turn':>19}{'final context':>15}")
    for p, w in workloads.items():
        print(f"{p:<15}{w.role:<32}{sum(w.deltas)/w.turns:>18.0f}{sum(w.gens)/w.turns:>19.0f}{w.final_context:>15}")

    for _ in range(args.warmup):
        run_workload(model, build("synthetic", 2, args.c0), cache=True, meter=NullMeter(), device=device, seed=12345)

    jobs = [(p, b, c, r) for r in range(args.repeats) for p in profiles for b in args.batch for c in args.cache]
    random.Random(args.seed).shuffle(jobs)

    resuming = args.resume and out.exists() and calls_path.exists()
    if resuming:
        with out.open(newline="") as f:
            old = list(csv.DictReader(f))
        if old and list(old[0].keys()) != FIELDS:
            sys.exit(f"{out} has different columns; rerun without --resume or use a new --out")
        done = {(r["profile"], int(r["batch"]), r["cache"], int(r["repeat"])) for r in old}
        jobs = [j for j in jobs if j not in done]
        print(f"resuming: {len(done)} done, {len(jobs)} to run")

    failed = []
    mode = "a" if resuming else "w"
    with out.open(mode, newline="") as f, calls_path.open(mode, newline="") as fc:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        wc = csv.writer(fc)
        if not resuming:
            w.writeheader()
            wc.writerow(["profile", "batch", "cache", "repeat", "turn", "context_len", "prefill_tokens",
                         "decode_steps", "prefill_j", "decode_j", "prefill_s", "decode_s"])

        for i, (p, b, c, r) in enumerate(jobs, 1):
            wl, cache = workloads[p], c == "on"
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            task_meter.start()
            try:
                res = run_workload(model, wl, cache=cache, meter=phase_meter, device=device, batch=b,
                                   seed=args.seed + 1000 * r + b)
            except RuntimeError as err:
                if not _is_oom(err):
                    raise
                task_meter.stop()
                phase_meter.stop()
                torch.cuda.empty_cache()
                failed.append((p, b, c, r))
                print(f"[{i}/{len(jobs)}] {p} batch={b} cache={c} rep={r}: OUT OF MEMORY, skipped")
                continue
            window_j = task_meter.stop()
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

            task_s = res.prefill_s + res.decode_s
            task_j = res.prefill_j + res.decode_j
            predicted = wl.prefill_tokens(cache)
            out_tokens = b * wl.generated_tokens
            row = {
                "profile": p, "batch": b, "cache": c, "repeat": r, "turns": wl.turns, "c0": wl.c0,
                "sum_delta": sum(wl.deltas), "sum_gen": wl.generated_tokens, "final_context": wl.final_context,
                "prefill_tokens": res.prefill_tokens, "predicted_prefill_tokens": predicted,
                "tokens_match": res.prefill_tokens == predicted,
                "prefill_j": round(res.prefill_j, 3), "decode_j": round(res.decode_j, 3), "task_j": round(task_j, 3),
                "task_window_j": round(window_j, 3),
                "prefill_s": round(res.prefill_s, 4), "decode_s": round(res.decode_s, 4), "task_s": round(task_s, 4),
                "idle_w": round(idle_w, 3), "task_window_j_net": round(window_j - idle_w * task_s, 3),
                "j_per_agent": round(window_j / b, 3), "wh_per_agent": round(window_j / b / 3600, 5),
                "j_per_output_token": round(window_j / out_tokens, 4) if out_tokens else None,
                "meter_mode": phase_meter.mode, "peak_mem_gb": round(peak_gb, 3),
            }
            w.writerow(row)
            f.flush()
            for call in res.calls:
                wc.writerow([p, b, c, r, call.turn, call.context_len, call.prefill_tokens, call.decode_steps,
                             round(call.prefill_j, 4), round(call.decode_j, 4),
                             round(call.prefill_s, 4), round(call.decode_s, 4)])
            fc.flush()
            flag = "ok" if row["tokens_match"] else "MISMATCH"
            print(f"[{i}/{len(jobs)}] {p:<14} batch={b} cache={c:<3} rep={r}  tokens {flag}  "
                  f"{window_j:8.1f} J ({row['wh_per_agent']:.4f} Wh/agent)  {task_s:6.1f} s  peak {peak_gb:.2f} GB")

    phase_meter.close()
    task_meter.close()
    if failed:
        print(f"\n{len(failed)} job(s) ran out of memory and were skipped: {failed}")
    print(f"\nwrote {out}, {calls_path} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
