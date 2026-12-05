"""Summarise and plot the agent benchmark (run_agent_bench.py).

    python plot_bench.py                         # results/agent_bench.csv -> results/plots_agent_bench/

Energy is the whole-task window (one NVML reading around each task), median
over repeats, divided by the number of concurrent agents. Writes
bench_summary.csv, bench_energy.{png,pdf} and bench_paper_figure.pdf, and
prints a Markdown table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False, "hatch.color": "white",
})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/agent_bench.csv")
    p.add_argument("--outdir", default=None)
    p.add_argument("--energy", choices=["raw", "net"], default="raw")
    args = p.parse_args()

    runs = Path(args.runs)
    outdir = Path(args.outdir) if args.outdir else runs.parent / f"plots_{runs.stem}"
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(runs)
    meta = json.loads(runs.with_suffix(".json").read_text()) if runs.with_suffix(".json").exists() else {}
    roles = {k: v["role"] for k, v in meta.get("workloads", {}).items()}

    ecol = "task_window_j" if args.energy == "raw" else "task_window_j_net"
    df["j_agent"] = df[ecol] / df["batch"]
    df["decode_share"] = df["decode_j"] / (df["prefill_j"] + df["decode_j"])
    g = df.groupby(["profile", "batch", "cache"]).agg(
        j_agent=("j_agent", "median"), decode_share=("decode_share", "median"),
        sum_delta=("sum_delta", "first"), sum_gen=("sum_gen", "first"), turns=("turns", "first"),
        final_context=("final_context", "first"), match=("tokens_match", "all"), n=("repeat", "size"))

    def get(prof, b, c, col="j_agent"):
        try:
            return float(g.loc[(prof, b, c), col])
        except KeyError:
            return np.nan

    batches = sorted(df["batch"].unique())
    bmax = max(batches)
    rows = []
    for prof in df["profile"].unique():
        off1, on1, onb = get(prof, 1, "off"), get(prof, 1, "on"), get(prof, bmax, "on")
        any_row = g.loc[prof].iloc[0]
        rows.append({
            "profile": prof, "role": roles.get(prof, ""),
            "tool_tokens_per_turn": any_row["sum_delta"] / any_row["turns"],
            "reply_tokens_per_turn": any_row["sum_gen"] / any_row["turns"],
            "final_context": int(any_row["final_context"]),
            "wh_cache_off": off1 / 3600, "wh_cache_on": on1 / 3600,
            f"wh_cache_on_batch{bmax}": onb / 3600 if bmax > 1 else np.nan,
            "cache_saving_pct": 100 * (1 - on1 / off1),
            f"batch{bmax}_saving_pct": 100 * (1 - onb / on1) if bmax > 1 else np.nan,
            "decode_share_cache_on": get(prof, 1, "on", "decode_share"),
            "j_per_output_token_cache_on": on1 / any_row["sum_gen"],
        })
    s = pd.DataFrame(rows).sort_values("wh_cache_off", ascending=False)
    s.to_csv(outdir / "bench_summary.csv", index=False)

    def draw(ax, fs=8):
        y = np.arange(len(s))
        h = 0.26
        series = [("wh_cache_off", BLUE, None, "cache off"), ("wh_cache_on", ORANGE, "////", "cache on")]
        if bmax > 1:
            series.append((f"wh_cache_on_batch{bmax}", AQUA, "....", f"cache on, {bmax} agents batched"))
        for k, (col, color, hatch, label) in enumerate(series):
            ax.barh(y + (k - (len(series) - 1) / 2) * h, s[col], h * 0.92, color=color, hatch=hatch,
                    edgecolor="white", lw=0.6, label=label)
        for yi, (_, r) in zip(y, s.iterrows()):   # direct label: caching saving, in text ink
            ax.annotate(f"−{r.cache_saving_pct:.0f}%", (max(r.wh_cache_off, r.wh_cache_on), yi),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=fs - 1, color=INK)
        ax.set_yticks(y, s["profile"])
        ax.invert_yaxis()
        ax.set_xlabel("energy per agent task (Wh, median)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, s[[c for c, *_ in series]].max().max() * 1.22)

    fig, ax = plt.subplots(figsize=(7, 0.55 * len(s) + 1.2))
    draw(ax)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Agent benchmark: {int(s['final_context'].max())}-token max context, "
                 f"{int(df['turns'].iloc[0])} turns (label: saving from caching)", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"bench_energy.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, ax = plt.subplots(figsize=(3.4, 0.33 * len(s) + 0.9))
        draw(ax, fs=7)
        ax.legend(loc="lower right", fontsize=6.3)
        fig.savefig(outdir / "bench_paper_figure.pdf", bbox_inches="tight")
        fig.savefig(outdir / "bench_paper_figure.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    print(f"Energy = {args.energy} whole-task window, median over repeats, per agent. Output: {outdir}\n")
    hdr = ["profile", "tool tok/turn", "reply tok/turn", "Wh off", "Wh on"]
    if bmax > 1:
        hdr += [f"Wh on x{bmax}"]
    hdr += ["cache saves", f"batch x{bmax} saves" if bmax > 1 else "", "decode share", "J/out token"]
    hdr = [h for h in hdr if h]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for _, r in s.iterrows():
        cells = [r.profile, f"{r.tool_tokens_per_turn:.0f}", f"{r.reply_tokens_per_turn:.0f}",
                 f"{r.wh_cache_off:.3f}", f"{r.wh_cache_on:.3f}"]
        if bmax > 1:
            cells += [f"{r[f'wh_cache_on_batch{bmax}']:.3f}"]
        cells += [f"{r.cache_saving_pct:.0f}%"]
        if bmax > 1:
            cells += [f"{r[f'batch{bmax}_saving_pct']:.0f}%"]
        cells += [f"{r.decode_share_cache_on:.0%}", f"{r.j_per_output_token_cache_on:.2f}"]
        print("| " + " | ".join(cells) + " |")
    if not df["tokens_match"].all():
        print("\nWARNING: some tasks prefilled a different number of tokens than the workload predicts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
