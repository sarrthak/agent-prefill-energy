"""Plot measured results against the token model and the two-term (overhead + FLOPs) model.

    python plot_results.py                                  # results/agent_runs.csv -> results/plots_agent_runs/
    python plot_results.py --runs results/agent_runs_gen0.csv
    python plot_results.py --energy net                     # idle-subtracted (only if idle_w is trustworthy)

Per (turns, cache) the script takes the MEDIAN over repeats, so one bad repeat
(e.g. a run that spilled into system memory) does not move the result. Tasks
whose prefill throughput is below --spill-frac of their group's median are also
listed and left out of the per-call model fit.

Writes into the output folder (PNG for viewing, PDF for LaTeX):
  ratios.{png,pdf}            cache-off / cache-on: tokens, model time, measured time, prefill energy, task energy
  energy_breakdown.{png,pdf}  prefill vs decode energy per task, cache off vs on
  prefill_time_fit.{png,pdf}  per-call prefill time vs FLOPs with the two-term fit
  paper_figure.pdf            ratios + energy breakdown stacked, sized for one column of a two-column paper
  baseline.{png,pdf}          energy per generated token vs batch (if baseline.csv exists)
  summary.csv, ratios.csv, fit.json
and prints a Markdown table.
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

from agent_energy.predict import QWEN25_05B, prefill_flops

# Colour-blind-safe categorical slots (validated all-pairs for deutan/protan/tritan;
# worst CVD dE 12.6). Models are drawn in neutral inks with distinct dash patterns,
# and every series also differs by marker, so identity never rests on colour alone.
BLUE = "#257de0"     # slot 1: prefill / cache off / measured time
ORANGE = "#f47230"   # slot 2: decode / cache on / measured prefill energy
AQUA = "#00b894"     # slot 3: measured whole-task energy
INK = "#191919"      # text and two-term model
INK2 = "#666666"     # secondary text and token model

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})


def save(fig, outdir: Path, name: str) -> None:
    fig.savefig(outdir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def flag_spills(df: pd.DataFrame, frac: float) -> pd.Series:
    """True for tasks whose prefill throughput collapsed relative to their group."""
    tps = df["prefill_tokens"] / df["prefill_s"]
    med = tps.groupby([df["turns"], df["cache"]]).transform("median")
    return tps < frac * med


def fit_two_term(calls: pd.DataFrame, model: dict) -> dict:
    """prefill_s = overhead + flops / rate, fitted by least squares over all calls."""
    flops = np.array([prefill_flops(int(n), int(L), **model)
                      for n, L in zip(calls["prefill_tokens"], calls["context_len"])])
    X = np.c_[np.ones(len(calls)), flops / 1e12]
    y = calls["prefill_s"].to_numpy()
    (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ [alpha, beta]
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"overhead_s": float(alpha), "tflops_per_s": float(1 / beta), "r2": float(r2),
            "n_calls": int(len(calls)), "flops": flops, "pred": pred}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/agent_runs.csv")
    p.add_argument("--baseline", default="results/baseline.csv")
    p.add_argument("--energy", choices=["raw", "net"], default="raw",
                   help="raw (default) or idle-subtracted; net needs idle power measured at true idle")
    p.add_argument("--outdir", default=None, help="default: <runs folder>/plots_<runs name>")
    p.add_argument("--spill-frac", type=float, default=0.5)
    p.add_argument("--layers", type=int, default=QWEN25_05B["layers"])
    p.add_argument("--attn-dim", type=int, default=QWEN25_05B["attn_dim"])
    p.add_argument("--linear-params", type=float, default=QWEN25_05B["linear_params"])
    args = p.parse_args()

    runs = Path(args.runs)
    calls_path = runs.with_name(runs.stem + "_calls.csv")
    outdir = Path(args.outdir) if args.outdir else runs.parent / f"plots_{runs.stem}"
    outdir.mkdir(parents=True, exist_ok=True)
    model = {"layers": args.layers, "attn_dim": args.attn_dim, "linear_params": args.linear_params}

    df = pd.read_csv(runs)
    df["tokens_match"] = df["tokens_match"].astype(str).str.lower().eq("true")
    sfx = "_net" if args.energy == "net" else ""
    if args.energy == "net" and (df[f"prefill_j{sfx}"] < 0).any():
        print("WARNING: negative idle-subtracted energies; idle power was probably measured above true idle. "
              "Use --energy raw.")
    df["spill"] = flag_spills(df, args.spill_frac)
    if df["spill"].any():
        print("Tasks with collapsed prefill throughput (kept in medians, left out of the fit):")
        print(df.loc[df["spill"], ["turns", "cache", "repeat", "prefill_tokens", "prefill_s"]].to_string(index=False))

    c0, delta, gen = int(df["c0"].iloc[0]), int(df["delta"].iloc[0]), int(df["gen"].iloc[0])
    pre, task = f"prefill_j{sfx}", f"task_j{sfx}"
    df["decode_e"] = df[task] - df[pre]

    s = (df.groupby(["turns", "cache"])
           .agg(n=("repeat", "size"), prefill_tokens=("prefill_tokens", "first"),
                all_tokens_match=("tokens_match", "all"), prefill_j=(pre, "median"),
                decode_j=("decode_e", "median"), task_j=(task, "median"),
                prefill_s=("prefill_s", "median"), task_s=("task_s", "median"))
           .reset_index())
    s.to_csv(outdir / "summary.csv", index=False)

    # two-term model, fitted per call (spilled tasks excluded)
    fit = None
    if calls_path.exists():
        calls = pd.read_csv(calls_path)
        bad = df.loc[df["spill"], ["turns", "cache", "repeat"]]
        if not bad.empty:
            calls = calls.merge(bad.assign(_bad=True), on=["turns", "cache", "repeat"], how="left")
            calls = calls[calls["_bad"].isna()].drop(columns="_bad")
        fit = fit_two_term(calls, model)
        calls = calls.assign(flops=fit["flops"], pred=fit["pred"])
        task_pred = (calls.groupby(["turns", "cache", "repeat"])["pred"].sum()
                          .groupby(["turns", "cache"]).median())
        json.dump({k: v for k, v in fit.items() if k not in ("flops", "pred")} | {"model": model},
                  open(outdir / "fit.json", "w"), indent=2)

        fig, ax = plt.subplots(figsize=(5, 3.4))
        for cache, color, marker, label in [("off", BLUE, "o", "cache off"), ("on", ORANGE, "^", "cache on")]:
            d = calls[calls["cache"] == cache]
            ax.scatter(d["flops"] / 1e12, d["prefill_s"] * 1000, s=12, marker=marker, alpha=0.6,
                       color=color, edgecolors="white", linewidths=0.4, label=label)
        xs = np.linspace(0, calls["flops"].max() / 1e12, 50)
        ax.plot(xs, (fit["overhead_s"] + xs / fit["tflops_per_s"]) * 1000, color=INK, lw=1,
                label=f"{fit['overhead_s']*1000:.0f} ms + FLOPs / {fit['tflops_per_s']:.0f} TFLOP/s  "
                      f"($R^2$ = {fit['r2']:.3f})")
        ax.set_xlabel("prefill work per call (TFLOP)")
        ax.set_ylabel("prefill time per call (ms)")
        ax.legend(fontsize=8)
        save(fig, outdir, "prefill_time_fit")

    # ratios
    on = s[s["cache"] == "on"].set_index("turns")
    off = s[s["cache"] == "off"].set_index("turns")
    turns = sorted(set(on.index) & set(off.index))
    r = pd.DataFrame({
        "turns": turns,
        "token_ratio": [off.loc[T, "prefill_tokens"] / on.loc[T, "prefill_tokens"] for T in turns],
        "model_time_ratio": [task_pred.loc[(T, "off")] / task_pred.loc[(T, "on")] for T in turns] if fit else np.nan,
        "time_ratio": [off.loc[T, "prefill_s"] / on.loc[T, "prefill_s"] for T in turns],
        "prefill_energy_ratio": [off.loc[T, "prefill_j"] / on.loc[T, "prefill_j"] for T in turns],
        "task_energy_ratio": [off.loc[T, "task_j"] / on.loc[T, "task_j"] for T in turns],
        "decode_share_cache_on": [on.loc[T, "decode_j"] / on.loc[T, "task_j"] for T in turns],
    })
    r.to_csv(outdir / "ratios.csv", index=False)

    def draw_ratios(ax, small=False):
        ms, lw, fs = (3.5, 1.3, 6) if small else (6, 2, 8)
        series = [("token_ratio", "--", INK2, "s", "prefill tokens (token model)", 0),
                  ("model_time_ratio", ":", INK, "^", "prefill time, two-term model", None),
                  ("time_ratio", "-", BLUE, "o", "prefill time, measured", 4),
                  ("prefill_energy_ratio", "-", ORANGE, "D", "prefill energy, measured", -6),
                  ("task_energy_ratio", "-", AQUA, "X", "whole-task energy, measured", 4)]
        last = r["turns"].iloc[-1]
        for col, ls, color, marker, label, dy in series:
            if col == "model_time_ratio" and not fit:
                continue
            ax.plot(r["turns"], r[col], ls, color=color, marker=marker, ms=ms, lw=lw, label=label,
                    markeredgecolor="white", markeredgewidth=0.4)
            if dy is not None:   # direct label at the last point, in text ink (relief for low-contrast hues)
                v = r[col].iloc[-1]
                ax.annotate((f"{v:.2f}" if v < 10 else f"{v:.1f}") + "\u00d7", (last, v), xytext=(5, dy), textcoords="offset points",
                            fontsize=fs, color=INK, va="center")
        ax.set_xlim(r["turns"].min() - 2, last * 1.17)
        ax.set_xticks(r["turns"])
        ax.set_xlabel("turns per task $T$")
        ax.set_ylabel("cache off / cache on (×)")
        ax.set_ylim(bottom=0)

    def draw_breakdown(ax):
        # colour = phase (prefill / decode), hatch = cache on; white gaps separate segments
        x = np.arange(len(turns))
        w = 0.38
        plt.rcParams["hatch.color"] = "white"
        for i, (cache, hatch) in enumerate([("off", None), ("on", "////")]):
            d = s[s["cache"] == cache].set_index("turns").loc[turns]
            xi = x + (i - 0.5) * w
            ax.bar(xi, d["prefill_j"] / 1000, w * 0.94, color=BLUE, hatch=hatch, edgecolor="white", lw=0.8,
                   label=f"prefill, cache {cache}")
            ax.bar(xi, d["decode_j"] / 1000, w * 0.94, bottom=d["prefill_j"] / 1000, color=ORANGE, hatch=hatch,
                   edgecolor="white", lw=0.8, label=f"decode, cache {cache}")
        ax.set_xticks(x, [str(T) for T in turns])
        ax.set_xlabel("turns per task $T$ (left bar: cache off, right: cache on)")
        ax.set_ylabel("energy per task (kJ)")
        ax.grid(axis="x", visible=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    draw_ratios(ax)
    ax.legend(fontsize=8)
    ax.set_title(f"Cache-off / cache-on ($C_0$={c0}, $\\Delta$={delta}, gen={gen})", fontsize=10)
    save(fig, outdir, "ratios")

    fig, ax = plt.subplots(figsize=(6, 4))
    draw_breakdown(ax)
    ax.legend(fontsize=8, ncol=2)
    save(fig, outdir, "energy_breakdown")

    # one-column figure for the paper: (a) ratios, (b) breakdown
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.35), gridspec_kw={"height_ratios": [1.2, 1]})
        draw_ratios(a1, small=True)
        a1.set_ylim(0, max(r["token_ratio"].max() * 1.5, 1))
        a1.legend(fontsize=6, loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.8, labelspacing=0.3)
        a1.set_title("(a) cache-off / cache-on ratios", fontsize=8, loc="left")
        draw_breakdown(a2)
        a2.set_xlabel("turns per task $T$ (left bar: cache off, right: cache on)", fontsize=7)
        a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
                           plt.Rectangle((0, 0), 1, 1, facecolor="#bbbbbb", hatch="////", edgecolor="white")],
                  labels=["prefill", "decode", "cache on (hatched)"], fontsize=6.3, loc="upper left")
        a2.set_title("(b) energy per task (median of runs)", fontsize=8, loc="left")
        fig.tight_layout(h_pad=0.6)
        fig.savefig(outdir / "paper_figure.pdf", bbox_inches="tight")
        fig.savefig(outdir / "paper_figure.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # baseline
    bpath = Path(args.baseline)
    if bpath.exists():
        b = pd.read_csv(bpath)
        bcol = "j_per_token_net" if args.energy == "net" else "j_per_token"
        bs = b.groupby("batch")[bcol].median().reset_index()
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.plot(bs["batch"], bs[bcol] * 1000, marker="o", color=BLUE, lw=2, ms=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs["batch"], [str(v) for v in bs["batch"]])
        ax.set_xlabel("batch size")
        ax.set_ylabel(f"mJ per generated token ({args.energy})")
        ax.set_ylim(bottom=0)
        save(fig, outdir, "baseline")

    # table
    print(f"\nMedians over repeats, energy = {args.energy}. Output: {outdir}")
    if fit:
        print(f"Two-term fit: {fit['overhead_s']*1000:.1f} ms per call + FLOPs at {fit['tflops_per_s']:.1f} TFLOP/s, "
              f"R^2 = {fit['r2']:.3f} over {fit['n_calls']} calls")
    print("\n| T | token ratio | model time ratio | time ratio | prefill energy ratio | task energy ratio | decode share (cache on) |")
    print("|---|---|---|---|---|---|---|")
    for _, row in r.iterrows():
        print(f"| {row.turns:.0f} | {row.token_ratio:.2f} | {row.model_time_ratio:.2f} | {row.time_ratio:.2f} | "
              f"{row.prefill_energy_ratio:.2f} | {row.task_energy_ratio:.2f} | {row.decode_share_cache_on:.0%} |")
    if not df["tokens_match"].all():
        print("\nWARNING: some runs processed a different number of prefill tokens than predicted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
