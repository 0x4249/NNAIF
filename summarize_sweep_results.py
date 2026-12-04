"""
Summarize a dimension sweep (one CUTEst problem run at several sizes N): the
"BROYDNBDLS Dimension Sweep" and "ARGTRIGLS Dimension Sweep" benchmarks in
exp_configs/high_dimensional_cutest_exps.py. Pick the problem with --problem.

Usage (from the NNAIF conda env):
    python summarize_sweep_results.py <save-location> [--problem BROYDNBDLS] [--budget 2000]
                                      [--out sweep_summary_<problem>] [--no-paper]

Loads runs the same way as summarize_nnaif_results.py, keeps only <problem>, and writes:
    <out>/sweep_table.csv          final mean/std log10 gap, run counts and mean iteration
                                   time for every N x method
    <out>/sweep_final_mean.csv     the final mean log10 gap as a grid: one row per N,
                                   one column per method
    <out>/sweep_best_vs_best.csv   best NNAIF variant vs best baseline at each N, and which wins
    <out>/sweep_final_gap.png      final log10 gap vs N, one line per method (the main figure)
    <out>/sweep_curves.png         log10 gap vs evaluations, one panel per N
    <out>/sweep_iter_time.png      mean seconds per iteration vs N (surrogate overhead)

Paper results run with the same optimizer settings (BROYDNBDLS N=5000, ARGTRIGLS N=200;
25 runs each) are drawn on the main figure as hollow reference markers; --no-paper hides
them. Paper results from the low dimensional config (BROYDNBDLS N=50, ARGTRIGLS N=10) are
not drawn: that config uses a d+1 point stencil with the NNAIF filter off.
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize_nnaif_results import ORDER, PAPER, load_runs, on_grid

# Fixed categorical order, so each method keeps its color in every figure
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600",
                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
MARKERS = dict(zip(ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))
TEXT, GRID = "#333333", "#d9d9d9"

# Paper results that used the sweep's optimizer settings (medium / high / very high
# config), drawn as reference markers. Sizes the paper ran under the low dimensional
# config are left out: its stencil and disabled NNAIF filter make them a different setup.
PAPER_SAME_SETTINGS = {"BROYDNBDLS": [5000], "ARGTRIGLS": [200]}


def style(m):
    """NNAIF variants solid, baselines dashed: identity isn't carried by color alone."""
    return dict(color=COLORS.get(m, "#777777"), marker=MARKERS.get(m, "o"),
                linestyle="-" if m.startswith("NNAIF") else "--", linewidth=1.5, markersize=6)


def tidy(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=8)


def size_of(label):
    m = re.search(r"\bN=(\d+)", label)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save_base")
    ap.add_argument("--problem", default="BROYDNBDLS")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--out", default=None, help="output folder (default: sweep_summary_<problem>)")
    ap.add_argument("--no-paper", action="store_true", help="hide the paper's reference markers")
    a = ap.parse_args()
    a.out = a.out or f"sweep_summary_{a.problem}"

    runs =[r for r in load_runs(a.save_base) if r["base"] == a.problem]
    for r in runs:
        r["N"] = size_of(r["problem"])
    runs = [r for r in runs if r["N"] is not None]
    if not runs:
        raise SystemExit(f"No {a.problem} runs with an N size parameter found under "
                         + os.path.abspath(a.save_base)
                         + "\nCheck the path: it should be the folder you passed to -sb.")
    os.makedirs(a.out, exist_ok=True)
    grid = np.arange(0, a.budget + 1, 10)

    groups = defaultdict(list)
    for r in runs:
        groups[(r["N"], r["method"])].append(r)

    rows, curves_by, warn = [], {}, []
    for (n, meth), rs in sorted(groups.items()):
        curves = np.vstack([on_grid(r["evals"], r["gap"], grid) for r in rs])
        curves_by[(n, meth)] = curves
        final = curves[:, -1]
        if np.isnan(final).any():
            warn.append(f"N={n} / {meth}: {int(np.isnan(final).sum())} run(s) have NaN final gap")
        times = [np.nanmean(r["time"]) for r in rs if r["time"] is not None and len(r["time"])]
        rows.append({"N": n, "method": meth, "runs": len(rs),
                     "stopped_early": sum(r["evals"][-1] < a.budget for r in rs),
                     "start_log10_gap": np.nanmean(curves[:, 0]),
                     "final_mean_log10_gap": np.nanmean(final),
                     "final_std_log10_gap": np.nanstd(final),
                     "mean_iter_time_s": np.mean(times) if times else np.nan})

    table = pd.DataFrame(rows)
    methods = [m for m in ORDER if m in set(table["method"])] + \
              sorted(set(table["method"]) - set(ORDER))
    table["method"] = pd.Categorical(table["method"], methods)
    table = table.sort_values(["N", "method"])
    sizes = sorted(table["N"].unique())
    table.to_csv(os.path.join(a.out, "sweep_table.csv"), index=False, float_format="%.3g")
    wide = table.pivot(index="N", columns="method", values="final_mean_log10_gap")
    wide.to_csv(os.path.join(a.out, "sweep_final_mean.csv"), float_format="%.3g")

    # Best NNAIF vs best baseline at each N. margin > 0 means NNAIF ends lower (better).
    best = []
    for n, t in table.groupby("N"):
        is_nn = t["method"].astype(str).str.startswith("NNAIF")
        nn, alt = t[is_nn], t[~is_nn]
        if nn.empty or alt.empty:
            continue
        bn = nn.loc[nn["final_mean_log10_gap"].idxmin()]
        ba = alt.loc[alt["final_mean_log10_gap"].idxmin()]
        margin = ba["final_mean_log10_gap"] - bn["final_mean_log10_gap"]
        best.append({"N": n,
                     "best_NNAIF": bn["final_mean_log10_gap"], "NNAIF_variant": bn["method"],
                     "best_baseline": ba["final_mean_log10_gap"], "baseline_method": ba["method"],
                     "margin_orders_of_magnitude": margin,
                     "winner": "NNAIF" if margin > 0 else "baseline"})
    best = pd.DataFrame(best)
    best.to_csv(os.path.join(a.out, "sweep_best_vs_best.csv"), index=False, float_format="%.3g")

    # Main figure: final gap vs N
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in methods:
        t = table[table["method"] == m]
        ax.errorbar(t["N"], t["final_mean_log10_gap"], yerr=t["final_std_log10_gap"],
                    label=m, capsize=2, elinewidth=0.8, **style(m))
    paper_pts = [] if a.no_paper else [
        (n, PAPER[f"{a.problem} (N={n})"]) for n in PAPER_SAME_SETTINGS.get(a.problem, [])
        if f"{a.problem} (N={n})" in PAPER]
    for n, p in paper_pts:
        ax.plot([n], [p[0]], "o", mfc="none", mec=TEXT, mew=1.3, markersize=9,
                label=f"Paper N={n}: best NNAIF")
        ax.plot([n], [p[1]], "s", mfc="none", mec=TEXT, mew=1.3, markersize=9,
                label=f"Paper N={n}: best baseline ({p[2]})")
    ax.set_xscale("log")
    xt = sorted(set(sizes) | {n for n, _ in paper_pts})
    ax.set_xticks(xt)
    ax.set_xticklabels([str(x) for x in xt])
    ax.minorticks_off()
    ax.set_title(f"{a.problem}: final optimality gap vs. dimension", color=TEXT, fontsize=10)
    ax.set_xlabel("Dimension N", color=TEXT)
    ax.set_ylabel(r"Final $\log_{10}(f_s(x)-f_s(x^\star))$  (mean $\pm$ 1 std)", color=TEXT)
    tidy(ax)
    ax.legend(fontsize=7, ncol=4, frameon=False, labelcolor=TEXT,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.set_size_inches(6.4, 4.8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "sweep_final_gap.png"), dpi=200, bbox_inches="tight")

    # Convergence curves, one panel per N, shared y-axis so panels compare directly
    k = len(sizes)
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.2), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        for m in methods:
            if (n, m) not in curves_by:
                continue
            c = curves_by[(n, m)]
            st = style(m)
            ax.plot(grid, np.nanmean(c, 0), color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.5, label=m)
        ax.set_title(f"N = {n}", color=TEXT, fontsize=10)
        ax.set_xlabel("Black-box evaluations", color=TEXT, fontsize=8)
        tidy(ax)
    axes[0][0].set_ylabel(r"Mean $\log_{10}$ gap", color=TEXT)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(methods), fontsize=8, frameon=False,
               labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(a.out, "sweep_curves.png"), dpi=200)

    # Iteration time vs N
    if table["mean_iter_time_s"].notna().any():
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for m in methods:
            t = table[(table["method"] == m) & table["mean_iter_time_s"].notna()]
            ax.plot(t["N"], t["mean_iter_time_s"], label=m, **style(m))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(x) for x in sizes])
        ax.minorticks_off()
        ax.set_title(f"{a.problem}: mean wall-clock time per iteration", color=TEXT, fontsize=10)
        ax.set_xlabel("Dimension N", color=TEXT)
        ax.set_ylabel("Seconds per iteration", color=TEXT)
        tidy(ax)
        ax.legend(fontsize=7, ncol=2, frameon=False, labelcolor=TEXT)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "sweep_iter_time.png"), dpi=200)
    plt.close("all")

    pd.set_option("display.width", 160)
    print(f"Loaded {len(runs)} {a.problem} runs at N = {', '.join(map(str, sizes))}.\n")
    counts = table.pivot(index="N", columns="method", values="runs")
    print("Runs per N x method:\n" + counts.to_string() + "\n")
    print(best.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for w in warn:
        print("WARNING:", w)
    print(f"\nWrote tables and plots to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
