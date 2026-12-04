"""
Summarize NNAIF CUTEst experiment results (run_cutest_experiments.py output).

Usage (from the NNAIF conda env, so torch/numpy/pandas/matplotlib are available):
    python summarize_nnaif_results.py <save-location> [--budget 2000] [--out results_summary]

What it does
  * Walks <save-location>/<hash>/ folders, reading experiment_dictionary.json and score_list.pkl.
  * Labels each run by method (e.g. NNAIF-I, NNAIF-BFGS, IF-I, IF-BFGS, GD, BFGS, EMNA, CMA-ES).
  * Puts every run on a common evaluation grid (carrying the last value forward, since runs
    can stop early when h <= h_min or values blow up).
  * Writes:
      <out>/final_table.csv        final mean/std log10 gap per problem x method, plus run counts
      <out>/best_vs_paper.csv      best NNAIF vs best baseline, side by side with the paper's numbers
      <out>/curves_<PROBLEM>.png   mean +/- 1 std of log10 optimality gap vs. evaluations
      <out>/iter_time_<PROBLEM>.png  mean per-iteration wall-clock time (surrogate overhead)
"""
import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVALS = "Total Function Evaluations"
GAP = "log10(True Optimality Gap)"
TIME = "Iteration Time (s)"

# Paper values: best final mean log10 gap (Table 1 = main text, Table 2 = appendix)
# problem label -> (NNAIF, best alternative, alternative's name)
PAPER = {
    # Low dimensional (Table 1 / Table 2)
    "ARGTRIGLS (N=10)": (-5.77, -9.91, "CMA-ES"),
    "CHNROSNB (N=25)": (1.36, 0.843, "GD"),
    "ROSENBR": (-7.36, -11.1, "CMA-ES"),
    "BEALE": (-5.76, -11.2, "CMA-ES"),
    "BOX3": (-5.74, -12.3, "CMA-ES"),
    "BOXPOWER (N=10)": (-4.73, -6.88, "IF"),
    "BROYDNBDLS (N=50)": (-0.605, -4.19, "GD"),
    "COOLHANSLS": (2.60, -1.75, "CMA-ES"),
    "HEART6LS": (1.65, -0.284, "CMA-ES"),
    "METHANB8LS": (-1.78, -1.80, "IF"),
    "VIBRBEAM": (3.15, 1.81, "CMA-ES"),
    # Medium dimensional (Table 1 / Table 2)
    "ARGTRIGLS (N=200)": (1.27, 0.351, "GD"),
    "COATING": (3.08, 2.91, "BFGS"),
    "GENHUMPS (N=100)": (6.30, 3.36, "IF"),
    "MANCINO (N=100)": (11.6, 7.99, "GD"),
    "GENROSE (N=100)": (2.55, 2.23, "GD"),
    "POWELLSG (N=80)": (2.20, 1.66, "GD"),
    "QUARTC (N=100)": (8.87, 3.06, "GD"),
    # High dimensional (Table 1 / Table 2)
    "BOXPOWER (N=1000)": (0.713, 1.60, "CMA-ES"),
    "CHAINWOO (NS=499)": (4.20, 6.05, "GD"),
    "MODBEALE (N/2=1000)": (4.15, 5.86, "CMA-ES"),
    "SROSENBR (N/2=250)": (1.39, 1.16, "GD"),
    "ARWHEAD (N=500)": (2.40, 1.53, "GD"),
    "EXTROSNB (N=1000)": (-4.10e-5, 4.61, "GD"),
    "CYCLOOCFLS (P=1000)": (3.22, 3.01, "GD"),
    # Very high dimensional (Table 1 / Table 2)
    "BROYDNBDLS (N=5000)": (-9.72, 5.05, "GD"),
    "DIXMAANC (M=3000)": (-8.77, 5.33, "GD"),
    "NONDIA (N=5000)": (-1.86e-8, 4.87, "EMNA"),
    "POWELLSG (N=5000)": (5.28, 5.31, "CMA-ES"),
    "POWER (N=5000)": (-11.7, 13.9, "GD"),
    "SROSENBR (N/2=2500)": (2.40, 4.42, "GD"),
}

ORDER = ["NNAIF-I", "NNAIF-BFGS", "IF-I", "IF-BFGS", "GD", "BFGS", "EMNA", "CMA-ES"]


def method_label(opt):
    name, hess = opt["name"], opt.get("hessian approximation")
    if name == "NNAIF":
        return f"NNAIF-{hess}"
    if name == "IMFIL":
        return f"IF-{hess}"
    if name == "SG-PGD":
        return "GD" if hess == "I" else "BFGS"
    return name  # EMNA, CMA-ES


def safe_name(prob):
    """Turn a problem label into a safe file name, e.g. 'SROSENBR (N/2=250)' -> 'SROSENBR_N-2=250'."""
    return prob.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "").replace(",", "")


def to_float(v):
    try:
        return float(v)
    except Exception:
        return float(v.item())


def load_runs(save_base):
    runs = []
    # Search recursively, so the path can be the results folder or any folder above it
    for p, _, files in sorted(os.walk(save_base)):
        if "score_list.pkl" not in files:
            continue
        d = os.path.basename(p)
        exp_f, score_f = (os.path.join(p, "experiment_dictionary.json"),
                          os.path.join(p, "score_list.pkl"))
        if not (os.path.isfile(exp_f) and os.path.isfile(score_f)):
            continue
        with open(exp_f) as f:
            exp = json.load(f)
        with open(score_f, "rb") as f:
            scores = pickle.load(f)
        df = pd.DataFrame(scores)
        if GAP not in df:
            continue  # noise-free benchmark, no gap recorded
        prob = exp["CUTEst problem dictionary"]
        sif = prob["SIF params"]
        tag = ", ".join(f"{k}={v}" for k, v in sif.items())
        runs.append({
            "problem": prob["CUTEst problem"] + (f" ({tag})" if tag else ""),
            "base": prob["CUTEst problem"],
            "method": method_label(exp["optimizer dictionary"]),
            "run": exp["runs"],
            "evals": df[EVALS].map(to_float).to_numpy(),
            # Floor at -16 (double precision): a gap of exactly 0 gives log10 = -inf
            "gap": np.maximum(df[GAP].map(to_float).to_numpy(), -16.0),
            "time": df[TIME].map(to_float).to_numpy() if TIME in df else None,
            "exp_id": d,
        })
    return runs


def on_grid(evals, vals, grid):
    """Value at each grid point = last recorded value with evals <= grid point."""
    idx = np.searchsorted(evals, grid, side="right") - 1
    out = vals[np.clip(idx, 0, None)].astype(float)
    out[idx < 0] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save_base")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--out", default="results_summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = load_runs(a.save_base)
    if not runs:
        raise SystemExit("No runs with score_list.pkl found under " + os.path.abspath(a.save_base)
                         + "\nCheck the path: it should be the folder you passed to -sb.")
    grid = np.arange(0, a.budget + 1, 10)

    groups = defaultdict(list)
    for r in runs:
        groups[(r["problem"], r["method"])].append(r)

    rows, warn = [], []
    for (prob, meth), rs in sorted(groups.items()):
        curves = np.vstack([on_grid(r["evals"], r["gap"], grid) for r in rs])
        n_nan = int(np.isnan(curves[:, -1]).sum())
        if n_nan:
            warn.append(f"{prob} / {meth}: {n_nan} run(s) have NaN final gap "
                        "(log10 of a gap <= 0, i.e. f_s fell to or below the listed optimum)")
        stopped_early = sum(r["evals"][-1] < a.budget for r in rs)
        final = curves[:, -1]
        rows.append({"problem": prob, "method": meth, "runs": len(rs),
                     "stopped_early": stopped_early,
                     "final_mean_log10_gap": np.nanmean(final),
                     "final_std_log10_gap": np.nanstd(final),
                     "start_log10_gap": np.nanmean(curves[:, 0])})
        groups[(prob, meth)] = (rs, curves)

    table = pd.DataFrame(rows)
    table["method"] = pd.Categorical(table["method"], ORDER + sorted(set(table["method"]) - set(ORDER)))
    table = table.sort_values(["problem", "method"])
    table.to_csv(os.path.join(a.out, "final_table.csv"), index=False, float_format="%.3g")

    # Best NNAIF vs best baseline, alongside the paper
    cmp_rows = []
    for prob, t in table.groupby("problem", observed=True):
        nn = t[t["method"].astype(str).str.startswith("NNAIF")]
        alt = t[~t["method"].astype(str).str.startswith("NNAIF")]
        if nn.empty or alt.empty:
            continue
        bn = nn.loc[nn["final_mean_log10_gap"].idxmin()]
        ba = alt.loc[alt["final_mean_log10_gap"].idxmin()]
        p = PAPER.get(prob, (np.nan, np.nan, ""))
        cmp_rows.append({"problem": prob,
                         "ours_NNAIF": bn["final_mean_log10_gap"], "ours_NNAIF_variant": bn["method"],
                         "ours_best_alt": ba["final_mean_log10_gap"], "ours_best_alt_method": ba["method"],
                         "paper_NNAIF": p[0], "paper_best_alt": p[1], "paper_best_alt_method": p[2]})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(a.out, "best_vs_paper.csv"), index=False, float_format="%.3g")

    # Plots
    for prob in sorted(set(table["problem"])):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        figt, axt = plt.subplots(figsize=(6, 3.6))
        for meth in ORDER:
            if (prob, meth) not in groups:
                continue
            rs, curves = groups[(prob, meth)]
            m, s = np.nanmean(curves, 0), np.nanstd(curves, 0)
            ax.plot(grid, m, label=meth)
            ax.fill_between(grid, m - s, m + s, alpha=0.15)
            if rs[0]["time"] is not None:
                tc = np.vstack([on_grid(r["evals"], r["time"], grid) for r in rs])
                axt.plot(grid, np.nanmean(tc, 0), label=meth)
        ax.set(title=prob, xlabel="Black-box evaluations", ylabel=r"$\log_{10}(f_s(x)-f_s(x^\star))$")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"curves_{safe_name(prob)}.png"), dpi=150)
        axt.set(title=prob + " - iteration time", xlabel="Black-box evaluations", ylabel="Seconds / iteration")
        axt.legend(fontsize=7, ncol=2)
        figt.tight_layout()
        figt.savefig(os.path.join(a.out, f"iter_time_{safe_name(prob)}.png"), dpi=150)
        plt.close("all")

    pd.set_option("display.width", 160)
    print(f"Loaded {len(runs)} runs across {table['problem'].nunique()} problems.\n")
    print(cmp.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for w in warn:
        print("WARNING:", w)
    print(f"\nWrote tables and plots to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()