# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Cascade test, step 2: accuracy and time of a confidence-based cascade PANNs -> CrossGated.

Rule: PANNs runs first. If its confidence (highest softmax probability) is at least tau, its
prediction is kept and AST is NOT run. Otherwise AST runs and the CrossGated prediction is used.

Time per clip (median CPU times of Table 4 of the article, ms):
  PANNs only 420 ; CrossGated (both encoders) 3417.
  cascade time = 420 + (share of clips that call AST) * (3417 - 420).

Two results are printed:
  1. the whole curve (accuracy and time for many thresholds tau);
  2. a fair choice of tau: for each test fold, tau is chosen on the OTHER folds only
     (the smallest share of AST calls that loses at most --tolerance points of accuracy
     compared with CrossGated), then applied to the test fold.

Usage:
  python analyse_cascade.py esc50
  python analyse_cascade.py urban
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

T_PANNS = 420.0      # ms per clip, PANNs only (Table 4)
T_BOTH = 3417.0      # ms per clip, PANNs + AST + head (Table 4)
# coarse grid at the bottom, fine grid at the top (confidences of a smoothed model pile up near 0.9)
TAUS = np.round(np.concatenate([np.arange(0.0, 0.85, 0.05), np.arange(0.85, 1.0001, 0.01)]), 2)


def cascade_on(df, tau):
    """Accuracy (%) and share of clips that call AST for one threshold."""
    early = df.panns_conf.values >= tau
    pred = np.where(early, df.panns_pred.values, df.cg_pred.values)
    acc = (pred == df.y_true.values).mean() * 100
    return acc, 1.0 - early.mean()


def per_fold_table(raw):
    """One row per (fold, tau): accuracy and AST share, averaged over the seeds of that fold."""
    rows = []
    for (seed, fold), g in raw.groupby(["seed", "fold"]):
        for tau in TAUS:
            acc, share = cascade_on(g, tau)
            rows.append({"seed": seed, "fold": fold, "tau": tau, "acc": acc, "ast_share": share})
    t = pd.DataFrame(rows)
    return t.groupby(["fold", "tau"], as_index=False)[["acc", "ast_share"]].mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["esc50", "urban"])
    parser.add_argument("--results", default="results")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="Accepted loss of accuracy (points) compared with CrossGated")
    args = parser.parse_args()

    path = Path(args.results) / f"{args.dataset}_cascade_raw.csv"
    raw = pd.read_csv(path)
    n_seed, n_fold = raw.seed.nunique(), raw.fold.nunique()
    print(f"{args.dataset}: {len(raw)} rows, {n_seed} seed(s), {n_fold} folds\n")

    tab = per_fold_table(raw)
    curve = tab.groupby("tau")[["acc", "ast_share"]].mean().reset_index()
    curve["time_ms"] = T_PANNS + curve.ast_share * (T_BOTH - T_PANNS)
    curve["speedup"] = T_BOTH / curve.time_ms
    ref_p = curve[curve.tau == 0.0].acc.iloc[0]       # tau=0: AST never called = PANNs only
    ref_c = curve.acc.iloc[-1]                          # tau=1.0: AST always called = CrossGated
    print(f"PANNs only: {ref_p:.1f} % (420 ms)   CrossGated: {ref_c:.1f} % (3417 ms)\n")
    print("Whole curve (tau = confidence threshold of PANNs):")
    print(curve.round({"acc": 1, "ast_share": 2, "time_ms": 0, "speedup": 2}).to_string(index=False))
    out_curve = Path(args.results) / f"{args.dataset}_cascade_curve.csv"
    curve.to_csv(out_curve, index=False)

    # Fair choice of tau: chosen on the other folds, applied to the test fold
    folds = sorted(tab.fold.unique())
    chosen_acc, chosen_share, chosen_tau = [], [], []
    for f in folds:
        other = tab[tab.fold != f].groupby("tau")[["acc", "ast_share"]].mean()
        cg_other = other.acc.iloc[-1]                 # tau=1.0: AST always called
        ok = other[other.acc >= cg_other - args.tolerance]
        tau = ok.ast_share.idxmin()                   # smallest AST share among acceptable taus
        row = tab[(tab.fold == f) & (tab.tau == tau)].iloc[0]
        chosen_acc.append(row.acc)
        chosen_share.append(row.ast_share)
        chosen_tau.append(float(tau))
    share = float(np.mean(chosen_share))
    t_ms = T_PANNS + share * (T_BOTH - T_PANNS)
    cg_acc = tab[tab.tau == 1.0].acc.mean()
    print(f"\nFair choice of tau (loss of at most {args.tolerance:.1f} point on the other folds):")
    print(f"  tau chosen per fold: {chosen_tau}")
    print(f"  accuracy: {np.mean(chosen_acc):.1f} % (CrossGated {cg_acc:.1f} %)")
    print(f"  share of clips calling AST: {share * 100:.0f} %")
    print(f"  time: {t_ms:.0f} ms per clip instead of {T_BOTH:.0f} ms  (x{T_BOTH / t_ms:.2f} faster)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        ax.plot(curve.time_ms, curve.acc, marker="o", ms=3, color="k")
        ax.scatter([t_ms], [np.mean(chosen_acc)], color="tab:red", zorder=3, label="chosen tau")
        ax.set_xlabel("Time per clip (ms)")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(Path(args.results) / f"{args.dataset}_cascade.pdf")
        print(f"\nFigure: {Path(args.results) / (args.dataset + '_cascade.pdf')}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
