# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Figure of the cascade for the article: accuracy versus estimated time per clip, two panels
(a) ESC-50 and (b) UrbanSound8K.

It reads the raw files written by cascade_test.py (esc50_cascade_raw.csv and urban_cascade_raw.csv),
recomputes the curve and the "fair" threshold exactly as analyse_cascade.py does (tau chosen on the
other folds, applied to the test fold), and draws:
  - the curve of the cascade when tau changes (black line);
  - PANNs only (left end), CrossGated (right end);
  - the cascade with the threshold chosen on the other folds (red dot).

Usage:
  python make_cascade_figure.py --results C:\\Users\\21268\\cascade_results
Output: cascade_figure.pdf (and .png) in the same folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyse_cascade as ac


def analyse(raw, tolerance=1.0):
    tab = ac.per_fold_table(raw)
    curve = tab.groupby("tau")[["acc", "ast_share"]].mean().reset_index()
    curve["time_ms"] = ac.T_PANNS + curve.ast_share * (ac.T_BOTH - ac.T_PANNS)
    chosen_acc, chosen_share = [], []
    for f in sorted(tab.fold.unique()):
        other = tab[tab.fold != f].groupby("tau")[["acc", "ast_share"]].mean()
        ok = other[other.acc >= other.acc.iloc[-1] - tolerance]
        tau = ok.ast_share.idxmin()
        row = tab[(tab.fold == f) & (tab.tau == tau)].iloc[0]
        chosen_acc.append(row.acc)
        chosen_share.append(row.ast_share)
    share = float(np.mean(chosen_share))
    chosen = (ac.T_PANNS + share * (ac.T_BOTH - ac.T_PANNS), float(np.mean(chosen_acc)))
    return curve, chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None, help="Output folder (default: the results folder)")
    args = parser.parse_args()
    res = Path(args.results)
    out = Path(args.out) if args.out else res

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, (name, title) in zip(axes, [("esc50", "(a) ESC-50"), ("urban", "(b) UrbanSound8K")]):
        raw = pd.read_csv(res / f"{name}_cascade_raw.csv")
        curve, (t_ms, acc) = analyse(raw)
        ax.plot(curve.time_ms, curve.acc, color="0.15", lw=1.0, marker="o", ms=2, zorder=2,
                label="Cascade (all thresholds)")
        ax.scatter(curve.time_ms.iloc[0], curve.acc.iloc[0], marker="s", s=28, color="0.15",
                   zorder=3, label="PANNs only")
        ax.scatter(curve.time_ms.iloc[-1], curve.acc.iloc[-1], marker="D", s=28, color="0.15",
                   zorder=3, label="CrossGated")
        ax.scatter([t_ms], [acc], marker="o", s=34, color="tab:red", zorder=4,
                   edgecolor="white", linewidth=0.6, label="Cascade, threshold from the other folds")
        ax.annotate(f"{acc:.1f} %, {t_ms:.0f} ms", (t_ms, acc), textcoords="offset points",
                    xytext=(8, -12), fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Estimated time per clip (ms)")
        ax.grid(color="0.9", lw=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "cascade_figure.pdf")
    fig.savefig(out / "cascade_figure.png", dpi=200)
    print(f"Figure: {out / 'cascade_figure.pdf'}")


if __name__ == "__main__":
    main()
