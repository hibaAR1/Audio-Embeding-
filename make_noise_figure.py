# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Figure of the noise test for the article, from noise_summary.csv (written by noise_test.py evaluate).
(a) accuracy of PANNs only, CrossGated and the cascade for every condition (mean over 3 seeds, bars =
standard deviation over the seeds); (b) share of clips for which the cascade calls AST.

Usage:
  python make_noise_figure.py --results C:\\Users\\21268\\noise_results
Output: noise_figure.pdf (and .png) in the same folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"clean": "Clean", "white 20 dB": "White\n20 dB", "white 10 dB": "White\n10 dB",
          "white 0 dB": "White\n0 dB", "pink 10 dB": "Pink\n10 dB", "urban 10 dB": "Real\n10 dB"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="noise_results")
    args = parser.parse_args()
    res = Path(args.results)
    df = pd.read_csv(res / "noise_summary.csv")
    order = [c for c in LABELS if c in set(df.condition)]
    df = df.set_index("condition").loc[order]
    x = np.arange(len(df))
    labels = [LABELS[c] for c in df.index]

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    w = 0.26
    series = [("panns", "PANNs only", "0.78"), ("cg", "CrossGated", "0.35"), ("cascade", "Cascade", "tab:red")]
    for k, (key, name, color) in enumerate(series):
        ax1.bar(x + (k - 1) * w, df[f"{key}_mean"], w * 0.92, yerr=df[f"{key}_std"], color=color,
                label=name, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "0.15"}, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Accuracy", fontsize=8)
    ax1.set_ylim(0, 100)
    ax1.legend(frameon=False, ncol=3, loc="upper right", fontsize=7, columnspacing=1.0, handlelength=1.2)

    ax2.bar(x, df["ast_share_mean"], 0.55, yerr=df["ast_share_std"], color="tab:red", zorder=2,
            error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "0.15"})
    for xi, v in zip(x, df["ast_share_mean"]):
        ax2.text(xi, v + 4, f"{v:.0f}", ha="center", fontsize=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel("Clips calling AST (%)")
    ax2.set_title("(b) Share of clips for which AST is run", fontsize=8)
    ax2.set_ylim(0, 80)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="0.9", lw=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(res / "noise_figure.pdf")
    fig.savefig(res / "noise_figure.png", dpi=200)
    print(f"Figure: {res / 'noise_figure.pdf'}")


if __name__ == "__main__":
    main()
