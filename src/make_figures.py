"""Figures 1 and 2 of the Stage 4 v4 report and the paper, drawn from <run>/asr_all.csv.

    python src/make_figures.py --run results/v4 --out results/v4/figures

Figure 1: attack success rate against eps at a 2% margin and the 5% filter threshold, three oracles.
Figure 2: attack success rate against eps divided by the margin, LSTM on returns, margins 1%, 2%, 3%.
Markers are 10-seed means at each measured eps; vertical bars run from the lowest to the highest seed.
Points are not joined, because nothing was measured between them.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_ATTACK = "best_with_analytic"          # condition C reported in the documents
COL = {"A": "#1b1b1b", "S": "#7a7a7a", "B": "#1f6fb4", "C": "#c0392b"}
MK = {"A": "o", "S": "s", "B": "^", "C": "D"}
MARGIN_STYLE = {0.01: ("#1b9e77", "o"), 0.02: ("#d95f02", "s"), 0.03: ("#7570b3", "^")}


def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
                         "legend.fontsize": 10.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def series(a, model, cond, attack, thr, margin=0.02):
    q = a[(a.model == model) & (a.cond == cond) & (a.attack == attack) & (a.thr == thr) & np.isclose(a.margin, margin) & (a.eps > 0)]
    g = q.groupby("eps").asr
    return g.mean().index.values * 100, g.mean().values, g.min().values, g.max().values


def points(ax, x, m, lo, hi, color, marker, label, filled=True, dx=0.0):
    ax.errorbar(x + dx, m, yerr=[m - lo, hi - m], fmt=marker, ms=4.2, mfc=color if filled else "white", mec=color,
                ecolor=color, elinewidth=0.7, capsize=0, lw=0, label=label, zorder=3)


def letter(ax, s):
    ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=12, va="bottom", ha="right")


def figure1(a, path):
    panels = [("lstm_price", "LSTM on returns"), ("lstm_feat", "LSTM, volume features"), ("naive", "Last-price oracle")]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.4), sharex=True, sharey=True)
    for i, (ax, (model, title)) in enumerate(zip(axes, panels, strict=True)):
        spec = [("A", "A", "pgd", "none", "A: no filter, PGD", -0.03), ("B", "B", "pgd", "frr5", "B: filter, unaware attacker", 0.0),
                ("C", "C", C_ATTACK, "frr5", "C: filter, adaptive attacker", 0.03)]
        if model != "naive":   # for the last-price oracle PGD equals the shift, so one A series is enough
            spec.insert(1, ("S", "A", "shift", "none", "A: no filter, price shift only", -0.015))
        for key, cond, atk, thr, lab, dx in spec:
            points(ax, *series(a, model, cond, atk, thr), COL[key], MK[key], lab, filled=key != "S", dx=dx)
        ax.axvline(2.0, color="#555555", lw=0.8, ls="--", zorder=1)
        ax.set_xlim(0, 4.2); ax.set_ylim(-3, 103); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_title(title)
        letter(ax, "abc"[i])
    axes[0].set_ylabel("Attack success rate (%)")
    fig.text(0.5, 0.215, "Attack bound ε (% of price); dashed line: 2% liquidation margin", ha="center", va="top", fontsize=11)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.21, 1, 1), w_pad=1.6)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def figure2(a, path):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.1), sharex=True, sharey=True)
    spec = [("A", "pgd", "none", "A: no filter"), ("B", "pgd", "frr5", "B: filter, unaware"), ("C", C_ATTACK, "frr5", "C: filter, adaptive")]
    for i, (ax, (cond, atk, thr, title)) in enumerate(zip(axes, spec, strict=True)):
        for margin, (color, marker) in MARGIN_STYLE.items():
            x, m, lo, hi = series(a, "lstm_price", cond, atk, thr, margin=margin)
            points(ax, x / (margin * 100), m, lo, hi, color, marker, f"margin {margin * 100:g}%")
        ax.axvline(1.0, color="#555555", lw=0.8, ls="--", zorder=1)
        ax.set_xscale("log"); ax.set_xlim(0.025, 5); ax.set_ylim(-3, 103)
        ticks = [0.05, 0.25, 1, 4]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off(); ax.set_title(title)
        letter(ax, "abc"[i])
    axes[0].set_ylabel("Attack success rate (%)")
    fig.text(0.5, 0.165, "Attack bound / liquidation margin (log scale); dashed line: bound equals margin", ha="center", va="top", fontsize=11)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1.6)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    a = pd.read_csv(os.path.join(args.run, "asr_all.csv"))
    style()
    figure1(a, os.path.join(args.out, "fig1_asr_vs_eps.png"))
    figure2(a, os.path.join(args.out, "fig2_asr_vs_eps_over_margin.png"))
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
