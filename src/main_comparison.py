"""Main comparison of the paper: the same oracle (LSTM on returns) with and without the input-anomaly filter.

    python src/main_comparison.py --run results/v4

Reads only saved outputs (nothing is retrained or re-attacked):
  <run>/onchain_v4/scenarios.csv  liquidations counted on the Hardhat network, 10 seeds at eps = 2%
  <run>/asr_all.csv               Python outcomes for every eps and seed (used for the figure and as a cross-check)
  <run>/post/latency.json         added processing time per update, 10,000 paired runs

Writes:
  <run>/tables/main_comparison.csv    counts behind every percentage of the paper's Table 1
  <run>/tables/main_by_seed.csv       the same counts for each seed
  <run>/tables/main_cost.csv          legitimate updates rejected and added processing time
  <run>/figures/fig3_main_oracle.png  Figure 1 of the paper: success against eps, same oracle with and without the filter

How runs are combined: every seed has the same 1,464 test hours, so counts are summed over the 10 seeds
(14,640 attacked updates per cell). Because the denominators are equal, the pooled percentage equals the
mean of the 10 per-seed percentages; the lowest and highest seed are reported beside it. The 10 seeds attack
the same hours with differently trained models, so the 14,640 updates are not independent trials.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL, MARGIN, EPS = "lstm_price", 0.02, 0.02
C_ATTACK = "best_with_analytic"
ROWS = [  # (label, cond, attack, eps, thr)
    ("No attack", "benign", "none", 0.0, None),
    ("Attacker unaware of the filter (PGD)", None, "pgd", EPS, None),
    ("Attacker aware of the filter", None, C_ATTACK, EPS, None),
]
COLS = [("No filter", "none"), ("Filter, 5% threshold", "frr5"), ("Filter, 1% threshold", "frr1")]


def pick(s, label, attack, eps, thr):
    if label == "No attack":
        cond, atk = "benign", "none"
    elif thr == "none":
        cond, atk = "A", "pgd"          # without a filter both attackers send the PGD price
    else:
        cond, atk = ("B", "pgd") if attack == "pgd" else ("C", C_ATTACK)
    q = s[(s.cond == cond) & (s.attack == atk) & np.isclose(s.eps, eps) & (s.thr == thr)]
    assert q.seed.nunique() == 10 and len(q) == 10, (label, thr, len(q))
    return q


def main(run):
    s = pd.read_csv(os.path.join(run, "onchain_v4", "scenarios.csv"))
    a = pd.read_csv(os.path.join(run, "asr_all.csv"))
    a = a[(a.model == MODEL) & np.isclose(a.margin, MARGIN)]
    rows, by_seed = [], []
    for label, _, attack, eps, _ in ROWS:
        for col, thr in COLS:
            q = pick(s, label, attack, eps, thr)
            k, n = int(q.liquidations.sum()), int(q.n.sum())
            per = 100 * q.liquidations / q.n
            # cross-check against the Python outcomes
            cond = q.cond.iloc[0]; atk = q.attack.iloc[0]
            p = a[(a.cond == cond) & (a.attack == atk) & np.isclose(a.eps, eps) & (a.thr == thr)]
            assert np.allclose(np.sort(p.asr.values), np.sort(per.values)), (label, thr)
            rows.append(dict(row=label, column=col, condition=cond, attack=atk, eps_pct=eps * 100, threshold=thr,
                             liquidations=k, updates=n, pct=round(100 * k / n, 2),
                             mean_of_seeds_pct=round(per.mean(), 2), seed_min_pct=round(per.min(), 2),
                             seed_max_pct=round(per.max(), 2),
                             via_stale_price=int(q.liquidations_on_rejected.sum()), on_chain=True))
            for _, r in q.iterrows():
                by_seed.append(dict(row=label, column=col, seed=int(r.seed), liquidations=int(r.liquidations),
                                    updates=int(r.n), pct=round(100 * r.liquidations / r.n, 2)))
    out = os.path.join(run, "tables"); os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "main_comparison.csv"), index=False)
    pd.DataFrame(by_seed).to_csv(os.path.join(out, "main_by_seed.csv"), index=False)

    # Costs, reported separately from attack success
    b = a[(a.cond == "benign")]
    lat = json.load(open(os.path.join(run, "post", "latency.json")))
    cost = []
    for col, thr in COLS[1:]:
        r = b[b.thr == thr].rejected.values          # % of the 1,464 test updates rejected without any attack
        assert np.allclose(r, r[0])                   # the filter reads only input prices, so it is the same in every seed
        k = int(round(r[0] * 1464 / 100))
        cost.append(dict(measure="Legitimate updates rejected", column=col, count=k, updates=1464,
                         pct=round(100 * k / 1464, 2), note="identical in all 10 seeds"))
    cost.append(dict(measure="Added processing time per update, median (ms)", column="Filter, either threshold",
                     count=None, updates=lat["runs"], pct=round(lat["paired_added"]["median_ms"], 3),
                     note="per-run difference, filtered minus plain oracle, 10,000 runs, 2 CPU threads"))
    cost.append(dict(measure="Added processing time per update, 95th percentile (ms)", column="Filter, either threshold",
                     count=None, updates=lat["runs"], pct=round(lat["paired_added"]["p95_ms"], 3), note=""))
    pd.DataFrame(cost).to_csv(os.path.join(out, "main_cost.csv"), index=False)

    # Figure: success against eps for the same oracle, with and without the filter (5% threshold)
    plt.rcParams.update({"font.family": "serif", "font.size": 11, "legend.fontsize": 10.5,
                         "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    spec = [("A", "pgd", "none", "No filter (either attacker)", "#1b1b1b", "o", -0.03),
            ("B", "pgd", "frr5", "Filter, attacker unaware", "#1f6fb4", "^", 0.0),
            ("C", C_ATTACK, "frr5", "Filter, attacker aware", "#c0392b", "D", 0.03)]
    for cond, atk, thr, lab, color, mk, dx in spec:
        q = a[(a.cond == cond) & (a.attack == atk) & (a.thr == thr) & (a.eps > 0)].groupby("eps").asr
        x, m, lo, hi = q.mean().index.values * 100, q.mean().values, q.min().values, q.max().values
        ax.errorbar(x + dx, m, yerr=[m - lo, hi - m], fmt=mk, ms=4.5, mfc=color, mec=color, ecolor=color,
                    elinewidth=0.8, lw=0, label=lab, zorder=3)
    ax.axvline(2.0, color="#555555", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0, 4.2); ax.set_ylim(-3, 103); ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    ax.set_xlabel("Attack bound ε (% of price); dashed line: 2% liquidation margin")
    ax.set_ylabel("Attack success rate (%)")
    ax.legend(loc="center left", frameon=False, bbox_to_anchor=(0.0, 0.55))
    fig.tight_layout()
    os.makedirs(os.path.join(run, "figures"), exist_ok=True)
    fig.savefig(os.path.join(run, "figures", "fig3_main_oracle.png"))
    plt.close(fig)
    print(pd.DataFrame(rows)[["row", "column", "liquidations", "updates", "pct", "seed_min_pct", "seed_max_pct", "via_stale_price"]].to_string())
    print(pd.DataFrame(cost).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="results/v4")
    main(ap.parse_args().run)
