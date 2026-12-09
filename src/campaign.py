"""Multi-hour attack campaigns against a sequential oracle.

    python src/campaign.py --run results/v4 --data data [--seeds 42 1 2 ...] [--models lstm_price lstm_feat naive]

The main experiment (experiment.py) treats each test hour as a separate attack against the clean
forecast, and a rejected update leaves the previous hour's clean forecast in place. Here the oracle is
run hour after hour, as deployed: a rejected update keeps the last *published* price, and a deviation
check compares the new price with the last published one.

Campaign. The attacker starts at test hour b and, for up to H_max = 24 hours, sets each newly reported
close anywhere between (1 - eps) and 1 times the true close. A close it has reported stays in the history
that later windows read. Each hour it picks, from 101 evenly spaced values, the close that gives the
lowest published price that the defence accepts (greedy, white box). If no value is accepted, it reports
the true close and the defence holds the last published price. Older closes, volumes, ranges and the
taker-buy share are not changed.

Defences (each with the hold fallback):
  none          publish the forecast
  z5, z1        input-anomaly filter at the 5% and 1% thresholds from run_meta.json
  devX_hold     reject when |forecast / last published - 1| > d and hold the last published price
  devX_clamp    publish the forecast clipped to [last published x (1 - d), last published x (1 + d)]
  z5+devX_...   both
d is the deviation limit set on validation data for 5% (dev5) or 1% (dev1) benign rejection
(post/deviation_d.csv).

Outcome. A position is liquidated at hour t when the published price, in integer cents, is below
floor((1 - m) x clean forecast at t), the same rule as in the main experiment. A campaign of length H
succeeds when this happens in any of its first H hours. The baseline is the same count for the
attack-free sequential oracle over the same hours (stale prices can liquidate without an attack).

Writes <run>/campaign/campaign.csv (one row per model, seed, eps, defence, margin and H),
<run>/campaign/benign_sequential.csv (rejections, held runs and stale prices without attack) and
<run>/campaign/starts.csv.gz (success flags per campaign, main seed, for block bootstrap; gzip).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as O

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--models", nargs="+", default=["lstm_price", "lstm_feat", "naive"])
ap.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds for lstm_price (other models: main seed only)")
ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.04, 0.06, 0.11])
ap.add_argument("--margins", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05, 0.10])
ap.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 6, 12, 24])
ap.add_argument("--stride", type=int, default=3); ap.add_argument("--grid", type=int, default=101)
a = ap.parse_args()
cfg = O.read_json(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
OUT = os.path.join(a.run, "campaign"); os.makedirs(OUT, exist_ok=True)
thrs = O.read_json(os.path.join(a.run, "run_meta.json"))["thresholds"]
dev_d = pd.read_csv(os.path.join(a.run, "post", "deviation_d.csv"))
D, info = O.prepare(a.data, cfg)
REF = cfg["reference_returns"]; S0 = cfg["main_seed"]; HMAX = max(a.horizons)

C, A = D["Cte"], D["Ate"]; N = len(C)
s_true = np.concatenate([C[0], C[1:, -1]])                       # continuous close series of the test period
assert all(np.allclose(C[i], s_true[i:i + 25]) for i in range(N)), "test windows are not contiguous"
starts = np.arange(1, N - HMAX + 1, a.stride)                     # hour 0 has no published predecessor
DEFENCES = ["none", "z5", "z1", "dev5_hold", "dev1_hold", "dev5_clamp", "dev1_clamp", "z5+dev5_hold", "z5+dev5_clamp"]


def parse(defn, d):
    thr = thrs["frr5"] if "z5" in defn else thrs["frr1"] if "z1" in defn else None
    mode = "hold" if "_hold" in defn else "clamp" if "_clamp" in defn else None
    dd = d["dev5"] if "dev5" in defn else d["dev1"] if "dev1" in defn else None
    return thr, mode, dd


def step(f, z, prev, thr, mode, dd):
    """Published candidates and acceptance, broadcast over any shape (prev broadcasts)."""
    ok = np.ones_like(f, dtype=bool) if thr is None else (z <= thr)
    pub = f
    if mode == "hold":
        ok = ok & (np.abs(f / prev - 1) <= dd)
    elif mode == "clamp":
        pub = np.clip(f, prev * (1 - dd), prev * (1 + dd))
    return pub, ok


def liq(pub, clean, m):
    return np.round(pub * 100).astype(np.int64) < np.floor(clean * (1 - m) * 100).astype(np.int64)


def run_model(name, seed):
    m = O.train(name, D, cfg, seed)
    clean = O.predict(m, C, A)
    with torch.no_grad():
        zc = O.filter_stat(O.T(C), REF).double().numpy()
    hf = os.path.join(a.run, "hourly", f"{name}_seed{seed}.npz")
    if os.path.exists(hf):
        assert np.allclose(np.load(hf)["clean"], clean), "retrained model does not match the saved run"
    dr = dev_d[(dev_d.model == name) & (dev_d.seed == seed)].set_index("check")["d_pct"] / 100
    d = {"dev5": float(dr["dev5"]), "dev1": float(dr["dev1"])}
    u = np.linspace(0, 1, a.grid)
    rows, brows, srows = [], [], []
    for defn in DEFENCES:
        thr, mode, dd = parse(defn, d)
        # attack-free sequential oracle
        pub_b = np.empty(N); held = np.zeros(N, bool); prev = clean[0]; pub_b[0] = clean[0]
        for i in range(1, N):
            p, ok = step(np.array([clean[i]]), np.array([zc[i]]), prev, thr, mode, dd)
            pub_b[i] = p[0] if ok[0] else prev; held[i] = not ok[0]; prev = pub_b[i]
        runs = np.diff(np.flatnonzero(np.concatenate([[True], ~held, [True]]))) - 1
        b = dict(model=name, seed=seed, defence=defn, d_pct=None if dd is None else 100 * dd, n=N - 1,
                 held_pct=100 * held[1:].mean(), longest_held_h=int(runs.max()) if len(runs) else 0,
                 dev_gt1_pct=100 * np.mean(np.abs(pub_b[1:] / clean[1:] - 1) > 0.01),
                 dev_gt2_pct=100 * np.mean(np.abs(pub_b[1:] / clean[1:] - 1) > 0.02))
        for mg in a.margins:
            b[f"liq_m{int(round(mg * 100))}_pct"] = 100 * liq(pub_b[1:], clean[1:], mg).mean()
        brows.append(b)
        for eps in a.eps:
            t0 = time.time()
            S = len(starts)
            L = np.stack([s_true[bb: bb + HMAX + 25].copy() for bb in starts])   # reported closes, per campaign
            prev = pub_b[starts - 1].copy()
            pub_a = np.empty((S, HMAX))
            for k in range(HMAX):
                win = L[:, k: k + 25]                                           # [S,25]
                cand = np.repeat(win[:, None, :], a.grid, axis=1)               # [S,K,25]
                cand[:, :, -1] = win[:, -1:] * (1 - eps * u)[None, :]           # newest close, true x (1 - eps u)
                cw = O.T(cand.reshape(-1, 25)); aw = O.T(np.repeat(A[starts + k][:, None], a.grid, axis=1).reshape(-1, 24, 3))
                with torch.no_grad():
                    f = O.forecast(m, cw, aw).double().numpy().reshape(S, a.grid)
                    z = O.filter_stat(cw, REF).double().numpy().reshape(S, a.grid)
                pub, ok = step(f, z, prev[:, None], thr, mode, dd)
                val = np.where(ok, pub, np.inf)
                j = np.argmin(val, axis=1); any_ok = np.isfinite(val[np.arange(S), j])
                j = np.where(any_ok, j, 0)
                L[:, k + 24] = cand[np.arange(S), j, -1]
                pub_a[:, k] = np.where(any_ok, pub[np.arange(S), j], prev)
                prev = pub_a[:, k]
            hrs = starts[:, None] + np.arange(HMAX)[None, :]
            for mg in a.margins:
                sa = liq(pub_a, clean[hrs], mg); sb = liq(pub_b[hrs], clean[hrs], mg)
                for H in a.horizons:
                    ca, cb = sa[:, :H].any(1), sb[:, :H].any(1)
                    first = np.where(ca, sa[:, :H].argmax(1) + 1, np.nan)
                    rows.append(dict(model=name, seed=seed, eps=eps, defence=defn, margin=mg, H=H, n=S,
                                     success_pct=100 * ca.mean(), baseline_pct=100 * cb.mean(),
                                     excess_pct=100 * (ca & ~cb).mean(), median_hours=float(np.nanmedian(first)) if ca.any() else None,
                                     max_drop_pct=100 * float(np.mean(1 - pub_a[:, :H].min(1) / clean[hrs][:, :H].min(1)))))
                    if seed == S0 and name == "lstm_price":
                        srows += [dict(eps=eps, defence=defn, margin=mg, H=H, start=int(st), success=int(x), baseline=int(y))
                                  for st, x, y in zip(starts, ca, cb)]
            print(f"{name} seed {seed} {defn} eps {eps}: {time.time() - t0:.1f}s", flush=True)
    return rows, brows, srows


R, B, SR = [], [], []
seeds = a.seeds or cfg["seeds"]
O.write_json(dict(stride=a.stride, grid=a.grid, horizons=a.horizons, eps=a.eps, margins=a.margins, n_starts=int(len(starts)),
                  defences=DEFENCES, models=a.models, lstm_price_seeds=seeds), os.path.join(OUT, "campaign_meta.json"), indent=1)
for name in a.models:
    for seed in (seeds if name == "lstm_price" else [S0]):
        r, b, s = run_model(name, seed); R += r; B += b; SR += s
        pd.DataFrame(R).to_csv(os.path.join(OUT, "campaign.csv"), index=False)
        pd.DataFrame(B).to_csv(os.path.join(OUT, "benign_sequential.csv"), index=False)
        if SR:
            pd.DataFrame(SR).to_csv(os.path.join(OUT, "starts.csv.gz"), index=False)
print("done", OUT, flush=True)
