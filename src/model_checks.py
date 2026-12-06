"""Checks that need the trained model (main seed). Run alone, after experiment.py run and postprocess.py,
because part 1 times the oracle.

    python src/model_checks.py --run results/v4 --data data

1. latency.json: per-update time of the plain oracle, the filter alone and the filtered oracle,
   median and 95th percentile over 10,000 runs each, plus the paired per-run difference.
2. continuity.csv: the adaptive attacker against the deviation check was computed in postprocess.py
   under a continuity assumption (any price between the clean forecast and the attack price can be
   reached). Here it is checked with a real search: the PGD perturbation is scaled by s in [0, 1]
   (401 points) and the lowest forecast inside the deviation band is published.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as O

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--model", default="lstm_price"); ap.add_argument("--runs", type=int, default=10000)
ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.03])
a = ap.parse_args()
cfg = O.read_json(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
OUT = os.path.join(a.run, "post"); os.makedirs(OUT, exist_ok=True)
thrs = O.read_json(os.path.join(a.run, "run_meta.json"))["thresholds"]
D, info = O.prepare(a.data, cfg)
s0 = cfg["main_seed"]; ref_n = cfg["reference_returns"]
m = O.train(a.model, D, cfg, s0)
h = dict(np.load(os.path.join(a.run, "hourly", f"{a.model}_seed{s0}.npz")))
clean = O.predict(m, D["Cte"], D["Ate"])
assert np.allclose(clean, h["clean"]), "retrained model differs from the saved run"

# ------------------------------------------------------------------ 1. latency
c1, a1 = O.T(D["Cte"][:1]), O.T(D["Ate"][:1])
thr = thrs["frr5"]
def plain():
    with torch.no_grad(): return O.forecast(m, c1, a1)
def filt_only():
    with torch.no_grad(): return O.filter_stat(c1, ref_n) > thr
def filtered():
    with torch.no_grad():
        return None if O.filter_stat(c1, ref_n) > thr else O.forecast(m, c1, a1)
for f in (plain, filt_only, filtered):
    for _ in range(200): f()
tp, tf, tw = [], [], []
for _ in range(a.runs):  # interleaved, so drift in machine load affects all three alike
    t = time.perf_counter_ns(); plain(); tp.append(time.perf_counter_ns() - t)
    t = time.perf_counter_ns(); filt_only(); tf.append(time.perf_counter_ns() - t)
    t = time.perf_counter_ns(); filtered(); tw.append(time.perf_counter_ns() - t)
tp, tf, tw = (np.array(x) / 1e6 for x in (tp, tf, tw))
q = lambda x: dict(median_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)), mean_ms=float(np.mean(x)))
lat = dict(model=a.model, runs=a.runs, threads=torch.get_num_threads(), plain=q(tp), filter_only=q(tf), filtered=q(tw),
           paired_added=q(tw - tp), block_time_s=12.0,
           added_as_share_of_block_pct=float(100 * np.percentile(tw - tp, 95) / 12000.0),
           note="paired_added is the per-run difference filtered - plain; its median need not equal the difference of the medians.")
O.write_json(lat, os.path.join(OUT, "latency.json"), indent=1)
print(json.dumps(lat, indent=1), flush=True)

# ------------------------------------------------------------------ 2. continuity check
C, A = O.T(D["Cte"]), O.T(D["Ate"]); n = C.shape[0]
prev = h["stale"]; vc = h["val_clean"]; dv = np.abs(vc[1:] / vc[:-1] - 1)
dset = {"dev5": float(np.quantile(dv, 0.95)), "dev1": float(np.quantile(dv, 0.99))}
S = np.linspace(0, 1, 401); rows = []
for eps in a.eps:
    dp = O.atk_pgd(m, C, A, eps, cfg, s0)
    with torch.no_grad():
        F = np.stack([O.forecast(m, O.perturb(C, s * dp), A).double().numpy() for s in S], 1)      # [n, 401]
        Z = np.stack([O.filter_stat(O.perturb(C, s * dp), ref_n).numpy() for s in S], 1)
    assert np.allclose(F[:, -1], h[f"price|A|pgd|{eps}|none"]), "PGD path differs from the saved run"
    step_gap = np.max(np.abs(np.diff(F, axis=1)) / F[:, :-1], axis=1)
    for dn, d in dset.items():
        lo, hi = prev * (1 - d), prev * (1 + d)
        for filt in ("none", "frr5", "frr1"):
            okm = (F >= lo[:, None]) & (F <= hi[:, None])
            if filt != "none":
                okm &= Z <= thrs[filt]
            any_ok = okm.any(1)
            pub = np.where(any_ok, np.where(okm, F, np.inf).min(1), 0.0)
            for mg in cfg["margins"]:
                liq = np.floor(clean * (1 - mg) * 100).astype(np.int64)
                pc = np.round(np.where(any_ok, pub, prev) * 100).astype(np.int64)
                s = pc < liq
                rows.append(dict(model=a.model, seed=s0, eps=eps, check=dn, filt=filt, margin=mg, asr_search=100 * s.mean(),
                                 asr_search_attack=100 * (s & any_ok).mean(), rejected=100 * (~any_ok).mean(),
                                 max_step_gap_pct=100 * float(step_gap.max()), median_step_gap_pct=100 * float(np.median(step_gap))))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "continuity.csv"), index=False)
print(pd.DataFrame(rows).to_string(), flush=True)
