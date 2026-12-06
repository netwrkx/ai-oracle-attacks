"""Replay scenarios on a local Hardhat network against the lending contract (contracts/LendingV4.sol).

    python src/replay_onchain.py --run results/v4 [--model lstm_price]

Scope: every scenario of the main seed, plus the eps = 2% scenarios of the other seeds.
Scenarios (margin 2%, hold fallback): benign under no filter and both thresholds; A shift, FGSM, PGD;
B PGD at both thresholds; C adaptive_best and C best_with_analytic at both thresholds.
Writes <run>/onchain_v4/: chunk inputs and outputs, scenarios.csv (one row per scenario), meta.json.
The replay is resumable: a chunk whose output file exists is not run again. Each chunk runs in a fresh
Node process, because one in-process Hardhat network holding all transactions exhausts memory.
"""
import argparse, json, os, subprocess, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--model", default="lstm_price")
ap.add_argument("--chunk", type=int, default=24); ap.add_argument("--hours", type=int, default=0); ap.add_argument("--other-eps", type=float, default=0.02)
a = ap.parse_args()
with open(os.path.join(HERE, "config.json")) as f:
    cfg = json.load(f)
OUT = os.path.abspath(os.path.join(a.run, "onchain_v4")); os.makedirs(OUT, exist_ok=True)
MARGIN = cfg["main_margin"]; S0 = cfg["main_seed"]
asr_all = pd.read_csv(os.path.join(a.run, "asr_all.csv"))
EPS = sorted(float(e) for e in asr_all.loc[asr_all.eps > 0, "eps"].unique())
TN = list(cfg["frr_targets"])


def outcome(pub, rej, clean, stale, margin):
    liq = np.floor(clean * (1 - margin) * 100).astype(np.int64)
    pc = np.round(np.where(rej, stale, pub) * 100).astype(np.int64)
    return pc, liq, rej


scen = []  # (seed, name, pub_c, liq_c, rej, clean)
for seed in cfg["seeds"]:
    fp = os.path.join(a.run, "hourly", f"{a.model}_seed{seed}.npz")
    if not os.path.exists(fp):
        print("missing", fp, flush=True); continue
    h = dict(np.load(fp))
    if a.hours:  # test mode: first hours only
        h = {k: (v[:a.hours] if v.ndim == 1 and len(v) == len(h["clean"]) else v) for k, v in h.items()}
    clean, stale = h["clean"], h["stale"]
    eps_list = EPS if seed == S0 else [a.other_eps]
    for tn in TN + ["none"]:
        rj = h[f"benign_rej|{tn}"] if tn != "none" else np.zeros(len(clean), bool)
        scen.append((seed, f"benign|none|0|{tn}", *outcome(clean, rj, clean, stale, MARGIN), clean))
    for eps in eps_list:
        keys = [f"A|{k}|{eps}|none" for k in ("shift", "fgsm", "pgd")]
        keys += [f"{c}|{k}|{eps}|{tn}" for tn in TN for c, k in (("B", "pgd"), ("C", "adaptive_best"), ("C", "best_with_analytic"))]
        for k in keys:
            scen.append((seed, k, *outcome(h["price|" + k], h["rej|" + k], clean, stale, MARGIN), clean))
print("scenarios", len(scen), "transactions", sum(len(s[2]) for s in scen), flush=True)

t0 = time.time(); got = {}
for ci in range(0, len(scen), a.chunk):
    part = scen[ci:ci + a.chunk]; j = ci // a.chunk
    fin, fout = os.path.join(OUT, f"in_{j}.json"), os.path.join(OUT, f"out_{j}.json")
    if not os.path.exists(fout):  # resumable
        with open(fin, "w") as f:
            json.dump({"scenarios": [{"name": f"{s}|{n}", "pub": p.tolist(), "liq": l.tolist()} for s, n, p, l, _, _ in part]}, f)
        r = subprocess.run(["node", os.path.join(ROOT, "onchain.js"), fin, fout], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
    with open(fout) as f:
        o = json.load(f)
    for s in o["scenarios"]:
        got[s["name"]] = s
    meta = o["meta"]
    print(f"chunk {j + 1}/{int(np.ceil(len(scen) / a.chunk))}: {time.time() - t0:.0f}s", flush=True)

rows, gas_all, gas_liq, gas_noliq = [], [], [], []
for seed, name, pc, lc, rej, clean in scen:
    g = got[f"{seed}|{name}"]
    ch = np.array(g["success"], bool); py = pc < lc
    rep = np.array([int(x) for x in g["repaid"]], dtype=object); sez = np.array([int(x) for x in g["seized"]], dtype=object)
    # liquidator profit valued at the clean forecast, in USD: seized ETH x clean price - repaid debt
    clean_c = np.round(clean * 100).astype(np.int64)
    prof_cents = np.array([(int(sz) * int(cc)) / 1e18 - int(rp) / 1e4 if s else 0.0 for sz, cc, rp, s in zip(sez, clean_c, rep, ch, strict=True)])
    gas = np.array(g["gas"]); gas_all += gas.tolist(); gas_liq += gas[ch].tolist(); gas_noliq += gas[~ch].tolist()
    cond, atk, eps, thr = name.split("|")
    rows.append(dict(seed=seed, cond=cond, attack=atk, eps=float(eps), thr=thr, n=len(ch), liquidations=int(ch.sum()),
                     liquidations_on_rejected=int((ch & rej).sum()), agree_with_python=float(np.mean(ch == py)),
                     asr=100 * ch.mean(), profit_usd_total=float(prof_cents.sum() / 100),
                     profit_usd_mean_per_liq=float(prof_cents[ch].mean() / 100) if ch.any() else 0.0,
                     profit_usd_median_per_liq=float(np.median(prof_cents[ch]) / 100) if ch.any() else 0.0,
                     gas_median=float(np.median(gas)), gas_p95=float(np.percentile(gas, 95))))
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "scenarios.csv"), index=False)
# cross-check against asr_all.csv (margin 2%)
mg = df.merge(asr_all[asr_all.margin == MARGIN].assign(eps=lambda x: x.eps.astype(float)),
              left_on=["seed", "cond", "attack", "eps", "thr"], right_on=["seed", "cond", "attack", "eps", "thr"], suffixes=("", "_py"))
mg = mg[mg.model == a.model]
m = dict(meta, transactions=int(df.n.sum()), scenarios=len(df), seconds=round(time.time() - t0, 1),
         all_agree=bool((df.agree_with_python == 1.0).all()), min_agreement=float(df.agree_with_python.min()),
         asr_vs_asr_all_max_abs_diff=float(np.max(np.abs(mg["asr"] - mg["asr_py"]))) if len(mg) else None, rows_matched=len(mg),
         gas_median=float(np.median(gas_all)), gas_p95=float(np.percentile(gas_all, 95)),
         gas_median_liquidated=float(np.median(gas_liq)) if gas_liq else None, gas_p95_liquidated=float(np.percentile(gas_liq, 95)) if gas_liq else None,
         gas_median_not_liquidated=float(np.median(gas_noliq)), gas_p95_not_liquidated=float(np.percentile(gas_noliq, 95)),
         model=a.model, margin=MARGIN, scope=f"main seed {S0}: all scenarios; other seeds: eps {a.other_eps}")
with open(os.path.join(OUT, "meta.json"), "w") as f:
    json.dump(m, f, indent=1)
print(json.dumps(m, indent=1), flush=True)
