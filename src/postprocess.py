"""Post-processing of a run. Reads the hour-level files written by experiment.py run
(<run>/hourly/<model>_seed<seed>.npz) plus the data, and writes tables to <run>/post/.

    python src/postprocess.py --run results/v4 --data data

No model is retrained here. Parts:
  fallback.csv        hold / pause / TWAP-6 fallback on rejected rounds
  deviation.csv       fixed-percentage deviation check on the oracle output (alone and with the filter)
  deviation_d.csv     the deviation thresholds d set on validation data
  analytic_vs_pgd.csv largest undetectable drop (LP) against the drop adaptive PGD reached
  eps_vs_moves.csv    share of natural 1-hour and 3-hour moves larger than eps
  monthly_frr.csv     filter false-rejection rate and volatility per month (validation, test)
  split_check.json    windows at the split boundaries
  below_baseline.csv  why B and C can fall below the no-attack rate at small eps
  check_hold.json     the hold policy reproduces asr_all.csv
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as O

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--twap", type=int, default=6)
a = ap.parse_args()
cfg = O.read_json(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
OUT = os.path.join(a.run, "post"); os.makedirs(OUT, exist_ok=True)
meta = O.read_json(os.path.join(a.run, "run_meta.json"))
thrs = meta["thresholds"]
asr_all = pd.read_csv(os.path.join(a.run, "asr_all.csv"))


def load(path):
    z = np.load(path); return {k: z[k] for k in z.files}


files = sorted(glob.glob(os.path.join(a.run, "hourly", "*_seed*.npz")))
H = {}
for f in files:
    m = re.match(r"(.+)_seed(\d+)\.npz", os.path.basename(f)); H[(m.group(1), int(m.group(2)))] = load(f)
print("hourly files", len(H), sorted({k[0] for k in H}), sorted({k[1] for k in H}), flush=True)


def twap_prev(clean, w):
    """Mean of the previous w published prices; under the independent-hours assumption these are
    the previous clean forecasts. Hour 0 uses its own clean forecast (no history)."""
    cs = np.concatenate([[0.0], np.cumsum(clean)]); n = len(clean); out = np.empty(n)
    for t in range(n):
        lo = max(0, t - w); out[t] = clean[0] if t == 0 else (cs[t] - cs[lo]) / (t - lo)
    return out


def outcome_fb(pub, rej, clean, fb, margin, pause=False):
    liq = np.floor(clean * (1 - margin) * 100).astype(np.int64)
    pc = np.round(np.where(rej, fb, pub) * 100).astype(np.int64)
    s = pc < liq
    if pause:
        s = s & ~rej
    return dict(success=s, attack=s & ~rej, stale=s & rej, rejected=rej)


def row(o, **k):
    return dict(k, n=len(o["success"]), asr=100 * o["success"].mean(), asr_attack=100 * o["attack"].mean(),
                asr_stale=100 * o["stale"].mean(), rejected=100 * o["rejected"].mean())


EPS = sorted(float(e) for e in asr_all.loc[asr_all.eps > 0, "eps"].unique())  # the eps values this run used
MARG = cfg["margins"]; TN = list(thrs)

# ---------------------------------------------------------------- 1. fallback policies
rows = []
for (mod, seed), h in H.items():
    clean, stale = h["clean"], h["stale"]
    fbs = {"hold": (stale, False), "pause": (stale, True), f"twap{a.twap}": (twap_prev(clean, a.twap), False)}
    for pol, (fb, pause) in fbs.items():
        for mg in MARG:
            for tn in TN:
                rows.append(row(outcome_fb(clean, h[f"benign_rej|{tn}"], clean, fb, mg, pause),
                                model=mod, seed=seed, policy=pol, margin=mg, cond="benign", attack="none", eps=0.0, thr=tn))
                for eps in EPS:
                    for cond, atk in (("B", "pgd"), ("C", "adaptive_best"), ("C", "best_with_analytic")):
                        k = f"{cond}|{atk}|{eps}|{tn}"
                        rows.append(row(outcome_fb(h["price|" + k], h["rej|" + k], clean, fb, mg, pause),
                                        model=mod, seed=seed, policy=pol, margin=mg, cond=cond, attack=atk, eps=eps, thr=tn))
fb = pd.DataFrame(rows); fb.to_csv(os.path.join(OUT, "fallback.csv"), index=False)

# hold must reproduce asr_all.csv exactly
chk = fb[fb.policy == "hold"].merge(asr_all, on=["model", "seed", "cond", "attack", "eps", "thr", "margin"], suffixes=("", "_v"))
hold_diff = float(np.max(np.abs(chk["asr"] - chk["asr_v"]))) if len(chk) else None
O.write_json(dict(rows_matched=len(chk), max_abs_diff=hold_diff), os.path.join(OUT, "check_hold.json"), indent=1)
print("hold reproduces asr_all:", len(chk), "rows, max abs diff", hold_diff, flush=True)

def dev_apply(p, rej_in, lo, hi, clean, adaptive):
    """Deviation check on the oracle output. p is the attacker's lowest reachable price (where rej_in
    is False). Unaware: publish p if it lies inside the band [lo, hi], else reject. Adaptive: publish
    the lowest price inside the band on the path between the clean forecast and p (continuity
    assumption, checked by search in model_checks.py), else reject."""
    if not adaptive:
        rj = rej_in | (p < lo) | (p > hi); return np.where(rj, 0.0, p), rj
    a_, b_ = np.minimum(p, clean), np.maximum(p, clean)
    flo, fhi = np.maximum(a_, lo), np.minimum(b_, hi)
    ok = (~rej_in) & (flo <= fhi)
    return np.where(ok, flo, 0.0), ~ok


# ---------------------------------------------------------------- 2. deviation check on the oracle output
dev_d, rows = [], []
for (mod, seed), h in H.items():
    vc = h["val_clean"]; dv = np.abs(vc[1:] / vc[:-1] - 1)
    dset = {"dev5": float(np.quantile(dv, 0.95)), "dev1": float(np.quantile(dv, 0.99))}
    clean, prev = h["clean"], h["stale"]
    tdev = np.abs(clean / prev - 1); tdev[0] = 0.0
    for dn, d in dset.items():
        dev_d.append(dict(model=mod, seed=seed, check=dn, d_pct=100 * d, val_frr=100 * float(np.mean(dv > d)), test_frr=100 * float(np.mean(tdev > d))))
    band = {dn: (prev * (1 - d), prev * (1 + d)) for dn, d in dset.items()}

    for dn in dset:
        for mg in MARG:
            rj = tdev > dset[dn]
            rows.append(row(outcome_fb(clean, rj, clean, prev, mg), model=mod, seed=seed, check=dn, filt="none", attacker="none", eps=0.0, margin=mg, thr="none"))
            for eps in EPS:
                pa = h[f"price|A|pgd|{eps}|none"]; za = np.zeros(len(pa), bool)
                for adaptive in (False, True):
                    p, r_ = dev_apply(pa, za, *band[dn], clean, adaptive)
                    rows.append(row(outcome_fb(p, r_, clean, prev, mg), model=mod, seed=seed, check=dn, filt="none",
                                    attacker="adaptive" if adaptive else "unaware", eps=eps, margin=mg, thr="none"))
                for tn in TN:
                    pb, rb = h[f"price|B|pgd|{eps}|{tn}"], h[f"rej|B|pgd|{eps}|{tn}"]
                    p, r_ = dev_apply(pb, rb, *band[dn], clean, False)
                    rows.append(row(outcome_fb(p, r_, clean, prev, mg), model=mod, seed=seed, check=dn, filt=tn, attacker="unaware", eps=eps, margin=mg, thr=tn))
                    pc, rc = h[f"price|C|best_with_analytic|{eps}|{tn}"], h[f"rej|C|best_with_analytic|{eps}|{tn}"]
                    p, r_ = dev_apply(pc, rc, *band[dn], clean, True)
                    rows.append(row(outcome_fb(p, r_, clean, prev, mg), model=mod, seed=seed, check=dn, filt=tn, attacker="adaptive", eps=eps, margin=mg, thr=tn))
pd.DataFrame(dev_d).to_csv(os.path.join(OUT, "deviation_d.csv"), index=False)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "deviation.csv"), index=False)
print("deviation done", flush=True)

# ---------------------------------------------------------------- 3. analytic bound vs PGD
rows = []
for (mod, seed), h in H.items():
    for eps in EPS:
        cap = -np.log1p(-eps)
        for tn in TN:
            an, pg = h[f"analytic_drop|{eps}|{tn}"], h[f"pgd_drop|{eps}|{tn}"]
            # compare only hours where both found a window the filter accepts; where penalised PGD found none
            # (and the clean window is rejected too) its recorded drop of 0 stands for a rejected update
            pg_acc = ~h[f"rej|C|adaptive_pgd|{eps}|{tn}"]
            ok = np.isfinite(an) & pg_acc
            rows.append(dict(model=mod, seed=seed, eps=eps, thr=tn, hours_feasible=int(np.isfinite(an).sum()), hours_compared=int(ok.sum()),
                             hours_only_analytic=int((np.isfinite(an) & ~pg_acc).sum()), n=len(an),
                             cap_pct=100 * cap, analytic_median_pct=100 * float(np.median(an[ok])), pgd_median_pct=100 * float(np.median(pg[ok])),
                             analytic_mean_pct=100 * float(np.mean(an[ok])), pgd_mean_pct=100 * float(np.mean(pg[ok])),
                             share_filter_binds=100 * float(np.mean(an[ok] < cap - 1e-9)),
                             share_analytic_ge_pgd=100 * float(np.mean(an[ok] >= pg[ok] - 1e-7)),
                             mean_gap_pct=100 * float(np.mean(an[ok] - pg[ok])),
                             lp_calls=int(h[f"analytic_lp_calls|{eps}|{tn}"][0])))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "analytic_vs_pgd.csv"), index=False)
print("analytic vs pgd done", flush=True)

# ---------------------------------------------------------------- 4-6. data checks
df, _ = O.load_csvs(a.data)
C, A, y, tt, split, (b1, b2) = O.make_windows(df, cfg)
c = df["close"].to_numpy(); t = pd.to_datetime(df["t"], utc=True).dt.tz_convert(None)   # naive UTC
r1 = np.abs(c[1:] / c[:-1] - 1); r3 = np.abs(c[3:] / c[:-3] - 1)
tt1 = t.iloc[1:].to_numpy(); tt3 = t.iloc[3:].to_numpy()
test_start = b2.tz_convert(None).to_datetime64()
rows = []
for eps in EPS:
    for per, m1, m3 in (("year", np.ones(len(r1), bool), np.ones(len(r3), bool)), ("test", tt1 >= test_start, tt3 >= test_start)):
        rows.append(dict(eps=eps, period=per, share_1h_above=100 * float(np.mean(r1[m1] > eps)), share_3h_above=100 * float(np.mean(r3[m3] > eps)),
                         p95_1h=100 * float(np.quantile(r1[m1], 0.95)), p99_1h=100 * float(np.quantile(r1[m1], 0.99))))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "eps_vs_moves.csv"), index=False)

with torch.no_grad():
    zs = O.filter_stat(O.T(C), cfg["reference_returns"]).numpy()
lr = np.log(C[:, -1] / C[:, -2])
mon = pd.Series(tt).dt.strftime("%Y-%m").to_numpy()
rows = []
for s, name in ((0, "train"), (1, "val"), (2, "test")):
    for mo in sorted(set(mon[split == s])):
        k = (split == s) & (mon == mo)
        rows.append(dict(split=name, month=mo, n=int(k.sum()), vol_1h_pct=100 * float(np.std(lr[k])),
                         **{f"frr_{tn}": 100 * float(np.mean(zs[k] > thrs[tn])) for tn in TN}))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "monthly_frr.csv"), index=False)

ti = tt.tz_convert(None).to_numpy() if hasattr(tt, "tz_convert") else tt
first_in = {}
for s, name in ((1, "val"), (2, "test")):
    k = np.where(split == s)[0]; bd = b1 if s == 1 else b2
    # inputs of the first windows of a split start before its boundary: this is past data, available at publish time
    n_cross = int(np.sum(ti[k] - np.timedelta64(cfg["window_returns"] + 1, "h") < bd.tz_convert(None).to_datetime64()))
    first_in[name] = dict(first_target=str(tt[k[0]]), windows_with_inputs_before_boundary=n_cross)
split_check = dict(boundaries=[str(b1), str(b2)],
                   max_train_target=str(tt[split == 0].max()), min_val_target=str(tt[split == 1].min()),
                   max_val_target=str(tt[split == 1].max()), min_test_target=str(tt[split == 2].min()),
                   no_target_overlap=bool(tt[split == 0].max() < tt[split == 1].min() and tt[split == 1].max() < tt[split == 2].min()),
                   **first_in,
                   note="Split is by target time. A window's inputs are the 25 closes before its target, so the first 25 windows "
                        "of validation and test use closes from the previous split as inputs; these are past prices, available "
                        "when the update is published, so no future information enters. Feature scaling uses training windows only; "
                        "filter thresholds use validation windows only.")
O.write_json(split_check, os.path.join(OUT, "split_check.json"), indent=1)

# ---------------------------------------------------------------- 7. B and C below the no-attack rate
rows = []
for (mod, seed), h in H.items():
    clean, stale = h["clean"], h["stale"]
    for mg in MARG:
        for tn in TN:
            rb = h[f"benign_rej|{tn}"]; ob = outcome_fb(clean, rb, clean, stale, mg)
            for eps in EPS:
                for cond, atk in (("B", "pgd"), ("C", "adaptive_best"), ("C", "best_with_analytic")):
                    k = f"{cond}|{atk}|{eps}|{tn}"; ra = h["rej|" + k]
                    oa = outcome_fb(h["price|" + k], ra, clean, stale, mg)
                    sw = rb & ~ra                                  # rejected without attack, accepted under attack
                    rows.append(dict(model=mod, seed=seed, margin=mg, thr=tn, eps=eps, cond=cond, attack=atk,
                                     benign_asr=100 * ob["success"].mean(), attacked_asr=100 * oa["success"].mean(),
                                     hours_rej_to_acc=int(sw.sum()), lost_stale_successes=int((ob["stale"] & sw & ~oa["success"]).sum()),
                                     hours_acc_to_rej=int((~rb & ra).sum()), new_successes=int((oa["success"] & ~ob["success"]).sum()),
                                     lost_successes=int((ob["success"] & ~oa["success"]).sum())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "below_baseline.csv"), index=False)
print("all post-processing written to", OUT, flush=True)
