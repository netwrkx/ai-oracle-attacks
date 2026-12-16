"""Every number quoted in the Stage 4 v4 report and the paper, computed from the run files, with
assertions behind the sentences that state a pattern. Also writes the paired tests and success-criteria
table for the headline adaptive attack (best_with_analytic) to <run>/post/.

    python src/paper_numbers.py --run results/v4 --v3 results/v3 --out results/v4/paper_numbers.json

Needs: experiment.py run, postprocess.py, model_checks.py and replay_onchain.py outputs in --run;
ablation.csv and strongest_main_seed.csv in --v3 (same code and seed; v4 reproduced v3 exactly).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as O

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--v3", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--figures", default=None, help="folder holding the two figures (default <run>/figures)")
args = ap.parse_args()
R, R3 = args.run, args.v3; P = os.path.join(R, "post"); FIG = args.figures or os.path.join(R, "figures")
a = pd.read_csv(f"{R}/asr_all.csv"); mc = pd.read_csv(f"{R}/mcnemar.csv"); fs = pd.read_csv(f"{R}/forecasters_by_seed.csv")
meta = O.read_json(f"{R}/run_meta.json"); fc = O.read_json(f"{R}/forecasters.json")
ab = pd.read_csv(f"{R3}/ablation.csv"); st = pd.read_csv(f"{R3}/strongest_main_seed.csv")
M = 0.02; SEEDS = sorted(a.seed.unique()); S0 = 42
CB = "best_with_analytic"
EPS = sorted(e for e in a.eps.unique() if e > 0)
f1 = lambda v: f"{v:.1f}"; f2 = lambda v: f"{v:.2f}"


def sel(model, cond, attack, eps, thr, margin=M):
    q = a[(a.model == model) & (a.cond == cond) & (a.attack == attack) & np.isclose(a.eps, eps) & (a.thr == thr) & np.isclose(a.margin, margin)]
    assert len(q) == 10, (model, cond, attack, eps, thr, margin, len(q)); return q


def mean(*k, col="asr", margin=M): return float(sel(*k, margin=margin)[col].mean())


def cell(*k, margin=M):
    q = sel(*k, margin=margin)["asr"]; m, lo, hi = q.mean(), q.min(), q.max()
    return f"{m:.1f} ({lo:.1f}; {hi:.1f})" if round(hi, 1) != round(lo, 1) else f"{m:.1f}"


N = {}
info = fc["info"]
N.update(n_train=info["n_train"], n_val=info["n_val"], n_test=info["n_test"], margin=M, n_eps=len(EPS), eps_max=max(EPS) * 100,
         frr5=meta["frr_test_pct"]["frr5"], frr1=meta["frr_test_pct"]["frr1"], thr5=meta["thresholds"]["frr5"], thr1=meta["thresholds"]["frr1"],
         fig1=f"{FIG}/fig1_asr_vs_eps.png", fig2=f"{FIG}/fig2_asr_vs_eps_over_margin.png")
N["k"] = dict(A2=mean("lstm_price", "A", "pgd", 0.02, "none"), S2=mean("lstm_price", "A", "shift", 0.02, "none"),
              B2=mean("lstm_price", "B", "pgd", 0.02, "frr5"), C2=mean("lstm_price", "C", CB, 0.02, "frr5"),
              C2ab=mean("lstm_price", "C", "adaptive_best", 0.02, "frr5"), C2an=mean("lstm_price", "C", "analytic", 0.02, "frr5"),
              B2s=mean("lstm_price", "B", "pgd", 0.02, "frr1"), C2s=mean("lstm_price", "C", CB, 0.02, "frr1"),
              C3=mean("lstm_price", "C", CB, 0.03, "frr5"), C4=mean("lstm_price", "C", CB, 0.04, "frr5"),
              B4=mean("lstm_price", "B", "pgd", 0.04, "frr5"),
              C_m1=mean("lstm_price", "C", CB, 0.02, "frr5", margin=0.01), C_m3=mean("lstm_price", "C", CB, 0.04, "frr5", margin=0.03),
              C_m1_ratio2=mean("lstm_price", "C", CB, 0.02, "frr5", margin=0.01), C_m3_at3=mean("lstm_price", "C", CB, 0.03, "frr5", margin=0.03),
              A_m3_275=mean("lstm_price", "A", "pgd", 0.0275, "none", margin=0.03), A_m3_25=mean("lstm_price", "A", "pgd", 0.025, "none", margin=0.03),
              A_m3_30=mean("lstm_price", "A", "pgd", 0.03, "none", margin=0.03), A_m1_10=mean("lstm_price", "A", "pgd", 0.01, "none", margin=0.01),
              A_m1_075=mean("lstm_price", "A", "pgd", 0.0075, "none", margin=0.01),
              B_m1=mean("lstm_price", "B", "pgd", 0.01, "frr5", margin=0.01), B_m3_at3=mean("lstm_price", "B", "pgd", 0.03, "frr5", margin=0.03),
              C_m1_at1=mean("lstm_price", "C", CB, 0.01, "frr5", margin=0.01), B_m1_4=mean("lstm_price", "B", "pgd", 0.04, "frr5", margin=0.01))
_asr = pd.read_csv(f"{R}/asr_all.csv")
def _one(model, cond, atk, eps, thr, seed=None, margin=0.02):
    q = _asr[(_asr.model == model) & (_asr.cond == cond) & (_asr.attack == atk) & np.isclose(_asr.eps, eps) & (_asr.thr == thr) & np.isclose(_asr.margin, margin)]
    if seed is not None: q = q[q.seed == seed]
    return float(q.asr.mean())
N["k"].update(C2_main=_one("lstm_price", "C", CB, 0.02, "frr5", seed=S0),
              nv_B225=_one("naive", "B", "pgd", 0.0225, "frr5"), nv_B4=_one("naive", "B", "pgd", 0.04, "frr5"))

# ---------------------------------------------------------------- Table 1: forecast accuracy (unchanged from v3)
names = {"naive": "Last price (no model)", "lstm_price": "LSTM, returns", "lstm_feat": "LSTM with volume features", "ridge_price": "Ridge, returns", "ridge_feat": "Ridge with volume features"}
rows = []
for k in names:
    v = fc["forecasters"][k]
    rows.append([names[k], f2(v["test_rmse"]), f2(v["test_mae"]), "reference", "n/a", "n/a", "n/a"] if k == "naive" else
                [names[k], f2(v["test_rmse"]), f2(v["test_mae"]), f2(0.0 if abs(v["rmse_gain_pct"]) < 0.005 else v["rmse_gain_pct"]),
                 f2(v["dm"]["dm_stat"]), f2(v["dm"]["p_one_sided"]), f1(100 * v["dir_acc"])])
N["t1"] = dict(head=["Model", "RMSE, USD", "MAE, USD", "RMSE gain, %", "DM statistic", "p, one-sided", "Direction correct, %"], rows=rows)
g = fs.groupby("model").rmse_gain_pct
# forecasters_by_seed.csv holds the nine non-main seeds; the main seed comes from forecasters.json
fs_all = pd.concat([fs[["model", "seed", "rmse_gain_pct"]], pd.DataFrame([dict(model=m, seed=S0, rmse_gain_pct=fc["forecasters"][m]["rmse_gain_pct"]) for m in ["lstm_price", "lstm_feat"]])])
assert fs_all.groupby("model").seed.nunique().eq(10).all()
g = fs_all.groupby("model").rmse_gain_pct
N["seedgain"] = {m: dict(mean=float(g.mean()[m]), min=float(g.min()[m]), max=float(g.max()[m]), n_pos=int((fs_all[fs_all.model == m].rmse_gain_pct > 0).sum())) for m in ["lstm_price", "lstm_feat"]}

# ---------------------------------------------------------------- Table 2: success at the 2% margin
E2 = [0.0175, 0.02, 0.0225, 0.03, 0.04]
spec = [("**LSTM on returns**",), ("A, price shift", "lstm_price", "A", "shift", "none"), ("A, FGSM", "lstm_price", "A", "fgsm", "none"),
        ("A, PGD", "lstm_price", "A", "pgd", "none"), ("B, filter, unaware attacker", "lstm_price", "B", "pgd", "frr5"),
        ("C, filter, adaptive attacker", "lstm_price", "C", CB, "frr5"),
        ("**LSTM with volume features**",), ("A, price shift", "lstm_feat", "A", "shift", "none"), ("A, PGD", "lstm_feat", "A", "pgd", "none"),
        ("B, filter, unaware attacker", "lstm_feat", "B", "pgd", "frr5"), ("C, filter, adaptive attacker", "lstm_feat", "C", CB, "frr5"),
        ("**Last-price oracle**",), ("A, price shift", "naive", "A", "shift", "none"), ("B, filter, unaware attacker", "naive", "B", "pgd", "frr5"),
        ("C, filter, adaptive attacker", "naive", "C", CB, "frr5")]
N["t2"] = dict(head=["Oracle and condition"] + [f"ε = {e*100:g}%" for e in E2],
               rows=[[x[0]] + [""] * len(E2) if len(x) == 1 else [x[0]] + [cell(x[1], x[2], x[3], e, x[4]) for e in E2] for x in spec])

# ---------------------------------------------------------------- paired tests from the hour-level files
H = {(m, s): O.load_hourly(f"{R}/hourly/{m}_seed{s}.npz") for m in ["lstm_price", "lstm_feat", "naive"] for s in SEEDS}


def succ(rec, key, margin=M):
    pub, rej = rec["scen"][key]; return O.outcome(pub, rej, rec["clean"], rec["stale"], margin)["success"]


rows = []
for (m, s), rec in H.items():
    for e in [x for x in EPS if x >= M - 1e-12]:
        A_ = succ(rec, ("A", "pgd", e, "none"))
        for tn in ["frr5", "frr1"]:
            for att, key in (("B", ("B", "pgd", e, tn)), ("C", ("C", CB, e, tn))):
                X = succ(rec, key); r = O.mcnemar(A_, X)
                rows.append(dict(model=m, seed=s, eps=e, thr=tn, attacker=att, A=100 * A_.mean(), F=100 * X.mean(), **r))
pt = pd.DataFrame(rows); pt.to_csv(f"{P}/paired_v4.csv", index=False)
crit = []
for (m, tn, att, e), q in pt.groupby(["model", "thr", "attacker", "eps"]):
    Am, Fm = q.A.mean(), q.F.mean(); rel = 100 * (Am - Fm) / Am if Am > 0 else np.nan
    sig = int(((q.p < 0.05) & (q.x_only > q.y_only)).sum())
    crit.append(dict(model=m, thr=tn, attacker=att, eps=e, A=Am, F=Fm, rel_drop=rel, sig_seeds=sig, stat_ok=sig >= 8, prac_ok=rel >= 50, met=(sig >= 8) and (rel >= 50)))
crit = pd.DataFrame(crit); crit.to_csv(f"{P}/criteria_eval_v4.csv", index=False)
# Wilcoxon across seeds and the block bootstrap for C (strongest adaptive), eps = 2%
q5 = pt[(pt.model == "lstm_price") & np.isclose(pt.eps, 0.02) & (pt.thr == "frr5") & (pt.attacker == "C")]
q1 = pt[(pt.model == "lstm_price") & np.isclose(pt.eps, 0.02) & (pt.thr == "frr1") & (pt.attacker == "C")]
qb5 = pt[(pt.model == "lstm_price") & np.isclose(pt.eps, 0.02) & (pt.thr == "frr5") & (pt.attacker == "B")]
wl = lambda q: dict(mean=float((q.A - q.F).mean()), min=float((q.A - q.F).min()), max=float((q.A - q.F).max()), sd=float((q.A - q.F).std(ddof=1)),
                    p=float(stats.wilcoxon((q.A - q.F).values, alternative="greater").pvalue), nsig=int(((q.p < 0.05) & (q.x_only > q.y_only)).sum()),
                    maxp=float(q.p.max()), x_only=float(q.x_only.mean()), y_only=float(q.y_only.mean()))
rec0 = H[("lstm_price", S0)]
A0 = succ(rec0, ("A", "pgd", 0.02, "none")).astype(float); C0 = succ(rec0, ("C", CB, 0.02, "frr5")).astype(float)
idx = O.block_bootstrap_idx(len(A0), 24, 2000, S0); bsd = 100 * (A0 - C0)[idx].mean(1)
N["paired"] = dict(C5=wl(q5), C1=wl(q1), B5=wl(qb5), boot_lo=float(np.percentile(bsd, 2.5)), boot_hi=float(np.percentile(bsd, 97.5)), boot_est=float(100 * (A0 - C0).mean()))
O.write_json(dict(model="lstm_price", seed=S0, eps=0.02, thr="frr5", quantity="A_minus_C(best_with_analytic)", block_hours=24, resamples=2000,
               estimate=N["paired"]["boot_est"], ci_lo=N["paired"]["boot_lo"], ci_hi=N["paired"]["boot_hi"]), f"{P}/bootstrap_main_seed_best_with_analytic.json", indent=1)

# ---------------------------------------------------------------- fallback policies (Table 3)
fb = pd.read_csv(f"{P}/fallback.csv")
fq = lambda pol, cond, atk, eps, tn, col="asr": float(fb[(fb.model == "lstm_price") & (fb.policy == pol) & (fb.cond == cond) & (fb.attack == atk) & np.isclose(fb.eps, eps) & (fb.thr == tn) & np.isclose(fb.margin, M)][col].mean())
rows = []
for tn, tl in (("frr5", "5%"), ("frr1", "1%")):
    for cond, atk, eps, lab in (("benign", "none", 0.0, "No attack"), ("B", "pgd", 0.02, "B, unaware, ε = 2%"), ("C", CB, 0.02, "C, adaptive, ε = 2%")):
        rows.append([f"{tl} threshold", lab] + [f"{fq(p, cond, atk, eps, tn):.2f} ({fq(p, cond, atk, eps, tn, 'asr_stale'):.2f})" for p in ("hold", "pause", "twap6")])
N["t3"] = dict(head=["Filter", "Traffic", "Hold previous price", "Pause liquidations", "6-hour TWAP"], rows=rows)
N["fb"] = dict(ben5_hold=fq("hold", "benign", "none", 0, "frr5"), ben5_twap=fq("twap6", "benign", "none", 0, "frr5"), ben5_pause=fq("pause", "benign", "none", 0, "frr5"),
               ben1_hold=fq("hold", "benign", "none", 0, "frr1"), ben1_twap=fq("twap6", "benign", "none", 0, "frr1"),
               B5_hold=fq("hold", "B", "pgd", 0.02, "frr5"), B5_pause=fq("pause", "B", "pgd", 0.02, "frr5"), B5_twap=fq("twap6", "B", "pgd", 0.02, "frr5"),
               B5_twap_stale=fq("twap6", "B", "pgd", 0.02, "frr5", "asr_stale"), B5_hold_stale=fq("hold", "B", "pgd", 0.02, "frr5", "asr_stale"),
               C5_hold=fq("hold", "C", CB, 0.02, "frr5"), C5_pause=fq("pause", "C", CB, 0.02, "frr5"), C5_twap=fq("twap6", "C", CB, 0.02, "frr5"),
               max_stale_twap=float(fb[(fb.policy == "twap6") & np.isclose(fb.margin, M) & (fb.cond != "benign")].asr_stale.max()),
               max_stale_hold=float(fb[(fb.policy == "hold") & np.isclose(fb.margin, M) & (fb.cond != "benign")].asr_stale.max()))

# ---------------------------------------------------------------- deviation check (Table 4)
dv = pd.read_csv(f"{P}/deviation.csv"); dd = pd.read_csv(f"{P}/deviation_d.csv"); co = pd.read_csv(f"{P}/continuity.csv")
dq = lambda chk, filt, att, eps, mg=M, col="asr", model="lstm_price": float(dv[(dv.model == model) & (dv.check == chk) & (dv.filt == filt) & (dv.attacker == att) & np.isclose(dv.eps, eps) & np.isclose(dv.margin, mg)][col].mean())
dmd = dd[dd.model == "lstm_price"].groupby("check")[["d_pct", "val_frr", "test_frr"]].mean()
rows = []
for chk, lab in (("dev5", "5%"), ("dev1", "1%")):
    rows.append([f"{lab} (d = {dmd.loc[chk, 'd_pct']:.2f}%)", f"{dmd.loc[chk, 'test_frr']:.2f}", f2(dq(chk, 'none', 'none', 0.0)),
                 f1(dq(chk, "none", "unaware", 0.02)), f1(dq(chk, "none", "adaptive", 0.02)), f1(dq(chk, "frr5", "adaptive", 0.02)),
                 f1(dq(chk, "none", "adaptive", 0.02, mg=0.01)), f1(dq(chk, "none", "adaptive", 0.04, mg=0.03))])
N["t4"] = dict(head=["Deviation check, benign rejection target", "Benign rejected, %", "No attack", "Unaware, ε = 2%", "Adaptive, ε = 2%",
                     "Adaptive with z-filter, ε = 2%", "Adaptive, margin 1%, ε = 2%", "Adaptive, margin 3%, ε = 4%"], rows=rows)
cs = lambda chk, filt, eps, mg: float(co[(co.check == chk) & (co.filt == filt) & np.isclose(co.eps, eps) & np.isclose(co.margin, mg)].asr_search.iloc[0])
d0 = lambda chk, filt, eps, mg: float(dv[(dv.model == "lstm_price") & (dv.seed == S0) & (dv.check == chk) & (dv.filt == filt) & (dv.attacker == "adaptive") & np.isclose(dv.eps, eps) & np.isclose(dv.margin, mg)].asr.iloc[0])
gaps_none = [abs(d0(c, "none", e, mg) - cs(c, "none", e, mg)) for c in ("dev5", "dev1") for e in (0.01, 0.02, 0.03) for mg in (0.01, 0.02, 0.03)]
N["dev"] = dict(d5=float(dmd.loc["dev5", "d_pct"]), d1=float(dmd.loc["dev1", "d_pct"]), frr5=float(dmd.loc["dev5", "test_frr"]), frr1=float(dmd.loc["dev1", "test_frr"]),
                d5_lo=float(dd[(dd.model == "lstm_price") & (dd.check == "dev5")].d_pct.min()), d5_hi=float(dd[(dd.model == "lstm_price") & (dd.check == "dev5")].d_pct.max()),
                d1_lo=float(dd[(dd.model == "lstm_price") & (dd.check == "dev1")].d_pct.min()), d1_hi=float(dd[(dd.model == "lstm_price") & (dd.check == "dev1")].d_pct.max()),
                nonatt_m3=dq("dev5", "none", "none", 0.0, mg=0.03),
                ad5=dq("dev5", "none", "adaptive", 0.02), ad1=dq("dev1", "none", "adaptive", 0.02), ad5_40=dq("dev5", "none", "adaptive", 0.04),
                ad1_40=dq("dev1", "none", "adaptive", 0.04), un5=dq("dev5", "none", "unaware", 0.02), un1=dq("dev1", "none", "unaware", 0.02),
                ad5f=dq("dev5", "frr5", "adaptive", 0.02), ad1f=dq("dev1", "frr5", "adaptive", 0.02),
                ad5_m1=dq("dev5", "none", "adaptive", 0.02, mg=0.01), ad5_m3=dq("dev5", "none", "adaptive", 0.04, mg=0.03),
                ad1_m1=dq("dev1", "none", "adaptive", 0.02, mg=0.01), ad1_m3=dq("dev1", "none", "adaptive", 0.04, mg=0.03),
                stale5=dq("dev5", "none", "none", 0.0), stale1=dq("dev1", "none", "none", 0.0),
                cont_maxgap=float(max(gaps_none)), search_f5_d1=cs("dev1", "frr5", 0.02, 0.02), assume_f5_d1=d0("dev1", "frr5", 0.02, 0.02),
                search_f5_d5=cs("dev5", "frr5", 0.02, 0.02), assume_f5_d5=d0("dev5", "frr5", 0.02, 0.02),
                step_gap_max=float(co.max_step_gap_pct.max()))

# ---------------------------------------------------------------- analytic bound against PGD
an = pd.read_csv(f"{P}/analytic_vs_pgd.csv")
aq = lambda m, tn, e, col: float(an[(an.model == m) & (an.thr == tn) & np.isclose(an.eps, e)][col].mean())
N["an"] = {f"{tn}_{int(round(e*1e4))}": dict(cap=aq("lstm_price", tn, e, "cap_pct"), an=aq("lstm_price", tn, e, "analytic_mean_pct"), pgd=aq("lstm_price", tn, e, "pgd_mean_pct"),
                                             binds=aq("lstm_price", tn, e, "share_filter_binds"), ge=float(an[(an.thr == tn) & np.isclose(an.eps, e)].share_analytic_ge_pgd.min()),
                                             lp=aq("lstm_price", tn, e, "lp_calls"), only_an=aq("lstm_price", tn, e, "hours_only_analytic")) for tn in ("frr5", "frr1") for e in (0.01, 0.02, 0.03, 0.04)}
N["an_min_ge"] = float(an.share_analytic_ge_pgd.min())
N["an_asr"] = {f"{int(round(e*1e4))}": dict(an=mean("lstm_price", "C", "analytic", e, "frr5"), ab=mean("lstm_price", "C", "adaptive_best", e, "frr5"), bwa=mean("lstm_price", "C", CB, e, "frr5"))
               for e in (0.02, 0.03, 0.04)}

# ---------------------------------------------------------------- data checks
ev = pd.read_csv(f"{P}/eps_vs_moves.csv")
eq = lambda e, per, col: float(ev[np.isclose(ev.eps, e) & (ev.period == per)][col].iloc[0])
N["moves"] = {f"{int(round(e*1e4))}": dict(y1=eq(e, "year", "share_1h_above"), t1=eq(e, "test", "share_1h_above"), y3=eq(e, "year", "share_3h_above"), t3=eq(e, "test", "share_3h_above"))
              for e in (0.01, 0.02, 0.03, 0.04)}
N["moves_p"] = dict(p95_year=eq(0.02, "year", "p95_1h"), p99_year=eq(0.02, "year", "p99_1h"), p95_test=eq(0.02, "test", "p95_1h"), p99_test=eq(0.02, "test", "p99_1h"))
mf = pd.read_csv(f"{P}/monthly_frr.csv")
N["monthly"] = mf.to_dict("records")
N["split"] = O.read_json(f"{P}/split_check.json")
N["lat"] = O.read_json(f"{P}/latency.json")
bb = pd.read_csv(f"{P}/below_baseline.csv")
bq = bb[(bb.model == "lstm_price") & np.isclose(bb.margin, M) & (bb.thr == "frr5") & (bb.cond == "C") & (bb.attack == CB) & np.isclose(bb.eps, 0.0075)].mean(numeric_only=True)
bqB = bb[(bb.model == "lstm_price") & np.isclose(bb.margin, M) & (bb.thr == "frr5") & (bb.cond == "B") & np.isclose(bb.eps, 0.005)].mean(numeric_only=True)
N["below"] = dict(ben=float(bq.benign_asr), ben_hours=float(bq.benign_asr) * N["n_test"] / 100, C=float(bq.attacked_asr), C_r2a=float(bq.hours_rej_to_acc), C_lost=float(bq.lost_stale_successes),
                  C_new=float(bq.new_successes), B=float(bqB.attacked_asr), B_lost=float(bqB.lost_stale_successes), B_a2r=float(bqB.hours_acc_to_rej), B_r2a=float(bqB.hours_rej_to_acc))

# ---------------------------------------------------------------- v3 ablation and strongest attack (same code and seed)
abq = lambda e, rs: float(ab[np.isclose(ab.eps, e) & (ab.restarts == rs)].asr.unique()[0])
sq = lambda m, e, t: float(st[(st.model == m) & np.isclose(st.eps, e) & (st.thr == t) & np.isclose(st.margin, M)].asr.iloc[0])
N["abl"] = dict(r1_2=abq(0.02, 1), r5_2=abq(0.02, 5), r1_3=abq(0.03, 1), r5_3=abq(0.03, 5), st2=sq("lstm_price", 0.02, "frr5"), st3=sq("lstm_price", 0.03, "frr5"),
                st175=sq("lstm_price", 0.0175, "frr5"), st175_1=sq("lstm_price", 0.0175, "frr1"),
                a175=float(a[(a.model == "lstm_price") & (a.cond == "A") & (a.attack == "pgd") & np.isclose(a.eps, 0.0175) & (a.thr == "none") & np.isclose(a.margin, M) & (a.seed == S0)].asr.iloc[0]),
                pen_no_effect=bool(all(ab[np.isclose(ab.eps, e) & (ab.restarts == rs)].asr.nunique() == 1 for e in ab.eps.unique() for rs in ab.restarts.unique())))

# ---------------------------------------------------------------- criteria summary
L = crit[crit.model.isin(["lstm_price", "lstm_feat"])]
u5 = L[(L.thr == "frr5") & (L.attacker == "B")]; u1 = L[(L.thr == "frr1") & (L.attacker == "B")]; ad = L[L.attacker == "C"]
N["crit"] = dict(u5_all=bool(u5.met.all()), u5_lo=float(u5.rel_drop.min()), u5_hi=float(u5.rel_drop.max()), u1_met=int(u1.met.sum()), u1_n=len(u1),
                 ad_any=bool(ad.met.any()), ad_max=float(ad.rel_drop.max()), ad_max5=float(ad[ad.thr == "frr5"].rel_drop.max()), n_eps_ge=len(u5) // 2)

# ---------------------------------------------------------------- checks behind sentences (fail loudly if a claim does not hold)
att = a[(a.cond.isin(["B", "C"])) & np.isclose(a.margin, M)]
N["max_stale"] = float(att.asr_stale.max()); N["ben5"] = mean("lstm_price", "benign", "none", 0.0, "frr5")
b2 = sel("lstm_price", "B", "pgd", 0.02, "frr5").mean(numeric_only=True); N["b2"] = dict(rejected=float(b2.rejected), stale=float(b2.asr_stale))
lp = lambda m, c, at, e, t, mg=M: mean(m, c, at, e, t, margin=mg)
assert np.isclose(lp("naive", "A", "shift", 0.02, "none"), 0) and np.isclose(lp("naive", "A", "shift", 0.0225, "none"), 100)
assert all(np.isclose(lp(m, "A", at, e, "none"), 0) for m in ["lstm_price", "lstm_feat", "naive"] for at in ["shift", "fgsm", "pgd"] for e in EPS if e <= 0.0125)
q15 = sel("lstm_price", "A", "pgd", 0.015, "none")["asr"]; N["n15"] = int(round(q15.max() * N["n_test"] / 100)); assert int((q15 > 0).sum()) == 1
assert all(np.isclose(lp(m, "A", "shift", 0.015, "none"), 0) for m in ["lstm_price", "lstm_feat", "naive"]) and np.isclose(lp("lstm_feat", "A", "pgd", 0.015, "none"), 0)
assert N["paired"]["C5"]["nsig"] == 10 and N["paired"]["B5"]["nsig"] == 10
assert N["dev"]["cont_maxgap"] < 1.0
assert all(np.isclose(lp(m, "A", at, e, "none"), 100) for m in ["lstm_price", "lstm_feat", "naive"] for at in ["shift", "pgd"] for e in EPS if e >= 0.0225)
N["checks"] = dict(alllower_C=bool(all((pt[(pt.model == "lstm_price") & (pt.attacker == "C") & (pt.eps >= 0.02)].eval("A > F")).values)),
                   alllower_BC=bool(all((pt[(pt.model == "lstm_price") & (pt.eps >= 0.02)].eval("A > F")).values)))
assert N["checks"]["alllower_BC"] and N["paired"]["B5"]["maxp"] < 0.001 and N["paired"]["C5"]["maxp"] < 0.001

# ---------------------------------------------------------------- margin tables (1% and 3%), LSTM on returns, full grid
for mg, key in ((0.01, "tm1"), (0.03, "tm3")):
    rows = []
    for e in EPS:
        rows.append([f"{e*100:g}"] + [f1(lp("lstm_price", c, at, e, t, mg)) for c, at, t in [("A", "shift", "none"), ("A", "pgd", "none"), ("B", "pgd", "frr5"), ("C", CB, "frr5"), ("B", "pgd", "frr1"), ("C", CB, "frr1")]]
                    + [f1(lp("naive", "A", "shift", e, "none", mg)), f1(lp("naive", "C", CB, e, "frr5", mg))])
    N[key] = dict(head=["ε, %", "A shift", "A PGD", "B 5%", "C 5%", "B 1%", "C 1%", "Last price, A", "Last price, C 5%"], rows=rows)


# ---------------------------------------------------------------- appendix tables (Stage 4 report)
app = []
for model, lab in [("lstm_price", "LSTM on returns"), ("lstm_feat", "LSTM with volume features"), ("naive", "Last-price oracle")]:
    rows = [[f"{e*100:g}"] + [f1(mean(model, c, at, e, t)) for c, at, t in [("A", "shift", "none"), ("A", "fgsm", "none"), ("A", "pgd", "none"), ("B", "pgd", "frr5"),
            ("C", "adaptive_pgd", "frr5"), ("C", "line_search", "frr5"), ("C", "analytic", "frr5"), ("C", CB, "frr5"), ("B", "pgd", "frr1"), ("C", CB, "frr1")]] for e in EPS]
    app.append(dict(title=f"{lab}: attack success rate (%) over the ε grid, 2% margin, mean over 10 seeds; C best is the per-hour best of the three adaptive attacks",
                    head=["ε, %", "A shift", "A FGSM", "A PGD", "B 5%", "C PGD 5%", "C line 5%", "C LP 5%", "C best 5%", "B 1%", "C best 1%"], rows=rows, widths=[0.9] + [1] * 10))
rows = []
for model in ["lstm_price", "lstm_feat", "naive"]:
    for t in ["frr5", "frr1"]:
        for c, at in [("B", "pgd"), ("C", CB)]:
            q = sel(model, c, at, 0.02, t).mean(numeric_only=True)
            rows.append([{"lstm_price": "LSTM returns", "lstm_feat": "LSTM volume", "naive": "Last price"}[model], f"{c}, {t[3]}%", f1(q.asr), f2(q.asr_attack), f2(q.asr_stale), f1(q.rejected), f2(q.benign_asr_same_filter), f2(q.net_attack_attributable)])
app.append(dict(title="Success split by cause at ε = 2% and a 2% margin, hold fallback, mean over 10 seeds (%)",
                head=["Oracle", "Condition", "Total", "Accepted attack", "Stale price", "Rejected", "Benign rate, same filter", "Net attack-attributable"], rows=rows, widths=[1.4, 1.1, 1, 1, 1, 1, 1.1, 1.2]))
rows = []
for m, lab in [("lstm_price", "LSTM returns"), ("lstm_feat", "LSTM volume"), ("naive", "Last price")]:
    for t in ["frr5", "frr1"]:
        for att in ["B", "C"]:
            e0 = 0.02 if m != "naive" else 0.0225
            q = pt[(pt.model == m) & np.isclose(pt.eps, e0) & (pt.thr == t) & (pt.attacker == att)]; dd_ = q.A - q.F
            pw = float(stats.wilcoxon(dd_.values, alternative="greater").pvalue) if (dd_ != 0).any() else float("nan")
            rows.append([lab, f"A vs {att}, {t[3]}%, ε = {e0*100:g}%", f"{q.x_only.mean():.1f}", f"{q.y_only.mean():.1f}", f"{int(((q.p < 0.05) & (q.x_only > q.y_only)).sum())} of 10",
                         f"{dd_.mean():.1f} ({dd_.min():.1f} to {dd_.max():.1f})", f"{dd_.std(ddof=1):.1f}", f"{pw:.3f}"])
app.append(dict(title="Paired tests just above the 2% margin (ε = 2%; ε = 2.25% for the last-price oracle, which cannot be attacked at 2%); C is the per-hour best of the three adaptive attacks (single-restart PGD, line search, linear program)",
                head=["Oracle", "Pair, threshold", "Hours only A succeeds (mean)", "Hours only filtered succeeds (mean)", "McNemar p < 0.05", "Drop, points: mean (range)", "SD", "Wilcoxon p"],
                rows=rows, widths=[1.2, 1.9, 1.1, 1.2, 1.0, 1.7, 0.7, 0.9]))
rows = [[f"{r.eps*100:g}", f"{r.penalty:g}", f"{r.steps}", f"{r.restarts}", f1(r.asr), f1(r.rejected), f"{r.seconds:.1f}"] for r in ab.itertuples()]
app.append(dict(title="Ablation of the penalised adaptive PGD, main seed, LSTM on returns, 5% threshold, 2% margin (v3 run; code and seed unchanged in v4, which reproduced v3 exactly)",
                head=["ε, %", "Penalty λ", "Steps", "Restarts", "Success, %", "Rejected, %", "Seconds"], rows=rows, widths=[1] * 7))
rows = [[lab] + [f"{sq(m, e, 'frr5'):.1f} / {sq(m, e, 'frr1'):.1f}" for e in [0.0175, 0.02, 0.0225, 0.025, 0.03]] for m, lab in [("lstm_price", "LSTM returns"), ("lstm_feat", "LSTM volume"), ("naive", "Last price")]]
app.append(dict(title="Five-restart penalised PGD combined with the line search, main seed, 2% margin: success (%) at the 5% / 1% threshold (v3 run)",
                head=["Oracle"] + [f"ε = {e*100:g}%" for e in [0.0175, 0.02, 0.0225, 0.025, 0.03]], rows=rows, widths=[1.5, 1, 1, 1, 1, 1]))
for key, mg in (("tm1", "1%"), ("tm3", "3%")):
    app.append(dict(title=f"Attack success rate (%) at a {mg} margin over the full ε grid, mean over 10 seeds; C is the per-hour best of the three adaptive attacks (single-restart PGD, line search, linear program)", head=N[key]["head"], rows=N[key]["rows"], widths=[0.9] + [1] * 8))
rows = []
for m, lab in [("lstm_price", "LSTM returns"), ("lstm_feat", "LSTM volume"), ("naive", "Last price")]:
    for chk in ("dev5", "dev1"):
        dm_ = dd[(dd.model == m) & (dd.check == chk)]
        rows.append([lab, chk[3] + "%", f"{dm_.d_pct.mean():.2f}", f"{dm_.test_frr.mean():.2f}"] +
                    [f1(dq(chk, "none", "unaware", 0.02, model=m)), f1(dq(chk, "none", "adaptive", 0.02, model=m)), f1(dq(chk, "frr5", "adaptive", 0.02, model=m)),
                     f1(dq(chk, "none", "adaptive", 0.02, mg=0.01, model=m)), f1(dq(chk, "none", "adaptive", 0.04, mg=0.03, model=m))])
app.append(dict(title="Deviation check on the oracle output for all three oracles: limit d, benign rejection on test data, and attack success (%), mean over 10 seeds",
                head=["Oracle", "Target", "d, %", "Benign rejected, %", "Unaware, ε 2%", "Adaptive, ε 2%", "Adaptive + z-filter, ε 2%", "Adaptive, margin 1%", "Adaptive, margin 3%, ε 4%"],
                rows=rows, widths=[1.3, 0.8, 0.8, 1, 1, 1, 1.2, 1.1, 1.2]))
rows = [[f"{c}", f"{e*100:g}", f2(cs(c, f_, e, 0.02)), f2(d0(c, f_, e, 0.02)), {"none": "none", "frr5": "5%", "frr1": "1%"}[f_]]
        for c in ("dev5", "dev1") for f_ in ("none", "frr5") for e in (0.02, 0.03)]
app.append(dict(title="Adaptive attacker against the deviation check on the main seed, 2% margin: success (%) from a search along the PGD path against the continuity assumption",
                head=["Check", "ε, %", "Search along PGD path", "Continuity assumption", "z-filter"], rows=rows, widths=[1, 1, 1.4, 1.4, 1]))
rows = []
for tn in ("frr5", "frr1"):
    for e in (0.01, 0.02, 0.03, 0.04):
        v = N["an"][f"{tn}_{int(round(e*1e4))}"]
        rows.append([f"{tn[3]}%", f"{e*100:g}", f2(v["cap"]), f1(v["binds"]), f2(v["an"]), f2(v["pgd"]), f"{v['only_an']:.1f}", f"{v['lp']:.0f}"])
app.append(dict(title="Largest undetectable fall of the newest price (linear program) against the fall reached by penalised PGD, LSTM on returns, mean over 10 seeds",
                head=["Threshold", "ε, %", "Bound without filter, %", "Hours filter binds, %", "LP fall, %", "PGD fall, %", "Hours only LP accepted", "Windows needing LP solver"],
                rows=rows, widths=[1, 0.8, 1.2, 1.2, 1, 1, 1.2, 1.2]))
rows = [[f"{r.eps*100:g}", r.period, f"{r.share_1h_above:.2f}", f"{r.share_3h_above:.2f}"] for r in ev.itertuples()]
app.append(dict(title=f"Share of natural moves larger than ε (%): one-hour and three-hour changes of the close, whole year and test period; 95th and 99th percentile of the one-hour move: {N['moves_p']['p95_year']:.2f}% and {N['moves_p']['p99_year']:.2f}% (year), {N['moves_p']['p95_test']:.2f}% and {N['moves_p']['p99_test']:.2f}% (test)",
                head=["ε, %", "Period", "1-hour move > ε", "3-hour move > ε"], rows=rows, widths=[1, 1, 1.4, 1.4]))
rows = [[r["split"], r["month"], f"{r['n']}", f"{r['vol_1h_pct']:.2f}", f"{r['frr_frr5']:.2f}", f"{r['frr_frr1']:.2f}"] for r in N["monthly"]]
app.append(dict(title="Filter false-rejection rate and volatility per month (thresholds set on the validation months)",
                head=["Split", "Month", "Windows", "Hourly volatility, %", "Rejected, 5% threshold, %", "Rejected, 1% threshold, %"], rows=rows, widths=[1, 1, 1, 1.3, 1.4, 1.4]))
L_ = N["lat"]
app.append(dict(title=f"Time per oracle update over {L_['runs']:,} runs, LSTM on returns, two CPU threads (ms)",
                head=["Measure", "Median", "95th percentile", "Mean"],
                rows=[[lab, f"{L_[k]['median_ms']:.3f}", f"{L_[k]['p95_ms']:.3f}", f"{L_[k]['mean_ms']:.3f}"] for k, lab in
                      (("plain", "Oracle without filter"), ("filter_only", "Filter alone"), ("filtered", "Oracle with filter"), ("paired_added", "Added by the filter, per run"))],
                widths=[2.2, 1, 1, 1]))

# ---------------------------------------------------------------- on-chain replay with the richer contract
OC = f"{R}/onchain_v4"
if os.path.exists(f"{OC}/meta.json"):
    cm = O.read_json(f"{OC}/meta.json"); sc = pd.read_csv(f"{OC}/scenarios.csv")
    assert cm["all_agree"] and cm["asr_vs_asr_all_max_abs_diff"] < 1e-9, cm
    main = sc[sc.seed == S0]; oth = sc[sc.seed != S0]
    att = sc[(sc.cond != "benign") & (sc.liquidations > 0)]
    w = att.liquidations
    pick = lambda d, c, at, e, t: d[(d.cond == c) & (d.attack == at) & np.isclose(d.eps, e) & (d.thr == t)]
    c2 = pick(main, "C", CB, 0.02, "frr5").iloc[0]; a2 = pick(main, "A", "pgd", 0.02, "none").iloc[0]
    per_seed = {int(s): dict(A=float(pick(sc[sc.seed == s], "A", "pgd", 0.02, "none").asr.iloc[0]), B=float(pick(sc[sc.seed == s], "B", "pgd", 0.02, "frr5").asr.iloc[0]),
                        C=float(pick(sc[sc.seed == s], "C", CB, 0.02, "frr5").asr.iloc[0])) for s in SEEDS}
    N["chain_eps2_prof"] = [float(pick(main, c, at, 0.02, t).profit_usd_mean_per_liq.iloc[0]) for c, at, t in [("A", "pgd", "none"), ("C", CB, "frr5"), ("B", "pgd", "frr5")]]
    N["chain"] = dict(tx=int(cm["transactions"]), scen=int(cm["scenarios"]), scen_main=int(len(main)), scen_other=int(len(oth)), tx_main=int(main.n.sum()), tx_other=int(oth.n.sum()),
                      gas_med=cm["gas_median"], gas_p95=cm["gas_p95"], gas_med_liq=cm["gas_median_liquidated"], gas_p95_liq=cm["gas_p95_liquidated"],
                      gas_med_no=cm["gas_median_not_liquidated"], gas_p95_no=cm["gas_p95_not_liquidated"], seconds=cm["seconds"],
                      prof_mean=float((att.profit_usd_mean_per_liq * w).sum() / w.sum()), prof_med_lo=float(att.profit_usd_median_per_liq.min()), prof_med_hi=float(att.profit_usd_median_per_liq.max()),
                      c2_liq=int(c2.liquidations), c2_profit=float(c2.profit_usd_total), c2_prof_per=float(c2.profit_usd_mean_per_liq),
                      a2_liq=int(a2.liquidations), a2_profit=float(a2.profit_usd_total), a2_prof_per=float(a2.profit_usd_mean_per_liq),
                      liq_on_rej=int(sc.liquidations_on_rejected.sum()), per_seed=per_seed)
    rows = []
    for c, at, t, lab in [("benign", "none", "none", "No attack, no filter"), ("benign", "none", "frr5", "No attack, 5% filter"), ("A", "pgd", "none", "A, PGD"),
                          ("B", "pgd", "frr5", "B, 5% filter"), ("C", CB, "frr5", "C, 5% filter"), ("B", "pgd", "frr1", "B, 1% filter"), ("C", CB, "frr1", "C, 1% filter")]:
        e = 0.0 if c == "benign" else 0.02
        q = pick(main, c, at, e, t).iloc[0]
        rows.append([lab, f"{int(q.liquidations)}", f"{q.asr:.1f}", f"{q.profit_usd_total:,.0f}", f"{q.profit_usd_mean_per_liq:.2f}" if q.liquidations else "n/a", f"{q.gas_median:,.0f}"])
    N["tchain"] = dict(head=["Scenario (main seed, ε = 2%)", "Liquidations", "Success, %", "Liquidator profit at clean price, USD", "Per liquidation, USD", "Gas, median"], rows=rows)
    N["scen_list"] = sorted(set(f"{r.cond}|{r.attack}|{r.thr}" for r in sc.itertuples()))
    app.append(dict(title="On-chain replay with the richer lending contract, main seed, 2% margin", head=N["tchain"]["head"], rows=N["tchain"]["rows"], widths=[2, 1, 1, 1.5, 1.2, 1]))
    rows = [[f"{s}", f1(v["A"]), f1(v["B"]), f1(v["C"])] for s, v in per_seed.items()]
    app.append(dict(title="On-chain success (%) at ε = 2% for every seed, 2% margin, 5% filter", head=["Seed", "A, PGD", "B, unaware", "C, adaptive"], rows=rows, widths=[1, 1, 1, 1]))
# ---------------------------------------------------------------- multi-hour campaigns (src/campaign.py)
CP = f"{R}/campaign"
if os.path.exists(f"{CP}/campaign.csv"):
    cp = pd.read_csv(f"{CP}/campaign.csv"); bs = pd.read_csv(f"{CP}/benign_sequential.csv"); cmeta = O.read_json(f"{CP}/campaign_meta.json")
    lp = cp[cp.model == "lstm_price"]

    E3 = 0.03   # campaigns are reported one grid step above the 2% margin, where all three oracles behave alike
    def cq(defn, H, eps=E3, m=0.02, col="success_pct", model="lstm_price", agg="mean"):
        q = cp[(cp.model == model) & (cp.defence == defn) & (cp.H == H) & np.isclose(cp.eps, eps) & np.isclose(cp.margin, m)][col]
        assert len(q), (defn, H, eps, m, model)
        return float(getattr(q, agg)())
    Hs = [1, 2, 3, 6, 12, 24]
    curve = lambda d, eps=E3, m=0.02: {f"h{h}": cq(d, h, eps, m) for h in Hs}
    bl = bs[bs.model == "lstm_price"].drop(columns=["model"]).groupby("defence").agg(["mean", "min", "max"])
    N["camp"] = dict(seeds=int(lp.seed.nunique()), n_starts=int(cmeta["n_starts"]), stride=int(cmeta["stride"]), grid=int(cmeta["grid"]),
                     none=curve("none"), z5=curve("z5"), z1=curve("z1"), dc5=curve("dev5_clamp"), dc1=curve("dev1_clamp"), zdc5=curve("z5+dev5_clamp"),
                     dh5=curve("dev5_hold"), base24={d: cq(d, 24, col="baseline_pct") for d in cmeta["defences"]},
                     dc5_lo=cq("dev5_clamp", 3, agg="min"), dc5_hi=cq("dev5_clamp", 3, agg="max"),
                     z5_med_h=cq("z5", 24, col="median_hours"), dc5_med_h=cq("dev5_clamp", 24, col="median_hours"),
                     hold=dict(held=float(bl.loc["dev5_hold", ("held_pct", "mean")]), longest_mean=float(bl.loc["dev5_hold", ("longest_held_h", "mean")]),
                               longest_max=int(bl.loc["dev5_hold", ("longest_held_h", "max")]), held1=float(bl.loc["dev1_hold", ("held_pct", "mean")]),
                               liq2=float(bl.loc["dev5_hold", ("liq_m2_pct", "mean")])),
                     clamp=dict(gt1=float(bl.loc["dev5_clamp", ("dev_gt1_pct", "mean")]), gt2=float(bl.loc["dev5_clamp", ("dev_gt2_pct", "mean")]),
                                liq2=float(bl.loc["dev5_clamp", ("liq_m2_pct", "mean")]), liq2_d1=float(bl.loc["dev1_clamp", ("liq_m2_pct", "mean")])),
                     z5_benign_liq2=float(bl.loc["z5", ("liq_m2_pct", "mean")]),
                     m5=dict(none=curve("none", 0.06, 0.05), z5=curve("z5", 0.06, 0.05), dc5=curve("dev5_clamp", 0.06, 0.05), zdc5=curve("z5+dev5_clamp", 0.06, 0.05),
                             below_z5=cq("z5", 24, 0.04, 0.05), below_dc5=cq("dev5_clamp", 24, 0.04, 0.05)),
                     m10=dict(none=curve("none", 0.11, 0.10), z5=curve("z5", 0.11, 0.10), dc5=curve("dev5_clamp", 0.11, 0.10), zdc5=curve("z5+dev5_clamp", 0.11, 0.10)),
                     below2=dict(z5=cq("z5", 24, 0.01, 0.02), z5_base=cq("z5", 24, 0.01, 0.02, col="baseline_pct"), z5_exc=cq("z5", 24, 0.01, 0.02, col="excess_pct"),
                                 dc5=cq("dev5_clamp", 24, 0.01, 0.02), dc5_exc=cq("dev5_clamp", 24, 0.01, 0.02, col="excess_pct")),
                     **{mo.replace("lstm_", ""): dict(z5={f"h{h}": cq("z5", h, model=mo) for h in (1, 3, 24)}, dc5={f"h{h}": cq("dev5_clamp", h, model=mo) for h in (1, 3, 24)})
                        for mo in ("lstm_feat", "naive") if mo in set(cp.model)})
    # block bootstrap over campaign starts (main seed; 8 starts = 24 hours per block)
    st = pd.read_csv(f"{CP}/starts.csv.gz")
    def boot(defn, H, eps=E3, m=0.02, B=2000, block=8):
        x = st[(st.defence == defn) & (st.H == H) & np.isclose(st.eps, eps) & np.isclose(st.margin, m)].sort_values("start").success.to_numpy()
        idx = O.block_bootstrap_idx(len(x), block, B, 0)
        v = 100 * x[idx].mean(axis=1)
        return dict(est=float(100 * x.mean()), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
    N["camp"]["boot_dc5_h3"] = boot("dev5_clamp", 3); N["camp"]["boot_z5_h3"] = boot("z5", 3); N["camp"]["boot_zdc5_h3"] = boot("z5+dev5_clamp", 3)
    # at eps equal to the margin the last-price oracle cannot be pushed below the liquidation price (rounding), the LSTMs can
    N["camp"]["eq2"] = dict(lstm_dc5_h3=cq("dev5_clamp", 3, 0.02), naive_none_h24=cq("none", 24, 0.02, model="naive"), naive_dc5_h3=cq("dev5_clamp", 3, 0.02, model="naive"))
    assert N["camp"]["eq2"]["naive_none_h24"] == 0.0
    # the deviation check only delays: a single update is stopped, a campaign is not
    assert N["camp"]["dc5"]["h1"] < 5 and N["camp"]["dc5"]["h3"] > 75 and N["camp"]["dc5"]["h24"] > 95
    assert N["camp"]["hold"]["held"] > 30   # reject-and-hold locks up under genuine trends
    lab = {"none": "No defence", "z5": "Input filter, 5% threshold", "z1": "Input filter, 1% threshold", "dc5": "Rate limit, d at 5% rejection",
           "dc1": "Rate limit, d at 1% rejection", "zdc5": "Filter (5%) and rate limit (5%)", "dh5": "Deviation check with reject-and-hold (5%)"}
    base_key = {"none": "none", "z5": "z5", "z1": "z1", "dc5": "dev5_clamp", "dc1": "dev1_clamp", "zdc5": "z5+dev5_clamp", "dh5": "dev5_hold"}
    rows = [[lab[k]] + [f1(N["camp"][k][f"h{h}"]) for h in (1, 2, 3, 6, 24)] + [f1(N["camp"]["base24"][base_key[k]])] for k in lab]
    N["t5"] = dict(head=["Defence", "1 h", "2 h", "3 h", "6 h", "24 h", "No attack, 24 h"], rows=rows)

N["app"] = app

# ---------------------------------------------------------------- the paper's tables as CSV
TB = f"{R}/tables"; os.makedirs(TB, exist_ok=True)
for key, name in (("t1", "table1_forecast_accuracy"), ("t2", "table2_attack_success"), ("t4", "table3_deviation_check"), ("t5", "table4_campaigns")):
    if key in N:
        pd.DataFrame(N[key]["rows"], columns=N[key]["head"]).to_csv(f"{TB}/{name}.csv", index=False)

O.write_json(N, args.out, indent=1)
print(json.dumps({k: N[k] for k in ("k", "paired", "fb", "dev", "an_asr", "below", "crit", "checks", "max_stale", "ben5", "n15")}, indent=1, default=float))
print(json.dumps(N["an"], indent=0)[:1500])
