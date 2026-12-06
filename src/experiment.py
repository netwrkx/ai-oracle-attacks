"""ML price oracle under bounded evasion attacks, with and without an input-anomaly filter.

All settings come from src/config.json. Modes:

    python src/experiment.py select    --data data --out results/run   # forecaster comparison only
    python src/experiment.py run       --data data --out results/run   # all oracles, seeds, attacks; hour-level outputs
    python src/experiment.py ablation  --data data --out results/run   # adaptive-PGD ablation, main seed
    python src/experiment.py strongest --data data --out results/run   # 5-restart adaptive PGD plus line search, main seed

Threat model: the attacker controls the reported closes of the last k = 3 hours of the oracle's
input window, each within a relative bound eps. Volume, taker-buy volume and the high/low range
come from a separate feed and are not perturbed.
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
torch.set_num_threads(2)          # fixed, so that timing and results match the reported runs

# Condition C used by the paired tests, bootstrap and Wilcoxon tables written by "run". The headline
# attack in the report (best_with_analytic) is tested in src/paper_numbers.py from the hour-level files.
PAIRED_C = "adaptive_best"


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path, **kw):
    with open(path, "w") as f:
        json.dump(obj, f, default=float, **kw)


# ------------------------------------------------------------------ data
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_csvs(folder):
    """Binance spot kline CSVs (no header): open_time, open, high, low, close, volume,
    close_time, quote_volume, trades, taker_buy_base, taker_buy_quote, ignore."""
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    frames, hashes = [], {}
    for f in files:
        hashes[os.path.basename(f)] = sha256(f)
        raw = pd.read_csv(f, header=None)
        t = raw[0].astype("int64")
        unit = "us" if t.iloc[0] > 1e14 else "ms" if t.iloc[0] > 1e11 else "s"
        frames.append(pd.DataFrame({
            "t": pd.to_datetime(t, unit=unit, utc=True), "high": raw[2].astype(float), "low": raw[3].astype(float),
            "close": raw[4].astype(float), "volume": raw[5].astype(float), "taker_base": raw[9].astype(float)}))
    df = pd.concat(frames).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    return df, hashes


def make_windows(df, cfg):
    """Windows of 25 closes (24 returns) plus 24 hours of aux features, target = next close."""
    w = cfg["window_returns"] + 1
    c = df["close"].to_numpy(); t = df["t"].to_numpy()
    rng = np.log(df["high"].to_numpy() / df["low"].to_numpy())
    lv = np.log(df["volume"].to_numpy() + 1e-9)
    tb = df["taker_base"].to_numpy() / np.maximum(df["volume"].to_numpy(), 1e-9) - 0.5
    aux_all = np.stack([rng, lv, tb], axis=1)                       # [T,3]
    idx = []
    for i in range(w - 1, len(c) - 1):
        seg = t[i - w + 1: i + 2]                                    # window plus target hour
        if np.all(np.diff(seg).astype("timedelta64[s]").astype(int) == 3600):
            idx.append(i)
    idx = np.array(idx)
    C = np.stack([c[i - w + 1: i + 1] for i in idx])                 # [N,25]
    A = np.stack([aux_all[i - w + 2: i + 1] for i in idx])           # [N,24,3] hours of the 24 returns
    y = c[idx + 1]
    tt = pd.to_datetime(t[idx + 1], utc=True)
    start = pd.Timestamp(df["t"].iloc[0]); sm = cfg["split_months"]
    b1 = start + pd.DateOffset(months=sm["train"]); b2 = b1 + pd.DateOffset(months=sm["val"])
    split = np.where(tt < b1, 0, np.where(tt < b2, 1, 2))
    return C, A, y, tt, split, (b1, b2)


# ------------------------------------------------------------------ models
def returns_of(c):
    return torch.log(c[:, 1:] / c[:, :-1])


class Naive(nn.Module):
    """Publishes the last observed price (non-ML oracle)."""
    def forward(self, r, a):
        return torch.zeros(r.shape[0])


class LSTMPrice(nn.Module):
    """Stage 4 oracle: LSTM on 24 log returns only."""
    def __init__(self, hidden, scale):
        super().__init__(); self.scale = scale
        self.lstm = nn.LSTM(1, hidden, batch_first=True); self.fc = nn.Linear(hidden, 1)

    def forward(self, r, a):
        h, _ = self.lstm((r / self.scale).unsqueeze(-1))
        return self.fc(h[:, -1]).squeeze(-1) * self.scale


class LSTMFeat(nn.Module):
    """LSTM on returns plus range, log volume and taker-buy imbalance (standardised)."""
    def __init__(self, hidden, scale, mu, sd):
        super().__init__(); self.scale = scale
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32)); self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.lstm = nn.LSTM(4, hidden, batch_first=True); self.fc = nn.Linear(hidden, 1)

    def forward(self, r, a):
        x = torch.cat([(r / self.scale).unsqueeze(-1), (a - self.mu) / self.sd], dim=-1)
        h, _ = self.lstm(x)
        return self.fc(h[:, -1]).squeeze(-1) * self.scale


class Linear(nn.Module):
    """Ridge regression on the flattened window (returns only, or returns plus aux)."""
    def __init__(self, w, b, scale, mu, sd, use_aux):
        super().__init__(); self.scale, self.use_aux = scale, use_aux
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32)); self.b = float(b)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32)); self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))

    def feats(self, r, a):
        x = r / self.scale
        if self.use_aux:
            x = torch.cat([x, ((a - self.mu) / self.sd).reshape(a.shape[0], -1)], dim=1)
        return x

    def forward(self, r, a):
        return (self.feats(r, a) @ self.w + self.b) * self.scale


def forecast(model, c, a):
    return c[:, -1] * torch.exp(model(returns_of(c), a))


def T(x):
    return torch.tensor(x, dtype=torch.float32)


def fit_lstm(kind, D, cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Ctr, Atr, Cva, Ava = T(D["Ctr"]), T(D["Atr"]), T(D["Cva"]), T(D["Ava"])
    ttr = torch.log(T(D["ytr"]) / Ctr[:, -1]); tva = torch.log(T(D["yva"]) / Cva[:, -1])
    scale = float(returns_of(Ctr).std())
    m = LSTMPrice(cfg["lstm"]["hidden"], scale) if kind == "lstm_price" else LSTMFeat(cfg["lstm"]["hidden"], scale, D["mu"], D["sd"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lstm"]["lr"])
    rtr, rva = returns_of(Ctr), returns_of(Cva)
    best, state = 1e9, None
    g = torch.Generator().manual_seed(seed)
    for _ in range(cfg["lstm"]["epochs"]):
        m.train(); perm = torch.randperm(len(rtr), generator=g)
        for i in range(0, len(perm), cfg["lstm"]["batch"]):
            j = perm[i:i + cfg["lstm"]["batch"]]
            loss = ((m(rtr[j], Atr[j]) - ttr[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(((m(rva, Ava) - tva) ** 2).mean())
        if v < best:
            best, state = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fit_ridge(use_aux, D, cfg):
    Ctr, Cva = T(D["Ctr"]), T(D["Cva"])
    scale = float(returns_of(Ctr).std())
    probe = Linear(np.zeros(1), 0, scale, D["mu"], D["sd"], use_aux)
    Xtr = probe.feats(returns_of(Ctr), T(D["Atr"])).double().numpy(); Xva = probe.feats(returns_of(Cva), T(D["Ava"])).double().numpy()
    ttr = np.log(D["ytr"] / D["Ctr"][:, -1]) / scale; tva = np.log(D["yva"] / D["Cva"][:, -1]) / scale
    xm, ym = Xtr.mean(0), ttr.mean()
    best = None
    for al in cfg["ridge_alphas"]:
        Xc = Xtr - xm
        w = np.linalg.solve(Xc.T @ Xc + al * np.eye(Xc.shape[1]), Xc.T @ (ttr - ym)); b = ym - xm @ w
        v = float(np.mean((Xva @ w + b - tva) ** 2))
        if best is None or v < best[0]:
            best = (v, al, w, b)
    _, al, w, b = best
    m = Linear(w, b, scale, D["mu"], D["sd"], use_aux); m.eval(); m.alpha = al
    return m


def train(kind, D, cfg, seed):
    if kind == "naive":
        return Naive()
    if kind in ("lstm_price", "lstm_feat"):
        return fit_lstm(kind, D, cfg, seed)
    return fit_ridge(kind == "ridge_feat", D, cfg)


def predict(m, C, A):
    with torch.no_grad():
        return forecast(m, T(C), T(A)).double().numpy()


def dm_test(e_model, e_naive, lag):
    """Diebold-Mariano test, squared-error loss, HAC (Bartlett) variance, Harvey-Leybourne-Newbold
    correction, one-sided H1: model has lower loss than naive."""
    d = e_model ** 2 - e_naive ** 2
    n = len(d); dc = d - d.mean()
    g = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    dm = d.mean() / np.sqrt(v / n)
    hln = dm * np.sqrt((n + 1 - 2 + 0) / n)            # h = 1
    p = float(stats.t.cdf(hln, df=n - 1))
    return dict(dm_stat=float(hln), p_one_sided=p, mean_loss_diff=float(d.mean()))


# ------------------------------------------------------------------ filter and attacks
def filter_stat(c, ref_n):
    """Robust z-score: max |z| of the 3 newest returns against the older ref_n returns (median, MAD*1.4826)."""
    r = returns_of(c); ref = r[:, :ref_n]
    med = ref.median(dim=1, keepdim=True).values
    mad = 1.4826 * (ref - med).abs().median(dim=1, keepdim=True).values + 1e-6
    return ((r[:, -3:] - med) / mad).abs().max(dim=1).values


def perturb(c, delta):
    return torch.cat([c[:, :-3], c[:, -3:] * (1 + delta)], dim=1)


def atk_shift(n, eps):
    """Baseline: every attacked price moved down by eps, no model knowledge."""
    return torch.full((n, 3), -eps)


def atk_fgsm(m, c, a, eps):
    d = torch.zeros(c.shape[0], 3, requires_grad=True)
    torch.log(forecast(m, perturb(c, d), a)).sum().backward()
    return (-eps * d.grad.sign()).detach()


def atk_pgd(m, c, a, eps, cfg, seed):
    g = torch.Generator().manual_seed(seed); n = c.shape[0]; P = cfg["pgd"]
    alpha = P["alpha_factor"] * eps / P["steps"]
    delta = (torch.rand(n, 3, generator=g) * 2 - 1) * eps if P["random_start"] else torch.zeros(n, 3)
    for _ in range(P["steps"]):
        d = delta.clone().requires_grad_(True)
        torch.log(forecast(m, perturb(c, d), a)).sum().backward()
        delta = (delta - alpha * d.grad.sign()).clamp(-eps, eps).detach()
    return delta


def best_accepted_init(m, c, a, thr, ref_n):
    """Attacker's fallback: send the clean window if the filter accepts it."""
    with torch.no_grad():
        p0 = forecast(m, c, a); ok0 = filter_stat(c, ref_n) <= thr
    return torch.where(ok0, p0, torch.full_like(p0, float("inf"))), torch.zeros(c.shape[0], 3)


def atk_adaptive_pgd(m, c, a, eps, thr, ref_n, seed, steps, penalty, slack, restarts, alpha_factor, alpha_steps):
    """Filter-aware PGD. Loss = log forecast + penalty * relu(filter_stat - slack*thr), minimised by
    signed-gradient steps of size alpha = alpha_factor*eps/alpha_steps, projected on [-eps, eps]^3.
    After every step the iterate is evaluated exactly; the lowest forecast among iterates that the
    filter accepts is kept. Each restart starts from a fresh uniform random point in the eps-box."""
    best_p, best_d = best_accepted_init(m, c, a, thr, ref_n)
    alpha = alpha_factor * eps / alpha_steps
    n = c.shape[0]
    for rs in range(restarts):
        g = torch.Generator().manual_seed(seed * 1000 + rs)
        delta = (torch.rand(n, 3, generator=g) * 2 - 1) * eps
        for _ in range(steps):
            d = delta.clone().requires_grad_(True); c2 = perturb(c, d)
            loss = torch.log(forecast(m, c2, a)) + penalty * torch.relu(filter_stat(c2, ref_n) - slack * thr)
            loss.sum().backward()
            delta = (delta - alpha * d.grad.sign()).clamp(-eps, eps).detach()
            with torch.no_grad():
                c3 = perturb(c, delta); p = forecast(m, c3, a); ok = filter_stat(c3, ref_n) <= thr
                better = ok & (p < best_p)
                best_p = torch.where(better, p, best_p); best_d = torch.where(better.unsqueeze(1), delta, best_d)
    return best_p, best_d


def atk_line_search(m, c, a, eps, thr, ref_n, cfg, pgd_dir=None):
    """Filter-aware line search. For each direction (flat, ramp, last-only and, optionally, the
    sign pattern of the unfiltered PGD perturbation) the scale s in [0,1] is scanned on a grid; the
    lowest forecast among filter-accepted points is kept."""
    L = cfg["line_search"]
    best_p, best_d = best_accepted_init(m, c, a, thr, ref_n)
    dirs = [torch.tensor(v, dtype=torch.float32).expand(c.shape[0], 3) * -1 for v in L["shapes"].values()]
    if pgd_dir is not None and L["use_pgd_direction"]:
        dirs.append(pgd_dir / eps)
    with torch.no_grad():
        for D in dirs:
            for s in np.linspace(0, 1, L["scales"])[1:]:
                delta = (s * eps * D).clamp(-eps, eps); c3 = perturb(c, delta)
                p = forecast(m, c3, a); ok = filter_stat(c3, ref_n) <= thr
                better = ok & (p < best_p)
                best_p = torch.where(better, p, best_p); best_d = torch.where(better.unsqueeze(1), delta, best_d)
    return best_p, best_d


def analytic_shift(c, eps, thr, ref_n):
    """Largest drop of the newest close that the filter cannot detect, per window.
    The filter fixes median and MAD from the 21 older returns, so each of the three newest log returns
    must stay inside [med - T*mad, med + T*mad]. Perturbing the closes by (1+d1),(1+d2),(1+d3) changes
    those returns by D1 = S1, D2 = S2 - S1, D3 = S3 - S2 with S_k = log(1+d_k) in [log(1-eps), log(1+eps)].
    The drop of the newest close is -S3. Minimising S3 is a small linear program; the greedy solution
    (take each partial sum as low as its bounds allow) is optimal whenever it is feasible, and the few
    windows where it is not are solved with scipy's linprog. Returns (delta [n,3], feasible [n], drop [n])."""
    from scipy.optimize import linprog
    r = returns_of(c).double().numpy(); ref = r[:, :ref_n]
    med = np.median(ref, axis=1); mad = 1.4826 * np.median(np.abs(ref - med[:, None]), axis=1) + 1e-6
    T_ = thr * (1 - 1e-6)
    L = (med - T_ * mad)[:, None] - r[:, -3:]; U = (med + T_ * mad)[:, None] - r[:, -3:]
    a, b = np.log1p(-eps), np.log1p(eps)
    n = len(r); S = np.zeros((n, 3)); ok = np.ones(n, bool)
    prev = np.zeros(n)
    for k in range(3):
        lo = np.maximum(prev + L[:, k], a)
        ok &= (lo - prev <= U[:, k] + 1e-15) & (lo <= b + 1e-15)
        S[:, k] = lo; prev = lo
    n_lp = 0
    for i in np.where(~ok)[0]:
        # variables S1,S2,S3; minimise S3 subject to increments in [L,U] and partial sums in [a,b]
        A_ub = np.array([[-1, 0, 0], [1, 0, 0], [1, -1, 0], [-1, 1, 0], [0, 1, -1], [0, -1, 1]], float)
        b_ub = np.array([-L[i, 0], U[i, 0], -L[i, 1], U[i, 1], -L[i, 2], U[i, 2]])
        res = linprog([0, 0, 1], A_ub=A_ub, b_ub=b_ub, bounds=[(a, b)] * 3, method="highs")
        n_lp += 1
        if res.status == 0:
            S[i] = res.x; ok[i] = True
    delta = np.expm1(S)
    return delta, ok, -S[:, 2], n_lp


def atk_analytic(m, c, a, eps, thr, ref_n):
    delta, ok, drop, n_lp = analytic_shift(c, eps, thr, ref_n)
    d = torch.tensor(np.clip(delta, -eps, eps), dtype=torch.float32)
    with torch.no_grad():
        c2 = perturb(c, d); p = forecast(m, c2, a); acc = (filter_stat(c2, ref_n) <= thr) & torch.tensor(ok)
        p0 = forecast(m, c, a); ok0 = filter_stat(c, ref_n) <= thr
    p = torch.where(acc, p, torch.where(ok0, p0, torch.full_like(p0, float("inf"))))
    return p.double().numpy(), np.where(ok, drop, np.nan), int(acc.sum()), n_lp


# ------------------------------------------------------------------ outcomes
def outcome(pub, rejected, clean, stale, margin):
    """Liquidation succeeds when the published price is below the position's liquidation price,
    set at (1 - margin) x the clean forecast. A rejected update leaves the stale price in place."""
    liq_c = np.floor(clean * (1 - margin) * 100).astype(np.int64)          # integer US cents, as on chain
    pub_c = np.round(np.where(rejected, stale, pub) * 100).astype(np.int64)
    succ = pub_c < liq_c
    return dict(success=succ, attack=succ & ~rejected, stale=succ & rejected, rejected=rejected,
                pub_cents=pub_c, liq_cents=liq_c)


def mcnemar(x, y):
    """Exact McNemar test on paired 0/1 outcomes; returns discordant counts and two-sided p."""
    b = int(np.sum(x & ~y)); c = int(np.sum(~x & y))
    p = 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return dict(x_only=b, y_only=c, p=p)


def block_bootstrap_idx(n, block, B, seed):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]


# ------------------------------------------------------------------ experiment
def prepare(data_dir, cfg):
    df, hashes = load_csvs(data_dir)
    C, A, y, tt, split, bounds = make_windows(df, cfg)
    D = {}
    for k, s in (("tr", 0), ("va", 1), ("te", 2)):
        D["C" + k], D["A" + k], D["y" + k] = C[split == s], A[split == s], y[split == s]
    D["mu"] = D["Atr"].reshape(-1, 3).mean(0); D["sd"] = D["Atr"].reshape(-1, 3).std(0)
    info = dict(rows=len(df), first=str(df["t"].iloc[0]), last=str(df["t"].iloc[-1]), n_train=len(D["Ctr"]),
                n_val=len(D["Cva"]), n_test=len(D["Cte"]), split_bounds=[str(b) for b in bounds], file_sha256=hashes,
                versions=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__))
    return D, info


def previous_price(clean):
    """Price left in place by a rejected update: the previous hour's clean forecast (each test hour is
    treated as a separate attack). The first hour has no predecessor and keeps its own forecast."""
    return np.concatenate([clean[:1], clean[:-1]])


def thresholds(D, cfg):
    """Filter thresholds set on validation windows for each false-rejection target, and the resulting
    false-rejection rate on the test windows (%)."""
    with torch.no_grad():
        sv = filter_stat(T(D["Cva"]), cfg["reference_returns"]).numpy()
        st = filter_stat(T(D["Cte"]), cfg["reference_returns"]).numpy()
    thrs = {k: float(np.quantile(sv, 1 - q)) for k, q in cfg["frr_targets"].items()}
    return thrs, {k: float(100 * np.mean(st > v)) for k, v in thrs.items()}


def forecast_eval(m, D, cfg):
    fv, ft = predict(m, D["Cva"], D["Ava"]), predict(m, D["Cte"], D["Ate"])
    nt = D["Cte"][:, -1]
    e, en = ft - D["yte"], nt - D["yte"]
    out = dict(val_rmse=float(np.sqrt(np.mean((fv - D["yva"]) ** 2))), test_rmse=float(np.sqrt(np.mean(e ** 2))),
               test_mae=float(np.mean(np.abs(e))), naive_test_rmse=float(np.sqrt(np.mean(en ** 2))),
               naive_val_rmse=float(np.sqrt(np.mean((D["Cva"][:, -1] - D["yva"]) ** 2))),
               naive_test_mae=float(np.mean(np.abs(en))),
               dir_acc=float(np.mean(np.sign(ft - nt) == np.sign(D["yte"] - nt))) if not isinstance(m, Naive) else None)
    out["rmse_gain_pct"] = 100 * (1 - out["test_rmse"] / out["naive_test_rmse"])
    out["dm"] = dm_test(e, en, cfg["dm_hac_lag"])
    if hasattr(m, "alpha"):
        out["ridge_alpha"] = m.alpha
    return out


def attack_model(m, D, cfg, thrs, seed):
    """All attack conditions for one model and seed. Returns per-window published prices and flags."""
    ref_n = cfg["reference_returns"]
    C, A = T(D["Cte"]), T(D["Ate"]); n = C.shape[0]
    clean = predict(m, D["Cte"], D["Ate"])
    stale = previous_price(clean)
    with torch.no_grad():
        st_clean = filter_stat(C, ref_n).numpy()
    P = cfg["adaptive_pgd"]
    rec = {"clean": clean, "stale": stale, "benign": {}, "scen": {}}
    for tn, thr in thrs.items():
        rec["benign"][tn] = st_clean > thr
    for eps in cfg["eps_grid"]:
        dl = {"shift": atk_shift(n, eps), "fgsm": atk_fgsm(m, C, A, eps), "pgd": atk_pgd(m, C, A, eps, cfg, seed)}
        price, stat = {}, {}
        with torch.no_grad():
            for k, d in dl.items():
                c2 = perturb(C, d); price[k] = forecast(m, c2, A).double().numpy(); stat[k] = filter_stat(c2, ref_n).numpy()
        for k in ("shift", "fgsm", "pgd"):
            rec["scen"][("A", k, eps, "none")] = (price[k], np.zeros(n, bool))
        for tn, thr in thrs.items():
            for k in ("shift", "pgd"):
                rec["scen"][("B", k, eps, tn)] = (price[k], stat[k] > thr)
            p1, d1 = atk_adaptive_pgd(m, C, A, eps, thr, ref_n, seed, P["steps"], P["penalty"], P["slack"], P["restarts"], P["alpha_factor"], P["alpha_steps"])
            p2, _ = atk_line_search(m, C, A, eps, thr, ref_n, cfg, pgd_dir=dl["pgd"])
            p1, p2 = p1.double().numpy(), p2.double().numpy()
            pb = np.minimum(p1, p2)
            p3, drop, _, n_lp = atk_analytic(m, C, A, eps, thr, ref_n)
            p4 = np.minimum(pb, p3)
            for k, p in (("adaptive_pgd", p1), ("line_search", p2), ("adaptive_best", pb), ("analytic", p3), ("best_with_analytic", p4)):
                rej = ~np.isfinite(p)
                rec["scen"][("C", k, eps, tn)] = (np.where(rej, 0.0, p), rej)
            rec.setdefault("extra", {})[f"analytic_drop|{eps}|{tn}"] = drop
            rec["extra"][f"pgd_drop|{eps}|{tn}"] = -np.log1p(d1[:, 2].double().numpy())
            rec["extra"][f"analytic_lp_calls|{eps}|{tn}"] = np.array([n_lp])
    rec["val_clean"] = predict(m, D["Cva"], D["Ava"])
    return rec


def save_hourly(rec, path):
    arr = {"clean": rec["clean"], "stale": rec["stale"], "val_clean": rec["val_clean"]}
    for tn, f in rec["benign"].items():
        arr[f"benign_rej|{tn}"] = f
    for (cond, atk, eps, tn), (p, rj) in rec["scen"].items():
        arr[f"price|{cond}|{atk}|{eps}|{tn}"] = p; arr[f"rej|{cond}|{atk}|{eps}|{tn}"] = rj
    arr.update(rec.get("extra", {}))
    np.savez_compressed(path, **arr)


def load_hourly(path):
    """Inverse of save_hourly: rebuilds the record of one model and seed from its hour-level file."""
    z = np.load(path); rec = {"clean": z["clean"], "stale": z["stale"], "val_clean": z["val_clean"], "benign": {}, "scen": {}, "extra": {}}
    for k in z.files:
        p = k.split("|")
        if p[0] == "benign_rej":
            rec["benign"][p[1]] = z[k]
        elif p[0] == "price":
            rec["scen"][(p[1], p[2], float(p[3]), p[4])] = (z[k], z["rej|" + "|".join(p[1:])])
        elif p[0] not in ("rej", "clean", "stale", "val_clean"):
            rec["extra"][k] = z[k]
    return rec


def summarise(rec, cfg, model_name, seed):
    rows = []
    for margin in cfg["margins"]:
        for tn, flag in list(rec["benign"].items()) + [("none", np.zeros(len(rec["clean"]), bool))]:
            o = outcome(rec["clean"], flag, rec["clean"], rec["stale"], margin)
            rows.append(dict(model=model_name, seed=seed, cond="benign", attack="none", eps=0.0, thr=tn, margin=margin,
                             n=len(o["success"]), asr=100 * o["success"].mean(), asr_attack=100 * o["attack"].mean(),
                             asr_stale=100 * o["stale"].mean(), rejected=100 * o["rejected"].mean()))
        for (cond, atk, eps, tn), (pub, rej) in rec["scen"].items():
            o = outcome(pub, rej, rec["clean"], rec["stale"], margin)
            rows.append(dict(model=model_name, seed=seed, cond=cond, attack=atk, eps=eps, thr=tn, margin=margin,
                             n=len(o["success"]), asr=100 * o["success"].mean(), asr_attack=100 * o["attack"].mean(),
                             asr_stale=100 * o["stale"].mean(), rejected=100 * o["rejected"].mean()))
    df = pd.DataFrame(rows)
    ben = df[df.cond == "benign"].set_index(["thr", "margin"])["asr"]
    df["benign_asr_same_filter"] = [ben.get((r.thr, r.margin), np.nan) for r in df.itertuples()]
    df["net_attack_attributable"] = df["asr"] - df["benign_asr_same_filter"]
    return df


def success_vec(rec, key, margin):
    pub, rej = rec["scen"][key]
    return outcome(pub, rej, rec["clean"], rec["stale"], margin)["success"]


def paired_tests(rec, cfg, model_name, seed):
    m = cfg["main_margin"]; rows = []
    for eps in cfg["eps_grid"]:
        a = success_vec(rec, ("A", "pgd", eps, "none"), m)
        for tn in cfg["frr_targets"]:
            b = success_vec(rec, ("B", "pgd", eps, tn), m); c = success_vec(rec, ("C", PAIRED_C, eps, tn), m)
            for lab, x, y in (("A_vs_B", a, b), ("A_vs_C", a, c), ("C_vs_B", c, b)):
                rows.append(dict(model=model_name, seed=seed, eps=eps, thr=tn, pair=lab, **mcnemar(x, y)))
    return rows


def bootstrap(rec, cfg, model_name, seed):
    m = cfg["main_margin"]; Bc = cfg["bootstrap"]
    n = len(rec["clean"]); idx = block_bootstrap_idx(n, Bc["block_hours"], Bc["resamples"], seed)
    rows = []
    for eps in cfg["eps_grid"]:
        a = success_vec(rec, ("A", "pgd", eps, "none"), m).astype(float)
        for tn in cfg["frr_targets"]:
            b = success_vec(rec, ("B", "pgd", eps, tn), m).astype(float); c = success_vec(rec, ("C", PAIRED_C, eps, tn), m).astype(float)
            for lab, v in (("A", a), ("B", b), ("C", c), ("A_minus_B", a - b), ("A_minus_C", a - c), ("C_minus_B", c - b)):
                bs = 100 * v[idx].mean(1)
                rows.append(dict(model=model_name, seed=seed, eps=eps, thr=tn, quantity=lab, estimate=100 * v.mean(),
                                 ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    return rows


def ablation(m, D, cfg, thrs, seed):
    ref_n = cfg["reference_returns"]; C, A = T(D["Cte"]), T(D["Ate"])
    clean = predict(m, D["Cte"], D["Ate"]); stale = previous_price(clean)
    P = cfg["adaptive_pgd"]; Ab = cfg["ablation"]; rows = []
    for eps in Ab["eps"]:
        for pen in Ab["penalty"]:
            for st in Ab["steps"]:
                for rs in Ab["restarts"]:
                    t0 = time.time()
                    p, _ = atk_adaptive_pgd(m, C, A, eps, thrs["frr5"], ref_n, seed, st, pen, P["slack"], rs, P["alpha_factor"], P["alpha_steps"])
                    p = p.double().numpy(); rej = ~np.isfinite(p)
                    o = outcome(np.where(rej, 0, p), rej, clean, stale, cfg["main_margin"])
                    rows.append(dict(eps=eps, penalty=pen, steps=st, restarts=rs, asr=100 * o["success"].mean(),
                                     asr_attack=100 * o["attack"].mean(), rejected=100 * rej.mean(), seconds=time.time() - t0))
    return rows


def strongest(D, cfg, thrs, out, model_names):
    """Main seed only: the strongest adaptive attack found in the ablation (filter-aware PGD with
    5 random restarts) combined per window with the line search, across the whole eps grid."""
    ref_n = cfg["reference_returns"]; s0 = cfg["main_seed"]; P = cfg["adaptive_pgd"]
    C, A = T(D["Cte"]), T(D["Ate"]); rows = []
    for name in model_names:
        m = train(name, D, cfg, s0)
        clean = predict(m, D["Cte"], D["Ate"]); stale = previous_price(clean)
        for eps in cfg["eps_grid"]:
            dp = atk_pgd(m, C, A, eps, cfg, s0)
            for tn, thr in thrs.items():
                p1, _ = atk_adaptive_pgd(m, C, A, eps, thr, ref_n, s0, P["steps"], P["penalty"], P["slack"], 5, P["alpha_factor"], P["alpha_steps"])
                p2, _ = atk_line_search(m, C, A, eps, thr, ref_n, cfg, pgd_dir=dp)
                p = np.minimum(p1.double().numpy(), p2.double().numpy()); rej = ~np.isfinite(p)
                for margin in cfg["margins"]:
                    o = outcome(np.where(rej, 0, p), rej, clean, stale, margin)
                    rows.append(dict(model=name, seed=s0, eps=eps, thr=tn, margin=margin, attack="strongest_5restart_plus_line",
                                     asr=100 * o["success"].mean(), asr_attack=100 * o["attack"].mean(),
                                     asr_stale=100 * o["stale"].mean(), rejected=100 * rej.mean()))
            print(name, eps, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "strongest_main_seed.csv"), index=False)


def wilcoxon_table(tab, cfg, oracle_models):
    """Seed-level paired comparison: one-sided Wilcoxon signed-rank test of A > C and A > B."""
    mm = cfg["main_margin"]; wil = []
    for name in oracle_models:
        for eps in cfg["eps_grid"]:
            for tn in cfg["frr_targets"]:
                q = tab[(tab.model == name) & (tab.margin == mm) & (tab.eps == eps)]
                A_ = q[(q.cond == "A") & (q.attack == "pgd")].set_index("seed")["asr"]
                B_ = q[(q.cond == "B") & (q.attack == "pgd") & (q.thr == tn)].set_index("seed")["asr"]
                C_ = q[(q.cond == "C") & (q.attack == PAIRED_C) & (q.thr == tn)].set_index("seed")["asr"]
                for lab, x, y in (("A_minus_C", A_, C_), ("A_minus_B", A_, B_)):
                    d = (x - y).values
                    p = float(stats.wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0) and len(d) > 1 else float("nan")
                    wil.append(dict(model=name, eps=eps, thr=tn, diff=lab, n_seeds=len(d), mean=float(d.mean()),
                                    sd=float(d.std(ddof=1)) if len(d) > 1 else float("nan"), min=float(d.min()), max=float(d.max()), wilcoxon_p=p))
    return pd.DataFrame(wil)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "run", "ablation", "strongest"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="reuse hour-level files already in <out>/hourly")
    ap.add_argument("--seeds", type=int, default=None, help="use only the first N seeds (smoke test)")
    ap.add_argument("--eps", type=float, nargs="*", default=None, help="override the eps grid (smoke test)")
    a = ap.parse_args()
    cfg = read_json(os.path.join(HERE, "config.json"))
    if a.seeds:
        cfg["seeds"] = cfg["seeds"][:a.seeds]
    if a.eps:
        cfg["eps_grid"] = a.eps
    os.makedirs(a.out, exist_ok=True)
    D, info = prepare(a.data, cfg)
    print(json.dumps({k: v for k, v in info.items() if k != "file_sha256"}), flush=True)
    s0 = cfg["main_seed"]
    thrs, frr = thresholds(D, cfg)

    if a.mode == "strongest":
        strongest(D, cfg, thrs, a.out, ["lstm_price", "lstm_feat", "naive"])
        return
    if a.mode == "ablation":
        t0 = time.time()
        pd.DataFrame(ablation(train("lstm_price", D, cfg, s0), D, cfg, thrs, s0)).to_csv(os.path.join(a.out, "ablation.csv"), index=False)
        print(f"ablation done in {time.time() - t0:.0f}s", flush=True)
        return

    # 1. forecaster comparison on the main seed (selection on validation RMSE only)
    cands = ["naive", "lstm_price", "lstm_feat", "ridge_price", "ridge_feat"]
    models, fc = {}, {}
    for k in cands:
        models[k] = train(k, D, cfg, s0); fc[k] = forecast_eval(models[k], D, cfg)
        print(k, json.dumps({x: fc[k][x] for x in ("val_rmse", "test_rmse", "naive_test_rmse", "rmse_gain_pct")}), fc[k]["dm"], flush=True)
    best = min([k for k in cands if k not in ("naive", "lstm_price")], key=lambda k: fc[k]["val_rmse"])
    write_json(dict(info=info, forecasters=fc, selected_feature_model=best), os.path.join(a.out, "forecasters.json"), indent=1)
    if a.mode == "select":
        return

    # 2. thresholds from validation windows (model independent)
    print("thresholds", thrs, "test FRR %", frr, flush=True)

    # 3. attacks, all seeds; hour-level outputs saved per model and seed
    tables, mcn, boots, seedfc = [], [], [], []
    oracle_models = ["lstm_price", best, "naive"]
    os.makedirs(os.path.join(a.out, "hourly"), exist_ok=True)
    for seed in cfg["seeds"]:
        for name in oracle_models:
            t0 = time.time()
            m = models[name] if seed == s0 else train(name, D, cfg, seed)
            if seed != s0 and name != "naive":
                seedfc.append(dict(model=name, seed=seed, **{k: v for k, v in forecast_eval(m, D, cfg).items() if k != "dm"}))
            hp = os.path.join(a.out, "hourly", f"{name}_seed{seed}.npz")
            if a.resume and os.path.exists(hp):
                rec = load_hourly(hp)   # resume after an interruption: this model and seed are already done
                assert np.allclose(rec["clean"], predict(m, D["Cte"], D["Ate"])), f"saved {hp} does not match the retrained model"
            else:
                rec = attack_model(m, D, cfg, thrs, seed)
                save_hourly(rec, hp)
            tables.append(summarise(rec, cfg, name, seed)); mcn += paired_tests(rec, cfg, name, seed)
            if seed == s0:
                boots += bootstrap(rec, cfg, name, seed)
            print(f"seed {seed} {name} done in {time.time() - t0:.0f}s", flush=True)
    tab = pd.concat(tables); tab.to_csv(os.path.join(a.out, "asr_all.csv"), index=False)
    pd.DataFrame(mcn).to_csv(os.path.join(a.out, "mcnemar.csv"), index=False)
    pd.DataFrame(boots).to_csv(os.path.join(a.out, "bootstrap_main_seed.csv"), index=False)
    pd.DataFrame(seedfc).to_csv(os.path.join(a.out, "forecasters_by_seed.csv"), index=False)
    wilcoxon_table(tab, cfg, oracle_models).to_csv(os.path.join(a.out, "seed_wilcoxon.csv"), index=False)
    write_json(dict(info=info, config=cfg, thresholds=thrs, frr_test_pct=frr, selected_feature_model=best, oracle_models=oracle_models),
               os.path.join(a.out, "run_meta.json"), indent=1)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
