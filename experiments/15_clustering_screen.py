"""Experiment 15: screen clustering ("IID") break setups for detectability, at a nominal miss rate.

Goal: find setups where only the TIMING of misses changes (VaR miss rate nominal) and enough evidence exists for a
clustering-focused detector to stand a chance; record every setup with a verdict ("too difficult" is a result too).
All K = 1, both levels, break at day 0. Families (real-world story in SCENARIOS.md):
  sharper    GARCH alpha up, alpha + beta = 0.8, omega tuned (exp 14)
  spells     alpha 0.15, alpha + beta 0.95 / 0.98 (longer memory), omega tuned
  react_mem  alpha 0.25 / 0.35, alpha + beta 0.98, omega tuned
  regime     market-wide calm/turbulent volatility multiplier (turbulent share 20%), calm level tuned; standalone
             K = 1 simulator (same recursion and draws as dgp.simulate_and_filter, regime chain from a separate RNG)
  slow       market unchanged; the bank's forecaster becomes slow (EWMA lambda 0.97 / 0.99, or static), with VaR and
             CoVaR multipliers set so that both the VaR and the joint miss rates are exactly nominal
Metrics on long paths (400 x 5000 days, first 100 dropped): rates, lag profile, Fano(250); information per 1000 days:
UC part KL(pi || p), band-only estimates (conditioning on the last 1-3 bands, days since the last miss, misses in the
last 20 / 60 days; best one reported), oracle ceiling mean KL(q_t || p) on 200 x 1000 days.
Verdict (screening heuristic; log gamma_hat ~ 8.7 for the rate mixture): too difficult if oracle < 8.7, hard if
band-only < 8.7 <= oracle, feasible if band-only >= 8.7, comfortable if band-only >= 20.

Usage: python experiments/15_clustering_screen.py [--stage screen|plot|all] [--smoke]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import optimize

from src import dgp, oracle, paths

LEVELS, NU, E, NTR = (0.9, 0.95), 5.0, 5001, 100
TUNE_PATHS, TUNE_N, BURN, TOL = 400, 5000, 100, 0.0005
OR_PATHS, OR_N = 200, 1000
LOG_GAMMA, COMFORT = float(np.log(6046.0)), 20.0
LAGS = (1, 2, 5, 10, 20, 50)
SEED0 = 15000
SMOKE = dict(tune_paths=50, tune_n=1500, or_paths=30)

SETUPS = [
    dict(key="sharper_a0.40", family="sharper", label="sharper reaction α 0.40", alpha=0.40, pers=0.80),
    dict(key="spells_p0.95", family="spells", label="longer spells α+β 0.95", alpha=0.15, pers=0.95),
    dict(key="spells_p0.98", family="spells", label="longer spells α+β 0.98", alpha=0.15, pers=0.98),
    dict(key="react_mem_a0.25", family="react_mem", label="reaction+memory α 0.25, α+β 0.98", alpha=0.25, pers=0.98),
    dict(key="react_mem_a0.35", family="react_mem", label="reaction+memory α 0.35, α+β 0.98", alpha=0.35, pers=0.98),
    dict(key="regime_k3_d50", family="regime", label="regimes ×3 var, 50-day spells", k2=3.0, dur=50),
    dict(key="regime_k5_d20", family="regime", label="regimes ×5 var, 20-day spells", k2=5.0, dur=20),
    dict(key="regime_k5_d50", family="regime", label="regimes ×5 var, 50-day spells", k2=5.0, dur=50),
    dict(key="regime_k5_d100", family="regime", label="regimes ×5 var, 100-day spells", k2=5.0, dur=100),
    dict(key="regime_k10_d50", family="regime", label="regimes ×10 var, 50-day spells", k2=10.0, dur=50),
    dict(key="regime_k10_d100", family="regime", label="regimes ×10 var, 100-day spells", k2=10.0, dur=100),
    dict(key="slow_ewma0.97", family="slow", label="slow forecaster EWMA 0.97", lam=0.97),
    dict(key="slow_ewma0.99", family="slow", label="slow forecaster EWMA 0.99", lam=0.99),
    dict(key="slow_static", family="slow", label="slow forecaster static", lam=None),
]
SMOKE_KEYS = ("sharper_a0.40", "spells_p0.98", "react_mem_a0.35", "regime_k5_d50", "slow_static")
FAMILY_COLOR = {"sharper": "#2a78d6", "spells": "#eb6834", "react_mem": "#1baf7a", "regime": "#eda100",
                "slow": "#e87ba4"}
GALLERY_KEYS = ("sharper_a0.40", "spells_p0.98", "react_mem_a0.35", "regime_k5_d50", "slow_static")


def tag(smoke):
    return "_smoke" if smoke else ""


# =========================================================================== simulators -> dict of arrays
def _pack(Y, S, R, St, Rt, kap=None):
    tr = dict(Y=Y[..., :2], sig=S[..., :2], rho=R[..., 0], sig_true=St[..., :2], rho_true=Rt[..., 0])
    if kap is not None:
        tr["kappa"] = kap
    return tr


def garch_params(alpha, pers, omega, n):
    return dgp.DGPParams(K=1, E=E, n=n, t_break=0, beta_post=round(pers - alpha, 10), alpha_post=alpha,
                         omega_post=omega, dcc_break=False, break_in_X=True)


def sim_garch(s, omega, m, n, seed):
    p = garch_params(s["alpha"], s["pers"], omega, n)
    return _pack(*dgp.simulate_and_filter(m, p, np.random.default_rng(seed), return_true=True))


def regime_chain(m, n, dur_hi, rng):
    """Two-state chain over the n post-break days: turbulent spells of mean dur_hi, calm spells of mean 4 dur_hi
    (turbulent share 20%), started from the stationary law. Returns bool [m, n] (True = turbulent)."""
    p_hi, p_lo = 1 - 1 / dur_hi, 1 - 1 / (4 * dur_hi)
    u = rng.random((m, n + 1))
    st = np.empty((m, n), bool)
    cur = u[:, 0] < 0.2
    for t in range(n):
        st[:, t] = cur
        stay = np.where(cur, p_hi, p_lo)
        cur = np.where(u[:, t + 1] < stay, cur, ~cur)
    return st


def sim_regime(k2_hi, k2_lo, dur, m, n, seed, regime_seed, E_=E, t_star=0):
    """K = 1 copy of dgp.simulate_and_filter (pre-break parameters throughout, t* = 0) with a market-wide variance
    multiplier kappa_t^2 in {k2_lo, k2_hi} after the break: the base GARCH runs on y / kappa, y = kappa sqrt(h) eps.
    Same draws as dgp.simulate_and_filter(m, DGPParams(K=1, n=n, t_break=0, beta_post=0.7), rng(seed));
    the chain comes from rng(regime_seed). t_star > 0: no multiplier (kappa = 1) on days j <= t_star, regimes after
    (the chain is stationary, so its post-break part is too); t_star = 0 is the original."""
    p = dgp.DGPParams(K=1, E=E_, n=n, t_break=0, beta_post=0.7)
    rng = np.random.default_rng(seed)
    d, T = 2, p.n_trans + p.E + p.n
    Qbar = dgp._qbar(d, p.rho)
    nu, scale = p.nu, np.sqrt((p.nu - 2) / p.nu)
    w, a_g, b_g = p.garch_pre
    A, B = p.dcc_pre
    chain = regime_chain(m, n, dur, np.random.default_rng(regime_seed))
    kap_all = np.where(chain, np.sqrt(k2_hi), np.sqrt(k2_lo))           # [m, n]
    if t_star:
        kap_all[:, :t_star] = 1.0
        chain[:, :t_star] = False

    def norm(k):
        return rng.standard_normal((k, d))

    Y = np.empty((m, n, d)); SIG = np.empty((m, n, d)); RHO = np.empty((m, n, 1))
    St = np.empty((m, n, d)); Rt = np.empty((m, n, 1))
    y = norm(m); eps = norm(m); s2 = norm(m) ** 2
    Q = np.broadcast_to(Qbar, (m, d, d)).copy()
    kap_prev = np.ones((m, 1))
    fs2 = feps = fQ = y_prev = None
    i_break = p.n_trans + p.E
    for i in range(2, T + 1):
        s2 = w + a_g * (y / kap_prev) ** 2 + b_g * s2
        Q = (1 - A - B) * Qbar + A * (eps[:, :, None] * eps[:, None, :]) + B * Q
        R = dgp._normalise(Q)
        L = np.linalg.cholesky(R)
        z = scale * np.einsum("mij,mj->mi", L, norm(m))
        eps = z * np.sqrt(nu / rng.chisquare(nu, m))[:, None]
        kap = kap_all[:, i - i_break - 1, None] if i > i_break else np.ones((m, 1))
        y = kap * np.sqrt(s2) * eps
        kap_prev = kap
        s = i - p.n_trans
        if s < 1:
            continue
        if s == 1:
            fs2 = norm(m) ** 2
            fQ = np.broadcast_to(Qbar, (m, d, d)).copy()
        else:
            fs2 = w + a_g * y_prev ** 2 + b_g * fs2
            fQ = (1 - A - B) * Qbar + A * (feps[:, :, None] * feps[:, None, :]) + B * fQ
        feps = y / np.sqrt(fs2)
        y_prev = y
        j = s - p.E - 1
        if j >= 0:
            Y[:, j] = y; SIG[:, j] = np.sqrt(fs2); RHO[:, j] = dgp._normalise(fQ)[:, 0, 1:]
            St[:, j] = kap * np.sqrt(s2); Rt[:, j] = R[:, 0, 1:]
    return _pack(Y, SIG, RHO, St, Rt, kap=chain)


def sim_slow(s, m, n, seed):
    """Market unchanged (no break); returns the true process plus the slow forecaster's sigma-hat and rho-hat."""
    p = dgp.DGPParams(K=1, E=E, n=n, t_break=n, beta_post=0.7)
    tr = _pack(*dgp.simulate_and_filter(m, p, np.random.default_rng(seed), return_true=True))
    Y = tr["Y"]
    v0, c0 = 0.1 / (1 - 0.1 - 0.7), 0.5 * 0.1 / (1 - 0.1 - 0.7)             # unconditional variance, covariance
    if s["lam"] is None:
        sig = np.full(Y.shape, np.sqrt(v0)); rho = np.full(Y.shape[:2], 0.5)
    else:
        lam = s["lam"]
        v = np.full((Y.shape[0], 2), v0); c = np.full(Y.shape[0], c0)
        sig = np.empty(Y.shape); rho = np.empty(Y.shape[:2])
        for t in range(Y.shape[1]):
            sig[:, t] = np.sqrt(v); rho[:, t] = np.clip(c / np.sqrt(v[:, 0] * v[:, 1]), -0.99, 0.99)
            v = lam * v + (1 - lam) * Y[:, t] ** 2
            c = lam * c + (1 - lam) * Y[:, t, 0] * Y[:, t, 1]
    tr["sig"], tr["rho"] = sig, rho
    return tr


# =========================================================================== forecasts, indicators
def base_forecasts(tr, lv):
    return oracle.forecasts(tr, lv, NU)                                    # VaR, CoVaR from tr["sig"], tr["rho"]


def slow_multipliers(tr, lv, burn=BURN):
    """c_v, c_c so that the VaR and joint rates are exactly nominal on these paths (days after burn)."""
    var0, covar0 = base_forecasts(tr, lv)
    rx = (tr["Y"][:, burn:, 0] / var0[:, burn:]).ravel()
    c_v = float(np.quantile(rx, lv))                                       # P(Y_X > c_v VaR0) = 1 - lv
    iv = tr["Y"][:, burn:, 0] > c_v * var0[:, burn:]
    ry = (tr["Y"][:, burn:, 1] / covar0[:, burn:])[iv]
    c_c = float(np.quantile(ry, lv))                                       # P(Y_Y > c_c CoVaR0 | VaR miss) = 1 - lv
    return c_v, c_c


def indicators(tr, var, covar):
    iv = tr["Y"][..., 0] > var
    return iv.astype(np.int8), (iv & (tr["Y"][..., 1] > covar)).astype(np.int8)


# =========================================================================== information measures
def cond_kl(Z, ctx, p):
    """sum_c P(c) KL(P(Z | c) || p) over days with ctx >= 0 (nats/day)."""
    ok = ctx >= 0
    z, c = Z[ok], ctx[ok]
    n_ctx = c.max() + 1
    cnt = np.zeros((n_ctx, 3))
    np.add.at(cnt, (c, z), 1)
    tot = cnt.sum(1)
    q = cnt[tot > 0] / tot[tot > 0, None]
    w = tot[tot > 0] / tot.sum()
    return float(np.sum(w * np.sum(np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0), 1)))


def band_only_info(Z, p, h_max=60):
    """dict of band-only information rates (nats/day); Z [m, T] in {0,1,2}."""
    m, T = Z.shape
    out = {}
    for k in (1, 2, 3):
        ctx = np.full(Z.shape, -1)
        c = np.zeros((m, T - k), int)
        for j in range(1, k + 1):
            c = c * 3 + Z[:, k - j:T - j]
        ctx[:, k:] = c
        out[f"markov{k}"] = cond_kl(Z, ctx, p)
    miss = (Z >= 1)
    d = np.full(m, h_max)
    dur = np.empty(Z.shape, int)
    for t in range(T):
        dur[:, t] = d
        d = np.where(miss[:, t], 1, np.minimum(d + 1, h_max))
    ctx = dur - 1
    ctx[:, :h_max] = -1                                                    # need h_max days of history
    out["duration"] = cond_kl(Z, ctx, p)
    cs = np.concatenate([np.zeros((m, 1), int), np.cumsum(miss, 1)], 1)
    for wdw in (20, 60):
        cnt = np.full(Z.shape, -1)
        cnt[:, wdw:] = np.minimum(cs[:, wdw:T] - cs[:, :T - wdw], 15)
        out[f"count{wdw}"] = cond_kl(Z, cnt, p)
    out["best"] = max(out.values())
    out["best_by"] = max((v, k) for k, v in out.items() if k != "best")[1]
    return out


def lag_ratios(I, ks=LAGS):
    I = I.astype(float); p = I.mean()
    return [(I[:, :-k] * I[:, k:]).sum() / I[:, :-k].sum() / p for k in ks]


def fano(I, w=250):
    I = I.astype(float); p = I.mean()
    c = I[:, :(I.shape[1] // w) * w].reshape(I.shape[0], -1, w).sum(-1)
    return float(c.var() / (w * p * (1 - p)))


def verdict(oracle_info, band_info):
    if not np.isfinite(oracle_info):
        return "infeasible"
    if oracle_info < LOG_GAMMA:
        return "too difficult"
    if band_info < LOG_GAMMA:
        return "hard"
    return "comfortable" if band_info >= COMFORT else "feasible"


# =========================================================================== per-setup pipeline
def simulate(s, lv, tuned, m, n, seed):
    """tr with VaR/CoVaR forecasts and indicators for setup s at its tuned parameter."""
    if s["family"] in ("sharper", "spells", "react_mem"):
        tr = sim_garch(s, tuned, m, n, seed)
        var, covar = base_forecasts(tr, lv)
    elif s["family"] == "regime":
        tr = sim_regime(s["k2"], tuned, s["dur"], m, n, seed, seed + 50_000)
        var, covar = base_forecasts(tr, lv)
    else:
        tr = sim_slow(s, m, n, seed)
        var0, covar0 = base_forecasts(tr, lv)
        var, covar = tuned[0] * var0, tuned[1] * covar0
    tr["var"], tr["covar"] = var, covar
    tr["I_VaR"], tr["I_CoVaR"] = indicators(tr, var, covar)
    return tr


def tune(s, lv, m, n, seed):
    """Tuned parameter: omega (GARCH families), calm variance multiplier (regime), (c_v, c_c) (slow)."""
    target = 1 - lv
    if s["family"] == "slow":
        tr = sim_slow(s, m, n, seed)
        return slow_multipliers(tr, lv)
    f = lambda x: simulate(s, lv, float(np.exp(x)), m, n, seed)["I_VaR"][:, BURN:].mean() - target
    lo, hi = (np.log(0.02), np.log(1.5)) if s["family"] == "regime" else (np.log(0.002), np.log(0.6))
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None                                                        # nominal rate unreachable
    return float(np.exp(optimize.brentq(f, lo, hi, xtol=1e-4)))


def screen_one(s, il, lv, cfg):
    t0 = time.time()
    seed = SEED0 + 100 * SETUPS.index(s) + il
    tuned = tune(s, lv, cfg["tune_paths"], cfg["tune_n"], seed)
    row = dict(key=s["key"], family=s["family"], label=s["label"], level=lv, seed=seed)
    if tuned is None:
        row.update(verdict="infeasible", note="nominal VaR rate unreachable in the tuning bracket")
        return row, None
    tr = simulate(s, lv, tuned, cfg["tune_paths"], cfg["tune_n"], seed)
    Iv, Ic = tr["I_VaR"][:, BURN:], tr["I_CoVaR"][:, BURN:]
    pn = oracle.p_null(lv)
    Z = (Iv + Ic).astype(int)
    pi = np.array([(Z == j).mean() for j in range(3)])
    rv = Iv.mean(1); rj = Ic.mean(1)
    bo = band_only_info(Z, pn)
    lr = lag_ratios(Iv)
    # oracle ceiling on fresh 1000-day paths
    tro = simulate(s, lv, tuned, cfg["or_paths"], OR_N, seed + 777)
    q = oracle.oracle_q(tro, tro["var"], tro["covar"], NU)[:, BURN:]
    ko = float(np.mean(np.sum(q * np.log(q / pn), -1)))
    if isinstance(tuned, tuple):
        tune_desc = dict(tuned_name="c_v, c_c", tuned_value=f"{tuned[0]:.4f}, {tuned[1]:.4f}")
    else:
        tune_desc = dict(tuned_name="omega" if s["family"] != "regime" else "calm variance multiplier",
                         tuned_value=f"{tuned:.5f}")
    row.update(tune_desc, var_rate=Iv.mean(), var_rate_se=rv.std(ddof=1) / np.sqrt(rv.size), joint_rate=Ic.mean(),
               joint_rate_se=rj.std(ddof=1) / np.sqrt(rj.size), joint_nominal=(1 - lv) ** 2,
               **{f"lag{k}": v for k, v in zip(LAGS, lr)},
               joint_lag1=lag_ratios(Ic, (1,))[0], fano250=fano(Iv),
               uc_nats=1000 * float(np.sum(pi * np.log(pi / pn))),
               **{f"band_{k}_nats": 1000 * v for k, v in bo.items() if k not in ("best", "best_by")},
               band_best_nats=1000 * bo["best"], band_best_by=bo["best_by"], oracle_nats=1000 * ko,
               seconds=time.time() - t0)
    row["verdict"] = verdict(row["oracle_nats"], row["band_best_nats"])
    ex = None
    if lv == 0.95:
        cnt = tro["I_VaR"][:, BURN:].sum(1)
        i0 = int(np.argsort(cnt, kind="stable")[len(cnt) // 2])
        ex = dict(sig_true=tro["sig_true"][i0, :, 0], sig=tro["sig"][i0, :, 0], var=tro["var"][i0],
                  pi=q[i0, :, 1] + q[i0, :, 2], I_VaR=tro["I_VaR"][i0], I_CoVaR=tro["I_CoVaR"][i0],
                  kappa=tro["kappa"][i0] if "kappa" in tro else None,
                  pi_all=(q[..., 1] + q[..., 2]).ravel(), lag=np.array(lag_ratios(tro["I_VaR"][:, BURN:],
                                                                                   range(1, 31))))
    return row, ex


# =========================================================================== checks
def check_regime_matches_dgp():
    """S4: the regime simulator with multiplier 1 reproduces dgp.simulate_and_filter on the same draws."""
    m, n = 3, 60
    p = dgp.DGPParams(K=1, E=40, n=n, t_break=0, beta_post=0.7)
    ref = dgp.simulate_and_filter(m, p, np.random.default_rng(9), return_true=True)
    tr = sim_regime(1.0, 1.0, 50, m, n, 9, 99, E_=40)
    a = _pack(*ref)
    return max(float(np.abs(a[k] - tr[k]).max()) for k in ("Y", "sig", "rho", "sig_true", "rho_true"))


def checks(df, smoke):
    out = []
    err = check_regime_matches_dgp()
    out.append(("S4", "regime simulator with multiplier 1 = dgp.simulate_and_filter (same draws)", f"max |diff| {err:.1e}",
                err < 1e-12))
    ok = df[df.verdict != "infeasible"]
    for r in ok.itertuples():
        d = r.var_rate - (1 - r.level)
        out.append(("S1", f"VaR rate within ±{TOL} of nominal ({r.key}, {r.level})", f"{r.var_rate:.5f}",
                    abs(d) <= TOL))
        z = (r.joint_rate - r.joint_nominal) / r.joint_rate_se
        out.append(("S2", f"joint rate within 3 SE of nominal ({r.key}, {r.level})"
                    + ("" if r.family == "slow" else " [untargeted; flag only]"),
                    f"{r.joint_rate:.5f} vs {r.joint_nominal:.4f}, z = {z:+.2f}",
                    True if abs(z) <= 3 else ("FAIL" if r.family == "slow" else "FLAG")))
    ref = {("sharper_a0.40", 0.95): (5.6, 2.06), ("sharper_a0.40", 0.9): (6.5, 1.48),
           ("spells_p0.98", 0.95): (8.8, 1.40), ("spells_p0.98", 0.9): (9.9, 1.20),
           ("spells_p0.95", 0.95): (4.0, 1.28), ("spells_p0.95", 0.9): (4.8, 1.13)}
    if not smoke:
        for (k, lv), (o_ref, l_ref) in ref.items():
            r = df[(df.key == k) & np.isclose(df.level, lv)]
            if len(r):
                r = r.iloc[0]
                good = abs(r.oracle_nats - o_ref) <= 0.25 * o_ref and abs(r.lag1 - l_ref) <= 0.08
                out.append(("S3", f"agrees with the feasibility check ({k}, {lv})",
                            f"oracle {r.oracle_nats:.1f} vs {o_ref}, lag1 {r.lag1:.2f} vs {l_ref}", good))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = [v if isinstance(v, str) else ("PASS" if v else "FAIL") for v in ck["pass"]]
    ck.to_csv(paths.DERIVED / f"exp15_checks{tag(smoke)}.csv", index=False)
    return ck


# =========================================================================== stages
def screen(smoke):
    cfg = dict(tune_paths=SMOKE["tune_paths"], tune_n=SMOKE["tune_n"], or_paths=SMOKE["or_paths"]) if smoke else \
        dict(tune_paths=TUNE_PATHS, tune_n=TUNE_N, or_paths=OR_PATHS)
    setups = [s for s in SETUPS if (not smoke or s["key"] in SMOKE_KEYS)]
    rows, gallery = [], {}
    t00 = time.time()
    for il, lv in enumerate(LEVELS):
        for s in setups:
            row, ex = screen_one(s, il, lv, cfg)
            rows.append(row)
            if ex is not None:
                gallery[s["key"]] = ex
            if row["verdict"] == "infeasible":
                print(f"[{time.time() - t00:5.0f}s] {lv} {s['key']:18s} INFEASIBLE: {row['note']}", flush=True)
                continue
            print(f"[{time.time() - t00:5.0f}s] {lv} {s['key']:18s} {row['tuned_name']}={row['tuned_value']:>16s} "
                  f"VaR {row['var_rate']:.4f} joint {row['joint_rate']:.5f} lag1 {row['lag1']:.2f} "
                  f"lag20 {row['lag20']:.2f} Fano {row['fano250']:.2f} | nats/1000d UC {row['uc_nats']:.1f} "
                  f"band {row['band_best_nats']:.1f} ({row['band_best_by']}) oracle {row['oracle_nats']:.1f} "
                  f"-> {row['verdict']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp15_screen{tag(smoke)}.csv", index=False)
    np.savez_compressed(paths.DERIVED / f"exp15_gallery{tag(smoke)}.npz",
                        **{f"{k}__{f}": (v if v is not None else np.array([])) for k, ex in gallery.items()
                           for f, v in ex.items()})
    ck = checks(df, smoke)
    report(df, ck)
    return df


def report(df, ck):
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 90)
    cols = ["level", "key", "tuned_value", "var_rate", "joint_rate", "lag1", "lag5", "lag20", "lag50", "fano250",
            "uc_nats", "band_best_nats", "band_best_by", "oracle_nats", "verdict"]
    print("\n=== Screen (information in nats per 1000 days; alarm threshold log γ ≈ 8.7) ===")
    print(df[[c for c in cols if c in df]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    print(f"\n{int((ck.verdict == 'PASS').sum())} PASS, {int((ck.verdict == 'FLAG').sum())} FLAG, "
          f"{int((ck.verdict == 'FAIL').sum())} FAIL of {len(ck)}")


# =========================================================================== figures
def _style_ax(ax):
    ax.grid(True, color="#e6e6e3", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9a9a96")
    ax.tick_params(colors="#52514e", labelsize=8)


def plot(smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(paths.DERIVED / f"exp15_screen{tag(smoke)}.csv")
    keys = [s["key"] for s in SETUPS if s["key"] in set(df.key)]
    lab = {s["key"]: s["label"] for s in SETUPS}
    # ---- screen figure: information per setup (dose-response within family) + lag profiles
    fig, axes = plt.subplots(len(LEVELS), 2, figsize=(14, 4.2 * len(LEVELS) + 1), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
    for i, lv in enumerate(LEVELS):
        ax = axes[i, 0]
        g = df[np.isclose(df.level, lv)].set_index("key")
        ys = np.arange(len(keys))[::-1]
        for y, k in zip(ys, keys):
            r = g.loc[k]
            c = FAMILY_COLOR[r.family]
            if r.verdict == "infeasible":
                ax.text(0.12, y, "infeasible (nominal rate unreachable)", va="center", fontsize=7.5, color="#52514e")
                continue
            ax.plot([max(r.band_best_nats, 0.3), r.oracle_nats], [y, y], color=c, lw=1.2, alpha=0.6)
            ax.plot(max(r.band_best_nats, 0.3), y, "o", color=c, ms=7, mec="white", mew=1)
            ax.plot(r.oracle_nats, y, "o", mfc="white", mec=c, mew=1.6, ms=7)
            ax.text(max(r.oracle_nats, r.band_best_nats) * 1.25, y, r.verdict, va="center", fontsize=7.5,
                    color="#52514e")
        ax.axvline(LOG_GAMMA, color="#0b0b0b", ls=":", lw=1.2)
        ax.axvline(COMFORT, color="#9a9a96", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 80)
        ax.set_yticks(ys, [lab[k] for k in keys], fontsize=8)
        ax.set_xlabel("evidence per 1000 days, nats (filled: best detector that sees only the misses; "
                      "hollow: oracle ceiling)", fontsize=8, color="#52514e")
        ax.set_title(f"α = β = {lv}: dotted = alarm threshold log γ ≈ 8.7, dashed = 20 (comfortable)",
                     fontsize=9, color="#0b0b0b")
        _style_ax(ax)
        ax = axes[i, 1]
        for k in keys:
            r = g.loc[k]
            if r.verdict == "infeasible":
                continue
            ax.plot(LAGS, [r[f"lag{l}"] for l in LAGS], marker="o", ms=4, lw=1.5, color=FAMILY_COLOR[r.family],
                    alpha=0.9, label=lab[k])
        ax.axhline(1, color="#9a9a96", ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.set_xticks(LAGS, [str(l) for l in LAGS])
        ax.set_xlabel("days since a VaR miss, k", fontsize=8, color="#52514e")
        ax.set_ylabel("P(miss | miss k days ago) ÷ P(miss)", fontsize=8, color="#52514e")
        ax.set_title("how long clusters last", fontsize=9, color="#0b0b0b")
        _style_ax(ax)
    h, l = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(h, l, fontsize=6.8, frameon=False, ncol=1, loc="upper right")
    fig.tight_layout()
    f = paths.FIGURES / f"exp15_screen{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
    plt.close(fig)
    print(f"saved {f}")
    plot_gallery(smoke, df)


def plot_gallery(smoke, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(paths.DERIVED / f"exp15_gallery{tag(smoke)}.npz")
    keys = [k for k in GALLERY_KEYS if f"{k}__sig" in z.files]
    lab = {s["key"]: s["label"] for s in SETUPS}
    fam = {s["key"]: s["family"] for s in SETUPS}
    d0, d1 = 101, 500
    days = np.arange(d0, d1 + 1)
    sl = slice(d0 - 1, d1)
    pi_max = max(np.quantile(z[f"{k}__pi_all"], 0.995) for k in keys) * 100
    bins = np.linspace(0, pi_max, 45)
    fig, axes = plt.subplots(5, len(keys), figsize=(4 * len(keys), 14), sharey="row", squeeze=False)
    for j, k in enumerate(keys):
        c = FAMILY_COLOR[fam[k]]
        g = lambda f: z[f"{k}__{f}"]
        r = df[(df.key == k) & np.isclose(df.level, 0.95)].iloc[0]
        ax = axes[0, j]
        ax.plot(days, g("sig_true")[sl], color=c, lw=1.4, label="true volatility σ_X")
        ax.plot(days, g("sig")[sl], color="#52514e", lw=1.1, ls="--", label="model's forecast σ̂_X")
        if g("kappa").size:
            kap = g("kappa")[sl].astype(bool)
            ax.fill_between(days, 0, 1, where=kap, transform=ax.get_xaxis_transform(), color=c, alpha=0.12,
                            lw=0, label="turbulent regime")
        ax.set_title(lab[k], fontsize=9, color="#0b0b0b")
        ax = axes[1, j]
        ax.plot(days, 100 * g("pi")[sl], color=c, lw=1.2)
        ax.axhline(5, color="#9a9a96", ls=":", lw=1.2)
        ax = axes[2, j]
        iv, ij = days[g("I_VaR")[sl] == 1], days[g("I_CoVaR")[sl] == 1]
        ax.eventplot([iv], lineoffsets=0.4, linelengths=0.5, colors=c, linewidths=1.4)
        ax.eventplot([ij], lineoffsets=1.0, linelengths=0.5, colors="#0b0b0b", linewidths=1.4)
        ax.set_yticks([0.4, 1.0], ["VaR miss", "joint miss"])
        ax.set_ylim(0, 1.6)
        ax.set_xlabel("day after the break", fontsize=8, color="#52514e")
        ax = axes[3, j]
        pa = 100 * g("pi_all")
        ax.hist(np.clip(pa, 0, pi_max), bins=bins, density=True, color=c, alpha=0.85, edgecolor="white",
                linewidth=0.4)
        ax.axvline(5, color="#0b0b0b", ls=":", lw=1.3)
        ax.text(0.97, 0.93, f"mean {pa.mean():.1f}%  SD {pa.std():.1f}%", transform=ax.transAxes, ha="right",
                va="top", fontsize=8, color="#0b0b0b")
        ax.set_xlabel("true probability of a VaR miss on a day, %", fontsize=8, color="#52514e")
        ax = axes[4, j]
        ax.plot(range(1, 31), g("lag"), color=c, lw=1.8, marker="o", ms=3.5, mec="white")
        ax.axhline(1, color="#9a9a96", ls=":", lw=1.2)
        ax.text(0.97, 0.93, f"oracle {r.oracle_nats:.1f} nats, misses-only {r.band_best_nats:.1f}\n{r.verdict}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#0b0b0b")
        ax.set_xlabel("days since a VaR miss, k", fontsize=8, color="#52514e")
        for rr in range(5):
            _style_ax(axes[rr, j])
            if rr < 3:
                axes[rr, j].set_xlim(d0, d1)
    axes[0, 0].set_ylabel("volatility of the sector", fontsize=8.5, color="#52514e")
    axes[1, 0].set_ylabel("true probability of a\nVaR miss that day, %", fontsize=8.5, color="#52514e")
    axes[3, 0].set_ylabel("density", fontsize=8.5, color="#52514e")
    axes[4, 0].set_ylabel("P(miss | miss k days ago)\n÷ P(miss)", fontsize=8.5, color="#52514e")
    for j in range(len(keys)):
        axes[0, j].legend(fontsize=7, frameon=False, loc="upper left")
    fig.text(0.5, 0.004, "Level 0.95, K = 1, break at day 0, miss rate held at nominal in every column. Rows 1–3: the "
             "path with the median number of misses (days 101–500). Rows 4–5: all paths, days 101–1000. Dotted: a "
             "correct model (5% every day; ratio 1). Evidence in nats per 1000 days; alarm threshold ≈ 8.7.",
             ha="center", fontsize=7.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    f = paths.FIGURES / f"exp15_gallery{tag(smoke)}.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    print(f"saved {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "plot", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    if args.stage in ("screen", "all"):
        screen(args.smoke)
    if args.stage in ("plot", "all"):
        plot(args.smoke)
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
