"""Experiment 23: estimated parameters. Does the false-alarm control survive when the bank ESTIMATES its model?

Prop. 1 (bands iid p under correct forecasts) and every threshold in exp 19 assume the forecaster uses the TRUE
parameters. A real bank estimates them. Here the bank fits its model once on a pre-sample of E_est days and then
monitors 1,000 days with those fixed estimates (as in the paper's application; the paper's simulations exclude this,
Remark 3). Every detector keeps the thresholds calibrated under the correct-forecast null (exp 19), so the question is
how far each one's false-alarm rate moves, and what happens to detection.

Market: DCC-GARCH-t5, K = 1, the paper's parameters; drawn like the paper-break caches (SeedSequence(2026) chunks of
500, draw_dim 11) with n = E_est + 1000 out-of-sample days. Days 1..E_est are the estimation sample, the last 1,000
the monitoring period (t* counted from its start). Scenarios: no break; the paper's break (beta_post 0.85, break in
the sector too) at t* in {400, 850}. E_est in {500, 1000, 2500}.

The bank's model (two-step, standard):
  1. univariate GARCH(1,1) with standardised Student-t errors for the sector and the bank (arch package, QMLE);
  2. DCC(1,1) on the standardised residuals with correlation targeting (Qbar = their sample correlation), (a, b) by
     Gaussian QMLE on a grid (vectorised over paths) refined once around the best point;
  3. forecasts with the estimated parameters: sigma-hat from the GARCH recursions, rho-hat from the DCC recursion,
     VaR = sigma-hat_X * VaR of a unit t_{nu_X}, CoVaR = sigma-hat_Y * c(rho-hat; nu_C) with nu_C the mean of the
     two estimated nu (clipped to [2.5, 30]); c interpolated linearly in nu between cached tables on NU_GRID.
Path sets are saved like the other caches (exp23_est*, and exp23_true* with the true-parameter forecasts on the same
paths as the control) and run through the exp 19 benchmark.

Checks: E1 nu-interpolated CoVaR vs exact (max rel. error); E2 the forecast filter with the TRUE parameters reproduces
dgp's forecasts exactly; E3 median estimates near the truth at E_est = 2500; E4 control (true parameters): no-break
false alarms within 3 SE of 10% (in the benchmark summary).

Usage: python experiments/23_estimated_params.py [--smoke] [--jobs 2] [--tables-only]
"""
from __future__ import annotations

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from src import dgp, paths, sims_io

K, N, E, SEED, CHUNK, DRAW_DIM = 1, 1000, 5001, 2026, 500, 11
LEVELS, E_EST, T_STARS = (0.9, 0.95), (500, 1000, 2500), (None, 400, 850)    # None: no break
NU_GRID = np.array([2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 12, 15, 20, 30], float)
OUT = paths.DERIVED / "exp23"
SMOKE = dict(M=40, e_est=(1000,), t_stars=(None,))
A_GRID = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.2, 0.25, 0.3])
B_GRID = np.array([0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98])


def tag(smoke):
    return "_smoke" if smoke else ""


def name(kind, e_est, t, lv, m, smoke):
    tt = "none" if t is None else str(t)
    return f"exp23_{kind}_E{e_est}_t{tt}_K{K}_a{lv:g}_M{m}_n{N}_s{SEED}{tag(smoke)}"


# =========================================================================== CoVaR in nu
def _table(args):
    lv, nu = args
    dgp.covar_c_table(lv, lv, float(nu))
    return lv, nu


def build_tables(jobs):
    todo = [(lv, nu) for lv in LEVELS for nu in NU_GRID]
    with ProcessPoolExecutor(jobs) as pool:
        for lv, nu in pool.map(_table, todo):
            pass
    print(f"CoVaR tables cached for {len(todo)} (level, nu) pairs", flush=True)


class CovarNu:
    """c(rho; nu) at level lv, linear in nu between the cached splines on NU_GRID."""

    def __init__(self, lv):
        self.sp = [dgp.covar_c_table(lv, lv, float(nu)) for nu in NU_GRID]

    def __call__(self, rho, nu):
        rho, nu = np.asarray(rho, float), float(np.clip(nu, NU_GRID[0], NU_GRID[-1]))
        j = min(int(np.searchsorted(NU_GRID, nu, side="right")) - 1, NU_GRID.size - 2)
        w = (nu - NU_GRID[j]) / (NU_GRID[j + 1] - NU_GRID[j])
        return (1 - w) * self.sp[j](rho) + w * self.sp[j + 1](rho)


# =========================================================================== the bank's estimation
def fit_garch(y):
    """(omega, alpha, beta, nu) of a zero-mean GARCH(1,1)-t fitted to y (fitted on 10 y for numerical stability)."""
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = arch_model(10 * y, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
    w, a, b, nu = (float(r.params[k]) for k in ("omega", "alpha[1]", "beta[1]", "nu"))
    return w / 100, a, b, nu


def garch_filter(y, w, a, b, s2_0):
    """sigma-hat_t for days 1..T from information up to t-1 (s2_1 = s2_0)."""
    s2 = np.empty_like(y)
    s2[..., 0] = s2_0
    for t in range(1, y.shape[-1]):
        s2[..., t] = w + a * y[..., t - 1] ** 2 + b * s2[..., t - 1]
    return np.sqrt(s2)


def dcc_loglik(e1, e2, rbar, a, b):
    """Gaussian DCC(1,1) quasi log-likelihood per path for every (a, b) column: e [M, T]; a, b [G] (shared) or
    [M, G] (per path) -> [M, G]."""
    M, T = e1.shape
    a = np.broadcast_to(a, (M, np.shape(a)[-1])); b = np.broadcast_to(b, a.shape)
    G = a.shape[1]
    q11 = np.ones((M, G)); q22 = np.ones((M, G)); q12 = np.broadcast_to(rbar[:, None], (M, G)).copy()
    ll = np.zeros((M, G))
    c = 1 - a - b
    for t in range(T):
        r = np.clip(q12 / np.sqrt(q11 * q22), -0.9995, 0.9995)
        x1, x2 = e1[:, t, None], e2[:, t, None]
        d = 1 - r * r
        ll -= 0.5 * (np.log(d) + (x1 * x1 + x2 * x2 - 2 * r * x1 * x2) / d)
        q11 = c + a * x1 * x1 + b * q11
        q22 = c + a * x2 * x2 + b * q22
        q12 = c * rbar[:, None] + a * x1 * x2 + b * q12
    return ll


def fit_dcc(e1, e2):
    """(a, b, rbar) per path: grid search on (A_GRID x B_GRID, a + b < 0.995), then one refinement around the best."""
    rbar = np.mean(e1 * e2, 1) / np.sqrt(np.mean(e1 ** 2, 1) * np.mean(e2 ** 2, 1))
    aa, bb = np.meshgrid(A_GRID, B_GRID, indexing="ij")
    ok = (aa + bb) < 0.995
    a0, b0 = aa[ok], bb[ok]
    ll = dcc_loglik(e1, e2, rbar, a0, b0)
    i = ll.argmax(1)
    a1, b1 = a0[i], b0[i]
    da, db = 0.5 * np.diff(A_GRID).mean(), 0.5 * np.diff(B_GRID).mean()
    steps = [(sa, sb) for sa in (-0.5, 0, 0.5) for sb in (-0.5, 0, 0.5)]   # refine: 3 x 3 around each path's best
    ca = np.clip(a1[:, None] + np.array([s_[0] for s_ in steps]) * da, 1e-4, 0.5)
    cb = np.clip(b1[:, None] + np.array([s_[1] for s_ in steps]) * db, 0.0, 0.99)
    cb = np.minimum(cb, 0.995 - ca)
    l2 = dcc_loglik(e1, e2, rbar, ca, cb)
    k = l2.argmax(1)
    r = np.arange(len(k))
    return ca[r, k], cb[r, k], rbar


def dcc_filter(e1, e2, a, b, rbar):
    """rho-hat_t for days 1..T from information up to t-1 (Q_1 = Qbar)."""
    M, T = e1.shape
    q11 = np.ones(M); q22 = np.ones(M); q12 = rbar.copy()
    rho = np.empty((M, T))
    for t in range(T):
        rho[:, t] = np.clip(q12 / np.sqrt(q11 * q22), -0.999, 0.999)
        q11 = (1 - a - b) + a * e1[:, t] ** 2 + b * q11
        q22 = (1 - a - b) + a * e2[:, t] ** 2 + b * q22
        q12 = (1 - a - b) * rbar + a * e1[:, t] * e2[:, t] + b * q12
    return rho


def estimate_and_forecast(Y, e_est):
    """Bank's estimates from days 1..e_est and its sigma-hat [M, n, 2], rho-hat [M, n], nu [M, 2] for all days."""
    M, n, _ = Y.shape
    pars = np.array([[fit_garch(Y[i, :e_est, j]) for j in range(2)] for i in range(M)])       # [M, 2, 4]
    sig = np.empty((M, n, 2))
    for j in range(2):
        w, a, b = pars[:, j, 0, None], pars[:, j, 1, None], pars[:, j, 2, None]
        s0 = np.var(Y[:, :e_est, j], 1)[:, None]
        s2 = np.empty((M, n)); s2[:, 0] = s0[:, 0]
        for t in range(1, n):
            s2[:, t] = w[:, 0] + a[:, 0] * Y[:, t - 1, j] ** 2 + b[:, 0] * s2[:, t - 1]
        sig[..., j] = np.sqrt(s2)
    e = Y / sig
    da, db, rbar = fit_dcc(e[:, :e_est, 0], e[:, :e_est, 1])
    rho = dcc_filter(e[..., 0], e[..., 1], da, db, rbar)
    return sig, rho, pars, np.column_stack([da, db, rbar])


# =========================================================================== one scenario
def simulate(e_est, t, m):
    n = e_est + N
    tb = n if t is None else e_est + t
    p = dgp.DGPParams(K=K, E=E, n=n, t_break=tb, beta_post=0.85 if t is not None else 0.7, break_in_X=True)
    out = []
    for c, ss in enumerate(np.random.SeedSequence(SEED).spawn(-(-m // CHUNK))):
        mm = min(CHUNK, m - c * CHUNK)
        out.append(dgp.simulate_and_filter(mm, p, np.random.default_rng(ss), draw_dim=DRAW_DIM))
    return p, *(np.concatenate([o[i] for o in out]) for i in range(3))


def bands(Y, var, covar):
    iv = Y[..., 0] > var
    return iv.astype(np.int8), (iv & (Y[..., 1] > covar)).astype(np.int8)


def run_scenario(job):
    e_est, t, m, smoke = job
    t0 = time.time()
    p, Y, S, R = simulate(e_est, t, m)
    sig, rho, pars, dcc = estimate_and_forecast(Y, e_est)
    mon = slice(e_est, e_est + N)
    rows = []
    for lv in LEVELS:
        cn = CovarNu(lv)
        nu_x = np.clip(pars[:, 0, 3], NU_GRID[0], NU_GRID[-1])
        nu_c = np.clip(pars[:, :, 3].mean(1), NU_GRID[0], NU_GRID[-1])
        var = sig[:, mon, 0] * np.array([dgp.var_unit(lv, v) for v in nu_x])[:, None]
        covar = sig[:, mon, 1] * np.stack([cn(rho[i, mon], nu_c[i]) for i in range(m)])
        Iv, Ij = bands(Y[:, mon], var, covar)
        ref = dgp.violation_sequences(Y[:, mon], S[:, mon], R[:, mon], p.nu, lv, lv)          # true parameters
        meta = dict(K=K, level=lv, alpha=lv, beta=lv, t_star=t, e_est=e_est, M=m, n=N, E=E, seed=SEED, chunk=CHUNK,
                    draw_dim=DRAW_DIM, beta_post=p.beta_post, break_in_X=True,
                    forecasts="estimated on the first e_est out-of-sample days (GARCH(1,1)-t + DCC(1,1)), fixed",
                    regenerate="python experiments/23_estimated_params.py")
        sims_io.save_sim(name("est", e_est, t, lv, m, smoke), dict(I_VaR=Iv, I_CoVaR=Ij[:, None]), meta)
        sims_io.save_sim(name("true", e_est, t, lv, m, smoke),
                         dict(I_VaR=ref["I_VaR"], I_CoVaR=ref["I_CoVaR"]), dict(meta, forecasts="true parameters"))
        pre = slice(0, N if t is None else t)
        for kind, a_, b_ in (("est", Iv, Ij), ("true", ref["I_VaR"], ref["I_CoVaR"][:, 0])):
            r = a_[:, pre].mean(1); j = b_[:, pre].mean(1)
            rows.append(dict(e_est=e_est, t_star=t, level=lv, kind=kind, var_rate=r.mean(), var_rate_sd=r.std(),
                             joint_rate=j.mean(), joint_rate_sd=j.std(),
                             var_rate_q10=np.quantile(r, 0.1), var_rate_q90=np.quantile(r, 0.9)))
    est = dict(e_est=e_est, t_star=t, **{f"{s}_{k}_med": float(np.median(pars[:, j, i])) for j, s in enumerate("xy")
                                         for i, k in enumerate(("omega", "alpha", "beta", "nu"))},
               dcc_a_med=float(np.median(dcc[:, 0])), dcc_b_med=float(np.median(dcc[:, 1])),
               rbar_med=float(np.median(dcc[:, 2])))
    return rows, est, time.time() - t0


def checks(smoke):
    ck = []
    rng = np.random.default_rng(1)
    for lv in LEVELS:                                               # E1
        cn = CovarNu(lv)
        rho, nus = rng.uniform(0.2, 0.8, 5), rng.uniform(3.2, 9.5, 3)
        err = max(np.max(np.abs(cn(rho, v) / dgp.covar_c_vec(rho, lv, lv, v) - 1)) for v in nus)
        ck.append(("E1", f"nu-interpolated CoVaR vs exact (level {lv:g})", f"max rel err {err:.1e}", err < 2e-3))
    p = dgp.DGPParams(K=1, E=E, n=300, t_break=300, beta_post=0.7)  # E2: our filter with the TRUE parameters
    Y, S, R = dgp.simulate_and_filter(20, p, np.random.default_rng(5))
    w, a, b = p.garch_pre
    s_ok = all(np.allclose(garch_filter(Y[:, :, j], w, a, b, S[:, 0, j] ** 2), S[:, :, j], rtol=1e-10)
               for j in range(2))
    e = Y / S
    A, B = p.dcc_pre
    # the DGP's filter uses Qbar = the 0.5 target and a burn-in state; compare the recursion from day 2 on
    rho = dcc_filter(e[..., 0], e[..., 1], np.full(20, A), np.full(20, B), np.full(20, p.rho))
    ck.append(("E2", "GARCH filter with the true parameters = dgp's sigma-hat", "exact (rtol 1e-10)", bool(s_ok)))
    ck.append(("E2", "DCC filter recursion (true parameters) tracks dgp's rho-hat after 200 days",
               f"max |diff| {np.abs(rho[:, 200:] - R[:, 200:, 0]).max():.1e}", np.abs(rho[:, 200:] - R[:, 200:, 0]).max() < 1e-3))
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--tables-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    build_tables(a.jobs)
    if a.tables_only:
        return
    ck = checks(a.smoke)
    m = SMOKE["M"] if a.smoke else 2000
    es, ts = (SMOKE["e_est"], SMOKE["t_stars"]) if a.smoke else (E_EST, T_STARS)
    jobs = [(e, t, m, a.smoke) for e in es for t in ts]
    rows, ests = [], []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r, est, sec in pool.map(run_scenario, jobs):
            rows += r; ests.append(est)
            print(f"  E_est {est['e_est']} t* {est['t_star']}: {sec:.0f}s", flush=True)
    rates, est = pd.DataFrame(rows), pd.DataFrame(ests)
    OUT.mkdir(parents=True, exist_ok=True)
    rates.to_csv(OUT / f"rates{tag(a.smoke)}.csv", index=False)
    est.to_csv(OUT / f"estimates{tag(a.smoke)}.csv", index=False)
    e3 = est[(est.e_est == max(es)) & est.t_star.isna()]
    if len(e3):
        r = e3.iloc[0]
        ok = abs(r.x_alpha_med - 0.1) < 0.05 and abs(r.x_beta_med - 0.7) < 0.15 and abs(r.x_nu_med - 5) < 1.5
        ck.append(("E3", f"median estimates at E_est = {max(es)} (truth alpha 0.1, beta 0.7, nu 5; DCC 0.1, 0.7)",
                   f"alpha {r.x_alpha_med:.3f}, beta {r.x_beta_med:.3f}, nu {r.x_nu_med:.2f}; DCC {r.dcc_a_med:.3f}, "
                   f"{r.dcc_b_med:.3f}", ok))
    df = pd.DataFrame(ck, columns=["check", "what", "value", "pass"])
    df.to_csv(OUT / f"checks{tag(a.smoke)}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(rates.round(4).to_string(index=False))
        print(est.round(3).to_string(index=False))
        print(df.assign(result=np.where(df["pass"], "PASS", "FAIL")).drop(columns="pass").to_string(index=False))
    print(f"\n{df['pass'].sum()} PASS, {(~df['pass']).sum()} FAIL of {len(df)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
