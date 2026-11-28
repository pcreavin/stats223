"""Experiment 14: clustering break. Does the rate mixture fail when misses bunch together at a nominal rate?

Break 2: at t*, the GARCH shock reaction of both series (sector X and bank) changes, alpha: 0.10 -> alpha_post, with
beta_post = 0.8 - alpha_post (alpha + beta stays at the pre-break 0.8); DCC unbroken (0.1, 0.7) throughout. The
post-break omega' is tuned per (alpha_post, level) so that the VaR miss rate is nominal. Forecasts are the filter with
the TRUE pre-break parameters (no estimation step), as in experiments 11-13 (dgp.simulate_and_filter).

Milestone 1 stages (this file):
  tune   omega' by brentq on ~3.9 x 10^6 post-break days (800 paths x 5000 days, t* = 0, first 100 days of each path
         dropped; common random numbers across evaluations; seed 14000 + index) -> exp14_omega.csv
  sims   evaluation paths, K = 1, M = 2000, seed 2026 (common across alpha_post and t*), t* in {0, 400, 700, 850, 950}
  diag   band frequencies (pre-break, post-break, first 100 post-break days), lag-1 clustering ratios
         P(miss | miss yesterday) / P(miss) for VaR and joint misses, checks D0-D6 -> exp14_diagnostics.csv,
         exp14_m1_checks.csv

Milestone 2 stages:
  thresholds  mixture gamma_hat (Sahil's ecalibrate, B = 20,000, seed 11, day 1); Algorithm 1 thresholds for
              a = 1 / 0 (and a = 0.5 as a reference) with experiment 01's B and seeds; null size on Milestone B paths
  sweep       per-path alarm days (data/derived/exp14_alarms/), summary and paired tables, checks T1-T5
  plot        figures/exp14_power.png: power after the break vs clustering ratio (VaR row, joint row; t* = 0, 400);
              figures/exp14_power_tstar.png: power after the break vs t* (one panel per alpha_post x level)
  compare     figures/exp14_vs_original.png: this break vs the paper's persistence break on the same shocks
Power after the break is P(t* < tau <= 1000); in paired statistics a pre-break alarm is a failure to detect.

Usage: python experiments/14_clustering_break.py [--stage tune|sims|diag|m1|thresholds|sweep|plot|m2|compare] [--smoke]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

from src import dgp, null_sims, oracle, paths, sims_io

N, E, K, M, SEED = 1000, 5001, 1, 2000, 2026
LEVELS = (0.9, 0.95)
ALPHA_POST = (0.15, 0.20, 0.30, 0.40)
PERS = 0.8                                   # alpha + beta, pre and post
T_STARS = (0, 400, 700, 850, 950)
PLOT_T = (0, 400)                            # columns of the power-vs-clustering figure
TUNE_PATHS, TUNE_N, TUNE_BURN, TUNE_SEED0, TUNE_TOL = 800, 5000, 100, 14000, 0.0005
OMEGA_BRACKET = (0.05, 0.6)
N_BOOT = 400
D3_NOTE = ("untargeted drift of the joint rate (only the VaR rate is tuned); the best constant bet gains about "
           "KL(pi || p) nats/day from it (kl_drift_per_day, ~1e-5), i.e. ~0.01-0.03 nats over 1000 days vs "
           "log gamma_hat ~ 8.7; any drift above nominal biases towards detection, not against the mixture")
SMOKE = dict(alpha_post=(0.30,), M=100, tune_paths=50, tune_n=2000)


def params(ap: float, omega: float, t_star: int, n: int = N) -> dgp.DGPParams:
    return dgp.DGPParams(K=K, E=E, n=n, t_break=t_star, beta_post=round(PERS - ap, 10), alpha_post=ap,
                         omega_post=omega, dcc_break=False, break_in_X=True)


def tag(smoke: bool) -> str:
    return "_smoke" if smoke else ""


# --------------------------------------------------------------------------- statistics
def path_stats(I: np.ndarray) -> dict:
    """Per-path sums for rates and lag-1 clustering on a [M, T] 0/1 array."""
    I = I.astype(np.int64)
    return dict(n=np.full(I.shape[0], I.shape[1]), s=I.sum(1), prev=I[:, :-1].sum(1),
                pair=(I[:, :-1] * I[:, 1:]).sum(1), days=np.full(I.shape[0], I.shape[1] - 1),
                cur=I[:, 1:].sum(1))


def _ratio(st, idx=slice(None)):
    p = st["cur"][idx].sum() / st["days"][idx].sum()
    prev = st["prev"][idx].sum()
    return (st["pair"][idx].sum() / prev) / p if prev and p else np.nan


def rate_and_ratio(I: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Pooled rate with SE (sd of per-path rates / sqrt(M)) and lag-1 clustering ratio with a path-bootstrap SE."""
    st = path_stats(I)
    r = st["s"] / st["n"]
    rng = np.random.default_rng(seed)
    bs = [_ratio(st, rng.integers(0, r.size, r.size)) for _ in range(n_boot)]
    return dict(rate=st["s"].sum() / st["n"].sum(), rate_se=r.std(ddof=1) / np.sqrt(r.size),
                ratio=_ratio(st), ratio_se=np.nanstd(bs, ddof=1))


# --------------------------------------------------------------------------- tune
def tune_rates(ap, omega, lv, n_paths, n_days, seed):
    Y, S, R = dgp.simulate_and_filter(n_paths, params(ap, omega, 0, n=n_days), np.random.default_rng(seed))
    v = dgp.violation_sequences(Y, S, R, 5.0, lv, lv)
    return v["I_VaR"][:, TUNE_BURN:], v["I_CoVaR"][:, 0, TUNE_BURN:]


def tune(smoke: bool):
    aps = SMOKE["alpha_post"] if smoke else ALPHA_POST
    n_paths, n_days = (SMOKE["tune_paths"], SMOKE["tune_n"]) if smoke else (TUNE_PATHS, TUNE_N)
    rows = []
    for il, lv in enumerate(LEVELS):
        target = 1 - lv
        for ia, ap in enumerate(aps):
            seed = TUNE_SEED0 + 10 * il + ia
            t0, n_eval = time.time(), 0

            def f(om):
                nonlocal n_eval
                n_eval += 1
                return tune_rates(ap, om, lv, n_paths, n_days, seed)[0].mean() - target

            lo, hi = OMEGA_BRACKET
            om = optimize.brentq(f, lo, hi, xtol=1e-6, rtol=1e-10, maxiter=60)
            Iv, Ic = tune_rates(ap, om, lv, n_paths, n_days, seed)
            v, c = rate_and_ratio(Iv), rate_and_ratio(Ic)
            rows.append(dict(level=lv, alpha_post=ap, beta_post=round(PERS - ap, 10), omega_post=om,
                             uncond_var=om / (1 - PERS), uncond_var_pre=0.1 / (1 - PERS), seed=seed,
                             paths=n_paths, days=n_days - TUNE_BURN, var_rate=v["rate"], var_rate_se=v["rate_se"],
                             var_target=target, joint_rate=c["rate"], joint_rate_se=c["rate_se"],
                             joint_target=(1 - lv) ** 2, var_ratio=v["ratio"], var_ratio_se=v["ratio_se"],
                             joint_ratio=c["ratio"], joint_ratio_se=c["ratio_se"], n_eval=n_eval,
                             seconds=time.time() - t0))
            r = rows[-1]
            print(f"  level {lv} alpha_post {ap:.2f}: omega' = {om:.5f} (uncond var {r['uncond_var']:.3f}), "
                  f"VaR rate {r['var_rate']:.5f}, joint {r['joint_rate']:.5f}, ratio VaR {r['var_ratio']:.2f} "
                  f"joint {r['joint_ratio']:.2f}  [{n_eval} evals, {r['seconds']:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp14_omega{tag(smoke)}.csv", index=False)
    return df


def load_omega(smoke: bool) -> pd.DataFrame:
    return pd.read_csv(paths.DERIVED / f"exp14_omega{tag(smoke)}.csv")


# --------------------------------------------------------------------------- evaluation paths
def sim_name(lv, ap, om, t_star, m, smoke):
    return f"exp14_K{K}_a{lv:g}_ap{ap:g}_pers{PERS:g}_om{om:.5f}_t{t_star}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def simulate(smoke: bool):
    om = load_omega(smoke)
    m = SMOKE["M"] if smoke else M
    for r in om.itertuples():
        for t in T_STARS:
            name = sim_name(r.level, r.alpha_post, r.omega_post, t, m, smoke)
            if sims_io.exists(name):
                continue
            t0 = time.time()
            p = params(r.alpha_post, r.omega_post, t)
            ind = dgp.simulate_indicators(m, p, [r.level], SEED, chunk=500)[r.level]
            arrays = dict(I_VaR=ind["I_VaR"], I_CoVaR=ind["I_CoVaR"])
            meta = dict(K=K, level=r.level, alpha=r.level, beta=r.level, t_star=t, alpha_post=r.alpha_post,
                        beta_post=p.beta_post, omega_post=r.omega_post, dcc_break=False, break_in_X=True, M=m, n=N,
                        E=E, seed=SEED, nu=p.nu, rho=p.rho, garch_pre=p.garch_pre, dcc_pre=p.dcc_pre,
                        garch_post=p.garch_post, dcc_post=p.dcc_post, n_trans=p.n_trans, chunk=500,
                        forecasts="filter with the true pre-break parameters, no estimation")
            sims_io.save_sim(name, arrays, meta)
            print(f"  {name}: {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- diagnostics
def band_freqs(Z):
    return [float((Z == j).mean()) for j in range(3)]


def band_ses(Z):
    return [float((Z == j).mean(1).std(ddof=1) / np.sqrt(Z.shape[0])) for j in range(3)]


def diag_row(I_VaR, I_CoV, t_star, lv, **key):
    p = oracle.p_null(lv)
    Z = (I_VaR + I_CoV).astype(np.int8)
    w = min(100, (N - t_star) // 2)                      # startup window (shorter when few post-break days remain)
    post, first = slice(t_star, N), slice(t_star, t_star + w)
    row = dict(key, level=lv, t_star=t_star, p0=p[0], p1=p[1], p2=p[2], startup_window=w)
    for nm, sl in (("pre", slice(0, t_star)), ("post", post), ("first100", first)):
        if sl.stop - sl.start <= 0:
            continue
        f, s = band_freqs(Z[:, sl]), band_ses(Z[:, sl])
        row.update({f"{nm}_b{j}": f[j] for j in range(3)}, **{f"{nm}_b{j}_se": s[j] for j in range(3)})
    v, c = rate_and_ratio(I_VaR[:, post]), rate_and_ratio(I_CoV[:, post])
    row.update(var_rate=v["rate"], var_rate_se=v["rate_se"], joint_rate=c["rate"], joint_rate_se=c["rate_se"],
               var_ratio=v["ratio"], var_ratio_se=v["ratio_se"], joint_ratio=c["ratio"],
               joint_ratio_se=c["ratio_se"])
    # startup-effect test: first w post-break days vs the rest of the post-break period (per-path differences)
    for j in (1, 2):
        dlt = (Z[:, first] == j).mean(1) - (Z[:, t_star + w:] == j).mean(1)
        row[f"startup_b{j}_diff"] = dlt.mean()
        row[f"startup_b{j}_z"] = dlt.mean() / (dlt.std(ddof=1) / np.sqrt(dlt.size))
    # best constant-bet growth from the band-frequency drift: KL(pi || p) ~ sum (pi - p)^2 / (2 p), nats/day
    pi = np.array([row[f"post_b{j}"] for j in range(3)])
    row["kl_drift_per_day"] = float(np.sum((pi - p) ** 2 / (2 * p)))
    return row


def forecast_check():
    """D6: post-break forecasts equal the pre-break GARCH recursion run on the observed returns (no estimation),
    and match the null forecasts up to day t* + 1."""
    t_star, n = 30, 80
    p = params(0.3, 0.2, t_star, n=n)
    p = dgp.DGPParams(**{**p.__dict__, "E": 40})
    q = dgp.DGPParams(**{**p.__dict__, "t_break": n})
    Y, S, R = dgp.simulate_and_filter(4, p, np.random.default_rng(3))
    Y0, S0, _ = dgp.simulate_and_filter(4, q, np.random.default_rng(3))
    w, a, b = p.garch_pre
    rec = np.sqrt(w + a * Y[:, :-1] ** 2 + b * S[:, :-1] ** 2)
    err = float(np.abs(rec - S[:, 1:]).max())
    same = bool(np.array_equal(S[:, :t_star + 1], S0[:, :t_star + 1]))
    return err, same


def diag(smoke: bool):
    om = load_omega(smoke)
    m = SMOKE["M"] if smoke else M
    rows = []
    for lv in LEVELS:
        a, meta = sims_io.load_sim(null_sims.name(K, lv, 5000, SEED))
        rows.append(diag_row(a["I_VaR"], a["I_CoVaR"][:, 0], 0, lv, alpha_post=0.10, omega_post=0.1,
                             scenario="null (Milestone B, M = 5000)"))
    for r in om.itertuples():
        for t in T_STARS:
            a, _ = sims_io.load_sim(sim_name(r.level, r.alpha_post, r.omega_post, t, m, smoke))
            rows.append(diag_row(a["I_VaR"], a["I_CoVaR"][:, 0], t, r.level, alpha_post=r.alpha_post,
                                 omega_post=r.omega_post, scenario="break 2"))
    d = pd.DataFrame(rows)
    d.to_csv(paths.DERIVED / f"exp14_diagnostics{tag(smoke)}.csv", index=False)

    # ---- checks
    out = []
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_dgp.py::test_default_params_bit_identical",
                         "tests/test_dgp.py::test_alpha_break_pre_identical_post_changed"],
                        cwd=paths.ROOT, capture_output=True, text=True)
    out.append(("D0", "default DGP bit-identical (golden sha256) and break-2 pre-break days unchanged",
                pt.stdout.strip().splitlines()[-1], pt.returncode == 0))
    for r in om.itertuples():
        dv = r.var_rate - r.var_target
        out.append(("D1", f"tuning VaR rate within ±{TUNE_TOL} (level {r.level}, α_post {r.alpha_post:.2f})",
                    f"{r.var_rate:.5f} − {r.var_target:.3f} = {dv:+.5f}", abs(dv) <= TUNE_TOL))
    br = d[d.scenario == "break 2"]
    for r in br.itertuples():
        k = f"level {r.level}, α_post {r.alpha_post:.2f}, t* {r.t_star}"
        z = (r.var_rate - (1 - r.level)) / r.var_rate_se
        out.append(("D2", f"post-break VaR rate within 3 SE of nominal ({k})", f"{r.var_rate:.4f}, z = {z:+.2f}",
                    abs(z) <= 3))
        zj = (r.joint_rate - (1 - r.level) ** 2) / r.joint_rate_se
        out.append(("D3", f"post-break joint rate within 3 SE of nominal, untargeted ({k})",
                    f"{r.joint_rate:.5f} vs {(1 - r.level) ** 2:.4f}, z = {zj:+.2f}; KL drift "
                    f"{r.kl_drift_per_day:.1e} nats/day", "FLAG" if abs(zj) > 3 else True))
        z4 = [getattr(r, f"startup_b{j}_z") for j in (1, 2)]
        out.append(("D4", f"startup: first min(100, half) post-break days vs the rest, bands 1, 2 within 3 SE ({k})",
                    f"z = {z4[0]:+.2f}, {z4[1]:+.2f}", max(map(abs, z4)) <= 3))
    for lv in LEVELS:
        for t in T_STARS:
            g = br[np.isclose(br.level, lv) & (br.t_star == t)].sort_values("alpha_post")
            if len(g) < 2:
                inc = bool((g.var_ratio > 1).all())
            else:
                inc = bool((g.var_ratio > 1).all() and (np.diff(g.var_ratio) > 0).all())
            out.append(("D5", f"VaR clustering ratio > 1 and increasing in α_post (level {lv}, t* {t})",
                        " ".join(f"{x:.2f}" for x in g.var_ratio), inc))
    err, same = forecast_check()
    out.append(("D6", "forecasts = pre-break GARCH recursion on observed returns after t* (no estimation); "
                "identical to null forecasts up to t*+1", f"max |err| = {err:.1e}, identical = {same}",
                err < 1e-12 and same))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = [v if v == "FLAG" else ("PASS" if v else "FAIL") for v in ck["pass"]]
    ck["pass"] = ck["verdict"] != "FAIL"
    ck["note"] = np.where(ck["verdict"] == "FLAG", D3_NOTE, "")
    ck.to_csv(paths.DERIVED / f"exp14_m1_checks{tag(smoke)}.csv", index=False)
    return d, ck


def report(d, ck, smoke):
    pd.set_option("display.width", 200, "display.max_colwidth", 90, "display.max_rows", 200)
    cols = ["scenario", "level", "alpha_post", "omega_post", "t_star", "var_rate", "var_rate_se", "joint_rate",
            "joint_rate_se", "startup_b1_z", "startup_b2_z", "var_ratio", "var_ratio_se", "joint_ratio",
            "joint_ratio_se", "kl_drift_per_day"]
    print("\n=== Diagnostics, evaluation paths (post-break days; null rows: all days) ===")
    print(d[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    om = load_omega(smoke)
    print("\n=== Long tuning paths (figure x-axis) ===")
    print(om[["level", "alpha_post", "omega_post", "var_rate", "var_rate_se", "joint_rate", "joint_rate_se",
              "var_ratio", "var_ratio_se", "joint_ratio", "joint_ratio_se"]]
          .to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    n_flag = int((ck.verdict == "FLAG").sum())
    print(f"\n{int((ck.verdict == 'PASS').sum())} PASS, {n_flag} FLAG, {int((ck.verdict == 'FAIL').sum())} FAIL "
          f"of {len(ck)}")
    if n_flag:
        print(f"FLAG note (D3): {D3_NOTE}")
    br = d[d.scenario == "break 2"]
    if br.var_ratio.max() < 1.3:
        print("NOTE: clustering is weak at α + β = 0.8 (max VaR ratio < 1.3); propose trying α + β = 0.9.")


# =========================================================================== Milestone 2
M_WIN, IOTA, CV_B, CV_SEED0, CV_ALPHAS = 250, 0.1, 5000, 2026, (0.75, 0.9, 0.95)    # as experiments/01
A_OURS = (1.0, 0.0, 0.5)                      # a = 0.5 ours: pipeline reference only (headline uses theirs stored)
DETS = ("mixture", "theirs_a0.5", "theirs_a1", "theirs_a0")
LABEL = {"mixture": "rate mixture (12 bets, day 1)", "theirs_a0.5": "theirs, a = 0.5 (UC + Gini)",
         "theirs_a1": "theirs, a = 1 (UC only)", "theirs_a0": "theirs, a = 0 (Gini only)"}
STYLE = {"mixture": dict(color="#2a78d6", marker="s"), "theirs_a0.5": dict(color="#eb6834", marker="o"),
         "theirs_a1": dict(color="#1baf7a", marker="^"), "theirs_a0": dict(color="#eda100", marker="D")}
GAMMA_REF, GAMMA_REF_SE = 6046.0, 119.0       # Sahil's day-1 gamma_hat at 0.95 (EXTENSION2_RESULTS.md)
FOOTNOTE = "t* = 0: theirs cannot alarm before day 250, so delays are not like-for-like"
SMOKE2 = dict(cv_B=500, cal_B=2000, null_M=300)


def cv_path(smoke):
    return paths.DERIVED / f"exp14_cv{tag(smoke)}.csv"


def our_cv(smoke: bool, force: bool = False) -> pd.DataFrame:
    """Algorithm 1 CoVaR rows (K = 1) for a in A_OURS, same B and seeds as experiment 01; cached."""
    f = cv_path(smoke)
    if f.exists() and not force:
        return pd.read_csv(f)
    from src import critical_values as CV
    B = SMOKE2["cv_B"] if smoke else CV_B
    rows = []
    for a in A_OURS:
        for lv in LEVELS:
            t0 = time.time()
            df, sv, sc = CV.critical_values(M_WIN, N, [1], lv, lv, B, IOTA, a=a, seed=CV_SEED0 + CV_ALPHAS.index(lv),
                                            return_sups=True)
            th = CV.select_thresholds(sv, sc, 1, IOTA)
            r = df[df.SysRisk == "CoVaR"].iloc[0].to_dict()
            r.update(a=a, size_alg1=th["size"], nu=th["nu"], seed=CV_SEED0 + CV_ALPHAS.index(lv),
                     sup_var_ties=float(np.mean(sv == th["c_VaR"])), sup_covar_ties=float(np.mean(sc == th["c_SysRisk"])))
            rows.append(r)
            print(f"  CV a = {a:g}, level {lv}: c_VaR {r['c_VaR']:.3f}, c_SysRisk {r['c_SysRisk']:.3f}, "
                  f"Alg. 1 size {th['size']:.4f} [{time.time() - t0:.0f}s]", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False)
    return out


def mixture_gammas(smoke: bool) -> dict:
    from src import ecalibrate as ec
    B = SMOKE2["cal_B"] if smoke else ec.CAL_B
    cal = ec.calibrate(names=("rate",), levels=LEVELS, B=B, seed=ec.CAL_SEED)
    r = cal[(cal.detector == "rate") & (cal.window == "day1")]
    return {float(x.level): (float(x.gamma_hat), float(x.se)) for x in r.itertuples()}


def their_rows(cvo: pd.DataFrame, lv: float) -> dict:
    from src import data
    rows = {"theirs_a0.5": (null_sims.cv_rows(data.load_crit_values(), K, lv)[0], 0.5)}
    for a, key in ((1.0, "theirs_a1"), (0.0, "theirs_a0"), (0.5, "ours_a0.5")):
        rows[key] = (cvo[np.isclose(cvo.a, a) & np.isclose(cvo.alpha, lv)].iloc[0], a)
    return rows


def detector_days(I_VaR, I_CoVaR, lv, gamma, rows, keys) -> dict:
    """First alarm day [M] (1-based, inf = none by day N) per detector. I_CoVaR: [M, 1, N]."""
    from src import edetectors as ed, monitoring
    out = {}
    if "mixture" in keys:
        Z = ed.categories(I_VaR, I_CoVaR[:, 0])
        path = ed.learned_path("rate", Z, oracle.p_null(lv))
        out["mixture"] = ed.alarms(path, gamma, {"day1": (1, N)})["day1"]
    for key in keys:
        if key == "mixture":
            continue
        row, a = rows[key]
        j = [monitoring.monitor_covar(I_VaR[s:s + 1000], I_CoVaR[s:s + 1000], row, M_WIN, a=a).joint
             for s in range(0, I_VaR.shape[0], 1000)]
        out[key] = M_WIN - 1 + np.concatenate(j)
    return out


def null_ind(lv, smoke):
    a, _ = sims_io.load_sim(null_sims.name(K, lv, 5000, SEED))
    m = SMOKE2["null_M"] if smoke else None
    return a["I_VaR"][:m], a["I_CoVaR"][:m]


def thresholds(smoke: bool):
    cvo = our_cv(smoke)
    gam = mixture_gammas(smoke)
    rows, out = [], []
    for lv in LEVELS:
        I_VaR, I_CoVaR = null_ind(lv, smoke)
        days = detector_days(I_VaR, I_CoVaR, lv, gam[lv][0], their_rows(cvo, lv),
                             DETS + ("ours_a0.5",))
        Mn = I_VaR.shape[0]
        for det, d in days.items():
            s = float(np.isfinite(d).mean())
            se = np.sqrt(IOTA * (1 - IOTA) / Mn)
            rows.append(dict(level=lv, detector=det, size=s, se_nominal=se, M=Mn,
                             gamma=gam[lv][0] if det == "mixture" else np.nan))
            ref = " (reference)" if det == "ours_a0.5" else ""
            out.append(("T2", f"null size within 3 SE of 10% on Milestone B paths: {det}{ref}, level {lv}",
                        f"{s:.4f} (3 SE = {3 * se:.4f})", abs(s - IOTA) <= 3 * se))
    g95, se95 = gam[0.95]
    out.insert(0, ("T1", "mixture gamma_hat (0.95, day 1) reproduces 6,046 within 3 x 119",
                   f"{g95:.1f} ± {se95:.1f} (0.90: {gam[0.9][0]:.1f} ± {gam[0.9][1]:.1f})",
                   abs(g95 - GAMMA_REF) <= 3 * GAMMA_REF_SE))
    sz = pd.DataFrame(rows)
    sz.to_csv(paths.DERIVED / f"exp14_size{tag(smoke)}.csv", index=False)
    pd.DataFrame(out, columns=["id", "check", "value", "pass"]).to_csv(
        paths.DERIVED / f"exp14_m2_thr_checks{tag(smoke)}.csv", index=False)
    print("\n=== Algorithm 1 thresholds (ours, K = 1) ===")
    print(cvo[["a", "alpha", "c_VaR", "c_SysRisk", "nu", "size_alg1", "sup_var_ties", "sup_covar_ties"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nmixture gamma_hat (day 1): " + ", ".join(f"{lv}: {g:.1f} ± {s:.1f}" for lv, (g, s) in gam.items()))
    print("\n=== Null size (Milestone B null paths) ===")
    print(sz.pivot(index="detector", columns="level", values="size").to_string(float_format=lambda x: f"{x:.4f}"))
    return out


# --------------------------------------------------------------------------- sweep
def scenarios(smoke):
    om = load_omega(smoke)
    out = [dict(level=lv, alpha_post=0.10, omega_post=0.1, t_star=None, name=f"null_a{lv:g}") for lv in LEVELS]
    for r in om.itertuples():
        for t in T_STARS:
            out.append(dict(level=r.level, alpha_post=r.alpha_post, omega_post=r.omega_post, t_star=t,
                            name=f"a{r.level:g}_ap{r.alpha_post:g}_t{t}"))
    return out


def alarm_dir(smoke):
    return paths.DERIVED / f"exp14_alarms{tag(smoke)}"


def summarise(d, t_star, Mn):
    t = -1 if t_star is None else t_star                       # null: every alarm is false
    fin = np.isfinite(d)
    fa, pw = fin & (d <= t), fin & (d > t)
    dl = d[pw] - max(t, 0)
    se = lambda x: np.sqrt(x * (1 - x) / Mn)
    q = np.percentile(dl, [25, 50, 75]) if dl.size else (np.nan,) * 3
    return dict(rejection=fin.mean(), rejection_se=se(fin.mean()),
                false_alarm=fa.mean() if t_star else np.nan, false_alarm_se=se(fa.mean()) if t_star else np.nan,
                power_after=pw.mean() if t_star is not None else np.nan,
                power_after_se=se(pw.mean()) if t_star is not None else np.nan,
                no_alarm=(~fin).mean(), fa_all=fa.mean(), pw_all=pw.mean(), n_detect=int(pw.sum()), delay_q1=q[0], delay_median=q[1], delay_q3=q[2])


def paired(d_mix, d_th, t_star):
    from src import evaluation as ev
    det = lambda d: np.where(np.isfinite(d) & (d > t_star), d, np.inf)      # pre-break alarm = failure to detect
    m, th = det(d_mix), det(d_th)
    either = np.isfinite(m) | np.isfinite(th)
    n = int(either.sum())
    mf, tf, tie = int((m < th).sum()), int((th < m).sum()), int((np.isfinite(m) & (m == th)).sum())
    b, c, p = ev.mcnemar(np.isfinite(th), np.isfinite(m))
    pd_ = ev.paired_delay(th, m, t_star)
    return dict(n_either=n, mixture_first=mf / n if n else np.nan, theirs_first=tf / n if n else np.nan,
                tie=tie / n if n else np.nan, theirs_only=b, mixture_only=c, mcnemar_p=p, n_pairs=pd_["n_pairs"],
                delay_diff_median=pd_["diff_median"], delay_diff_ci_lo=pd_["ci_median"][0],
                delay_diff_ci_hi=pd_["ci_median"][1])


def sweep(smoke: bool):
    cvo, gam = our_cv(smoke), mixture_gammas(smoke)
    m = SMOKE["M"] if smoke else M
    om, dg = load_omega(smoke), pd.read_csv(paths.DERIVED / f"exp14_diagnostics{tag(smoke)}.csv")
    adir = alarm_dir(smoke)
    adir.mkdir(parents=True, exist_ok=True)
    rows, prs, out = [], [], []
    for sc in scenarios(smoke):
        lv, t = sc["level"], sc["t_star"]
        t0 = time.time()
        if t is None:
            I_VaR, I_CoVaR = null_ind(lv, smoke)
            lr = dg[(dg.scenario != "break 2") & np.isclose(dg.level, lv)].iloc[0]
            x = dict(var_ratio_long=lr.var_ratio, var_ratio_long_se=lr.var_ratio_se, joint_ratio_long=lr.joint_ratio,
                     joint_ratio_long_se=lr.joint_ratio_se)
        else:
            a, _ = sims_io.load_sim(sim_name(lv, sc["alpha_post"], sc["omega_post"], t, m, smoke))
            I_VaR, I_CoVaR = a["I_VaR"], a["I_CoVaR"]
            o = om[np.isclose(om.level, lv) & np.isclose(om.alpha_post, sc["alpha_post"])].iloc[0]
            x = dict(var_ratio_long=o.var_ratio, var_ratio_long_se=o.var_ratio_se, joint_ratio_long=o.joint_ratio,
                     joint_ratio_long_se=o.joint_ratio_se)
            e = dg[(dg.scenario == "break 2") & np.isclose(dg.level, lv) & np.isclose(dg.alpha_post, sc["alpha_post"])
                   & (dg.t_star == t)].iloc[0]
            x.update(var_ratio_eval=e.var_ratio, joint_ratio_eval=e.joint_ratio)
        days = detector_days(I_VaR, I_CoVaR, lv, gam[lv][0], their_rows(cvo, lv), DETS)
        np.savez_compressed(adir / f"{sc['name']}.npz", **days)
        Mn = I_VaR.shape[0]
        key = dict(scenario=sc["name"], level=lv, alpha_post=sc["alpha_post"], omega_post=sc["omega_post"],
                   t_star=t if t is not None else "none", M=Mn, **x)
        for det in DETS:
            s = summarise(days[det], t, Mn)
            rows.append(dict(key, detector=det, **s, footnote=FOOTNOTE if t == 0 else ""))
            out.append(("T5", f"false alarm + power after + no alarm = 1 ({sc['name']}, {det})",
                        f"{s['fa_all'] + s['pw_all'] + s['no_alarm']:.6f}",
                        bool(np.isclose(s["fa_all"] + s["pw_all"] + s["no_alarm"], 1))))
            if det != "mixture":
                f = days[det][np.isfinite(days[det])]
                out.append(("T4", f"theirs alarms no earlier than day 250 ({sc['name']}, {det})",
                            f"min {f.min():.0f}" if f.size else "no alarms", bool(f.size == 0 or f.min() >= M_WIN)))
        if t is not None:
            prs.append(dict(key, **paired(days["mixture"], days["theirs_a0.5"], t),
                            footnote=FOOTNOTE if t == 0 else ""))
        print(f"  {sc['name']}: {time.time() - t0:.1f}s", flush=True)
    files = [adir / f"{sc['name']}.npz" for sc in scenarios(smoke)]
    ok = all(f.exists() and set(np.load(f).files) == set(DETS) for f in files)
    out.insert(0, ("T3", "per-path alarm days saved for every scenario x detector",
                   f"{len(files)} files x {len(DETS)} detectors in {adir.name}/", ok))
    summ, pair = pd.DataFrame(rows), pd.DataFrame(prs)
    summ.to_csv(paths.DERIVED / f"exp14_summary{tag(smoke)}.csv", index=False)
    pair.to_csv(paths.DERIVED / f"exp14_paired{tag(smoke)}.csv", index=False)
    thr = pd.read_csv(paths.DERIVED / f"exp14_m2_thr_checks{tag(smoke)}.csv")
    ck = pd.concat([thr, pd.DataFrame(out, columns=["id", "check", "value", "pass"])], ignore_index=True)
    ck["verdict"] = np.where(ck["pass"].astype(bool), "PASS", "FAIL")
    ck.to_csv(paths.DERIVED / f"exp14_m2_checks{tag(smoke)}.csv", index=False)
    report2(summ, pair, ck)


def report2(summ, pair, ck):
    pd.set_option("display.width", 220, "display.max_rows", 300, "display.max_colwidth", 100)
    b = summ[summ.t_star != "none"].copy()
    piv = b.pivot_table(index=["level", "t_star", "alpha_post"], columns="detector",
                        values=["power_after", "delay_median"], aggfunc="first")
    print("\n=== Power after the break P(t* < τ ≤ 1000) ===")
    print(piv["power_after"][list(DETS)].to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== Median delay τ − t* (detections after t*) ===")
    print(piv["delay_median"][list(DETS)].to_string(float_format=lambda x: f"{x:.0f}"))
    fa = b[b.t_star != 0].pivot_table(index=["level", "t_star", "alpha_post"], columns="detector",
                                      values="false_alarm")
    print("\n=== False alarms P(τ ≤ t*), t* > 0 ===")
    print(fa[list(DETS)].to_string(float_format=lambda x: f"{x:.3f}"))
    nul = summ[summ.t_star == "none"].pivot_table(index="level", columns="detector", values="rejection")
    print("\n=== Null rejection (no break) ===")
    print(nul[list(DETS)].to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== Paired vs theirs a = 0.5 (pre-break alarm = failure to detect) ===")
    print(pair[["level", "t_star", "alpha_post", "n_either", "mixture_first", "theirs_first", "tie", "mixture_only",
                "theirs_only", "mcnemar_p", "delay_diff_median"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"\nNote: {FOOTNOTE}.")
    bad = ck[ck.verdict == "FAIL"]
    print(f"\n=== M2 checks: {int((ck.verdict == 'PASS').sum())}/{len(ck)} PASS ===")
    show = pd.concat([ck[ck.id.isin(["T1", "T2", "T3"])], bad[~bad.id.isin(["T1", "T2", "T3"])]])
    print(show[["id", "check", "value", "verdict"]].to_string(index=False))


# --------------------------------------------------------------------------- figure
def _style_ax(ax):
    ax.grid(True, color="#e6e6e3", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a96")
    ax.tick_params(colors="#52514e", labelsize=8)


def plot(smoke: bool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = pd.read_csv(paths.DERIVED / f"exp14_summary{tag(smoke)}.csv")
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4), sharey=True)
    cols = [(lv, t) for lv in LEVELS for t in PLOT_T]
    for i, (xv, xl) in enumerate((("var_ratio_long", "VaR clustering ratio"),
                                  ("joint_ratio_long", "joint clustering ratio"))):
        for j, (lv, t) in enumerate(cols):
            ax = axes[i, j]
            g = summ[np.isclose(summ.level, lv)]
            for det in DETS:
                o = g[(g.detector == det) & (g.t_star == str(t))].sort_values(xv)
                n0 = g[(g.detector == det) & (g.t_star == "none")]
                st = STYLE[det]
                eb = ax.errorbar(o[xv], o.power_after, yerr=2 * o.power_after_se, xerr=2 * o[f"{xv}_se"], lw=2,
                                 ms=6, color=st["color"], marker=st["marker"], mec="white", mew=1.2, capsize=0,
                                 elinewidth=0.8, label=LABEL[det])
                for c in eb[2]:
                    c.set_alpha(0.45)
                eb = ax.errorbar(n0[xv], n0.rejection, yerr=2 * n0.rejection_se, xerr=2 * n0[f"{xv}_se"], ls="none",
                                 marker=st["marker"], ms=6, mfc="white", mec=st["color"], mew=1.5, color=st["color"],
                                 elinewidth=0.8, capsize=0)
                for c in eb[2]:
                    c.set_alpha(0.45)
            ax.axhline(IOTA, color="#9a9a96", ls=":", lw=1)
            ax.set_ylim(0, 0.4)
            ax.set_title(f"α = β = {lv}, t* = {t}", fontsize=9, color="#0b0b0b")
            ax.set_xlabel(xl + " P(miss | miss yesterday) / P(miss)", fontsize=8, color="#52514e")
            _style_ax(ax)
        axes[i, 0].set_ylabel("power after the break\nP(t* < τ ≤ 1000)", fontsize=8.5, color="#52514e")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.008, "Hollow markers: no break (null; y = rejection rate, every alarm false). Dotted: 10%. "
             "Bars: ±2 SE. x from the long tuning paths. " + FOOTNOTE + ".", ha="center", fontsize=7.5,
             color="#52514e")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    f = paths.FIGURES / f"exp14_power{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
    plt.close(fig)
    print(f"saved {f}")


def plot_tstar(smoke: bool):
    """Power after the break vs t* (cf. the paper's Figure 2, left), one panel per alpha_post x level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = pd.read_csv(paths.DERIVED / f"exp14_summary{tag(smoke)}.csv")
    aps = sorted(summ[summ.t_star != "none"].alpha_post.unique())
    fig, axes = plt.subplots(len(aps), len(LEVELS), figsize=(10, 2.6 * len(aps) + 1.2), sharey=True, squeeze=False)
    for i, ap in enumerate(aps):
        for j, lv in enumerate(LEVELS):
            ax = axes[i, j]
            g = summ[np.isclose(summ.level, lv)]
            for det in DETS:
                st = STYLE[det]
                o = g[(g.detector == det) & np.isclose(g.alpha_post, ap) & (g.t_star != "none")].copy()
                o["t"] = o.t_star.astype(int)
                o = o.sort_values("t")
                ax.errorbar(o.t, o.power_after, yerr=2 * o.power_after_se, lw=2, ms=6, color=st["color"],
                            marker=st["marker"], mec="white", mew=1.2, capsize=0, elinewidth=0.8, label=LABEL[det])
                n0 = g[(g.detector == det) & (g.t_star == "none")]
                ax.errorbar([N] * len(n0), n0.rejection, yerr=2 * n0.rejection_se, ls="none", marker=st["marker"],
                            ms=6, mfc="white", mec=st["color"], mew=1.5, color=st["color"], elinewidth=0.8, capsize=0)
            ax.axhline(IOTA, color="#9a9a96", ls=":", lw=1)
            ax.axvline(M_WIN, color="#c3c2b7", ls="--", lw=0.8)
            ax.set_ylim(0, 0.4)
            ax.set_xlim(-30, N + 30)
            ax.set_title(f"α_post = {ap:.2f}, α = β = {lv}", fontsize=9, color="#0b0b0b")
            ax.set_xlabel("break day t*", fontsize=8, color="#52514e")
            _style_ax(ax)
        axes[i, 0].set_ylabel("power after the break\nP(t* < τ ≤ 1000)", fontsize=8.5, color="#52514e")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.008, "Hollow markers at t* = 1000: no break (rejection rate, every alarm false). Dotted: 10%. "
             "Dashed: day 250, the first day theirs can alarm. Bars: ±2 SE.", ha="center", fontsize=7.5,
             color="#52514e")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    f = paths.FIGURES / f"exp14_power_tstar{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
    plt.close(fig)
    print(f"saved {f}")


# --------------------------------------------------------------------------- original vs clustering break
CMP_LEVEL, CMP_T, CMP_DAYS, CMP_DRAW_DIM = 0.95, 400, (300, 700), 11     # draw_dim as power_sims (same shocks)
CMP_COLORS = {"original": "#2a78d6", "clustering": "#eb6834"}


def _truth(p, m, seed):
    """Simulated returns, forecast-filter and true sigma / rho for m paths (first seed chunk, power_sims draws)."""
    from src import oracle as orc
    ss = np.random.SeedSequence(seed).spawn(1)[0]
    Y, S, R, St, Rt = dgp.simulate_and_filter(m, p, np.random.default_rng(ss), draw_dim=CMP_DRAW_DIM,
                                              return_true=True)
    tr = dict(Y=Y[..., :2], sig=S[..., :2], rho=R[..., 0], sig_true=St[..., :2], rho_true=Rt[..., 0])
    var, covar = orc.forecasts(tr, CMP_LEVEL, p.nu)
    iv, ic = orc.indicators(tr, var, covar)
    q = orc.oracle_q(tr, var, covar, p.nu)
    return dict(tr, I_VaR=iv, I_CoVaR=ic[:, 0], pi=q[..., 1] + q[..., 2], pj=q[..., 2])


def _lag_ratio(I, ks):
    I = I.astype(float)
    p = I.mean()
    return np.array([(I[:, :-k] * I[:, k:]).sum() / I[:, :-k].sum() / p for k in ks])


def compare(smoke: bool):
    """The paper's persistence break vs this clustering break, on identical random shocks (level 0.95)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    om = load_omega(smoke)
    o = om[np.isclose(om.level, CMP_LEVEL)].sort_values("alpha_post").iloc[-1]       # strongest alpha_post
    m_ex, m_ag = (40, 100) if smoke else (200, 500)
    specs = {"original": lambda t: dgp.DGPParams(K=K, E=E, n=N, t_break=t, beta_post=0.85, break_in_X=True),
             "clustering": lambda t: params(o.alpha_post, o.omega_post, t)}
    title = {"original": "Original break (paper): GARCH and DCC β 0.7 → 0.85\n\"entering a crisis\": more risk, "
                         "for longer",
             "clustering": f"Clustering break (exp 14): α 0.1 → {o.alpha_post:.1f}, β 0.7 → {PERS - o.alpha_post:.1f}"
                           f", ω tuned\n\"sharper reactions, same average risk\""}
    ex = {k: _truth(f(CMP_T), m_ex, SEED) for k, f in specs.items()}
    ag = {k: _truth(f(0), m_ag, SEED + 1) for k, f in specs.items()}
    # example path: median number of post-break VaR misses under the clustering break (a typical path, not a pick)
    cnt = ex["clustering"]["I_VaR"][:, CMP_T:].sum(1)
    i0 = int(np.argsort(cnt, kind="stable")[len(cnt) // 2])
    d0, d1 = CMP_DAYS
    days = np.arange(d0, d1 + 1)
    sl = slice(d0 - 1, d1)
    burn = slice(100, N)
    ks = np.arange(1, 16)
    pi_all = np.concatenate([ag[k]["pi"][:, burn].ravel() for k in ag])
    hist_bins = np.linspace(0, np.quantile(pi_all, 0.995) * 100, 50)

    fig, axes = plt.subplots(5, 2, figsize=(12.5, 14), sharey="row")
    for j, k in enumerate(specs):
        c, e, a = CMP_COLORS[k], ex[k], ag[k]
        ax = axes[0, j]
        ax.plot(days, e["sig_true"][i0, sl, 0], color=c, lw=1.6, label="true volatility σ_X")
        ax.plot(days, e["sig"][i0, sl, 0], color="#52514e", lw=1.2, ls="--", label="model's forecast σ̂_X")
        ax.set_title(title[k], fontsize=9.5, color="#0b0b0b")
        ax = axes[1, j]
        ax.plot(days, 100 * e["pi"][i0, sl], color=c, lw=1.4)
        ax.axhline(100 * (1 - CMP_LEVEL), color="#9a9a96", ls=":", lw=1.2)
        ax = axes[2, j]
        iv = days[e["I_VaR"][i0, sl] == 1]
        ij = days[e["I_CoVaR"][i0, sl] == 1]
        ax.eventplot([iv], lineoffsets=0.4, linelengths=0.5, colors=c, linewidths=1.6)
        ax.eventplot([ij], lineoffsets=1.0, linelengths=0.5, colors="#0b0b0b", linewidths=1.6)
        ax.set_yticks([0.4, 1.0], ["VaR miss", "joint miss"])
        ax.set_ylim(0, 1.75)
        n_pre = int(e["I_VaR"][i0, d0 - 1:CMP_T].sum())
        n_post = int(e["I_VaR"][i0, CMP_T:d1].sum())
        ax.text(0.01, 0.93, f"VaR misses: {n_pre} in the {CMP_T - d0 + 1} days before, {n_post} in the "
                f"{d1 - CMP_T} days after", transform=ax.transAxes, fontsize=7.5, color="#52514e", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        for r in range(3):
            axes[r, j].axvline(CMP_T + 0.5, color="#9a9a96", ls="--", lw=1)
            axes[r, j].set_xlim(d0, d1)
        axes[2, j].set_xlabel(f"day (break after day {CMP_T})", fontsize=8, color="#52514e")
        ax = axes[3, j]
        pi = 100 * a["pi"][:, burn].ravel()
        ax.hist(pi, bins=hist_bins, density=True, color=c, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.axvline(100 * (1 - CMP_LEVEL), color="#0b0b0b", ls=":", lw=1.4)
        ax.text(0.98, 0.93, f"mean {pi.mean():.1f}%   SD {pi.std():.1f}%\n(correct model: 5% every day)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#0b0b0b")
        ax.set_xlabel("true probability of a VaR miss on a day, % (all days after the break, "
                      f"{m_ag} paths)", fontsize=8, color="#52514e")
        ax = axes[4, j]
        lr = _lag_ratio(a["I_VaR"][:, burn], ks)
        ax.plot(ks, lr, color=c, lw=2, marker="o", ms=5, mec="white")
        ax.axhline(1, color="#9a9a96", ls=":", lw=1.2)
        rate = a["I_VaR"][:, burn].mean()
        ax.text(0.98, 0.93, f"VaR miss rate {100 * rate:.1f}% (nominal 5%)\nlag-1 ratio {lr[0]:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#0b0b0b")
        ax.set_xlabel("days since a VaR miss, k", fontsize=8, color="#52514e")
        for r in range(5):
            _style_ax(axes[r, j])
    axes[0, 0].set_ylabel("volatility of the sector", fontsize=8.5, color="#52514e")
    axes[1, 0].set_ylabel("true probability of a\nVaR miss that day, %", fontsize=8.5, color="#52514e")
    axes[3, 0].set_ylabel("density", fontsize=8.5, color="#52514e")
    axes[4, 0].set_ylabel("P(miss | miss k days ago)\n÷ P(miss)", fontsize=8.5, color="#52514e")
    h, l = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(h, l, frameon=False, fontsize=8, loc="upper left")
    fig.text(0.5, 0.005,
             "Level α = β = 0.95, K = 1, both series break. Rows 1–3: one example path (same random shocks in both "
             "columns; the path with the median number of post-break misses). Rows 4–5: break at day 0, days "
             "101–1000 of fresh paths. Dotted: what a correct model gives (5% every day; ratio 1).",
             ha="center", fontsize=7.5, color="#52514e", wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    f = paths.FIGURES / f"exp14_vs_original{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
    plt.close(fig)
    print(f"saved {f}  (example path index {i0})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "sims", "diag", "m1", "thresholds", "sweep", "plot", "m2", "compare"],
                    default="m1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    if args.stage in ("tune", "m1"):
        print("tuning omega' ...", flush=True)
        tune(args.smoke)
    if args.stage in ("sims", "m1"):
        print("evaluation paths ...", flush=True)
        simulate(args.smoke)
    if args.stage in ("diag", "m1"):
        report(*diag(args.smoke), args.smoke)
    if args.stage in ("thresholds", "m2"):
        print("thresholds and null size ...", flush=True)
        thresholds(args.smoke)
    if args.stage in ("sweep", "m2"):
        print("sweep ...", flush=True)
        sweep(args.smoke)
    if args.stage in ("plot", "m2"):
        plot(args.smoke)
        plot_tstar(args.smoke)
    if args.stage == "compare":
        compare(args.smoke)
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
