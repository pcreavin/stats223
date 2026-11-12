"""Experiment 14: clustering break. Does the rate mixture fail when misses bunch together at a nominal rate?

Break 2: at t*, the GARCH shock reaction of both series (sector X and bank) changes, alpha: 0.10 -> alpha_post, with
beta_post = 0.8 - alpha_post (alpha + beta stays at the pre-break 0.8); DCC unbroken (0.1, 0.7) throughout. The
post-break omega' is tuned per (alpha_post, level) so that the VaR miss rate is nominal. Forecasts are the filter with
the TRUE pre-break parameters (no estimation step), as in experiments 11-13 (dgp.simulate_and_filter).

Milestone 1 stages (this file):
  tune   omega' by brentq on ~3.9 x 10^6 post-break days (800 paths x 5000 days, t* = 0, first 100 days of each path
         dropped; common random numbers across evaluations; seed 14000 + index) -> exp14_omega.csv
  sims   evaluation paths, K = 1, M = 2000, seed 2026 (common across alpha_post and t*), t* in {0, 400}
  diag   band frequencies (pre-break, post-break, first 100 post-break days), lag-1 clustering ratios
         P(miss | miss yesterday) / P(miss) for VaR and joint misses, checks D0-D6 -> exp14_diagnostics.csv,
         exp14_m1_checks.csv

Usage: python experiments/14_clustering_break.py [--stage tune|sims|diag|m1] [--smoke]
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
T_STARS = (0, 400)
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
    post, first = slice(t_star, N), slice(t_star, t_star + 100)
    row = dict(key, level=lv, t_star=t_star, p0=p[0], p1=p[1], p2=p[2])
    for nm, sl in (("pre", slice(0, t_star)), ("post", post), ("first100", first)):
        if sl.stop - sl.start <= 0:
            continue
        f, s = band_freqs(Z[:, sl]), band_ses(Z[:, sl])
        row.update({f"{nm}_b{j}": f[j] for j in range(3)}, **{f"{nm}_b{j}_se": s[j] for j in range(3)})
    v, c = rate_and_ratio(I_VaR[:, post]), rate_and_ratio(I_CoV[:, post])
    row.update(var_rate=v["rate"], var_rate_se=v["rate_se"], joint_rate=c["rate"], joint_rate_se=c["rate_se"],
               var_ratio=v["ratio"], var_ratio_se=v["ratio_se"], joint_ratio=c["ratio"],
               joint_ratio_se=c["ratio_se"])
    # startup-effect test: first 100 post-break days vs the rest of the post-break period (per-path differences)
    for j in (1, 2):
        dlt = (Z[:, first] == j).mean(1) - (Z[:, t_star + 100:] == j).mean(1)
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
        out.append(("D4", f"startup: first 100 post-break days vs rest of post-break, bands 1, 2 within 3 SE ({k})",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "sims", "diag", "m1"], default="m1")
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
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
