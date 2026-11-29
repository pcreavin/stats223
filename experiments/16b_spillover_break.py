"""Experiment 16b: bank-exposure (spillover) break, screen of the spillover factor kappa.

Story: the bank's exposure to the sector grows (fire sales, funding runs), so on days the sector is hit the bank's
losses are much larger than its model says. Sector untouched, so sector VaR misses stay nominal and all the evidence
sits in the joint band (a UC failure entirely in the joint band). Experiment 16 (correlation-only contagion) showed
that any dependence-only break is capped at 0.45 / 2.26 nats per 1000 days (levels 0.95 / 0.90).

Break: after t*, on sector-stress days, when the sector's TRUE standardised shock is above its 90% quantile
(eps_X > var_unit(0.90): the worst 10% of days, the same for both monitoring levels), the bank's return is multiplied by
kappa (dgp.DGPParams.spill_kappa, spill_level = SPILL_LEVEL = 0.90). The forecaster has the true sector sigma, so every
sector VaR miss (level 0.90 or 0.95) is a stress day; at 0.90 stress days = miss days, at 0.95 the extra stress days only
raise the bank's GARCH variance, which the forecaster tracks. One path set per kappa serves both levels.
(v1 of the screen used spill_level = monitoring level; kept as exp16_spill_screen_v1_levelq.csv for check S7.) The scaled return feeds the bank's true GARCH variance, so the
forecaster's sigma_bank stays equal to the true one; partial catch-up only through the forecaster's correlation filter
(it sees kappa-scaled bank shocks). The true DCC keeps the unscaled shocks. GARCH and DCC otherwise unbroken; forecasts
= filter with the true pre-break parameters, no estimation (as experiments 11-16).

Stage screen: break at day 0, SCREEN_PATHS x SCREEN_N days (first BURN dropped), common random numbers across kappa
(seed per level). Per (level, kappa): sector VaR rate, joint rate x nominal, P(bank miss | sector miss) (realised and
static: rho_hat = 0.5, no catch-up), band-frequency (UC) evidence, oracle evidence (oracle.oracle_q with spill=), the
analytic band KL at the realised joint rate with sector misses nominal, and a verdict:
  too difficult: oracle < 8.7;  hard: UC < 8.7 <= oracle;  feasible: UC >= 8.7;  comfortable: UC >= 20
(nats per 1000 days). Checks S0-S7 -> data/derived/exp16_spill_screen{_smoke}.csv, exp16_spill_screen_checks{...}.csv
S4 (oracle >= UC) uses an absolute tolerance of 1e-6 nats / 1000 days: at kappa = 1 both are 0 up to rounding of the KL
of q ~ p (v1 failed at a 1e-9 tolerance with 1.4e-13 vs 1.3e-8).

Stage sims: cached path sets, kappa in PATH_KAPPAS x t* in {0, 400, 700, 850, 950}, M = 2000, seed 2026, K = 1,
draw_dim 11, chunk 500 (power_sims draws: pre-break days = paper-break and null paths), saved per level.
Stage diag: checks P1-P8 on the path sets -> exp16_spill_diagnostics.csv, exp16_spill_checks.csv.

Usage: python experiments/16b_spillover_break.py [--stage screen|sims|diag|m2a] [--smoke]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from src import dgp, oracle, paths

E, K, NU = 5001, 1, 5.0
LEVELS = (0.9, 0.95)
KAPPAS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
SCREEN_PATHS, SCREEN_N, BURN, SCREEN_SEED0, DRAW_DIM = 200, 5000, 100, 16000, 11
LOG_GAMMA, COMFORTABLE = 8.7, 20.0
SPILL_LEVEL = 0.9                            # stress day: sector shock above its 90% quantile (both levels)
SMOKE = dict(kappas=(1.0, 2.0), paths=20, n=1000)


def tag(smoke):
    return "_smoke" if smoke else ""


def params(kappa, t_star=0, n=1000):
    return dgp.DGPParams(K=K, E=E, n=n, t_break=t_star, beta_post=0.7, dcc_break=False, break_in_X=True,
                         spill_kappa=kappa, spill_level=None if kappa is None else SPILL_LEVEL)


def simulate(p, m, seed):
    Y, S, R, St, Rt = dgp.simulate_and_filter(m, p, np.random.default_rng(seed), draw_dim=DRAW_DIM, return_true=True)
    return dict(Y=Y[..., :2], sig=S[..., :2], rho=R[..., 0], sig_true=St[..., :2], rho_true=Rt[..., 0])


def verdict(uc, orc):
    if orc < LOG_GAMMA:
        return "too difficult"
    if uc < LOG_GAMMA:
        return "hard"
    return "comfortable" if uc >= COMFORTABLE else "feasible"


def static_cond(kappa, lv):
    """P(bank miss | sector miss) with rho_true = rho_hat = 0.5 and no catch-up (closed form)."""
    a = stats.t.ppf(lv, NU)
    b = dgp.covar_c(0.5, lv, lv, NU) * np.sqrt(NU / (NU - 2))
    return float(oracle.band_probs_spill(a, b, 0.5, NU, kappa, stats.t.ppf(SPILL_LEVEL, NU))[2] / (1 - lv))


def band_kl(q, p0):
    return 1000 * float(oracle.kl(np.asarray(q), p0))


def screen(smoke: bool):
    kappas, m, n = (SMOKE["kappas"], SMOKE["paths"], SMOKE["n"]) if smoke else (KAPPAS, SCREEN_PATHS, SCREEN_N)
    rows, out = [], []
    for il, lv in enumerate(LEVELS):
        p0 = oracle.p_null(lv)
        seed = SCREEN_SEED0 + il
        null = simulate(params(None, n=n), m, seed)
        for kappa in kappas:
            t0 = time.time()
            tr = simulate(params(kappa, n=n), m, seed)
            if kappa == 1.0:
                same = all(np.array_equal(tr[k], null[k]) for k in tr)
                out.append(("S6", f"κ = 1 bit-identical to the unbroken DGP (level {lv})", f"identical = {same}", same))
            var, covar = oracle.forecasts(tr, lv, NU)
            iv, ic = oracle.indicators(tr, var, covar)
            q = oracle.oracle_q(tr, var, covar, NU, block=20, spill=(kappa, SPILL_LEVEL))[:, BURN:]
            iv, ic = iv[:, BURN:].astype(float), ic[:, 0, BURN:].astype(float)
            stress = (tr["Y"][:, BURN:, 0] / tr["sig_true"][:, BURN:, 0]) > dgp.var_unit(SPILL_LEVEL, NU)
            T = iv.shape[1]
            rv, rj = iv.mean(1), ic.mean(1)
            V, J = iv.sum(1), ic.sum(1)
            cond = J.sum() / V.sum()
            freq = np.array([1 - iv.mean(), iv.mean() - ic.mean(), ic.mean()])
            qbar = q.mean((0, 1))
            j = ic.mean()
            dj = (rj - q[..., 2].mean(1))
            row = dict(level=lv, kappa=kappa, paths=m, days=T, seed=seed,
                       var_rate=rv.mean(), var_z=(rv.mean() - (1 - lv)) / (rv.std(ddof=1) / np.sqrt(m)),
                       miss_not_stress_cells=int((iv.astype(bool) & ~stress).sum()),
                       stress_ne_var_cells=int((stress != iv.astype(bool)).sum()), stress_share=float(stress.mean()),
                       joint_rate=j, joint_rate_se=rj.std(ddof=1) / np.sqrt(m), joint_x_nominal=j / p0[2],
                       cond=cond, cond_se=float(np.sqrt(((J - cond * V) ** 2).sum()) / V.sum()),
                       cond_static=static_cond(kappa, lv), q_joint=qbar[2],
                       joint_vs_q_z=dj.mean() / (dj.std(ddof=1) / np.sqrt(m)),
                       rho_true=float(tr["rho_true"][:, BURN:].mean()), rho_forecast=float(tr["rho"][:, BURN:].mean()),
                       uc_freq=band_kl(freq, p0), uc_q=band_kl(qbar, p0),
                       oracle=1000 * float(oracle.kl(q, p0).mean()),
                       analytic=band_kl([lv, (1 - lv) - j, j], p0))
            # MC error of the analytic KL through j (delta method)
            dk = np.log(j / p0[2]) - np.log(((1 - lv) - j) / p0[1])
            row["analytic_se"] = 1000 * abs(dk) * row["joint_rate_se"]
            row["verdict"] = verdict(row["uc_freq"], row["oracle"])
            rows.append(row)
            print(f"  level {lv} κ {kappa:g}: P(bank|sector) {cond:.3f} (static {row['cond_static']:.3f}), joint "
                  f"{row['joint_x_nominal']:.2f}x, UC {row['uc_freq']:.2f}, oracle {row['oracle']:.2f} -> "
                  f"{row['verdict']} [{time.time() - t0:.0f}s]", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(paths.DERIVED / f"exp16_spill_screen{tag(smoke)}.csv", index=False)

    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_dgp.py", "-k", "spill or bit_identical",
                         "tests/test_oracle.py::test_band_probs_spill_vs_monte_carlo",
                         "tests/test_oracle.py::test_band_probs_spill_kappa_one_is_band_probs"],
                        cwd=paths.ROOT, capture_output=True, text=True)
    out.insert(0, ("S0", "dgp spill / golden tests and spill oracle tests", pt.stdout.strip().splitlines()[-1],
                   pt.returncode == 0))
    for r in d.itertuples():
        k = f"level {r.level}, κ {r.kappa:g}"
        out.append(("S1", f"sector VaR rate within 3 SE of nominal ({k})", f"{r.var_rate:.5f}, z = {r.var_z:+.2f}",
                    abs(r.var_z) <= 3))
        eq = np.isclose(r.level, SPILL_LEVEL)
        out.append(("S2", f"every sector VaR miss is a stress day{' and vice versa' if eq else ''} ({k})",
                    f"{r.miss_not_stress_cells} misses not stressed, {r.stress_ne_var_cells} differing cells, "
                    f"stress share {r.stress_share:.4f}",
                    r.miss_not_stress_cells == 0 and (r.stress_ne_var_cells == 0 or not eq)))
        out.append(("S3", f"joint frequency = oracle mean q_joint, same paths ({k})",
                    f"{r.joint_rate:.5f} vs {r.q_joint:.5f}, z = {r.joint_vs_q_z:+.2f}", abs(r.joint_vs_q_z) <= 3))
        out.append(("S4", f"oracle evidence ≥ UC evidence ({k})", f"{r.oracle:.2f} ≥ {r.uc_q:.2f}",
                    r.oracle >= r.uc_q - 1e-6))      # KL near 0 is rounding-limited (~1e-8 nats / 1000 days)
        out.append(("S5", f"analytic KL at realised joint rate = UC from mean q, within 3 MC SE ({k})",
                    f"{r.analytic:.2f} vs {r.uc_q:.2f} (SE {r.analytic_se:.2f})",
                    abs(r.analytic - r.uc_q) <= 3 * r.analytic_se + 1e-6))
    v1f = paths.DERIVED / "exp16_spill_screen_v1_levelq.csv"
    if not smoke and v1f.exists():                                   # v1: stress threshold = monitoring level
        v1 = pd.read_csv(v1f)
        for r in d.itertuples():
            o = v1[np.isclose(v1.level, r.level) & np.isclose(v1.kappa, r.kappa)].iloc[0]
            k = f"level {r.level}, κ {r.kappa:g}"
            if np.isclose(r.level, SPILL_LEVEL):
                same = all(np.isclose(getattr(r, c), o[c], rtol=0, atol=0) for c in ("joint_rate", "cond", "oracle",
                                                                                      "uc_freq", "rho_forecast"))
                out.append(("S7", f"identical to v1 screen at the level that defines the stress day ({k})",
                            f"oracle {r.oracle:.3f} vs v1 {o.oracle:.3f}", same))
            else:
                dd = [getattr(r, c) - o[c] for c in ("uc_freq", "oracle")]
                out.append(("S7", f"evidence barely changes vs v1 (stress = 95% quantile) ({k}): |Δ| ≤ 3 MC SE",
                            f"UC {o.uc_freq:.2f} → {r.uc_freq:.2f}, oracle {o.oracle:.2f} → {r.oracle:.2f}, "
                            f"P(bank|sector) {o.cond:.4f} → {r.cond:.4f}, ρ̂ {o.rho_forecast:.4f} → {r.rho_forecast:.4f}",
                            max(map(abs, dd)) <= 3 * r.analytic_se + 1e-6))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = np.where(ck["pass"].astype(bool), "PASS", "FAIL")
    ck.to_csv(paths.DERIVED / f"exp16_spill_screen_checks{tag(smoke)}.csv", index=False)
    return d, ck


def report(d, ck):
    pd.set_option("display.width", 220, "display.max_colwidth", 100, "display.max_rows", 200)
    print("\n=== Spillover screen (break at day 0; nats per 1000 days) ===")
    print(d[["level", "kappa", "var_rate", "var_z", "joint_x_nominal", "cond", "cond_se", "cond_static", "rho_true",
             "rho_forecast", "uc_freq", "uc_q", "analytic", "oracle", "verdict"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    n = ck.verdict.value_counts()
    print(f"\n{n.get('PASS', 0)} PASS, {n.get('FAIL', 0)} FAIL of {len(ck)}")


# =========================================================================== M2: path sets and diagnostics
M, SEED, CHUNK, N = 2000, 2026, 500, 1000
T_STARS = (0, 400, 700, 850, 950)
PATH_KAPPAS = (1.5, 1.75, 2.5)
LAGS = (1, 2, 5, 10, 20)
SMOKE2 = dict(kappas=(2.5,), t_stars=(0, 400), M=500)


def _exp16():
    """experiments/16_contagion_break.py as a module (shared statistics: diag_row, truth)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp16", paths.ROOT / "experiments" / "16_contagion_break.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grid2(smoke):
    return (SMOKE2["kappas"], SMOKE2["t_stars"], SMOKE2["M"]) if smoke else (PATH_KAPPAS, T_STARS, M)


def sim_name(lv, kappa, t_star, m, smoke):
    return f"exp16_spill_K{K}_a{lv:g}_kap{kappa:g}_sl{SPILL_LEVEL:g}_t{t_star}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def null_name(lv):
    from src import null_sims
    return null_sims.name(K, lv, 5000, SEED)


def paper_name(lv, t_star):
    from src import power_sims
    return power_sims.name(K, lv, t_star, 0.85, M, SEED)


def make_paths(smoke: bool):
    from src import sims_io
    kappas, ts, m = grid2(smoke)
    for kappa in kappas:
        for t in ts:
            names = {lv: sim_name(lv, kappa, t, m, smoke) for lv in LEVELS}
            if all(sims_io.exists(nm) for nm in names.values()):
                continue
            t0 = time.time()
            p = params(kappa, t)
            ind = dgp.simulate_indicators(m, p, LEVELS, SEED, chunk=CHUNK, draw_dim=DRAW_DIM)
            for lv, nm in names.items():
                meta = dict(p.__dict__, level=lv, alpha=lv, beta=lv, t_star=t, M=m, seed=SEED, chunk=CHUNK,
                            draw_dim=DRAW_DIM, garch_post=p.garch_post, dcc_post=p.dcc_post,
                            break_type="bank spillover: after t*, bank return x spill_kappa on days with sector shock "
                                       "above its spill_level quantile; feeds the bank's GARCH",
                            forecasts="filter with the true pre-break parameters, no estimation",
                            null_ref=null_name(lv), paper_ref=paper_name(lv, t),
                            regenerate="python experiments/16b_spillover_break.py --stage sims")
                sims_io.save_sim(nm, dict(I_VaR=ind[lv]["I_VaR"], I_CoVaR=ind[lv]["I_CoVaR"]), meta)
            print(f"  κ {kappa:g}, t* {t}: {time.time() - t0:.1f}s", flush=True)


def load(lv, kappa, t, m, smoke):
    from src import sims_io
    a, _ = sims_io.load_sim(sim_name(lv, kappa, t, m, smoke))
    return a["I_VaR"], a["I_CoVaR"][:, 0]


def cond_rate(Iv, Ij):
    V, J = Iv.sum(1).astype(float), Ij.sum(1).astype(float)
    c = J.sum() / V.sum()
    return c, float(np.sqrt(((J - c * V) ** 2).sum()) / V.sum())


def oracle_chunk(kappa, smoke):
    """Oracle on the first seed chunk (paths 0..499) of the t* = 0 set: q, evidence, same-path checks."""
    ex = _exp16()
    _, _, m = grid2(smoke)
    tr = ex.truth(params(kappa, 0), CHUNK, SEED, 0)
    rows = []
    for lv in LEVELS:
        p0 = oracle.p_null(lv)
        var, covar = oracle.forecasts(tr, lv, NU)
        iv, ic = oracle.indicators(tr, var, covar)
        q = oracle.oracle_q(tr, var, covar, NU, spill=(kappa, SPILL_LEVEL))
        Iv, Ij = load(lv, kappa, 0, m, smoke)
        dj = (ic[:, 0].mean(1) - q[..., 2].mean(1))
        qb = q.mean((0, 1))
        I, qj = ic[:, 0].astype(float), q[..., 2]
        # oracle-implied lag ratio E[q_(t+k) | joint miss at t] / E[q] vs the realised ratio on the same paths
        lag = {}
        for L in LAGS:
            lag[f"q_lag{L}"] = float((I[:, :-L] * qj[:, L:]).sum() / I[:, :-L].sum() / qj[:, L:].mean())
            lag[f"real_lag{L}"] = float((I[:, :-L] * I[:, L:]).sum() / I[:, :-L].sum() / I[:, L:].mean())
        gap = tr["rho_true"] - tr["rho"]                          # true minus forecast correlation
        lag["rho_gap"] = float(gap.mean())
        lag["rho_gap_after_joint"] = float((I[:, :-1] * gap[:, 1:]).sum() / I[:, :-1].sum())
        rows.append(dict(level=lv, kappa=kappa, paths=CHUNK, uc_q=band_kl(qb, p0), **lag,
                         oracle=1000 * float(oracle.kl(q, p0).mean()), q_joint=qb[2],
                         q_joint_sd_within=float(q[..., 2].std(1).mean()), q_joint_cv=float(q[..., 2].std() / qb[2]),
                         joint_vs_q_z=dj.mean() / (dj.std(ddof=1) / np.sqrt(dj.size)),
                         matches_cache=bool(np.array_equal(iv, Iv[:CHUNK]) and np.array_equal(ic[:, 0], Ij[:CHUNK]))))
    return rows


def diag2(smoke: bool):
    from src import sims_io
    ex = _exp16()
    kappas, ts, m = grid2(smoke)
    scr = pd.read_csv(paths.DERIVED / f"exp16_spill_screen{tag(smoke)}.csv")
    rows, out, orc = [], [], []
    nulls = {}
    for lv in LEVELS:
        a, _ = sims_io.load_sim(null_name(lv))
        nulls[lv] = (a["I_VaR"][:m], a["I_CoVaR"][:m, 0])
    for kappa in kappas:
        orc += oracle_chunk(kappa, smoke)
        for lv in LEVELS:
            nv, nj = nulls[lv]
            p0 = oracle.p_null(lv)
            for t in ts:
                Iv, Ij = load(lv, kappa, t, m, smoke)
                k = f"level {lv}, κ {kappa:g}, t* {t}"
                r = ex.diag_row(Iv, Ij, t, lv, scenario="spillover", kappa=kappa)
                c, cse = cond_rate(Iv[:, t:], Ij[:, t:])
                r.update(cond=c, cond_se=cse)
                if t > 0:
                    pa, _ = sims_io.load_sim(paper_name(lv, t))
                    same = (np.array_equal(Iv[:, :t], pa["I_VaR"][:m, :t])
                            and np.array_equal(Ij[:, :t], pa["I_CoVaR"][:m, 0, :t])
                            and np.array_equal(Iv[:, :t], nv[:, :t]) and np.array_equal(Ij[:, :t], nj[:, :t]))
                    out.append(("P1", f"pre-break days = paper-break and null paths, bit for bit ({k})",
                                f"{m} paths x {t} days", same))
                    pre = Iv[:, :t].mean(1)
                    zv = (pre.mean() - (1 - lv)) / (pre.std(ddof=1) / np.sqrt(m))
                    prej = Ij[:, :t].mean(1)
                    zj = (prej.mean() - p0[2]) / (prej.std(ddof=1) / np.sqrt(m))
                    r.update(pre_var_rate=pre.mean(), pre_var_z=zv, pre_joint_rate=prej.mean(), pre_joint_z=zj)
                    out.append(("P4", f"pre-break joint rate within 3 SE of nominal ({k})",
                                f"{prej.mean():.5f} vs {p0[2]:.4f}, z = {zj:+.2f}", abs(zj) <= 3))
                dv = int((Iv != nv).sum())
                out.append(("P2", f"sector I_VaR = null on all days, path by path ({k})", f"{dv} differing cells",
                            dv == 0))
                zpost = (r["var_rate"] - (1 - lv)) / r["var_rate_se"]
                zpre = f"before z = {r['pre_var_z']:+.2f}, " if t > 0 else ""
                out.append(("P3", f"sector VaR rate within 3 SE of nominal before and after ({k})",
                            f"{zpre}after {r['var_rate']:.4f} z = {zpost:+.2f}",
                            abs(zpost) <= 3 and (t == 0 or abs(r["pre_var_z"]) <= 3)))
                s = scr[np.isclose(scr.level, lv) & np.isclose(scr.kappa, kappa)]
                if len(s):
                    s = s.iloc[0]
                    z = (c - s.cond) / np.hypot(cse, s.cond_se)
                    out.append(("P5", f"post-break P(bank miss | sector miss) = long-path screen within 3 SE ({k})",
                                f"{c:.4f} vs {s.cond:.4f}, z = {z:+.2f}; joint {r['joint_ratio_nom']:.2f}x nominal",
                                abs(z) <= 3))
                z6 = [r[f"startup_b{b}_z"] for b in (1, 2)]
                out.append(("P6", f"startup: first {r['startup_window']} post-break days vs the rest, bands 1, 2 ({k})",
                            f"z = {z6[0]:+.2f}, {z6[1]:+.2f}", max(map(abs, z6)) <= 3))
                zs = np.array([(r[f"joint_lag{L}"] - 1) / r[f"joint_lag{L}_se"] for L in LAGS])
                ok = np.isfinite(zs)
                out.append(("P7", f"no timing structure: joint lag-k ratios within 3 SE of 1, k = {LAGS} ({k})",
                            "  ".join(f"{r[f'joint_lag{L}']:.2f}±{r[f'joint_lag{L}_se']:.2f}" for L in LAGS),
                            bool(ok.any() and np.abs(zs[ok]).max() <= 3)))
                rows.append(r)
    for o in orc:
        k = f"level {o['level']}, κ {o['kappa']:g}"
        out.append(("P8", f"oracle (spill-aware q) on paths 0..499, t* 0: joint frequency = mean q, recomputed = cache "
                    f"({k})", f"z = {o['joint_vs_q_z']:+.2f}, cache {o['matches_cache']}; UC {o['uc_q']:.2f} / oracle "
                    f"{o['oracle']:.2f} nats; q_joint CV {o['q_joint_cv']:.3f}",
                    abs(o["joint_vs_q_z"]) <= 3 and o["matches_cache"]))
        out.append(("P9", f"oracle-implied joint lag ratio E[q_(t+k) | joint miss at t] / E[q] vs realised, same paths "
                    f"({k}) [INFO: does q explain the clustering?]",
                    "  ".join(f"k{L}: {o[f'q_lag{L}']:.3f} / {o[f'real_lag{L}']:.2f}" for L in LAGS)
                    + f"; ρ − ρ̂: {o['rho_gap']:+.4f} overall, {o['rho_gap_after_joint']:+.4f} the day after a joint miss",
                    "INFO"))
    d, od = pd.DataFrame(rows), pd.DataFrame(orc)
    d.to_csv(paths.DERIVED / f"exp16_spill_diagnostics{tag(smoke)}.csv", index=False)
    od.to_csv(paths.DERIVED / f"exp16_spill_oracle{tag(smoke)}.csv", index=False)
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = [v if v == "INFO" else ("PASS" if v else "FAIL") for v in ck["pass"]]
    ck.to_csv(paths.DERIVED / f"exp16_spill_checks{tag(smoke)}.csv", index=False)
    return d, od, ck


def report2(d, od, ck):
    pd.set_option("display.width", 230, "display.max_colwidth", 120, "display.max_rows", 400)
    f4 = lambda x: f"{x:.4g}"
    print("\n=== Path sets: rates after the break ===")
    print(d[["level", "kappa", "t_star", "M", "var_rate", "var_rate_se", "joint_rate", "joint_rate_se",
             "joint_ratio_nom", "joint_ratio_nom_se", "cond", "cond_se", "startup_b1_z", "startup_b2_z"]]
          .to_string(index=False, float_format=f4))
    cols = [c for L in LAGS for c in (f"joint_lag{L}", f"joint_lag{L}_se")]
    print("\n=== Joint-miss lag profile, P(miss_t | miss_(t-k)) / P(miss) ± path-bootstrap SE ===")
    print(d[["level", "kappa", "t_star"] + cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== Oracle on paths 0..499, t* = 0 (nats per 1000 days) ===")
    print(od.to_string(index=False, float_format=f4))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    n = ck.verdict.value_counts()
    print(f"\n{n.get('PASS', 0)} PASS, {n.get('FAIL', 0)} FAIL, {n.get('INFO', 0)} INFO of {len(ck)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "sims", "diag", "m2a"], default="screen")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    if args.stage == "screen":
        report(*screen(args.smoke))
    if args.stage in ("sims", "m2a"):
        print("path sets ...", flush=True)
        make_paths(args.smoke)
    if args.stage in ("diag", "m2a"):
        report2(*diag2(args.smoke))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
