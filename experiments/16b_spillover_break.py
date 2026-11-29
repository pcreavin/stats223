"""Experiment 16b: bank-exposure (spillover) break, screen of the spillover factor kappa.

Story: the bank's exposure to the sector grows (fire sales, funding runs), so on days the sector is hit the bank's
losses are much larger than its model says. Sector untouched, so sector VaR misses stay nominal and all the evidence
sits in the joint band (a UC failure entirely in the joint band). Experiment 16 (correlation-only contagion) showed
that any dependence-only break is capped at 0.45 / 2.26 nats per 1000 days (levels 0.95 / 0.90).

Break: after t*, on days when the sector's TRUE standardised shock exceeds its VaR quantile (eps_X > var_unit(level);
the forecaster has the true sector sigma, so these are exactly the sector-miss days), the bank's return is multiplied
by kappa (dgp.DGPParams.spill_kappa / spill_level). The scaled return feeds the bank's true GARCH variance, so the
forecaster's sigma_bank stays equal to the true one; partial catch-up only through the forecaster's correlation filter
(it sees kappa-scaled bank shocks). The true DCC keeps the unscaled shocks. GARCH and DCC otherwise unbroken; forecasts
= filter with the true pre-break parameters, no estimation (as experiments 11-16).

Stage screen: break at day 0, SCREEN_PATHS x SCREEN_N days (first BURN dropped), common random numbers across kappa
(seed per level). Per (level, kappa): sector VaR rate, joint rate x nominal, P(bank miss | sector miss) (realised and
static: rho_hat = 0.5, no catch-up), band-frequency (UC) evidence, oracle evidence (oracle.oracle_q with spill=), the
analytic band KL at the realised joint rate with sector misses nominal, and a verdict:
  too difficult: oracle < 8.7;  hard: UC < 8.7 <= oracle;  feasible: UC >= 8.7;  comfortable: UC >= 20
(nats per 1000 days). Checks S0-S6 -> data/derived/exp16_spill_screen{_smoke}.csv, exp16_spill_screen_checks{...}.csv

Usage: python experiments/16b_spillover_break.py [--stage screen] [--smoke]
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
SMOKE = dict(kappas=(1.0, 2.0), paths=20, n=1000)


def tag(smoke):
    return "_smoke" if smoke else ""


def params(kappa, level, t_star=0, n=1000):
    return dgp.DGPParams(K=K, E=E, n=n, t_break=t_star, beta_post=0.7, dcc_break=False, break_in_X=True,
                         spill_kappa=kappa, spill_level=None if kappa is None else level)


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
    return float(oracle.band_probs_spill(a, b, 0.5, NU, kappa, a)[2] / (1 - lv))


def band_kl(q, p0):
    return 1000 * float(oracle.kl(np.asarray(q), p0))


def screen(smoke: bool):
    kappas, m, n = (SMOKE["kappas"], SMOKE["paths"], SMOKE["n"]) if smoke else (KAPPAS, SCREEN_PATHS, SCREEN_N)
    rows, out = [], []
    for il, lv in enumerate(LEVELS):
        p0 = oracle.p_null(lv)
        seed = SCREEN_SEED0 + il
        null = simulate(params(None, lv, n=n), m, seed)
        for kappa in kappas:
            t0 = time.time()
            tr = simulate(params(kappa, lv, n=n), m, seed)
            if kappa == 1.0:
                same = all(np.array_equal(tr[k], null[k]) for k in tr)
                out.append(("S6", f"κ = 1 bit-identical to the unbroken DGP (level {lv})", f"identical = {same}", same))
            var, covar = oracle.forecasts(tr, lv, NU)
            iv, ic = oracle.indicators(tr, var, covar)
            q = oracle.oracle_q(tr, var, covar, NU, block=20, spill=(kappa, lv))[:, BURN:]
            iv, ic = iv[:, BURN:].astype(float), ic[:, 0, BURN:].astype(float)
            stress = (tr["Y"][:, BURN:, 0] / tr["sig_true"][:, BURN:, 0]) > dgp.var_unit(lv, NU)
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
                       stress_ne_var_cells=int((stress != iv.astype(bool)).sum()),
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
        out.append(("S2", f"stress days = sector VaR-miss days ({k})", f"{r.stress_ne_var_cells} differing cells",
                    r.stress_ne_var_cells == 0))
        out.append(("S3", f"joint frequency = oracle mean q_joint, same paths ({k})",
                    f"{r.joint_rate:.5f} vs {r.q_joint:.5f}, z = {r.joint_vs_q_z:+.2f}", abs(r.joint_vs_q_z) <= 3))
        out.append(("S4", f"oracle evidence ≥ UC evidence ({k})", f"{r.oracle:.2f} ≥ {r.uc_q:.2f}",
                    r.oracle >= r.uc_q - 1e-6))      # KL near 0 is rounding-limited (~1e-8 nats / 1000 days)
        out.append(("S5", f"analytic KL at realised joint rate = UC from mean q, within 3 MC SE ({k})",
                    f"{r.analytic:.2f} vs {r.uc_q:.2f} (SE {r.analytic_se:.2f})",
                    abs(r.analytic - r.uc_q) <= 3 * r.analytic_se + 1e-6))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen"], default="screen")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    report(*screen(args.smoke))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
