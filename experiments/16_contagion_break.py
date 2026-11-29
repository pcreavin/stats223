"""Experiment 16: contagion (correlation) break. The sector's own risk is unchanged, but the bank's loss given sector
distress (CoVaR) is underestimated.

Break 3: at t*, the TRUE DCC target correlation Qbar (off-diagonal 0.5) becomes rho_post in {0.65, 0.8, 0.9}; DCC
alpha_Q = 0.1, beta_Q = 0.7 and both GARCH processes are unbroken (beta_post = 0.7, dcc_break = False). Forecasts are
the filter with the TRUE pre-break parameters and Qbar (rho = 0.5), no estimation, as in experiments 11-14.

Draws as power_sims (K = 1, draw_dim = 11, chunk 500, seed 2026), so paths coincide with the paper-break paths before
t* and with the Milestone B null paths (first 2000 of 5000) before t* and, for the sector, on every day.

Stages:
  sims     cached paths, levels 0.90 / 0.95 x rho_post 0.9 x t* in {0, 400, 700, 850, 950}, M = 2000 (exp16_* in sims/)
  budget   information budget per 1000 days (break at day 0; catalogue rho_post on all M paths, other rows on the first
           seed chunk = 500 paths): UC part 1000 KL(pibar || p)
           and oracle ceiling 1000 mean KL(q_t || p) from the true sigma, rho; same code on the paper break and exp14's
           strongest clustering break -> exp16_budget.csv
  diag     VaR / joint rates, lag-k profiles (path bootstrap), startup test, checks C0-C9 -> exp16_diagnostics.csv,
           exp16_checks.csv
  ceiling  the bound P(joint) <= P(bank > c) for any dependence-only break; checked against the brief (C10) in diag
  Verdict: too difficult (the oracle budget is below the ceiling, 0.45 / 2.26 nats per 1000 days, far below log gamma).
  m1 = sims + budget + diag.  --smoke: M = 500 (one seed chunk, still aligned with the cached paths), rho_post 0.9,
  t* in {0, 400}.

Usage: python experiments/16_contagion_break.py [--stage sims|budget|diag|ceiling|m1] [--smoke]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from scipy import stats

from src import dgp, null_sims, oracle, paths, power_sims, sims_io

N, E, K, M, SEED = 1000, 5001, 1, 2000, 2026
LEVELS = (0.9, 0.95)
RHO_PRE = 0.5
RHO_POST = (0.9,)                            # cached catalogue set (break recorded as too difficult)
BUDGET_RHO = (0.65, 0.8, 0.9)                # budget rows (approach to the ceiling)
T_STARS = (0, 400, 700, 850, 950)
DRAW_DIM, CHUNK = power_sims.DRAW_DIM, 500
LAGS = (1, 2, 5, 10, 20)
N_BOOT = 400
BURN = 100                                   # days dropped for "steady state" summaries (break at day 0)
REF_BUDGET = {"paper break (β_post 0.85)": 34.0, "exp14 clustering (α_post 0.4)": 6.0}
EXP14_AP = 0.4
SMOKE = dict(rho_post=(0.9,), t_stars=(0, 400), M=500)


def params(rho_post: float | None, t_star: int, n: int = N) -> dgp.DGPParams:
    return dgp.DGPParams(K=K, E=E, n=n, t_break=t_star, beta_post=0.7, dcc_break=False, break_in_X=True,
                         rho_post=rho_post)


def tag(smoke: bool) -> str:
    return "_smoke" if smoke else ""


def grid(smoke: bool):
    return (SMOKE["rho_post"], SMOKE["t_stars"], SMOKE["M"]) if smoke else (RHO_POST, T_STARS, M)


def sim_name(lv, rp, t_star, m, smoke):
    return f"exp16_K{K}_a{lv:g}_rp{rp:g}_t{t_star}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def null_name(lv):
    return null_sims.name(K, lv, 5000, SEED)


def paper_name(lv, t_star):
    return power_sims.name(K, lv, t_star, 0.85, M, SEED)


# --------------------------------------------------------------------------- paths
def simulate(smoke: bool):
    rps, ts, m = grid(smoke)
    for rp in rps:
        for t in ts:
            names = {lv: sim_name(lv, rp, t, m, smoke) for lv in LEVELS}
            if all(sims_io.exists(nm) for nm in names.values()):
                continue
            t0 = time.time()
            p = params(rp, t)
            ind = dgp.simulate_indicators(m, p, LEVELS, SEED, chunk=CHUNK, draw_dim=DRAW_DIM)
            for lv, nm in names.items():
                arrays = dict(I_VaR=ind[lv]["I_VaR"], I_CoVaR=ind[lv]["I_CoVaR"])
                meta = dict(p.__dict__, level=lv, alpha=lv, beta=lv, t_star=t, M=m, seed=SEED, chunk=CHUNK,
                            draw_dim=DRAW_DIM, garch_post=p.garch_post, dcc_post=p.dcc_post,
                            break_type="contagion: DGP DCC target Qbar off-diagonal rho -> rho_post after t*",
                            forecasts="filter with the true pre-break parameters and Qbar(rho), no estimation",
                            null_ref=null_name(lv), paper_ref=paper_name(lv, t))
                sims_io.save_sim(nm, arrays, meta)
            print(f"  rho_post {rp:g}, t* {t}: {time.time() - t0:.1f}s", flush=True)


def load(lv, rp, t, m, smoke):
    a, _ = sims_io.load_sim(sim_name(lv, rp, t, m, smoke))
    return a["I_VaR"], a["I_CoVaR"][:, 0]


# --------------------------------------------------------------------------- statistics (after experiment 14)
def lag_stats(I: np.ndarray, ks=LAGS) -> dict:
    """Per-path sums for the rate and lag-k ratios P(miss_t | miss_{t-k}) / P(miss) on a [M, T] 0/1 array."""
    I = I.astype(np.int64)
    T = I.shape[1]
    out = dict(s=I.sum(1), n=T)
    for k in ks:
        if k < T:
            out[k] = (I[:, :-k].sum(1), (I[:, :-k] * I[:, k:]).sum(1), I[:, k:].sum(1), T - k)
    return out


def _ratio(st, k, idx=slice(None)):
    prev, pair, cur, days = st[k]
    p = cur[idx].sum() / (days * cur[idx].size)
    pv = prev[idx].sum()
    return (pair[idx].sum() / pv) / p if pv and p else np.nan


def rate_and_lags(I: np.ndarray, ks=LAGS, n_boot=N_BOOT, seed=0) -> dict:
    """Pooled rate (SE: sd of per-path rates / sqrt(M)) and lag-k ratios with path-bootstrap SEs."""
    st = lag_stats(I, ks)
    r = st["s"] / st["n"]
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, r.size, r.size) for _ in range(n_boot)]
    out = dict(rate=r.mean(), rate_se=r.std(ddof=1) / np.sqrt(r.size))
    for k in ks:
        if k in st:
            out[f"lag{k}"] = _ratio(st, k)
            out[f"lag{k}_se"] = np.nanstd([_ratio(st, k, i) for i in idx], ddof=1)
        else:
            out[f"lag{k}"] = out[f"lag{k}_se"] = np.nan
    return out


def diag_row(I_VaR, I_J, t_star, lv, **key):
    """Post-break statistics (null rows: all days)."""
    p = oracle.p_null(lv)
    Z = (I_VaR + I_J).astype(np.int8)
    post = slice(t_star, N)
    w = min(100, (N - t_star) // 2)
    first = slice(t_star, t_star + w)
    row = dict(key, level=lv, t_star=t_star, M=I_VaR.shape[0], startup_window=w, var_nominal=p[1] + p[2],
               joint_nominal=p[2])
    v, j = rate_and_lags(I_VaR[:, post]), rate_and_lags(I_J[:, post], seed=1)
    row.update({f"var_{k}": x for k, x in v.items()}, **{f"joint_{k}": x for k, x in j.items()})
    row["joint_ratio_nom"] = j["rate"] / p[2]
    row["joint_ratio_nom_se"] = j["rate_se"] / p[2]
    for b in (1, 2):
        row[f"post_b{b}"] = float((Z[:, post] == b).mean())
        dlt = (Z[:, first] == b).mean(1) - (Z[:, t_star + w:] == b).mean(1)
        row[f"startup_b{b}_diff"] = dlt.mean()
        row[f"startup_b{b}_z"] = dlt.mean() / (dlt.std(ddof=1) / np.sqrt(dlt.size))
    return row


# --------------------------------------------------------------------------- truth and information budget
def truth(p: dgp.DGPParams, m: int, seed: int, chunk_index: int = 0) -> dict:
    """First seed chunk with power_sims' draws: returns, forecast inputs and the DGP's true sigma / rho."""
    ss = np.random.SeedSequence(seed).spawn(chunk_index + 1)[chunk_index]
    Y, S, R, St, Rt = dgp.simulate_and_filter(m, p, np.random.default_rng(ss), draw_dim=DRAW_DIM, return_true=True)
    return dict(Y=Y[..., :2], sig=S[..., :2], rho=R[..., 0], sig_true=St[..., :2], rho_true=Rt[..., 0])


def with_q(tr: dict, lv: float, nu: float = 5.0) -> dict:
    var, covar = oracle.forecasts(tr, lv, nu)
    iv, ic = oracle.indicators(tr, var, covar)
    return dict(tr, I_VaR=iv, I_CoVaR=ic[:, 0], q=oracle.oracle_q(tr, var, covar, nu))


def exp14_params(lv) -> dgp.DGPParams:
    om = pd.read_csv(paths.DERIVED / "exp14_omega.csv")          # copied read-only from ~/stats223-exp14
    o = om[np.isclose(om.level, lv) & np.isclose(om.alpha_post, EXP14_AP)].iloc[0]
    return dgp.DGPParams(K=K, E=E, n=N, t_break=0, beta_post=round(0.8 - EXP14_AP, 10), alpha_post=EXP14_AP,
                         omega_post=float(o.omega_post), dcc_break=False, break_in_X=True)


def budget(smoke: bool):
    """Catalogue rho_post: every seed chunk of the cached paths (M paths); other rho_post and the references: first
    seed chunk only."""
    rps, _, m = grid(smoke)
    specs = [(f"contagion ρ_post {rp:g}", rp, lambda lv, rp=rp: params(rp, 0),
              m // CHUNK if rp in rps else 1) for rp in BUDGET_RHO]
    specs += [("paper break (β_post 0.85)", np.nan, lambda lv: oracle.params(0, 0.85, K), 1),
              ("exp14 clustering (α_post 0.4)", np.nan, exp14_params, 1)]
    st = slice(BURN, N)
    rows = []
    for lv in LEVELS:
        p0 = oracle.p_null(lv)
        for label, rp, mk, n_ch in specs:
            t0 = time.time()
            acc = {k: [] for k in ("qb", "kl", "ic", "iv", "rt", "rf", "s1", "s2")}
            same = True
            for c in range(n_ch):
                tr = with_q(truth(mk(lv), CHUNK, SEED, chunk_index=c), lv)
                q = tr["q"]
                acc["qb"].append(q.mean(1))                          # [m, 3] per-path band means
                acc["kl"].append(oracle.kl(q, p0).mean(1))
                acc["ic"].append(tr["I_CoVaR"].mean(1))
                acc["iv"].append(tr["I_VaR"].mean(1))
                acc["rt"].append(tr["rho_true"][:, st].mean(1))
                acc["rf"].append(tr["rho"][:, st].mean(1))
                acc["s1"].append(q[:, st, 2].sum(1))
                acc["s2"].append((q[:, st, 2] ** 2).sum(1))
                if rp in rps:                                        # recomputed indicators = cached paths
                    Iv, Ij = load(lv, rp, 0, m, smoke)
                    sl = slice(c * CHUNK, (c + 1) * CHUNK)
                    same &= bool(np.array_equal(Iv[sl], tr["I_VaR"]) and np.array_equal(Ij[sl], tr["I_CoVaR"]))
            a = {k: np.concatenate(v) for k, v in acc.items()}
            qb, n_p = a["qb"], a["qb"].shape[0]
            nd = n_p * (N - BURN)
            pibar = qb.mean(0)
            row = dict(scenario=label, level=lv, rho_post=rp, paths=n_p,
                       uc_budget=1000 * float(oracle.kl(pibar, p0)), oracle_budget=1000 * float(a["kl"].mean()),
                       oracle_budget_path_sd=1000 * float(a["kl"].std(ddof=1)),
                       q_var=float(pibar[1] + pibar[2]), q_joint=float(pibar[2]),
                       q_joint_path_se=float(qb[:, 2].std(ddof=1) / np.sqrt(n_p)),
                       q_joint_sd=float(np.sqrt(a["s2"].sum() / nd - (a["s1"].sum() / nd) ** 2)),
                       rho_true=float(a["rt"].mean()), rho_forecast=float(a["rf"].mean()),
                       joint_rate=float(a["ic"].mean()), var_rate=float(a["iv"].mean()),
                       ref_budget=REF_BUDGET.get(label, np.nan), matches_cache=same if rp in rps else np.nan)
            # realised minus predicted misses per path (martingale differences): z for "frequencies match mean q"
            for nm, d in (("joint", a["ic"] - qb[:, 2]), ("var", a["iv"] - qb[:, 1] - qb[:, 2])):
                row[f"{nm}_vs_q_z"] = d.mean() / (d.std(ddof=1) / np.sqrt(d.size))
            rows.append(row)
            print(f"  level {lv} {label}: UC {row['uc_budget']:.2f}, oracle {row['oracle_budget']:.2f} nats/1000d, "
                  f"{n_p} paths [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp16_budget{tag(smoke)}.csv", index=False)
    return df


# --------------------------------------------------------------------------- ceiling (dependence-only breaks)
CEILING_REF = {0.95: dict(c=3.283, ceil_pct=0.409, ratio=1.64, kl=0.45),
               0.9: dict(c=2.245, ceil_pct=1.693, ratio=1.69, kl=2.26)}     # the brief's numbers


def ceiling() -> pd.DataFrame:
    """With unchanged marginals P(joint) <= P(bank > its CoVaR threshold c) = t5.sf(c sqrt(5/3)), c at rho_hat = 0.5;
    the most evidence any dependence-only break can carry (K = 1, sector misses nominal)."""
    nu, rows = 5.0, []
    for lv in LEVELS:
        p0 = oracle.p_null(lv)
        c = dgp.covar_c(RHO_PRE, lv, lv, nu)
        b = c * np.sqrt(nu / (nu - 2))
        ceil = float(stats.t.sf(b, nu))
        q = np.array([lv, (1 - lv) - ceil, ceil])
        near = float(oracle.band_probs(stats.t.ppf(lv, nu), b, 0.9995, nu)[2])
        rows.append(dict(level=lv, c=c, ceil_pct=100 * ceil, ratio=ceil / p0[2], kl=1000 * float(oracle.kl(q, p0)),
                         q_joint_rho_09995=near, **{f"ref_{k}": v for k, v in CEILING_REF[lv].items()}))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- diagnostics and checks
def diag(smoke: bool):
    rps, ts, m = grid(smoke)
    bud = pd.read_csv(paths.DERIVED / f"exp16_budget{tag(smoke)}.csv")
    rows, out = [], []
    nulls = {}
    for lv in LEVELS:
        a, _ = sims_io.load_sim(null_name(lv))
        nulls[lv] = (a["I_VaR"], a["I_CoVaR"][:, 0])
        rows.append(diag_row(*nulls[lv], 0, lv, scenario="null (Milestone B, M = 5000)", rho_post=RHO_PRE))
    for lv in LEVELS:
        nv, nj = nulls[lv][0][:m], nulls[lv][1][:m]
        for t in ts:
            pa, _ = sims_io.load_sim(paper_name(lv, t))
            for rp in rps:
                Iv, Ij = load(lv, rp, t, m, smoke)
                k = f"level {lv}, ρ_post {rp:g}, t* {t}"
                rows.append(diag_row(Iv, Ij, t, lv, scenario="contagion", rho_post=rp))
                if t > 0:
                    same = (np.array_equal(Iv[:, :t], pa["I_VaR"][:m, :t])
                            and np.array_equal(Ij[:, :t], pa["I_CoVaR"][:m, 0, :t])
                            and np.array_equal(Iv[:, :t], nv[:, :t]) and np.array_equal(Ij[:, :t], nj[:, :t]))
                    out.append(("C1", f"pre-break days = paper-break and null paths, bit for bit ({k})",
                                f"{m} paths x {t} days", same))
                dv = int((Iv != nv).sum())
                out.append(("C2", f"I_VaR = null on all days, path by path ({k})",
                            f"{dv} differing cells of {Iv.size}", dv == 0))
    d = pd.DataFrame(rows)
    d.to_csv(paths.DERIVED / f"exp16_diagnostics{tag(smoke)}.csv", index=False)

    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_dgp.py::test_default_params_bit_identical",
                         "tests/test_dgp.py::test_rho_post_none_bit_identical",
                         "tests/test_dgp.py::test_rho_post_pre_identical_sector_unchanged",
                         "tests/test_dgp.py::test_rho_post_correlation_moves"],
                        cwd=paths.ROOT, capture_output=True, text=True)
    out.insert(0, ("C0", "dgp: defaults bit-identical (golden sha256), rho_post pre-break / sector / correlation tests",
                   pt.stdout.strip().splitlines()[-1], pt.returncode == 0))
    br = d[d.scenario == "contagion"]
    for r in br.itertuples():
        k = f"level {r.level}, ρ_post {r.rho_post:g}, t* {r.t_star}"
        z = (r.var_rate - r.var_nominal) / r.var_rate_se
        out.append(("C3", f"post-break VaR rate within 3 SE of nominal ({k})", f"{r.var_rate:.4f}, z = {z:+.2f}",
                    abs(z) <= 3))
        zs = [(getattr(r, f"var_lag{L}") - 1) / getattr(r, f"var_lag{L}_se") for L in LAGS]
        out.append(("C6", f"VaR lag-k ratios within 3 SE of 1, k = {LAGS} ({k})",
                    " ".join(f"{getattr(r, f'var_lag{L}'):.2f}" for L in LAGS) + f"; max |z| {np.nanmax(np.abs(zs)):.2f}",
                    bool(np.nanmax(np.abs(zs)) <= 3)))
        out.append(("C7", f"joint lag-k ratios (k = {LAGS}) ± SE ({k})",
                    "  ".join(f"{getattr(r, f'joint_lag{L}'):.2f}±{getattr(r, f'joint_lag{L}_se'):.2f}" for L in LAGS),
                    "INFO"))
        z8 = [getattr(r, f"startup_b{b}_z") for b in (1, 2)]
        out.append(("C8", f"startup: first {r.startup_window} post-break days vs the rest, bands 1, 2 within 3 SE ({k})",
                    f"z = {z8[0]:+.2f}, {z8[1]:+.2f}", max(map(abs, z8)) <= 3))
    for lv in LEVELS:
        for t in ts:
            g = br[np.isclose(br.level, lv) & (br.t_star == t)].sort_values("rho_post")
            ok = bool((g.joint_ratio_nom > 1).all() and (np.diff(g.joint_ratio_nom) > 0).all())
            out.append(("C4", f"joint rate / nominal > 1 and increasing in ρ_post (level {lv}, t* {t})",
                        "  ".join(f"{x:.2f}±{s:.2f}" for x, s in zip(g.joint_ratio_nom, g.joint_ratio_nom_se)), ok))
    for r in bud[bud.matches_cache.notna()].itertuples():
        out.append(("C5", f"joint frequency = oracle mean q_joint on the same {r.paths} paths (realised − q per path, "
                    f"|z| ≤ 3); recomputed indicators = cache (level {r.level}, ρ_post {r.rho_post:g})",
                    f"{r.joint_rate:.5f} vs {r.q_joint:.5f}, z = {r.joint_vs_q_z:+.2f}; sector z = {r.var_vs_q_z:+.2f}; "
                    f"= cache: {bool(r.matches_cache)}", abs(r.joint_vs_q_z) <= 3 and bool(r.matches_cache)))
    cl = ceiling()
    for r in cl.itertuples():
        ok = all(round(getattr(r, k), dg) == getattr(r, f"ref_{k}") for k, dg in
                 (("c", 3), ("ceil_pct", 3), ("ratio", 2), ("kl", 2)))
        out.append(("C10", f"ceiling for dependence-only breaks reproduces the brief (level {r.level})",
                    f"c {r.c:.3f}, {r.ceil_pct:.3f}%, {r.ratio:.2f}x, {r.kl:.2f} nats vs {r.ref_c}, {r.ref_ceil_pct}%, "
                    f"{r.ref_ratio}x, {r.ref_kl}; band_probs at ρ 0.9995: {100 * r.q_joint_rho_09995:.3f}%", ok))
        g = bud[bud.rho_post.notna() & np.isclose(bud.level, r.level)]
        out.append(("C11", f"contagion oracle budget below the ceiling (level {r.level})",
                    " ".join(f"ρ {x.rho_post:g}: {x.oracle_budget:.2f}" for x in g.itertuples()) + f" < {r.kl:.2f}",
                    bool((g.oracle_budget < r.kl).all())))
    for r in bud.itertuples():
        out.append(("C9", f"budget: UC part ≤ oracle ceiling ({r.scenario}, level {r.level})",
                    f"{r.uc_budget:.2f} ≤ {r.oracle_budget:.2f} nats / 1000 days", r.uc_budget <= r.oracle_budget + 1e-9))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = [v if v == "INFO" else ("PASS" if v else "FAIL") for v in ck["pass"]]
    ck.to_csv(paths.DERIVED / f"exp16_checks{tag(smoke)}.csv", index=False)
    return d, bud, ck


def report(d, bud, ck):
    pd.set_option("display.width", 220, "display.max_colwidth", 110, "display.max_rows", 300)
    f4 = lambda x: f"{x:.4g}"
    print("\n=== Rates after the break (null rows: all days) ===")
    print(d[["scenario", "level", "rho_post", "t_star", "M", "var_rate", "var_rate_se", "joint_rate", "joint_rate_se",
             "joint_nominal", "joint_ratio_nom", "joint_ratio_nom_se", "startup_b1_z", "startup_b2_z"]]
          .to_string(index=False, float_format=f4))
    for nm in ("var", "joint"):
        print(f"\n=== Lag profile, {nm} misses: P(miss_t | miss_(t-k)) / P(miss), ± path-bootstrap SE ===")
        cols = []
        for L in LAGS:
            cols += [f"{nm}_lag{L}", f"{nm}_lag{L}_se"]
        print(d[["scenario", "level", "rho_post", "t_star"] + cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Information budget per 1000 days (break at day 0; oracle = true σ, ρ) ===")
    print(bud[["scenario", "level", "paths", "uc_budget", "oracle_budget", "oracle_budget_path_sd", "ref_budget",
               "q_var", "q_joint", "q_joint_sd", "rho_true", "rho_forecast", "joint_vs_q_z", "var_vs_q_z"]]
          .to_string(index=False, float_format=f4))
    print("ref_budget: values quoted in the brief (definition not in the repo); a sanity line, not a check.")
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    n = ck.verdict.value_counts()
    print(f"\n{n.get('PASS', 0)} PASS, {n.get('FAIL', 0)} FAIL, {n.get('INFO', 0)} INFO of {len(ck)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sims", "budget", "diag", "ceiling", "m1"], default="m1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    if args.stage in ("sims", "m1"):
        print("paths ...", flush=True)
        simulate(args.smoke)
    if args.stage in ("budget", "m1"):
        print("information budget ...", flush=True)
        budget(args.smoke)
    if args.stage == "ceiling":
        print(ceiling().to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    if args.stage in ("diag", "m1"):
        report(*diag(args.smoke))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
