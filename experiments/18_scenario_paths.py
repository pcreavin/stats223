"""Experiment 18: cached band path sets for the scenarios that so far had a screen only (exp 15c, exp 17).

Every set is K = 1, M = 2000 paths x n = 1000 days, both levels (alpha = beta = level), break at t* in T_STARS (the
break hits days j > t*), and is saved like the other path sets (sims_io; arrays I_VaR [M, n], I_CoVaR [M, 1, n]).

Family "fc" (exp 17, forecaster breaks; the market never breaks):
  One market for every row: DCC-GARCH-t5 with the pre-break parameters, drawn exactly like the paper-break caches
  (simulate_and_filter, SeedSequence(2026) children per 500-path chunk, draw_dim 11). Days j <= t* therefore match
  the paper-break paths day for day. Up to t* the bank uses the correct model; after t* it switches to the flawed
  forecaster of exp 17 (forecasts()):
    understated u in 0.9, 0.8, 0.7 | var_only u in 0.8, 0.7 | link rho_bar in 0.25, 0 | tails nu_b in 10, inf
Family "reg" (exp 15c, calm/turbulent regimes, 100-day turbulent spells, 20% turbulent):
  Markets x5 / x10 / x20 turbulent variance, calm multiplier from exp 15c. No multiplier up to t*, regimes after
  (sim_regime(t_star=...)); one draw per market, shared by every t*, level and u. After t* the bank rescales to
  u c_v VaR and u c_c CoVaR, with (c_v, c_c) from exp 15c (both rates nominal at u = 1: a pure timing break).
    u in 1 (timing only), 0.95, 0.9 (timing + rate shortfall)

Checks: F1 the "fc" market reproduces the correct-model bands of violation_sequences; F2 its days <= t* equal the
paper-break caches; F3 post-break rates match the exp 17 screen; R1 regime days <= t* at nominal rates; R2 at u = 1
both post-break rates within 3 SE of nominal (the exp 15c recalibration carries over to fresh draws); R3 u < 1 raises
both rates.

Usage: python experiments/18_scenario_paths.py [--family fc|reg|garch|slow|reg2|spill|z|regraw|new|all] [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import time

import numpy as np
import pandas as pd

from src import dgp, paths, power_sims, sims_io


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, paths.ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e17 = _load("exp17", "17_forecaster_breaks.py")
ex = e17.exp15

LEVELS, K, N, E, SEED, CHUNK, DRAW_DIM = (0.9, 0.95), 1, 1000, 5001, 2026, 500, 11
T_STARS = (0, 400, 700, 850, 950)
FC = [("understated", 0.9), ("understated", 0.8), ("understated", 0.7), ("var_only", 0.8), ("var_only", 0.7),
      ("link", 0.25), ("link", 0.0), ("tails", 10.0), ("tails", np.inf),
      # added after exp 19 showed the screen's "too difficult" cut-off was too strict: the full exp 17 strength grid
      ("understated", 0.95), ("understated", 0.85), ("understated", 0.75), ("var_only", 0.95), ("var_only", 0.9),
      ("var_only", 0.85), ("var_only", 0.75), ("link", 0.4), ("tails", 7.0)]
REG_MARKETS = ("regime_k5_d100", "regime_k10_d100", "regime_k20_d100")
REG_U = (1.0, 0.95, 0.9, 0.85)
REG_SEED = 18000
SMOKE = dict(M=200, t_stars=(0, 850), fc=FC[2:3] + FC[-1:], markets=REG_MARKETS[1:2], u=(1.0, 0.9))


def tag(smoke):
    return "_smoke" if smoke else ""


def s_tag(s):
    return "inf" if not np.isfinite(s) else f"{s:g}"


def fc_name(scen, s, lv, t, m, smoke):
    return f"exp18_fc_{scen}{s_tag(s)}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def reg_name(mkt, u, lv, t, m, smoke):
    return f"exp18_reg_{mkt}_u{u:g}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{REG_SEED}{tag(smoke)}"


def bands(Y, var, covar):
    iv = Y[..., 0] > var
    return iv.astype(np.int8), (iv & (Y[..., 1] > covar)).astype(np.int8)


def rate_z(I, nominal):
    """Post-break rate, its SE across paths, and z against nominal."""
    r = I.mean(1)
    se = r.std(ddof=1) / np.sqrt(len(r))
    return r.mean(), se, (r.mean() - nominal) / se


# =========================================================================== family fc
def fc_market(m):
    """Market with no break, drawn like power_sims (chunked SeedSequence(SEED), draw_dim 11)."""
    p = dgp.DGPParams(K=K, E=E, n=N, t_break=N, beta_post=0.7)
    out = []
    for c, ss in enumerate(np.random.SeedSequence(SEED).spawn(-(-m // CHUNK))):
        mm = min(CHUNK, m - c * CHUNK)
        out.append(dgp.simulate_and_filter(mm, p, np.random.default_rng(ss), draw_dim=DRAW_DIM))
    Y, S, R = (np.concatenate([o[i] for o in out]) for i in range(3))
    return p, Y, S, R


def make_fc(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    ts, rows = (SMOKE["t_stars"], SMOKE["fc"]) if smoke else (T_STARS, FC)
    t0 = time.time()
    p, Y, S, R = fc_market(m)
    tr = dict(sig=S, rho=R[..., 0])
    print(f"fc market: {m} paths in {time.time() - t0:.0f}s", flush=True)
    screen = pd.read_csv(paths.DERIVED / "exp17_screen.csv")
    for lv in LEVELS:
        ref = dgp.violation_sequences(Y, S, R, p.nu, lv, lv)
        v0, c0 = e17.forecasts(tr, lv, "understated", 1.0)
        I0v, I0j = bands(Y, v0, c0)
        ck.append(("F1", f"correct-model bands = violation_sequences (level {lv:g})", "exact",
                   np.array_equal(I0v, ref["I_VaR"]) and np.array_equal(I0j, ref["I_CoVaR"][:, 0])))
        for t in ts:
            pf = power_sims.name(K, lv, t, 0.85, 2000, SEED)
            if t and not smoke and sims_io.exists(pf):
                a, _ = sims_io.load_sim(pf)
                ok = np.array_equal(a["I_VaR"][:, :t], I0v[:, :t]) and np.array_equal(a["I_CoVaR"][:, 0, :t], I0j[:, :t])
                ck.append(("F2", f"days <= t* equal the paper-break cache (level {lv:g}, t* {t})", "exact", ok))
        for scen, s in rows:
            v1, c1 = e17.forecasts(tr, lv, scen, s)
            I1v, I1j = bands(Y, v1, c1)
            sc = screen[(screen.scenario == scen) & (screen.level == lv) & np.isclose(screen.strength, s)]
            for col, I in (("sector_rate", I1v), ("joint_rate", I1j)):
                r, se, _ = rate_z(I, 0)
                if len(sc):
                    ref, se_ref = sc[col].iloc[0], sc[col + "_se"].iloc[0]
                    z = (r - ref) / np.hypot(se, se_ref)
                    ck.append(("F3", f"{scen} {s_tag(s)}: {col} vs exp 17 screen (level {lv:g})",
                               f"{r:.4f} vs {ref:.4f}, z = {z:+.1f}", abs(z) < 3))
            for t in ts:
                Iv = np.concatenate([I0v[:, :t], I1v[:, t:]], 1)
                Ij = np.concatenate([I0j[:, :t], I1j[:, t:]], 1)
                meta = dict(family="fc", scenario=scen, strength=s, level=lv, alpha=lv, beta=lv, t_star=t, M=m, n=N,
                            E=E, K=K, nu=p.nu, seed=SEED, chunk=CHUNK, draw_dim=DRAW_DIM, garch_pre=p.garch_pre,
                            dcc_pre=p.dcc_pre, story=e17.SCEN[scen]["story"],
                            break_type="forecaster only: the market never breaks; after t* the bank issues the "
                                       "flawed VaR/CoVaR of experiments/17_forecaster_breaks.py forecasts()",
                            paper_ref=power_sims.name(K, lv, t, 0.85, 2000, SEED),
                            regenerate="python experiments/18_scenario_paths.py --family fc")
                sims_io.save_sim(fc_name(scen, s, lv, t, m, smoke), dict(I_VaR=Iv, I_CoVaR=Ij[:, None]), meta)
    print(f"fc: saved {len(rows) * len(ts) * len(LEVELS)} path sets in {time.time() - t0:.0f}s", flush=True)


# =========================================================================== family reg
def make_reg(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    ts, mkts, us = (SMOKE["t_stars"], SMOKE["markets"], SMOKE["u"]) if smoke else (T_STARS, REG_MARKETS, REG_U)
    c15 = pd.read_csv(paths.DERIVED / "exp15c_screen.csv")
    for im, mkt in enumerate(mkts):
        row = c15[c15.market == mkt].iloc[0]
        k2, dur, calm = float(row.k2), int(row.dur), float(row.calm)
        seed = REG_SEED + 10 * REG_MARKETS.index(mkt)
        for t in ts:
            t0 = time.time()
            tr = ex.sim_regime(k2, calm, dur, m, N, seed, seed + 50_000, t_star=t)
            for lv in LEVELS:
                cv, cc = (float(c15[(c15.market == mkt) & (c15.level == lv)][c].iloc[0]) for c in ("c_v", "c_c"))
                var0, covar0 = ex.base_forecasts(tr, lv)
                pre_v, pre_j = bands(tr["Y"], var0, covar0)
                if t:
                    for nm, I, nom in (("VaR", pre_v, 1 - lv), ("joint", pre_j, (1 - lv) ** 2)):
                        r, se, z = rate_z(I[:, :t], nom)
                        ck.append(("R1", f"{mkt} t* {t} level {lv:g}: {nm} rate before t* is nominal",
                                   f"{r:.4f}, z = {z:+.1f}", abs(z) < 3))
                for u in us:
                    Iv, Ij = bands(tr["Y"], u * cv * var0, u * cc * covar0)
                    Iv[:, :t], Ij[:, :t] = pre_v[:, :t], pre_j[:, :t]
                    if t < N - 200:
                        rv, sev, zv = rate_z(Iv[:, t:], 1 - lv)
                        rj, sej, zj = rate_z(Ij[:, t:], (1 - lv) ** 2)
                        if u == 1:
                            ck.append(("R2", f"{mkt} t* {t} level {lv:g}: post-break VaR and joint rates nominal",
                                       f"{rv:.4f} (z {zv:+.1f}), {rj:.5f} (z {zj:+.1f})", abs(zv) < 3 and abs(zj) < 3))
                        else:
                            ck.append(("R3", f"{mkt} t* {t} level {lv:g} u {u:g}: both rates above nominal",
                                       f"z {zv:+.1f}, {zj:+.1f}", zv > 3 and zj > 0))
                    meta = dict(family="reg", market=mkt, k2=k2, dur=dur, calm=calm, turbulent_share=0.2, u=u,
                                c_v=cv, c_c=cc, level=lv, alpha=lv, beta=lv, t_star=t, M=m, n=N, E=E, K=K, nu=NU,
                                seed=seed, regime_seed=seed + 50_000,
                                break_type="calm/turbulent variance regimes after t* (exp 15c market); the bank "
                                           "rescales to u c_v VaR, u c_c CoVaR after t* (u = 1: rates nominal)",
                                regenerate="python experiments/18_scenario_paths.py --family reg")
                    sims_io.save_sim(reg_name(mkt, u, lv, t, m, smoke), dict(I_VaR=Iv, I_CoVaR=Ij[:, None]), meta)
            print(f"  {mkt}, t* {t}: {time.time() - t0:.0f}s", flush=True)


# =========================================================================== families added after exp 19
# Exp 15 setups the screen had ruled out. GARCH timing breaks (rate held near nominal by the tuned omega of
# exp 15; the joint rate is not targeted, 1.07-1.17x nominal), the slow forecaster (EWMA / static VaR with the exp 15
# (c_v, c_c) recalibration, on the "fc" market), and more regime markets (calm multiplier of exp 15b / 15, both
# rates recalibrated to nominal on fresh tuning paths, u = 1: timing only).
GARCH = [("spells", 0.15, 0.95, "spells_p0.95"), ("spells", 0.15, 0.98, "spells_p0.98"),
         ("reactmem", 0.25, 0.98, "react_mem_a0.25"), ("reactmem", 0.35, 0.98, "react_mem_a0.35")]
SLOW = [("ewma", 0.97, "slow_ewma0.97"), ("ewma", 0.99, "slow_ewma0.99"), ("static", 0.0, "slow_static")]
REG2 = [("regime_k3_d50", 3.0, 50), ("regime_k5_d20", 5.0, 20), ("regime_k5_d50", 5.0, 50),
        ("regime_k10_d50", 10.0, 50), ("regime_k15_d50", 15.0, 50), ("regime_k20_d50", 20.0, 50)]
REG2_SEED, TUNE_M, TUNE_N = 18500, 300, 3000


def garch_name(fam, s, lv, t, m, smoke):
    return f"exp18_garch_{fam}{s:g}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def slow_name(fam, s, lv, t, m, smoke):
    return f"exp18_slow_{fam}{s:g}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def reg2_name(key, lv, t, m, seed, smoke):
    return f"exp18_reg2_{key}_u1_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{seed}{tag(smoke)}"


def _exp15_tuned(key, lv):
    d = pd.read_csv(paths.DERIVED / "exp15_screen.csv")
    v = d[(d.key == key) & np.isclose(d.level, lv)].tuned_value.iloc[0]
    return tuple(float(x) for x in str(v).split(",")) if "," in str(v) else float(v)


def _save(name, Iv, Ij, meta):
    sims_io.save_sim(name, dict(I_VaR=Iv.astype(np.int8), I_CoVaR=Ij.astype(np.int8)[:, None]), meta)


def make_garch(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    ts = SMOKE["t_stars"] if smoke else T_STARS
    for fam, a, pers, key in (GARCH[1:2] if smoke else GARCH):
        for lv in LEVELS:
            om = _exp15_tuned(key, lv)
            for t in ts:
                nm = garch_name(fam, a if fam == "reactmem" else pers, lv, t, m, smoke)
                t0 = time.time()
                p = dgp.DGPParams(K=K, E=E, n=N, t_break=t, beta_post=round(pers - a, 10), alpha_post=a,
                                  omega_post=om, dcc_break=False, break_in_X=True)
                ind = dgp.simulate_indicators(m, p, [lv], SEED, chunk=CHUNK, draw_dim=DRAW_DIM)[lv]
                Iv, Ij = ind["I_VaR"], ind["I_CoVaR"][:, 0]
                pf = power_sims.name(K, lv, t, 0.85, 2000, SEED)
                if t and not smoke and sims_io.exists(pf):
                    pa, _ = sims_io.load_sim(pf)
                    ck.append(("G1", f"{key} level {lv:g} t* {t}: days <= t* equal the paper-break cache", "exact",
                               np.array_equal(pa["I_VaR"][:, :t], Iv[:, :t])))
                if t < N - 200:
                    rv, _, zv = rate_z(Iv[:, t:], 1 - lv)
                    rj, _, zj = rate_z(Ij[:, t:], (1 - lv) ** 2)
                    ck.append(("G2", f"{key} level {lv:g} t* {t}: post-break VaR / joint rate (info)",
                               f"{rv:.4f} (z {zv:+.1f}), joint x{rj / (1 - lv) ** 2:.2f}", True))
                _save(nm, Iv, Ij, dict(family="garch", setup=key, alpha_post=a, persistence_post=pers, omega_post=om,
                                       level=lv, alpha=lv, beta=lv, t_star=t, M=m, n=N, E=E, K=K, seed=SEED,
                                       chunk=CHUNK, draw_dim=DRAW_DIM, dcc_break=False, break_in_X=True,
                                       break_type="GARCH (alpha, beta, omega) change at t*, omega tuned in exp 15 so "
                                                  "the VaR rate stays near nominal; forecasts from the pre-break filter",
                                       regenerate="python experiments/18_scenario_paths.py --family garch"))
                print(f"  {key} level {lv:g} t* {t}: {time.time() - t0:.0f}s", flush=True)


def slow_forecasts(Y, lam):
    """sigma-hat, rho-hat of the slow forecaster (exp 15 sim_slow), run from day 1 on the out-of-sample returns."""
    v0, c0 = 0.1 / (1 - 0.1 - 0.7), 0.5 * 0.1 / (1 - 0.1 - 0.7)
    if lam == 0.0:
        return np.full(Y.shape, np.sqrt(v0)), np.full(Y.shape[:2], 0.5)
    v = np.full((Y.shape[0], 2), v0); c = np.full(Y.shape[0], c0)
    sig = np.empty(Y.shape); rho = np.empty(Y.shape[:2])
    for t in range(Y.shape[1]):
        sig[:, t] = np.sqrt(v); rho[:, t] = np.clip(c / np.sqrt(v[:, 0] * v[:, 1]), -0.99, 0.99)
        v = lam * v + (1 - lam) * Y[:, t] ** 2
        c = lam * c + (1 - lam) * Y[:, t, 0] * Y[:, t, 1]
    return sig, rho


def make_slow(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    ts = SMOKE["t_stars"] if smoke else T_STARS
    p, Y, S, R = fc_market(m)
    tr = dict(sig=S, rho=R[..., 0])
    for fam, lam, key in (SLOW[2:] if smoke else SLOW):
        sig, rho = slow_forecasts(Y, lam)
        for lv in LEVELS:
            cv, cc = _exp15_tuned(key, lv)
            v0, c0 = e17.forecasts(tr, lv, "understated", 1.0)
            vs, cs = ex.base_forecasts(dict(sig=sig, rho=rho), lv)
            I0v, I0j = bands(Y, v0, c0)
            I1v, I1j = bands(Y, cv * vs, cc * cs)
            rv, _, zv = rate_z(I1v[:, 100:], 1 - lv)
            rj, _, zj = rate_z(I1j[:, 100:], (1 - lv) ** 2)
            ck.append(("S1", f"{key} level {lv:g}: slow-model VaR / joint rates (days 101-1000) near nominal",
                       f"{rv:.4f} (z {zv:+.1f}), {rj:.5f} (z {zj:+.1f})", abs(zv) < 3 and abs(zj) < 3))
            for t in ts:
                Iv = np.concatenate([I0v[:, :t], I1v[:, t:]], 1)
                Ij = np.concatenate([I0j[:, :t], I1j[:, t:]], 1)
                _save(slow_name(fam, lam, lv, t, m, smoke), Iv, Ij,
                      dict(family="slow", setup=key, lam=lam, c_v=cv, c_c=cc, level=lv, alpha=lv, beta=lv, t_star=t,
                           M=m, n=N, E=E, K=K, seed=SEED, chunk=CHUNK, draw_dim=DRAW_DIM,
                           break_type="forecaster only: after t* the bank switches to an EWMA / static volatility "
                                      "model, recalibrated (c_v, c_c of exp 15) to nominal rates",
                           regenerate="python experiments/18_scenario_paths.py --family slow"))
    print(f"slow: saved {len(SLOW) * len(ts) * len(LEVELS)} path sets", flush=True)


def _calm(key, lv):
    b = pd.read_csv(paths.DERIVED / "exp15b_regime.csv")
    r = b[(b.key == key) & np.isclose(b.level, lv) & (b.variant == "joint")]
    return float(r.calm.iloc[0]) if len(r) else _exp15_tuned(key, lv)


def make_reg2(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    ts = SMOKE["t_stars"] if smoke else T_STARS
    for im, (key, k2, dur) in enumerate(REG2[3:4] if smoke else REG2):
        seed = REG2_SEED + 10 * im
        for lv in LEVELS:
            calm = _calm(key, lv)
            tt = ex.sim_regime(k2, calm, dur, TUNE_M, TUNE_N, seed + 5, seed + 5 + 50_000)
            cv, cc = ex.slow_multipliers(tt, lv)
            for t in ts:
                t0 = time.time()
                tr = ex.sim_regime(k2, calm, dur, m, N, seed, seed + 50_000, t_star=t)
                var0, covar0 = ex.base_forecasts(tr, lv)
                pv, pj = bands(tr["Y"], var0, covar0)
                Iv, Ij = bands(tr["Y"], cv * var0, cc * covar0)
                Iv[:, :t], Ij[:, :t] = pv[:, :t], pj[:, :t]
                if t < N - 200:
                    rv, _, zv = rate_z(Iv[:, t:], 1 - lv)
                    rj, _, zj = rate_z(Ij[:, t:], (1 - lv) ** 2)
                    ck.append(("R4", f"{key} t* {t} level {lv:g}: post-break VaR and joint rates nominal",
                               f"{rv:.4f} (z {zv:+.1f}), {rj:.5f} (z {zj:+.1f})", abs(zv) < 3 and abs(zj) < 3))
                _save(reg2_name(key, lv, t, m, seed, smoke), Iv, Ij,
                      dict(family="reg2", market=key, k2=k2, dur=dur, calm=calm, c_v=cv, c_c=cc, u=1.0, level=lv,
                           alpha=lv, beta=lv, t_star=t, M=m, n=N, E=E, K=K, nu=NU, seed=seed, regime_seed=seed + 50_000,
                           tuning=dict(paths=TUNE_M, days=TUNE_N, seed=seed + 5),
                           break_type="calm/turbulent regimes after t* (exp 15 / 15b market, calm multiplier per "
                                      "level); the bank recalibrates both rates to nominal after t* (timing only)",
                           regenerate="python experiments/18_scenario_paths.py --family reg2"))
                print(f"  {key} level {lv:g} t* {t}: {time.time() - t0:.0f}s", flush=True)


def make_spill(smoke, ck):
    """Spillover kappa 1.25 and 2.0 through exp 16b's own path-set stage (same names and seeds as its caches)."""
    e16b = _load("exp16b", "16b_spillover_break.py")
    e16b.PATH_KAPPAS = (1.25, 2.0)
    if not smoke:
        e16b.make_paths(False)


# Sahil's breaks simulated directly on Z_t (src/zbreaks; experiments 13_cluster_break.py and 14_no_end_date.py),
# and the regime markets of exp 15c without the CoVaR recalibration ("raw": joint misses above nominal).
Z_CLUSTER = (0.15, 0.25, 0.40)                       # miss probability in a turbulent spell (13_cluster_break.py)
Z_RATES = dict(paper=(2.22, 4.07), medium=(1.65, 2.31), small=(1.27, 1.47), tiny=(1.15, 1.25))  # 14_no_end_date.py
Z_TSTARS = T_STARS + (800,)                          # + Sahil's t* = 800


def zclust_name(pt, lv, t, m, smoke):
    return f"exp18_zclust_pt{pt:g}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_s{SEED}{tag(smoke)}"


def zrate_name(key, lv, t, m, smoke):
    return f"exp18_zrate_{key}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_s{SEED}{tag(smoke)}"


def regraw_name(mkt, lv, t, m, smoke):
    return f"exp18_regraw_{mkt}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{REG_SEED}{tag(smoke)}"


def _save_Z(name, Z, meta):
    Z = np.asarray(Z)
    _save(name, (Z >= 1), (Z == 2), meta)


def make_z(smoke, ck):
    from src import zbreaks
    m = SMOKE["M"] if smoke else 2000
    ts = SMOKE["t_stars"] if smoke else Z_TSTARS
    for lv in LEVELS:
        for pt in Z_CLUSTER:
            for t in ts:
                Z = zbreaks.clustered_Z(m, N, t, pt, lv, SEED)
                if t < N - 200:
                    post = Z[:, t:]
                    r, _, z = rate_z((post >= 1).astype(float), 1 - lv)
                    ck.append(("Z1", f"clustered pi_turb {pt:g} level {lv:g} t* {t}: post-break miss rate nominal",
                               f"{r:.4f} (z {z:+.1f})", abs(z) < 3))
                _save_Z(zclust_name(pt, lv, t, m, smoke), Z,
                        dict(family="zclust", pi_turb=pt, spell=zbreaks.SPELL, p_turb=zbreaks.P_TURB, level=lv, alpha=lv,
                             beta=lv, t_star=t, M=m, n=N, K=K, seed=SEED,
                             break_type="Z_t simulated directly: iid p up to t*, then a calm/turbulent chain with the "
                                        "null stationary miss rate and joint share (zbreaks.clustered_Z)",
                             regenerate="python experiments/18_scenario_paths.py --family z"))
        if not np.isclose(lv, 0.95):
            continue                                  # the multipliers were measured from the GARCH breaks at 0.95
        for key, (ls, lj) in Z_RATES.items():
            for t in ts:
                Z = zbreaks.rate_Z(m, N, t, ls, lj, lv, SEED)
                _save_Z(zrate_name(key, lv, t, m, smoke), Z,
                        dict(family="zrate", size=key, lam_s=ls, lam_j=lj, level=lv, alpha=lv, beta=lv, t_star=t, M=m,
                             n=N, K=K, seed=SEED,
                             break_type="Z_t simulated directly: iid p up to t*, then iid with sector and joint miss "
                                        "rates x (lam_s, lam_j) (zbreaks.rate_Z)",
                             regenerate="python experiments/18_scenario_paths.py --family z"))
    print("z: saved", flush=True)


def make_regraw(smoke, ck):
    """Exp 15c regime markets (same draws as family reg) with the VaR recalibrated but the CoVaR not (c_c = 1)."""
    m = SMOKE["M"] if smoke else 2000
    ts, mkts = (SMOKE["t_stars"], SMOKE["markets"]) if smoke else (T_STARS, REG_MARKETS)
    c15 = pd.read_csv(paths.DERIVED / "exp15c_screen.csv")
    for mkt in mkts:
        row = c15[c15.market == mkt].iloc[0]
        k2, dur, calm = float(row.k2), int(row.dur), float(row.calm)
        seed = REG_SEED + 10 * REG_MARKETS.index(mkt)
        for t in ts:
            tr = ex.sim_regime(k2, calm, dur, m, N, seed, seed + 50_000, t_star=t)
            for lv in LEVELS:
                cv = float(c15[(c15.market == mkt) & (c15.level == lv)].c_v.iloc[0])
                var0, covar0 = ex.base_forecasts(tr, lv)
                pv, pj = bands(tr["Y"], var0, covar0)
                Iv, Ij = bands(tr["Y"], cv * var0, covar0)
                Iv[:, :t], Ij[:, :t] = pv[:, :t], pj[:, :t]
                if t < N - 200:
                    rv, _, zv = rate_z(Iv[:, t:], 1 - lv)
                    rj = Ij[:, t:].mean()
                    ck.append(("R5", f"{mkt} raw t* {t} level {lv:g}: VaR rate nominal, joint rate above (info)",
                               f"{rv:.4f} (z {zv:+.1f}), joint x{rj / (1 - lv) ** 2:.2f}", abs(zv) < 3))
                _save(regraw_name(mkt, lv, t, m, smoke), Iv, Ij,
                      dict(family="regraw", market=mkt, k2=k2, dur=dur, calm=calm, c_v=cv, c_c=1.0, level=lv, alpha=lv,
                           beta=lv, t_star=t, M=m, n=N, E=E, K=K, nu=NU, seed=seed, regime_seed=seed + 50_000,
                           break_type="calm/turbulent regimes after t* (exp 15c market, same draws as exp18_reg_*); "
                                      "the bank recalibrates its VaR only, so joint misses run above nominal",
                           regenerate="python experiments/18_scenario_paths.py --family regraw"))
            print(f"  {mkt} raw t* {t}", flush=True)


NU = ex.NU


def report(ck, smoke):
    df = pd.DataFrame(ck, columns=["check", "what", "value", "pass"])
    df.to_csv(paths.DERIVED / f"exp18_checks{tag(smoke)}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_colwidth", 90, "display.max_rows", 500):
        print(df.assign(pass_=np.where(df["pass"], "PASS", "FAIL")).drop(columns="pass").to_string(index=False))
    print(f"\n{df['pass'].sum()} PASS, {(~df['pass']).sum()} FAIL of {len(df)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["fc", "reg", "garch", "slow", "reg2", "spill", "z", "regraw", "new", "all"],
                    default="all")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ck = []
    t0 = time.time()
    if a.family in ("fc", "all"):
        make_fc(a.smoke, ck)
    if a.family in ("reg", "all"):
        make_reg(a.smoke, ck)
    for fam, fn in (("garch", make_garch), ("slow", make_slow), ("reg2", make_reg2), ("spill", make_spill),
                    ("z", make_z), ("regraw", make_regraw)):
        if a.family in (fam, "all") or (a.family == "new" and fam in ("garch", "slow", "reg2", "spill")):
            fn(a.smoke, ck)
    report(ck, a.smoke)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
