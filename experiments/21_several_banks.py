"""Experiment 21: several banks (K = 5). How should per-bank e-detectors be combined, and how do they compare with
their Bonferroni-sized Joint detector?

With K banks each day has one sector VaR miss and K joint misses; bank k's band Z_kt in {0, 1, 2} is iid p under
correct forecasts, but the null says nothing about how the banks' joint misses depend on each other on the same day.
So no single bettor on the 2^K joint patterns is valid; we combine per-bank SR detectors M_kt (each bank: rate23 or
allmix23 of exp 19, betting only on the shared past, so every M_kt - t is a martingale for the global filtration):
  max_bonf  alarm when ANY bank's M_kt >= gamma_K, gamma_K calibrated exactly on iid single-bank null paths to
            iota / K (Bonferroni: <= iota under any cross-bank dependence; names the bank, like theirs)
  avg_ville alarm on the AVERAGE (1/K) sum_k M_kt >= n / iota (E avg_t = t, so Ville's bound holds under any
            dependence; the Mei (2010) "sum of local statistics" rule)
  avg_cal   the average with gamma calibrated to exactly 10% on no-break paths of the full model (needs the null
            cross-bank dependence, i.e. the model; their thresholds do not)
  max_cal   the max rule calibrated the same way (for a size-matched comparison)
Theirs: their Joint detector with K = 5 at the published Algorithm 1 thresholds (a union bound over banks).

Scenarios (K = 5, M = 2000, n = 1000, seed 2026, chunk 500, draw_dim 11, so bank 1 equals the K = 1 caches):
  paper      the paper's break in the sector and every bank (beta_post 0.85, break_in_X = True)
  spill_all  every bank loses kappa x more on sector-stress days (exp 16b), kappa in KAPPAS
  spill_one  only bank 1 does (a single failing bank)
  no break   banks 1-5 of the K = 10 no-break cache (null_sims, M = 5000): false alarms, and avg_cal / max_cal
Break days t* in T_STARS, both levels.

Checks: K1 bank 1 = the K = 1 paper-break caches; K2 spill_all bank 1 = the K = 1 exp 16b caches; K3 spill_one:
bank 1 = spill_all bank 1, banks 2-5 = no-spill paths; K4 per-bank gamma_K gives iota / K on iid paths; K5
no-break false alarms (Bonferroni and Ville rules <= 10% + 3 SE, calibrated rules within 3 SE of 10%).

Usage: python experiments/21_several_banks.py [--smoke]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import importlib.util

from src import data, dgp, ecalibrate as ec, edetectors as ed, evaluation as ev, monitoring, null_sims, oracle, \
    paths, power_sims, sims_io

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b19)

K, N, E, SEED, CHUNK, DRAW_DIM, M_WIN, IOTA = 5, 1000, 5001, 2026, 500, 11, 250, 0.1
LEVELS, T_STARS, KAPPAS = (0.9, 0.95), (0, 400, 850), (1.5, 2.0)
DETS = ("rate23", "allmix23")
RULES = ("max_bonf", "avg_ville", "max_cal", "avg_cal")
# their structure with betting (added): ONE sector bettor (Bernoulli on the sector VaR misses, x 1.5 / 2 / 3) and ONE
# joint bettor per bank (Bernoulli on bank k's joint misses, x 1.5 / 2 / 3 / 5), full memory, alarms from day 1; alarm
# when any of the 1 + K crosses its threshold (names the sector or the bank). Thresholds:
#   struct_alg1  their Algorithm 1 rule on our statistics: gamma_V, gamma_C at the same quantile level nu of the iid
#                single-pair null maxima, nu set so P(V) + K P(C) - K P(V and C) = iota (model-free, like theirs)
#   struct_ville guaranteed: gamma_V = n / (iota / 2), gamma_C = n / (iota / (2K)) (Ville + Bonferroni)
#   struct_cal   the same quantile-level rule, nu set so the union is exactly 10% on the no-break model paths
STRUCT = ("struct_alg1", "struct_ville", "struct_cal")
OUT = paths.DERIVED / "exp21"
SMOKE = dict(M=100, t_stars=(400,), kappas=(2.0,), B=2000, null_M=300)


def tag(smoke):
    return "_smoke" if smoke else ""


def params(scen, t, kappa=None):
    if scen == "paper":
        return dgp.DGPParams(K=K, E=E, n=N, t_break=t, beta_post=0.85, break_in_X=True)
    return dgp.DGPParams(K=K, E=E, n=N, t_break=t, beta_post=0.7, dcc_break=False, break_in_X=True,
                         spill_kappa=kappa, spill_level=0.9, spill_banks=(0,) if scen == "spill_one" else None)


def sim_name(scen, kappa, lv, t, m, smoke):
    k = "" if kappa is None else f"_kap{kappa:g}"
    return f"exp21_{scen}{k}_K{K}_a{lv:g}_t{t}_M{m}_n{N}_E{E}_s{SEED}{tag(smoke)}"


def scenarios(smoke):
    ts, ks = (SMOKE["t_stars"], SMOKE["kappas"]) if smoke else (T_STARS, KAPPAS)
    return [("paper", None, t) for t in ts] + [(s, k, t) for s in ("spill_all", "spill_one") for k in ks for t in ts]


def make_paths(smoke, ck):
    m = SMOKE["M"] if smoke else 2000
    for scen, kappa, t in scenarios(smoke):
        names = {lv: sim_name(scen, kappa, lv, t, m, smoke) for lv in LEVELS}
        if all(sims_io.exists(n) for n in names.values()):
            continue
        t0 = time.time()
        p = params(scen, t, kappa)
        ind = dgp.simulate_indicators(m, p, LEVELS, SEED, chunk=CHUNK, draw_dim=DRAW_DIM)
        for lv, nm in names.items():
            meta = dict(p.__dict__, scenario=scen, level=lv, alpha=lv, beta=lv, t_star=t, M=m, seed=SEED, chunk=CHUNK,
                        draw_dim=DRAW_DIM, regenerate="python experiments/21_several_banks.py")
            sims_io.save_sim(nm, dict(I_VaR=ind[lv]["I_VaR"], I_CoVaR=ind[lv]["I_CoVaR"]), meta)
        print(f"  paths {scen} κ {kappa} t* {t}: {time.time() - t0:.0f}s", flush=True)
    if smoke:
        return
    for lv in LEVELS:                                               # K1 / K2 / K3: bank 1 and the other banks
        for t in T_STARS:
            a = sims_io.load_sim(sim_name("paper", None, lv, t, 2000, False))[0]
            b = sims_io.load_sim(power_sims.name(1, lv, t, 0.85, 2000, SEED))[0]
            ck.append(("K1", f"paper break bank 1 = K = 1 cache (level {lv:g}, t* {t})", "exact",
                       np.array_equal(a["I_VaR"], b["I_VaR"]) and np.array_equal(a["I_CoVaR"][:, 0], b["I_CoVaR"][:, 0])))
            for kappa in KAPPAS:
                sa = sims_io.load_sim(sim_name("spill_all", kappa, lv, t, 2000, False))[0]
                so = sims_io.load_sim(sim_name("spill_one", kappa, lv, t, 2000, False))[0]
                k1 = f"exp16_spill_K1_a{lv:g}_kap{kappa:g}_sl0.9_t{t}_M2000_n1000_E5001_s{SEED}"
                if sims_io.exists(k1):
                    c = sims_io.load_sim(k1)[0]
                    ck.append(("K2", f"spill_all κ {kappa:g} bank 1 = K = 1 exp 16b cache (level {lv:g}, t* {t})",
                               "exact", np.array_equal(sa["I_CoVaR"][:, 0], c["I_CoVaR"][:, 0])))
                ok1 = np.array_equal(so["I_CoVaR"][:, 0], sa["I_CoVaR"][:, 0])
                ck.append(("K3", f"spill_one κ {kappa:g}: bank 1 = spill_all bank 1 (level {lv:g}, t* {t})", "exact",
                           ok1 and np.array_equal(so["I_VaR"], sa["I_VaR"])))
                rest = so["I_CoVaR"][:, 1:, t:].mean() / (1 - lv) ** 2
                ck.append(("K3", f"spill_one κ {kappa:g}: banks 2-5 joint rate after t* (level {lv:g}, t* {t})",
                           f"x{rest:.3f} nominal", abs(rest - 1) < 0.08))


# =========================================================================== detectors
def bank_paths(det, I_VaR, I_CoVaR, lv, chunk=500):
    """SR paths [M, K, T] of one detector per bank (in path chunks, to bound memory)."""
    p = oracle.p_null(lv)
    out = np.empty((I_VaR.shape[0], I_CoVaR.shape[1], I_VaR.shape[1]))
    for s in range(0, I_VaR.shape[0], chunk):
        sl = slice(s, s + chunk)
        for k in range(I_CoVaR.shape[1]):
            out[sl, k] = ed.learned_path(det, ed.categories(I_VaR[sl], I_CoVaR[sl, k]), p)
    return out


def first_cross(X, gamma):
    """First 1-based day with X_t >= gamma (inf if none), X [..., T]."""
    return ed.alarms(X, gamma, {"w": (1, N)})["w"]


def gamma_bonf(det, lv, B, seed=ec.CAL_SEED):
    """Per-bank threshold for iota / K on iid single-bank null paths (the same null draws as exp 19)."""
    p = oracle.p_null(lv)
    mx = np.concatenate([ed.window_max(ed.learned_path(det, Z, p), {"w": (1, N)})["w"] for Z in ec.null_Z(lv, B, seed)])
    g = float(np.quantile(mx, 1 - IOTA / K))
    return g, float(np.mean(mx >= g))


def their_days(I_VaR, I_CoVaR, lv):
    row = null_sims.cv_rows(data.load_crit_values(), K, lv)[0]
    out, first = [], []
    for s in range(0, I_VaR.shape[0], 500):
        r = monitoring.monitor_covar(I_VaR[s:s + 500], I_CoVaR[s:s + 500], row, M_WIN)
        out.append(M_WIN - 1 + r.joint)
        first.append(np.argmin(r.run_length, -1))                    # 0 = VaR detector, k = CoVaR of bank k
    return np.concatenate(out), np.concatenate(first)


def null_set(lv, smoke):
    a, _ = sims_io.load_sim(null_sims.name(10, lv, 5000, SEED))
    m = SMOKE["null_M"] if smoke else None
    return a["I_VaR"][:m], a["I_CoVaR"][:m, :K]


def calibrate(smoke):
    """gamma per (detector, level, rule): max_bonf on iid paths; max_cal / avg_cal on the K = 5 no-break paths."""
    f = OUT / f"gamma{tag(smoke)}.csv"
    B = SMOKE["B"] if smoke else ec.CAL_B
    if f.exists():
        df = pd.read_csv(f)
        if "struct_alg1" in set(df.rule):
            return df
        return _add_struct(df.to_dict("records"), B, smoke, f)
    rows = []
    for lv in LEVELS:
        I_VaR, I_CoVaR = null_set(lv, smoke)
        for det in DETS:
            t0 = time.time()
            g, sz = gamma_bonf(det, lv, B)
            P = bank_paths(det, I_VaR, I_CoVaR, lv)
            mx_max = P.max(1).max(-1)
            mx_avg = P.mean(1).max(-1)
            rows += [dict(detector=det, level=lv, rule="max_bonf", gamma=g, iid_size=sz),
                     dict(detector=det, level=lv, rule="avg_ville", gamma=N / IOTA, iid_size=np.nan),
                     dict(detector=det, level=lv, rule="max_cal", gamma=float(np.quantile(mx_max, 1 - IOTA)),
                          iid_size=np.nan),
                     dict(detector=det, level=lv, rule="avg_cal", gamma=float(np.quantile(mx_avg, 1 - IOTA)),
                          iid_size=np.nan)]
            print(f"  calibrated {det} at {lv:g} [{time.time() - t0:.0f}s]", flush=True)
    return _add_struct(rows, B, smoke, f)


def _add_struct(rows, B, smoke, f):
    for lv in LEVELS:
        t0 = time.time()
        for rule, (gv, gc, sz) in struct_calibrate(lv, B, null_set(lv, smoke)).items():
            rows.append(dict(detector="struct", level=lv, rule=rule, gamma=gv, gamma_c=gc, iid_size=sz))
        print(f"  calibrated struct at {lv:g} [{time.time() - t0:.0f}s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def all_days(I_VaR, I_CoVaR, lv, cal):
    """{detector name: alarm days [M]} and {name: first-alarming bank [M]} (0-based; -1: VaR or no alarm)."""
    days, who = {}, {}
    days["theirs"], f = their_days(I_VaR, I_CoVaR, lv)
    who["theirs"] = np.where(np.isfinite(days["theirs"]), f - 1, -2)  # -1: their VaR detector alarmed first
    gs = cal[(cal.detector == "struct") & np.isclose(cal.level, lv)].set_index("rule")
    if len(gs):
        d2, w2 = struct_days(I_VaR, I_CoVaR, lv, {r: (gs.loc[r, "gamma"], gs.loc[r, "gamma_c"]) for r in STRUCT})
        days.update(d2); who.update(w2)
    for det in DETS:
        P = bank_paths(det, I_VaR, I_CoVaR, lv)
        g = cal[(cal.detector == det) & np.isclose(cal.level, lv)].set_index("rule").gamma
        for rule in RULES:
            name = f"{det}_{rule}"
            if rule.startswith("max"):
                per = np.stack([first_cross(P[:, k], g[rule]) for k in range(P.shape[1])], 1)
                days[name] = per.min(1)
                who[name] = np.where(np.isfinite(days[name]), per.argmin(1), -2)
            else:
                days[name] = first_cross(P.mean(1), g[rule])
    return days, who


# =========================================================================== their structure, betting
def struct_paths(I_VaR, I_CoVaR, lv):
    """(M_V [M, T], M_C [M, K, T]): the sector bettor and one joint bettor per bank (full memory, as exp 19's sep)."""
    Mv = b19._sr_mean(b19._bern_L(I_VaR, 1 - lv, ed.LAM_S))
    Mc = np.stack([b19._sr_mean(b19._bern_L(I_CoVaR[:, k], (1 - lv) ** 2, ed.LAM_J)) for k in range(I_CoVaR.shape[1])], 1)
    return Mv, Mc


def _bisect(f, lo=1e-5, hi=IOTA):
    """nu in (lo, hi) with f(nu) = iota, f increasing in nu."""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < IOTA else (lo, mid)
    return (lo + hi) / 2


def struct_calibrate(lv, B, null_paths):
    """{rule: (gamma_V, gamma_C, size info)} for the three STRUCT rules."""
    mv, mc = [], []
    for Z in ec.null_Z(lv, B, ec.CAL_SEED):                         # iid single (sector, bank) pairs, exact null
        Mv, Mc = struct_paths((Z >= 1).astype(np.int8), (Z == 2).astype(np.int8)[:, None], lv)
        mv.append(Mv.max(-1)); mc.append(Mc[:, 0].max(-1))
    mv, mc = np.concatenate(mv), np.concatenate(mc)
    q = lambda nu: (float(np.quantile(mv, 1 - nu)), float(np.quantile(mc, 1 - nu)))

    def target(nu):
        gv, gc = q(nu)
        pv, pc, pb = np.mean(mv >= gv), np.mean(mc >= gc), np.mean((mv >= gv) & (mc >= gc))
        return pv + K * pc - K * pb
    nu1 = _bisect(target)
    I_VaR, I_CoVaR = null_paths
    Mv, Mc = struct_paths(I_VaR, I_CoVaR, lv)
    nmv, nmc = Mv.max(-1), Mc.max(-1)                               # [M], [M, K]

    def union(nu):
        gv, gc = q(nu)
        return np.mean((nmv >= gv) | (nmc >= gc).any(1))
    nu3 = _bisect(union)
    gv1, gc1 = q(nu1)
    return {"struct_alg1": (gv1, gc1, float(target(nu1))),
            "struct_ville": (N / (IOTA / 2), N / (IOTA / (2 * K)), np.nan),
            "struct_cal": (*q(nu3), float(union(nu3)))}


def struct_days(I_VaR, I_CoVaR, lv, g):
    """{rule: alarm days [M]}, {rule: first detector [M]} (-1: sector, k: bank k, -2: no alarm)."""
    Mv, Mc = struct_paths(I_VaR, I_CoVaR, lv)
    days, who = {}, {}
    for rule, (gv, gc) in g.items():
        dv = first_cross(Mv, gv)
        dc = np.stack([first_cross(Mc[:, k], gc) for k in range(Mc.shape[1])], 1)
        allf = np.column_stack([dv, dc])
        days[rule] = allf.min(1)
        who[rule] = np.where(np.isfinite(days[rule]), allf.argmin(1) - 1, -2)
    return days, who


# =========================================================================== run
def run(smoke, cal):
    m = SMOKE["M"] if smoke else 2000
    rows = []
    jobs = [(s, k, t, lv) for s, k, t in scenarios(smoke) for lv in LEVELS] + [("no_break", None, N, lv) for lv in LEVELS]
    for scen, kappa, t, lv in jobs:
        t0 = time.time()
        if scen == "no_break":
            I_VaR, I_CoVaR = null_set(lv, smoke)
        else:
            a, _ = sims_io.load_sim(sim_name(scen, kappa, lv, t, m, smoke))
            I_VaR, I_CoVaR = a["I_VaR"], a["I_CoVaR"]
        days, who = all_days(I_VaR, I_CoVaR, lv, cal)
        common = ev.common_delays(days, t) if scen != "no_break" else {}
        for d, x in days.items():
            s = ev.summarise(x, t, len(x))
            w = who.get(d)
            bank1 = float(np.mean(w[np.isfinite(x) & (x > t)] == 0)) if w is not None and np.any(np.isfinite(x) & (x > t)) \
                else np.nan
            rows.append(dict(scenario=scen, kappa=0.0 if kappa is None else kappa, t_star=t, level=lv, detector=d, any_alarm=s["rejection"],
                             after=s["share_detected"], delay_median=s["delay_median"],
                             common_delay=common.get(d, {}).get("delay_median", np.nan),
                             n_common=common.get(d, {}).get("n_common", np.nan), first_bank1=bank1, M=len(x)))
        print(f"  {scen} κ {kappa} t* {t} level {lv:g}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def checks_after(tab, cal, ck):
    for r in cal[cal.rule == "max_bonf"].itertuples():
        ck.append(("K4", f"{r.detector} level {r.level:g}: per-bank γ_K gives ι/K on iid paths", f"{r.iid_size:.4f}",
                   abs(r.iid_size - IOTA / K) < 0.002))
    nb = tab[tab.scenario == "no_break"]
    se = np.sqrt(IOTA * (1 - IOTA) / nb.M)
    for r, s in zip(nb.itertuples(), se):
        cal_rule = r.detector.endswith("_cal")
        ok = abs(r.any_alarm - IOTA) < 3 * s if cal_rule else r.any_alarm < IOTA + 3 * s
        ck.append(("K5", f"no-break false alarms, {r.detector} (level {r.level:g})", f"{r.any_alarm:.4f}", bool(ok)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ck, t0 = [], time.time()
    make_paths(a.smoke, ck)
    cal = calibrate(a.smoke)
    tab = run(a.smoke, cal)
    tab.to_csv(OUT / f"summary{tag(a.smoke)}.csv", index=False)
    checks_after(tab, cal, ck)
    df = pd.DataFrame(ck, columns=["check", "what", "value", "pass"])
    df.to_csv(OUT / f"checks{tag(a.smoke)}.csv", index=False)
    with pd.option_context("display.width", 230, "display.max_rows", 300, "display.max_colwidth", 80):
        print(cal.round(4).to_string(index=False))
        g = tab[np.isclose(tab.level, 0.95)]
        print("\nafter-break detection % (no break: false alarms), level 0.95:")
        v = np.where(g.scenario == "no_break", g.any_alarm, g.after)
        print((100 * g.assign(v=v).pivot_table(index="detector", columns=["scenario", "kappa", "t_star"], values="v")).round(1).to_string())
        print("\nshare of after-break alarms first raised by bank 1 (max rules, theirs):")
        print((100 * g[g.scenario == "spill_one"].pivot_table(index="detector", columns=["kappa", "t_star"],
                                                              values="first_bank1")).round(0).to_string())
        print()
        print(df.assign(result=np.where(df["pass"], "PASS", "FAIL")).drop(columns="pass").to_string(index=False))
    print(f"\n{df['pass'].sum()} PASS, {(~df['pass']).sum()} FAIL of {len(df)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
