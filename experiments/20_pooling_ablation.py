"""Experiment 20: what drives the e-detectors' gain over their Joint detector? A 2 x 2 x 2 ablation.

Three ingredients, each on or off, every variant held to a 10% false-alarm rate over its alarm window:
  pooling  "joint23": ONE bettor on the three bands Z_t (the 23-bet band grid, the main rate bet from exp 19)
           "sep":   TWO bettors, as in their design: one on the sector VaR misses (Bernoulli, rate x 1.5 / 2 / 3)
                    and one on the joint misses (Bernoulli, rate x 1.5 / 2 / 3 / 5); alarm when either crosses its
                    threshold, the budget split so both have the same false-alarm rate (as in their Algorithm 1)
  memory   "w250":  SR over start days in the last 250 days only (a window, like theirs) | "full": every start day
  start    "d250":  alarms only on days 250-1000 (like theirs)                           | "d1": days 1-1000
"joint23_full_d1" is exp 19's rate23 (check A1). Reference rows "joint_*": the pooled bettor with the old 12 rate
bets (mixture_q), which all raise the sector rate; "joint_full_d1" is exp 12's rate mixture (check A1). Thresholds: 90th percentile of the window max over
the same B = 20,000 iid null band paths as exp 19 (seed 11).

Reported (level 0.95 headline): after-break detection and median delay on the paths all variants and theirs catch,
for the paper's break, spillover, understated risk (both bands), understated VaR only (sector band) and ignoring the
systemic link (joint band); and the average effect of switching each ingredient on, over the other two.

Checks: A1 joint_full_d1 = exp 19's rate alarm days, exactly; A2 the windowed SR equals a brute-force sum over
start days; A3 every variant's no-break false-alarm rate within 3 SE of 10%; A4 the separate variants' two halves
have equal null false-alarm rates.

Usage: python experiments/20_pooling_ablation.py --calibrate-only     # thresholds only; run before exp 19
       python experiments/20_pooling_ablation.py [--jobs 4] [--smoke]   # after exp 19 (uses its alarm days)
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import ecalibrate as ec, edetectors as ed, evaluation as ev, oracle, paths, sims_io

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

N, IOTA, LEVELS, MEM = 1000, 0.1, (0.9, 0.95), 250
VARIANTS = tuple("_".join(v) for v in itertools.product(("sep", "joint23", "joint"), ("w250", "full"), ("d250", "d1")))
POOL_ON, POOL_OFF = "joint23", "sep"                  # the 2 x 2 x 2 design; "joint" (12 bets) is a reference
# fixed-window betting (added): the likelihood ratio over exactly the last 250 days, i.e. ONLY the bettor that started
# 250 days ago (no restarts inside the window). With their structure, window and start day it differs from theirs only
# in the statistic (a one-sided likelihood ratio instead of coverage + Gini), and from *_w250_d250 only in the restarts.
FIX_VARIANTS = ("sep_fix250_d250", "joint23_fix250_d250")
VARIANTS = VARIANTS + FIX_VARIANTS
WIN = dict(d250=(250, N), d1=(1, N))
FAMILIES = ("paper", "spillover", "understated", "var_only", "link")
OUT = paths.DERIVED / "exp20"
SMOKE = dict(B=2000, M=300)


# =========================================================================== detectors
def sr_paths(L, mem=None):
    """Per-bet SR paths [..., T, J] from e-values L [..., T, J]; mem = days of start dates kept (None: all)."""
    M = np.empty(L.shape)
    m = np.zeros(L.shape[:-2] + L.shape[-1:])
    S = np.concatenate([np.zeros(L.shape[:-2] + (1,) + L.shape[-1:]), np.cumsum(np.log(L), -2)], -2)  # S_0..S_T
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(L.shape[-2]):
            m = (1.0 + m) * L[..., t, :]
            if mem is not None and t >= mem:              # drop the bettor that started mem days ago (day t+1-mem)
                m = np.maximum(m - np.exp(S[..., t + 1, :] - S[..., t + 1 - mem - 1, :]), 0.0)
            M[..., t, :] = m
    return M


def lr_window(L, mem):
    """Uniform average over bets of the likelihood ratio over the last `mem` days (all days so far before day mem)."""
    S = np.concatenate([np.zeros(L.shape[:-2] + (1,) + L.shape[-1:]), np.cumsum(np.log(L), -2)], -2)  # S_0..S_T
    T = L.shape[-2]
    lo = np.maximum(np.arange(1, T + 1) - mem, 0)                 # S index of the window start
    with np.errstate(over="ignore"):
        return np.exp(S[..., 1:, :] - S[..., lo, :]).mean(-1)


def bern_L(I, pi, lams):
    I = np.asarray(I, bool)[..., None]
    q = np.asarray(lams, float) * pi
    return np.where(I, q / pi, (1 - q) / (1 - pi))


def paths_of(variant, I_VaR, I_CoVaR, lv):
    """{'v': M [..., T], 'j': M} for sep, {'z': M} for joint (uniform average over the bets)."""
    pool, mem, _ = variant.split("_")
    fixed = mem == "fix250"
    mem = MEM if mem in ("w250", "fix250") else None
    p = oracle.p_null(lv)
    if fixed:
        if pool == "sep":
            pv, pj = 1 - lv, (1 - lv) ** 2
            return dict(v=lr_window(bern_L(I_VaR, pv, ed.LAM_S), mem), j=lr_window(bern_L(I_CoVaR, pj, ed.LAM_J), mem))
        Z = ed.categories(I_VaR, I_CoVaR)
        return dict(z=lr_window(np.stack([ed.e_values(Z, q, p) for q in ed.band_grid_p(p)], -1), mem))
    if pool in ("joint", "joint23"):
        Z = ed.categories(I_VaR, I_CoVaR)
        if mem is None:                                   # exactly exp 12's rate / exp 19's rate23
            return dict(z=ed.learned_path("rate" if pool == "joint" else "rate23", Z, p))
        qs = ed.mixture_q(p) if pool == "joint" else ed.band_grid_p(p)
        L = np.stack([ed.e_values(Z, q, p) for q in qs], -1)
        return dict(z=sr_paths(L, mem).mean(-1))
    pv, pj = 1 - lv, (1 - lv) ** 2
    return dict(v=sr_paths(bern_L(I_VaR, pv, ed.LAM_S), mem).mean(-1),
                j=sr_paths(bern_L(I_CoVaR, pj, ed.LAM_J), mem).mean(-1))


def null_maxima(variant, lv, B, seed):
    out = {}
    win = {"w": WIN[variant.split("_")[2]]}
    for Z in ec.null_Z(lv, B, seed):
        I_VaR, I_CoVaR = (Z >= 1).astype(np.int8), (Z == 2).astype(np.int8)
        for k, M in paths_of(variant, I_VaR, I_CoVaR, lv).items():
            out.setdefault(k, []).append(ed.window_max(M, win)["w"])
    return {k: np.concatenate(v) for k, v in out.items()}


def split_thresholds(mv, mj, iota=IOTA):
    """(gamma_v, gamma_j): each the same quantile q of its null maxima, q set so P(either) = iota (bisection)."""
    lo, hi = 1 - iota, 1 - iota / 2
    for _ in range(60):
        q = (lo + hi) / 2
        gv, gj = np.quantile(mv, q), np.quantile(mj, q)
        size = np.mean((mv >= gv) | (mj >= gj))
        lo, hi = (q, hi) if size > iota else (lo, q)
    q = (lo + hi) / 2
    return float(np.quantile(mv, q)), float(np.quantile(mj, q)), q


def calibrate(B, seed=ec.CAL_SEED):
    f = OUT / f"gamma_B{B}_s{seed}.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["variant", "level"])
    rows = old.to_dict("records")
    for lv in LEVELS:
        for v in VARIANTS:
            if ((old.variant == v) & np.isclose(old.level.astype(float), lv)).any():
                continue
            t0 = time.time()
            mx = null_maxima(v, lv, B, seed)
            if "z" in mx:
                g = float(np.quantile(mx["z"], 1 - IOTA))
                rows.append(dict(variant=v, level=lv, gamma_z=g, gamma_v=np.nan, gamma_j=np.nan,
                                 size=float(np.mean(mx["z"] >= g)), size_v=np.nan, size_j=np.nan))
            else:
                gv, gj, _ = split_thresholds(mx["v"], mx["j"])
                rows.append(dict(variant=v, level=lv, gamma_z=np.nan, gamma_v=gv, gamma_j=gj,
                                 size=float(np.mean((mx["v"] >= gv) | (mx["j"] >= gj))),
                                 size_v=float(np.mean(mx["v"] >= gv)), size_j=float(np.mean(mx["j"] >= gj))))
            print(f"  calibrated {v} at {lv:g} [{time.time() - t0:.0f}s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def alarm_days(variant, I_VaR, I_CoVaR, lv, cal):
    r = cal[(cal.variant == variant) & np.isclose(cal.level, lv)].iloc[0]
    win = {"w": WIN[variant.split("_")[2]]}
    P = paths_of(variant, I_VaR, I_CoVaR, lv)
    if "z" in P:
        return ed.alarms(P["z"], r.gamma_z, win)["w"]
    return np.fmin(ed.alarms(P["v"], r.gamma_v, win)["w"], ed.alarms(P["j"], r.gamma_j, win)["w"])


def compute(job):
    name, lv, cal, smoke = job
    f = OUT / f"days_{name}{'_smoke' if smoke else ''}.npz"
    days = {}
    if f.exists():
        with np.load(f) as z:
            days = {k: z[k] for k in z.files}
    todo = [v for v in VARIANTS if v not in days]
    if not todo:
        return name, 0.0
    t0 = time.time()
    a, _ = sims_io.load_sim(name)
    m = SMOKE["M"] if smoke else None
    I_VaR, I_CoVaR = a["I_VaR"][:m], a["I_CoVaR"][:m, 0]
    days.update({v: alarm_days(v, I_VaR, I_CoVaR, lv, cal) for v in todo})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **days)
    return name, time.time() - t0


def load(name, smoke):
    with np.load(OUT / f"days_{name}{'_smoke' if smoke else ''}.npz") as z:
        d = {k: z[k] for k in z.files}
    m = len(d["joint23_full_d1"])
    return d | {"theirs": b.load_days(name, False)["theirs"][:m]}


# =========================================================================== summaries
def summarise(reg, smoke):
    rows = []
    for r in reg.itertuples():
        days = load(r.name, smoke)
        common = ev.common_delays(days, r.t_star) if r.family != "no_break" else {}
        for d, x in days.items():
            s = ev.summarise(x, r.t_star, len(x))
            c = common.get(d, {})
            rows.append(dict(name=r.name, family=r.family, strength=r.strength, t_star=r.t_star, level=r.level,
                             variant=d, any_alarm=s["rejection"], after=s["share_detected"],
                             common_delay=c.get("delay_median", np.nan), n_common=c.get("n_common", np.nan),
                             M=len(x)))
    return pd.DataFrame(rows)


def effects(tab):
    """Average change in after-break detection (points) from switching each ingredient on, over the other two."""
    g = tab[(tab.family != "no_break") & tab.variant.isin(VARIANTS)].copy()
    parts = g.variant.str.split("_", expand=True)
    g["pool"], g["mem"], g["start"] = parts[0], parts[1], parts[2]
    g = g[g.pool.isin([POOL_ON, POOL_OFF]) & g.mem.isin(["w250", "full"])]
    out = []
    for keys, h in g.groupby(["family", "strength", "t_star", "level"]):
        for ing, on, off in (("pooling", POOL_ON, POOL_OFF), ("memory", "full", "w250"), ("start", "d1", "d250")):
            col = {"pooling": "pool", "memory": "mem", "start": "start"}[ing]
            a = h[h[col] == on].sort_values(["pool", "mem", "start"]).after.values
            z = h[h[col] == off].sort_values(["pool", "mem", "start"]).after.values
            out.append(dict(zip(["family", "strength", "t_star", "level"], keys), ingredient=ing,
                            effect=100 * float(np.mean(a - z))))
    return pd.DataFrame(out)


def checks(reg, tab, cal, smoke):
    out = []
    for v, ref in (("joint_full_d1", "rate"), ("joint23_full_d1", "rate23")):
        ok = True
        for r in reg.itertuples():
            x = load(r.name, smoke)[v]
            ok &= np.array_equal(x, b.load_days(r.name, False)[ref][:len(x)])
        out.append(("A1", f"{v} = exp 19 {ref} alarm days ({len(reg)} path sets)", "exact (full run only)", ok))
    rng = np.random.default_rng(3)
    L = rng.exponential(1.0, (4, 60, 2))
    w = 7
    brute = np.array([[sum(np.prod(L[i, k:t + 1, j]) for k in range(max(0, t - w + 1), t + 1)) for t in range(60)]
                      for i in range(4) for j in range(2)]).reshape(4, 2, 60).transpose(0, 2, 1)
    err = np.max(np.abs(sr_paths(L, w) / brute - 1))
    out.append(("A2", "windowed SR = brute-force sum over the last 7 start days", f"max rel err {err:.1e}", err < 1e-9))
    brute_fix = np.array([[np.prod(L[i, max(0, t - w + 1):t + 1, j]) for t in range(60)] for i in range(4)
                          for j in range(2)]).reshape(4, 2, 60).transpose(0, 2, 1).mean(-1)
    err5 = np.max(np.abs(lr_window(L, w) / brute_fix - 1))
    out.append(("A5", "fixed-window LR = brute-force product over the last 7 days", f"max rel err {err5:.1e}",
                err5 < 1e-9))
    nb = tab[(tab.family == "no_break") & tab.variant.isin(VARIANTS)]
    z = (nb.any_alarm - IOTA) / np.sqrt(IOTA * (1 - IOTA) / nb.M)
    out.append(("A3", f"no-break false alarms within 3 SE of 10% ({len(nb)} variant x set rows)",
                f"max |z| = {np.abs(z).max():.2f}", bool((np.abs(z) < 3).all())))
    s = cal.dropna(subset=["size_v"])
    out.append(("A4", "separate variants: VaR and joint halves have equal null false-alarm rates",
                f"max gap {np.max(np.abs(s.size_v - s.size_j)):.4f}", bool(np.all(np.abs(s.size_v - s.size_j) < 0.002))))
    return pd.DataFrame(out, columns=["check", "what", "value", "pass"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="only write the thresholds (exp 19 needs the separate bettors' ones before it runs)")
    a = ap.parse_args()
    t0 = time.time()
    cal = calibrate(SMOKE["B"] if a.smoke else ec.CAL_B)
    if a.calibrate_only:
        print(cal.round(4).to_string(index=False))
        print(f"\nthresholds written to {OUT}; total {time.time() - t0:.0f}s")
        return
    reg = b.registry({"paper", "spillover", "fc", "no_break"})
    reg = reg[reg.family.isin(FAMILIES + ("no_break",))].reset_index(drop=True)
    jobs = [(r.name, r.level, cal, a.smoke) for r in reg.itertuples()]
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, (name, sec) in enumerate(pool.map(compute, jobs), 1):
            if sec:
                print(f"  [{k}/{len(jobs)}] {name}: {sec:.0f}s", flush=True)
    tab = summarise(reg, a.smoke)
    sfx = "_smoke" if a.smoke else ""
    tab.to_csv(OUT / f"summary{sfx}.csv", index=False)
    eff = effects(tab)
    eff.to_csv(OUT / f"effects{sfx}.csv", index=False)
    ck = checks(reg, tab, cal, a.smoke)
    ck.to_csv(OUT / f"checks{sfx}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(cal.round(4).to_string(index=False))
        g = tab[np.isclose(tab.level, 0.95) & (tab.t_star == 850)]
        print("\nafter-break detection %, level 0.95, t* = 850:")
        print((100 * g.pivot_table(index="variant", columns=["family", "strength"], values="after")).round(1).to_string())
        print("\nmean effect of each ingredient (points of after-break detection), level 0.95, t* = 850:")
        e = eff[np.isclose(eff.level, 0.95) & (eff.t_star == 850)]
        print(e.pivot_table(index="ingredient", columns=["family", "strength"], values="effect").round(1).to_string())
        print()
        print(ck.assign(result=np.where(ck["pass"], "PASS", "FAIL")).drop(columns="pass").to_string(index=False))
    print(f"\n{ck['pass'].sum()} PASS, {(~ck['pass']).sum()} FAIL of {len(ck)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
