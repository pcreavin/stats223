"""GARCH check of Extension 4: the no-end-date comparison on the paper's full DCC-GARCH-t model (K = 1, 0.95).

Experiment 14 simulated the miss record Z_t directly (iid before t*, inflated iid rates after). Here Z_t comes from
the paper's pipeline instead (src/dgp.py: GARCH/DCC returns, VaR/CoVaR forecasts from the pre-break parameters,
break_in_X = True), with the break beta_post = 0.85 / 0.80 / 0.75 on day t* in {500, 5000}. These are the three GARCH
breaks whose measured miss rates set experiment 14's paper / medium / small rate breaks.

Thresholds are experiment 14's (ARL0 = 10,000 on iid null paths, src/forever.calibrate_arl); nothing is re-tuned.
Reported:
  * the miss record itself: miss rates in windows after the break (does the break stay the same size?) and
    clustering, P(miss | miss yesterday) / P(miss) (iid would give 1);
  * delays and false alarms per detector, next to experiment 14's shortcut numbers for the same break;
  * checks: pre-break miss rates equal the null; ARL0 on NO-break GARCH paths (B = 2000, 80,000 days) is within
    3 SE of 10,000 at the calibrated thresholds, i.e. the iid calibration carries over to the full model.

Usage: python experiments/15_garch_no_end_date.py [--M 1000] [--B 2000] [--force]
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import dgp, edetectors as ed, evaluation as ev, forever as fv, oracle, paths

SEED, NULL_SEED, LEVEL, CAP, ARL0 = 2026, 23, 0.95, 30_000, fv.ARL0
BREAKS = dict(paper=0.85, medium=0.80, small=0.75)
BREAK_T = (500, 5000)
GRID = [(kind, t) for kind in BREAKS for t in BREAK_T]
WINDOWS = ((1, 250), (251, 1000), (1001, 5000), (5001, CAP))     # days after the break, for the miss rates
OUT = paths.DERIVED / "exp15"


CLIPPED = {}                                                       # (seed, n, t*, beta_post) -> days clipped


def garch_Z(M, n, t_star, beta_post, seed, chunk=100):
    """Z_t [M, n] int8 from the paper's DGP with K = 1; t_star >= n means no break. Child seeds per chunk, so the
    pre-break days are identical across beta_post (common random numbers).

    Over tens of thousands of days the filtered correlation very rarely exceeds the CoVaR table's range (|rho| <=
    0.9995, never reached in 1,000-day runs); such days are clipped to the edge and counted in CLIPPED."""
    p = dgp.DGPParams(K=1, n=n, t_break=min(t_star, n), beta_post=beta_post, break_in_X=True)
    lim = dgp.RHO_GRID[-1]
    Z = np.empty((M, n), np.int8)
    clipped = 0
    for c, ss in enumerate(np.random.SeedSequence(seed).spawn(-(-M // chunk))):
        a, b = c * chunk, min(M, (c + 1) * chunk)
        Y, S, R = dgp.simulate_and_filter(b - a, p, np.random.default_rng(ss))
        clipped += int((np.abs(R) > lim).sum())
        np.clip(R, -lim, lim, out=R)
        ind = dgp.violation_sequences(Y, S, R, p.nu, LEVEL, LEVEL)
        Z[a:b] = ed.categories(ind["I_VaR"], ind["I_CoVaR"][:, 0])
        del Y, S, R, ind
    CLIPPED[(seed, n, t_star, beta_post)] = (clipped, M * n)
    return Z


DETS, TAG = fv.DETECTORS, ""        # --frozen: fv.FROZEN, outputs tagged "_frozen" (Sahil's originals untouched)


def thresholds(cal):
    c = cal.set_index("detector").threshold
    return {d: (float(c[d]), 1.0 if d in ("theirs", "sep") else float(ARL0)) for d in DETS}


def first_days(Z, thr):
    out = {}
    for d in thr:
        first = fv.run(d, Z, sorted(thr[d]), LEVEL)
        order = np.argsort(thr[d])
        out[f"{d}_cal"], out[f"{d}_ref"] = first[:, np.where(order == 0)[0][0]], first[:, np.where(order == 1)[0][0]]
    return out


def miss_stats(Z, lo, hi):
    """Sector / joint miss rate and clustering ratio P(miss | miss yesterday) / P(miss) on days lo..hi (1-based)."""
    z = Z[:, lo - 1:hi]
    m = z >= 1
    prev, cur = m[:, :-1], m[:, 1:]
    return dict(sector=float(m.mean()), joint=float((z == 2).mean()),
                cluster=float(cur[prev].mean() / cur.mean()) if prev.any() else np.nan)


def compute(kind, t, M, thr, force):
    f = OUT / f"days_{kind}_t{t}_M{M}_s{SEED}{TAG}.npz"
    fz = OUT / f"miss_{kind}_t{t}_M{M}_s{SEED}.csv"
    if f.exists() and fz.exists() and not force:
        return
    t0 = time.time()
    Z = garch_Z(M, t + CAP, t, BREAKS[kind], SEED)
    t_sim = time.time() - t0
    clip, tot = CLIPPED[(SEED, t + CAP, t, BREAKS[kind])]
    rows = [dict(window="before", clipped=clip, days=tot, **miss_stats(Z, 1, t))]
    rows += [dict(window=f"{lo}-{hi}", **miss_stats(Z, t + lo, t + hi)) for lo, hi in WINDOWS]
    pd.DataFrame(rows).to_csv(fz, index=False)
    np.savez_compressed(f, **first_days(Z, thr))
    print(f"  {kind}, t*={t}: simulated in {t_sim:.0f}s, done in {time.time() - t0:.0f}s", flush=True)


def null_arl(thr, B, force):
    f = OUT / f"null_B{B}_s{NULL_SEED}_T{fv.CAL_T}{TAG}.npz"
    if f.exists() and not force:
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    t0 = time.time()
    Z = garch_Z(B, fv.CAL_T, fv.CAL_T, 0.85, NULL_SEED)
    miss = miss_stats(Z, 1, fv.CAL_T)
    out = first_days(Z, thr)
    clip, tot = CLIPPED[(NULL_SEED, fv.CAL_T, fv.CAL_T, 0.85)]
    out["miss"] = np.array([miss["sector"], miss["joint"], miss["cluster"], clip, tot])
    np.savez_compressed(f, **out)
    print(f"  no-break paths: done in {time.time() - t0:.0f}s", flush=True)
    return out


def summarise(days, t):
    out = {}
    for k, d in days.items():
        ok = d > t
        delay = d[ok] - t
        out[k] = dict(false_alarm=float(np.mean(d <= t)), undetected=float(np.mean(~np.isfinite(delay))),
                      delay_median=float(np.median(delay)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--B", type=int, default=fv.CAL_B)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--frozen", action="store_true", help="the frozen detector set (outputs tagged _frozen)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    global DETS, TAG
    if a.frozen:
        DETS, TAG = fv.FROZEN, "_frozen"
    cal = fv.calibrate_arl(names=DETS, B=a.B)
    thr = thresholds(cal)
    for kind, t in GRID:
        compute(kind, t, a.M, thr, a.force)
    null = null_arl(thr, a.B, a.force)

    short = pd.read_csv(paths.DERIVED / f"exp14_M{a.M}_s{SEED}{TAG}_summary.csv")
    rows, miss, common = [], [], []
    for kind, t in GRID:
        with np.load(OUT / f"days_{kind}_t{t}_M{a.M}_s{SEED}{TAG}.npz") as z:
            days = {k: z[k] for k in z.files}
        for k, r in summarise(days, t).items():
            det, th = k.rsplit("_", 1)
            rows.append(dict(scenario=kind, t_star=t, detector=det, threshold=th, model="garch", **r))
        for det, r in ev.common_delays({d: days[f"{d}_cal"] for d in DETS}, t).items():
            common.append(dict(scenario=kind, t_star=t, detector=det, **r))
        m = pd.read_csv(OUT / f"miss_{kind}_t{t}_M{a.M}_s{SEED}.csv")
        miss.append(m.assign(scenario=kind, t_star=t))
    tab = pd.DataFrame(rows)
    s = short[short.scenario.isin(list(BREAKS))].assign(model="shortcut")
    both = pd.concat([tab, s[tab.columns]])
    miss, common = pd.concat(miss), pd.DataFrame(common)
    stem = OUT / f"exp15_M{a.M}_s{SEED}{TAG}"
    both.to_csv(f"{stem}_summary.csv", index=False)
    miss.to_csv(f"{stem}_miss.csv", index=False)
    common.to_csv(f"{stem}_common.csv", index=False)

    p = oracle.p_null(LEVEL)
    order = list(BREAKS)
    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.float_format", "{:,.3f}".format):
        print("\n=== the GARCH miss record: rates as multiples of the null (sector 5%, joint 0.25%) and clustering "
              "P(miss | miss yesterday) / P(miss) ===")
        mm = miss.assign(sector_x=miss.sector / (1 - LEVEL), joint_x=miss.joint / ((1 - LEVEL) ** 2))
        print(mm.pivot_table(index=["scenario", "t_star"], columns="window", values=["sector_x", "joint_x", "cluster"],
                             sort=False).reindex(order, level=0).to_string())
        print("  (experiment 14's shortcut: paper x2.22 / x4.07, medium x1.65 / x2.31, small x1.27 / x1.47, cluster 1)")
        c = both[both.threshold == "cal"]
        for col, name in (("delay_median", "median delay, days (undetected counted as never)"),
                          ("false_alarm", "false alarm before the break")):
            print(f"\n=== {name}: GARCH vs shortcut, every detector at ARL0 = 10,000 ===")
            print(c.pivot_table(index=["scenario", "t_star"], columns=["detector", "model"], values=col)
                  .reindex(order, level=0)[[(d, m) for d in DETS for m in ("garch", "shortcut")]].to_string())
        print("\n=== GARCH: median delay on paths every detector catches, and share where ours fires first ===")
        print(common.pivot_table(index=["scenario", "t_star"], columns="detector",
                                 values=["delay_median", "first_vs_ref"]).reindex(order, level=0).to_string())

    print("\n=== checks ===")
    chk = []
    for kind, t in GRID:
        pre = miss[(miss.scenario == kind) & (miss.t_star == t) & (miss.window == "before")].iloc[0]
        n = a.M * t
        z1 = (pre.sector - (1 - p[0])) / np.sqrt((1 - p[0]) * p[0] / n)
        z2 = (pre.joint - p[2]) / np.sqrt(p[2] * (1 - p[2]) / n)
        chk.append((f"{kind}, t*={t}: pre-break miss rates equal the null (|z| < 3, iid SE)",
                    f"sector z = {z1:+.2f}, joint z = {z2:+.2f}", bool(abs(z1) < 3 and abs(z2) < 3)))
    ms = null["miss"]
    clip = miss[miss.window == "before"]
    print(f"  (days with |rho| clipped to the CoVaR table edge: "
          + ", ".join(f"{r.scenario} t*={r.t_star}: {int(r.clipped)} of {int(r.days):,}" for r in clip.itertuples())
          + f"; no-break: {int(ms[3])} of {int(ms[4]):,})")
    chk.append(("no-break GARCH paths: misses not clustered (ratio within 0.05 of 1)", f"{ms[2]:.3f}",
                bool(abs(ms[2] - 1) < 0.05)))
    for det in DETS:
        d = null[f"{det}_cal"]
        x = np.where(np.isfinite(d), d, fv.CAL_T)
        arl, se, cens = x.mean(), x.std(ddof=1) / np.sqrt(a.B), float(np.mean(~np.isfinite(d)))
        chk.append((f"{det}: ARL0 on no-break GARCH paths within 3 SE of {ARL0:,} (SE of a difference)",
                    f"{arl:,.0f} (SE {se:,.0f}, z = {(arl - ARL0) / (np.sqrt(2) * se):+.2f}, censored {cens:.2%})",
                    bool(abs(arl - ARL0) < 3 * np.sqrt(2) * se)))
    for name, val, ok in chk:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {val}")
    print(f"\nwrote {stem.relative_to(paths.ROOT)}_{{summary,miss,common}}.csv")


if __name__ == "__main__":
    main()
