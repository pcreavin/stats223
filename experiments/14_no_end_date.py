"""Extension 4: monitoring with no end date (K = 1, alpha = beta = 0.95).

Every detector is calibrated to the same average run length ARL0 = 10,000 days with no break (src/forever.py,
2,000 null paths). Their Joint detector runs open-ended with both thresholds scaled by s; the e-detectors use gamma.
The e-detectors are also run at the guaranteed gamma = 10,000 (ARL0 >= gamma with no simulation).

Breaks, simulated on Z_t: iid null before t*, then
  rate     sector / joint miss rates x (2.22, 4.07), (1.65, 2.31), (1.27, 1.47), (1.15, 1.25) -- the first three are
           the measured post-break rates of the GARCH breaks beta_post = 0.85, 0.80, 0.75;
  cluster  25% bursts, average miss rate still 5% (zbreaks.clustered_Z_long).
t* in {500, 5000}; M = 1000 paths, each run until its first alarm or t* + 30,000 days. The same seed gives identical
pre-break days in every scenario.

Usage: python experiments/14_no_end_date.py [--M 1000] [--B 2000] [--jobs 3] [--force] [--plot-only]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import evaluation as ev, forever as fv, paths, zbreaks

SEED, LEVEL, CAP, ARL0 = 2026, 0.95, 30_000, fv.ARL0
RATES = dict(paper=(2.22, 4.07), medium=(1.65, 2.31), small=(1.27, 1.47), tiny=(1.15, 1.25))
BREAK_T = (500, 5000)
GRID = [(kind, t) for kind in (*RATES, "cluster") for t in BREAK_T]
LABEL = dict(theirs="theirs (Joint, rescaled)", rate="rate mixture", selfmix="self-exciting mix",
             allmix="rate + self-exciting", rate23="rate mixture", allmix23="rate + self-exc.", sep="separate bettors",
             all3="combined")
STYLE = dict(theirs=dict(color="#6b6b6b", marker="o"), rate=dict(color="#2a78d6", marker="s"),
             selfmix=dict(color="#e87ba4", marker="P"), allmix=dict(color="#008300", marker="X"),
             rate23=dict(color="#257de0", marker="s"), allmix23=dict(color="#f2a600", marker="X"),
             sep=dict(color="#ee7fac", marker="v"))
STYLE["all3"] = dict(color="#008a17", marker="P")


DETS = fv.DETECTORS                 # --frozen: fv.FROZEN (outputs tagged "_frozen"; Sahil's originals untouched)
TAG = ""


def cache_path(kind, t, M, tag=None):
    return paths.DERIVED / "forever" / f"days_{kind}_t{t}_M{M}_s{SEED}{TAG if tag is None else tag}.npz"


def scenario_Z(kind, t, M):
    n = t + CAP
    if kind == "cluster":
        return zbreaks.clustered_Z_long(M, n, t, 0.25, LEVEL, SEED)
    return zbreaks.rate_Z(M, n, t, *RATES[kind], LEVEL, SEED)


def thresholds(cal):
    """{detector: (calibrated, reference)}: reference = s = 1 for theirs, the guaranteed gamma = ARL0 for ours."""
    c = cal.set_index("detector").threshold
    return {d: (float(c[d]), 1.0 if d in ("theirs", "sep") else float(ARL0)) for d in DETS}


def compute(args):
    kind, t, M, thr, force, tag = args                  # workers re-import the module: detectors come from thr
    f = cache_path(kind, t, M, tag)
    if f.exists() and not force:
        return
    Z = scenario_Z(kind, t, M)
    days = {}
    for d in thr:
        first = fv.run(d, Z, sorted(thr[d]), LEVEL)
        order = np.argsort(thr[d])
        days[f"{d}_cal"], days[f"{d}_ref"] = first[:, np.where(order == 0)[0][0]], first[:, np.where(order == 1)[0][0]]
    np.savez_compressed(f, **days)


def fresh_null(cal, B, force):
    """ARL0 of every detector at its calibrated and reference threshold on NEW null paths (seed 22)."""
    f = paths.DERIVED / "forever" / f"freshnull_B{B}_s22{TAG}.npz"
    if f.exists() and not force:
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    thr = thresholds(cal)
    Z = fv.null_Z(B, fv.CAL_T, 22, LEVEL)
    out = {}
    for d in DETS:
        first = fv.run(d, Z, sorted(thr[d]), LEVEL)
        order = np.argsort(thr[d])
        out[f"{d}_cal"], out[f"{d}_ref"] = first[:, np.where(order == 0)[0][0]], first[:, np.where(order == 1)[0][0]]
    np.savez_compressed(f, **out)
    return out


def summarise(days, t):
    """Per detector: false alarms before t*, median/mean delay given no false alarm (undetected = never), undetected."""
    out = {}
    for k, d in days.items():
        ok = d > t                                                  # no false alarm before the break
        delay = d[ok] - t
        fin = np.isfinite(delay)
        out[k] = dict(false_alarm=float(np.mean(d <= t)), undetected=float(np.mean(~fin)) if ok.any() else np.nan,
                      delay_median=float(np.median(delay)) if ok.any() else np.nan,
                      delay_mean_detected=float(delay[fin].mean()) if fin.any() else np.nan,
                      delay_q25=float(np.percentile(delay, 25)) if ok.any() else np.nan,
                      delay_q75=float(np.percentile(delay, 75)) if ok.any() else np.nan)
    return out


def analyse(M):
    rows, common = [], []
    for kind, t in GRID:
        with np.load(cache_path(kind, t, M)) as z:
            days = {k: z[k] for k in z.files}
        key = dict(scenario=kind, t_star=t)
        for k, r in summarise(days, t).items():
            det, thr = k.rsplit("_", 1)
            rows.append(dict(key, detector=det, threshold=thr, **r))
        for det, r in ev.common_delays({d: days[f"{d}_cal"] for d in DETS}, t).items():
            common.append(dict(key, detector=det, **r))
    return pd.DataFrame(rows), pd.DataFrame(common)


def checks(null, B):
    out = []
    for k, d in null.items():
        det, thr = k.rsplit("_", 1)
        if det in ("theirs", "sep") and thr == "ref":      # their 1,000-day thresholds / sep's: no ARL guarantee
            continue
        x = np.where(np.isfinite(d), d, fv.CAL_T)
        arl, se, cens = x.mean(), x.std(ddof=1) / np.sqrt(B), float(np.mean(~np.isfinite(d)))
        if thr == "cal":                     # two independent estimates of one ARL (calibration, fresh): SE x sqrt 2
            out.append((f"{det}: ARL0 at the calibrated threshold within 3 SE of {ARL0:,} (SE of a difference)",
                        f"{arl:,.0f} (SE {se:,.0f}, z = {(arl - ARL0) / (np.sqrt(2) * se):+.2f}, censored {cens:.2%})",
                        bool(abs(arl - ARL0) < 3 * np.sqrt(2) * se)))
        else:
            out.append((f"{det}: guaranteed gamma = {ARL0:,} gives ARL0 >= {ARL0:,}",
                        f"{arl:,.0f} (SE {se:,.0f}, censored {cens:.2%})", bool(arl > ARL0 - 3 * se)))
        lim = 0.005 if thr == "cal" else 0.01            # censoring only lowers the ARL estimate (conservative)
        out.append((f"{det} ({thr}): censoring below {lim:.1%}", f"{cens:.2%}", cens < lim))
    return out


def plot_delay(tab, f):
    sub = tab[(tab.threshold == "cal") & (tab.scenario.isin(list(RATES)))]
    fig, axes = plt.subplots(1, len(BREAK_T), figsize=(10, 3.9), sharey=True)
    x = {k: v[0] for k, v in RATES.items()}
    for ax, t in zip(axes, BREAK_T):
        for det in DETS:
            s = sub[(sub.detector == det) & (sub.t_star == t)].copy()
            s["x"] = s.scenario.map(x)
            s = s.sort_values("x")
            ax.plot(s.x, s.delay_median, lw=2, ms=7, mfc="white", label=LABEL[det], **STYLE[det])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(list(x.values()), [f"×{v:g}" for v in x.values()])
        ax.minorticks_off()
        ax.set_xlabel("sector-miss rate after the break (×5%)")
        ax.set_title(f"break on day {t:,}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("median days from break to alarm")
    ticks = [100, 200, 500, 1000, 2000, 5000]
    axes[0].set_yticks(ticks, [f"{v:,}" for v in ticks])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f, dpi=150)
    plt.close(fig)


def plot_false_alarms(null, f):
    days = np.arange(1, 20_001)
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ref = np.sort(null["theirs_ref"])
    ax.plot(days, np.searchsorted(ref, days, side="right") / ref.size, color="#6b6b6b", lw=2, ls="--",
            label="theirs, 1,000-day thresholds kept")
    for det in DETS:                             # calibrated to the same ARL0, so these curves nearly coincide
        d = np.sort(null[f"{det}_cal"])
        ax.plot(days, np.searchsorted(d, days, side="right") / d.size, color=STYLE[det]["color"],
                lw=5 if det == "theirs" else 1.6, alpha=0.45 if det == "theirs" else 1,
                label=f"{LABEL[det]}, ARL0 = {ARL0:,}")
    ax.axvline(1000, color="black", lw=0.8, ls=":")
    ax.set_xlabel("day")
    ax.set_ylabel("share of no-break paths with a false alarm")
    ax.set_xlim(0, 20_000)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--B", type=int, default=fv.CAL_B)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--frozen", action="store_true", help="the frozen detector set (outputs tagged _frozen)")
    a = ap.parse_args()
    global DETS, TAG
    if a.frozen:
        DETS, TAG = fv.FROZEN, "_frozen"
    cal = fv.calibrate_arl(names=DETS, B=a.B)
    thr = thresholds(cal)
    print("thresholds for ARL0 = 10,000 (their s scales both of their thresholds; ours is gamma):")
    print(cal[["detector", "threshold", "se", "censored_near"]].to_string(index=False))
    null = fresh_null(cal, a.B, a.force and not a.plot_only)
    if not a.plot_only:
        with ProcessPoolExecutor(a.jobs) as ex:
            list(ex.map(compute, [(kind, t, a.M, thr, a.force, TAG) for kind, t in GRID]))
    tab, common = analyse(a.M)
    stem = paths.DERIVED / f"exp14_M{a.M}_s{SEED}{TAG}"
    tab.to_csv(f"{stem}_summary.csv", index=False)
    common.to_csv(f"{stem}_common.csv", index=False)
    order = [k for k in (*RATES, "cluster")]
    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.float_format", "{:,.3f}".format):
        for thr_kind, title in (("cal", "every detector at ARL0 = 10,000"),
                                ("ref", "theirs at its 1,000-day thresholds; ours at the guaranteed gamma = 10,000")):
            s = tab[tab.threshold == thr_kind]
            for col, name in (("delay_median", "median delay (days; undetected counted as never)"),
                              ("false_alarm", "false alarm before the break"),
                              ("undetected", f"not detected within {CAP:,} days")):
                print(f"\n=== {name}: {title} ===")
                print(s.pivot_table(index=["scenario", "t_star"], columns="detector", values=col)
                      .reindex(order, level=0)[list(DETS)].to_string())
        print("\n=== median delay on paths every detector catches after the break (ARL0 = 10,000) ===")
        print(common.pivot_table(index=["scenario", "t_star"], columns="detector", values="delay_median")
              .reindex(order, level=0)[list(DETS)].to_string())
        print("\n=== share of those paths where the detector fires before theirs ===")
        print(common.pivot_table(index=["scenario", "t_star"], columns="detector", values="first_vs_ref")
              .reindex(order, level=0)[list(DETS[1:])].to_string())
    print("\n=== checks (fresh null paths, seed 22) ===")
    for name, val, ok in checks(null, a.B):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {val}")
    plot_delay(tab, paths.FIGURES / f"exp14_delay_M{a.M}{TAG}.png")
    plot_false_alarms(null, paths.FIGURES / f"exp14_false_alarms{TAG}.png")
    print(f"\nwrote {stem.relative_to(paths.ROOT)}_{{summary,common}}.csv, figures/exp14_delay_M{a.M}.png, "
          "figures/exp14_false_alarms.png")


if __name__ == "__main__":
    main()
