"""Extension 3: a clustering-only break. Misses stay at their correct average rate but come in bursts.

Z_t is simulated directly (src/zbreaks.clustered_Z). It is iid p before t*, then follows a hidden calm/turbulent Markov
chain with the SAME stationary miss rate (5%) and joint share (5%), so only the timing of misses changes. The same
seed is used for every scenario, giving common random numbers: identical pre-break days across t* and pi_turb.

Detectors (alpha = beta = 0.95, K = 1):
  theirs   their Joint detector with their stored thresholds, on I_VaR = 1{Z >= 1}, I_CoVaR = 1{Z = 2}; it can
           alarm from day m = 250;
  learned  rate, plugin, cluster, selfmix, allmix at the calibrated gamma_hat (12a), alarming from day 1; the six
           single self-exciting plug-ins (self0..self5) for the sensitivity table.
Power is reported both ways: any alarm by day 1000 (the paper's definition) and alarms after the break only.
Delays are compared on the paths every headline detector catches after the break, so the differences add up.

Usage: python experiments/13_cluster_break.py [--M 2000] [--jobs 3] [--force] [--plot-only]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data, ecalibrate as ec, edetectors as ed, evaluation as ev, null_sims, oracle, paths, power_sims, \
    sims_io, zbreaks

N, M_WIN, IOTA, SEED, LEVEL = 1000, 250, 0.1, 2026, 0.95
PI_TURB = (0.15, 0.25, 0.40)                       # miss probability on turbulent days (calm days adjust)
BREAK_T = (0, 400, 800)
GRID = [(t, pt) for pt in PI_TURB for t in BREAK_T] + [(N, PI_TURB[1])]     # last row: no break
HEAD = ("theirs", "rate", "plugin", "cluster", "selfmix", "allmix")
WINDOW = "day1"
LABEL = dict(theirs="theirs (Joint)", rate="rate mixture", plugin="plug-in", cluster="cluster (old)",
             selfmix="self-exciting mix", allmix="rate + self-exciting")
STYLE = dict(theirs=dict(color="#6b6b6b", marker="o"), rate=dict(color="#2a78d6", marker="s"),
             plugin=dict(color="#eb6834", marker="^"), cluster=dict(color="#1baf7a", marker="D"),
             selfmix=dict(color="#e87ba4", marker="P"), allmix=dict(color="#008300", marker="X"))


def scenario_name(t, pt):
    return f"t{t}_pt{round(pt * 100):03d}"


def cache_path(t, pt, M):
    return paths.DERIVED / "exp13" / f"days_{scenario_name(t, pt)}_a{LEVEL:g}_M{M}_s{SEED}.npz"


def their_days(Z):
    """Alarm day of their Joint detector (m - 1 + run length; inf = no alarm), K = 1, their stored thresholds."""
    ind = dict(I_VaR=(Z >= 1).astype(np.int8), I_CoVaR=(Z == 2).astype(np.int8)[:, None, :])
    return M_WIN - 1 + null_sims.run_lengths(ind, data.load_crit_values(), 1, LEVEL)["rl_covar"][:, -1]


def calibration():
    return pd.concat([ec.calibrate(), ec.calibrate(names=ed.SELF_SINGLES)])


def compute(args):
    t, pt, M, force = args
    f = cache_path(t, pt, M)
    if f.exists() and not force:
        return
    Z = zbreaks.clustered_Z(M, N, t, pt, LEVEL, SEED)
    p, cal = oracle.p_null(LEVEL), calibration()
    days = dict(theirs=their_days(Z))
    for name in HEAD[1:] + ed.SELF_SINGLES:
        g = ec.lookup(cal, name, LEVEL, WINDOW)
        days[name] = ed.alarms(ed.learned_path(name, Z, p), g, {WINDOW: ed.WINDOWS[WINDOW]})[WINDOW]
    post_rate = (Z[:, t:] >= 1).mean(1) if t < N else np.full(M, np.nan)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **days, _post_miss_rate=post_rate)


def load(t, pt, M):
    with np.load(cache_path(t, pt, M)) as z:
        return {k: z[k] for k in z.files if not k.startswith("_")}, z["_post_miss_rate"]


def analyse(M):
    rows, delays = [], []
    for t, pt in GRID:
        days, _ = load(t, pt, M)
        key = dict(scenario=scenario_name(t, pt), t_star=t, pi_turb=pt if t < N else np.nan)
        for det, d in days.items():
            rows.append(dict(key, detector=det, **ev.summarise(d, t, M)))
        if t < N:
            for det, r in ev.common_delays({k: days[k] for k in HEAD}, t).items():
                delays.append(dict(key, detector=det, **r))
    return pd.DataFrame(rows), pd.DataFrame(delays)


def checks(tab, M):
    out = []
    se = np.sqrt(IOTA * (1 - IOTA) / M)
    nul = tab[tab.t_star == N].set_index("detector").rejection
    out.append(("false alarms with no break within 3 SE of 10% (every detector)",
                ", ".join(f"{k} {v:.3f}" for k, v in nul.items()), bool((np.abs(nul - IOTA) < 3 * se).all())))
    for t, pt in GRID:
        if t == N:
            continue
        _, r = load(t, pt, M)
        z = (r.mean() - (1 - LEVEL)) / (r.std(ddof=1) / np.sqrt(M))
        out.append((f"post-break miss rate = 5% ({scenario_name(t, pt)})", f"{r.mean():.4f} (z = {z:+.2f})",
                    bool(abs(z) < 3)))
    a, _ = sims_io.load_sim(power_sims.name(1, LEVEL, 400, 0.85, 2000, SEED))
    Z = ed.categories(a["I_VaR"], a["I_CoVaR"][:, 0])
    out.append(("their run lengths reproduced on saved Exp 12 indicators", "t400_b085",
                bool(np.array_equal(their_days(Z), M_WIN - 1 + a["rl_covar"][:, -1]))))
    return out


def plot_power(tab, f):
    fig, axes = plt.subplots(1, len(PI_TURB), figsize=(12, 3.8), sharey=True)
    for ax, pt in zip(axes, PI_TURB):
        sub = tab[(tab.pi_turb == pt)]
        for det in HEAD:
            s = sub[sub.detector == det].sort_values("t_star")
            ax.plot(s.t_star, s.share_detected, lw=2, ms=7, mfc="white", label=LABEL[det], **STYLE[det])
        ax.set_title(f"turbulent-day miss prob. {pt:.0%} (average stays 5%)", fontsize=9.5)
        ax.set_xlabel("break day t*")
        ax.set_xticks(BREAK_T)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("power (caught after the break)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        calibration()                                              # make sure the caches exist before forking
        with ProcessPoolExecutor(a.jobs) as ex:
            list(ex.map(compute, [(t, pt, a.M, a.force) for t, pt in GRID]))
    tab, dl = analyse(a.M)
    stem = paths.DERIVED / f"exp13_M{a.M}_s{SEED}"
    tab.to_csv(f"{stem}_summary.csv", index=False)
    dl.to_csv(f"{stem}_delays.csv", index=False)
    fmt = {"display.width": 220, "display.max_rows": 500, "display.float_format": "{:.3f}".format}
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        h = tab[tab.detector.isin(HEAD)]
        for col, title in (("share_detected", "power: alarm AFTER the break"),
                           ("rejection", "power: ANY alarm by day 1000 (the paper's definition)"),
                           ("prebreak_share", "false alarms before the break")):
            print(f"\n=== {title} ===")
            print(h.pivot_table(index=["pi_turb", "t_star"], columns="detector", values=col, dropna=False)
                  [list(HEAD)].to_string())
        print("\n=== median delay (days) on paths every detector catches after the break ===")
        print(dl.pivot_table(index=["pi_turb", "t_star"], columns="detector", values="delay_median")[list(HEAD)]
              .to_string())
        print("\n=== share of those paths where the detector fires before theirs ===")
        print(dl.pivot_table(index=["pi_turb", "t_star"], columns="detector", values="first_vs_ref")[list(HEAD[1:])]
              .to_string())
        print("\n=== sensitivity: power after the break, each self-exciting plug-in alone (delta, lam) ===")
        s = tab[tab.detector.isin(ed.SELF_SINGLES + ("selfmix",))].copy()
        s["detector"] = s.detector.map(lambda n: n if n == "selfmix" else
                                       "d{}_l{}".format(*ed.SELF_GRID[ed.SELF_SINGLES.index(n)]))
        print(s.pivot_table(index=["pi_turb", "t_star"], columns="detector", values="share_detected").to_string())
    print("\n=== checks ===")
    for name, val, ok in checks(tab, a.M):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {val}")
    plot_power(tab, paths.FIGURES / f"exp13_power_M{a.M}.png")
    print(f"\nwrote {stem.relative_to(paths.ROOT)}_{{summary,delays}}.csv and figures/exp13_power_M{a.M}.png")


if __name__ == "__main__":
    main()
