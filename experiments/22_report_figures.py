"""Experiment 22: figures for the report (docs/img/report/, PNG and PDF).

  fig1  "Two detectors, one path": one paper-break path (level 0.95, beta_post 0.85, t* = 400). Top: the daily bands
        (sector miss, joint miss). Middle: their two window statistics (VaR and CoVaR detector), each divided by its
        threshold, so either crossing 1 is their alarm. Bottom: our log-wealth (rate mixture, 23 bets) with the
        calibrated and the guaranteed threshold. The path is chosen by rule, not by eye: among the paths both
        detectors catch after the break, the one whose delay difference (theirs - ours) is closest to the median
        difference.

Usage: python experiments/22_report_figures.py [--fig 1]
"""
from __future__ import annotations

import argparse
import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data, edetectors as ed, monitoring, null_sims, oracle, paths, power_sims, sims_io

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

OUT = paths.ROOT / "docs" / "img" / "report"
N, M_WIN = 1000, 250
INK, INK2, GRID, SHADE = "#0b0b0b", "#52514e", "#e6e6e3", "#f3f1ec"
C_THEIRS, C_THEIRS2, C_OURS = "#6b6b6b", "#a8a8a3", "#257de0"
C_SECTOR, C_JOINT = "#9a9a96", "#f47230"


def _style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a96")
    ax.tick_params(colors=INK2, labelsize=8)


def fig1(lv=0.95, t=400, bp=0.85):
    name = power_sims.name(1, lv, t, bp, 2000, 2026)
    a, _ = sims_io.load_sim(name)
    days = b.load_days(name, False)
    d0, d1 = days["theirs"], days["rate23"]
    both = np.isfinite(d0) & np.isfinite(d1) & (d0 > t) & (d1 > t)
    diff = d0 - d1
    med = np.median(diff[both])
    i = int(np.flatnonzero(both)[np.argmin(np.abs(diff[both] - med))])
    I_VaR, I_CoVaR = a["I_VaR"][i], a["I_CoVaR"][i, 0]
    Z = ed.categories(I_VaR, I_CoVaR)
    p = oracle.p_null(lv)
    M = ed.learned_path("rate23", Z[None], p)[0]
    cal = pd.read_csv(paths.DERIVED / "exp19" / "gamma_B20000_s11.csv")
    g_hat = b.gamma_of(cal, "rate23", lv)
    row = null_sims.cv_rows(data.load_crit_values(), 1, lv)[0]
    stat, thr = monitoring.covar_paths(I_VaR[None], I_CoVaR[None, None], row, M_WIN)
    stat = stat[0] / thr                                           # [T - m + 1, 2]: VaR, CoVaR detector / threshold
    x_stat = np.arange(M_WIN, N + 1)
    day = np.arange(1, N + 1)
    assert int(d0[i]) == M_WIN - 1 + int(np.argmax((stat > 1).any(1))) + 1
    assert int(d1[i]) == int(np.argmax(M >= g_hat)) + 1

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[0.6, 1.2, 1.2]))
    for ax in axes:
        ax.axvspan(t, N, color=SHADE, zorder=0, lw=0)
        _style(ax)
    ax = axes[0]
    s1, s2 = day[Z == 1], day[Z == 2]
    ax.vlines(s1, 0, 0.6, color=C_SECTOR, lw=0.9, label="sector VaR miss")
    ax.vlines(s2, 0, 1.0, color=C_JOINT, lw=1.4, label="joint miss (sector and bank)")
    ax.set_yticks([])
    ax.set_ylim(0, 1.15)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2, bbox_to_anchor=(0, 1.32))
    ax.text(t + 8, 1.02, f"break at day {t}", fontsize=7.5, color=INK2, va="bottom")

    ax = axes[1]
    ax.plot(x_stat, stat[:, 0], color=C_THEIRS, lw=1.4, label="their VaR detector")
    ax.plot(x_stat, stat[:, 1], color=C_THEIRS2, lw=1.4, ls="--", label="their CoVaR detector")
    ax.axhline(1, color=INK, lw=0.9)
    ax.text(N - 5, 1.03, "threshold", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.axvline(d0[i], color=C_THEIRS, lw=1.1, ls=":")
    ax.text(d0[i] + 6, ax.get_ylim()[1] * 0.92, f"their alarm\nday {int(d0[i])}", fontsize=7.5, color=INK2, va="top")
    ax.set_ylabel("window statistic\n÷ threshold", fontsize=8, color=INK2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.text(M_WIN + 5, ax.get_ylim()[0] + 0.05, "first possible alarm: day 250", fontsize=7, color=INK2, va="bottom")

    ax = axes[2]
    TOP = 7.0
    ax.plot(day, np.log10(day), color=C_THEIRS2, lw=1.0, ls="--", label="expected wealth with no break (= day)")
    ax.plot(day, np.log10(M), color=C_OURS, lw=1.6, label="our wealth (rate mixture)")   # runs off the top
    ax.axhline(np.log10(g_hat), color=INK, lw=0.9)
    ax.axhline(4, color=INK, lw=0.9, ls=":")
    ax.text(N - 5, np.log10(g_hat) - 0.08, f"calibrated γ̂ = {g_hat:,.0f}", fontsize=7.5, color=INK2, ha="right",
            va="top")
    ax.text(N - 5, 4.08, "guaranteed γ = 10,000", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.axvline(d1[i], color=C_OURS, lw=1.1, ls=":")
    ax.text(d1[i] - 6, 5.2, f"our alarm\nday {int(d1[i])}", fontsize=7.5, color=C_OURS, ha="right", va="bottom")
    if np.log10(M).max() > TOP:
        x_top = int(np.argmax(np.log10(M) >= TOP)) + 1
        ax.annotate(f"keeps growing: $10^{{{np.log10(M).max():.0f}}}$ by day {N}", xy=(x_top, TOP),
                    xytext=(x_top + 20, TOP - 0.6),
                    fontsize=7.5, color=C_OURS, va="top", arrowprops=dict(arrowstyle="-", color=C_OURS, lw=0.8))
    ax.set_ylabel("log₁₀ wealth", fontsize=8, color=INK2)
    ax.set_xlabel("day", fontsize=8.5, color=INK2)
    ax.set_xlim(0, N)
    ax.set_ylim(0, TOP + 0.2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    fig.tight_layout(h_pad=0.6)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_two_detectors.{ext}", dpi=200)
    plt.close(fig)
    print(f"fig1: path {i}, their alarm day {int(d0[i])}, ours {int(d1[i])} (median difference {med:.0f} days)")


# =========================================================================== fig2: what can be detected
FIG2_PANELS = [("understated", "Understated risk", "rate: VaR and CoVaR × u", "VaR and CoVaR × u"),
               ("spillover", "Bank losses spill over", "joint misses only", "bank loss × κ on stress days"),
               ("link", "Model ignores the systemic link", "joint misses only", "bank's mean correlation ρ̂"),
               ("regime_u1", "Calm / turbulent regimes", "timing only (rates nominal)", "turbulent variance ×"),
               ("z_cluster", "Misses come in bursts", "timing only (rate nominal)", "miss probability in a burst"),
               ("tails", "Thin-tailed (Gaussian) model", "mixed directions", "bank's model")]
FIG2_DETS = ("theirs", "rate23", "selfmix", "allmix23", "sep")
FIG2_LABEL = dict(theirs="theirs (Joint)", rate23="rate mixture", selfmix="self-exciting", allmix23="rate + self-exc.",
                  sep="separate bettors")
FIG2_STYLE = dict(theirs=dict(color=C_THEIRS, marker="o"), rate23=dict(color="#257de0", marker="s"),
                  selfmix=dict(color="#00b894", marker="D"), allmix23=dict(color="#f2a600", marker="X"),
                  sep=dict(color="#ee7fac", marker="v"))
FIG2_NONE = dict(understated=1.0, spillover=1.0, link=0.5, regime_u1=1.0, z_cluster=0.05, tails=5.0)
FIG2_REV = dict(understated=True, link=True)


def _fig2_label(fam, s):
    if fam == "tails":
        return "Gaussian" if not np.isfinite(s) else f"t$_{{{s:g}}}$"
    if fam == "z_cluster":
        return f"{100 * s:.0f}%"
    return f"{s:g}"


def fig2(lv=0.95, t=400):
    tab = pd.read_csv(paths.DERIVED / "exp19" / "summary.csv")
    nb = tab[np.isclose(tab.level, lv) & (tab.family == "no_break") & (tab.t_star == 1000)].set_index("detector")
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9), sharey=True)
    for ax, (fam, title, kind, xl) in zip(axes.flat, FIG2_PANELS):
        g = tab[np.isclose(tab.level, lv) & (tab.family == fam) & (tab.t_star == t)]
        xs = sorted(g.strength.unique(), reverse=FIG2_REV.get(fam, False))
        ax.axhspan(0, 0.15, color=SHADE, lw=0, zorder=0)
        for d in FIG2_DETS:
            o = g[g.detector == d].set_index("strength").after
            if d not in nb.index or len(o) < len(xs):
                continue                                           # not computed yet
            y = [nb.loc[d, "any_alarm"]] + [o.loc[x] for x in xs]
            ax.plot(range(len(xs) + 1), 100 * np.array(y), lw=1.6, ms=4.5, mfc="white", mew=1.3, label=FIG2_LABEL[d],
                    **FIG2_STYLE[d])
        ax.set_xticks(range(len(xs) + 1), ["none"] + [_fig2_label(fam, x) for x in xs])
        ax.set_title(f"{title}\n", fontsize=8.5, color=INK, loc="left", pad=2)
        ax.text(0, 1.0, kind, transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
        ax.set_xlabel(xl, fontsize=7.5, color=INK2)
        ax.set_ylim(0, 102)
        _style(ax)
        ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("detected after the break (%)", fontsize=7.5, color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2, w_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_detectability.{ext}", dpi=200)
    plt.close(fig)
    print("fig2: detectors drawn:", l)


# =========================================================================== fig3: what drives the gain
FIG3_STEPS = [("theirs", "theirs"), ("sep_fix250_d250", "bet, fixed\n250-day window"),
              ("sep_w250_d250", "+ restarts"), ("sep_full_d250", "+ full\nmemory"), ("sep_full_d1", "+ alarms\nfrom day 1"),
              ("joint23_full_d1", "+ pooled\nbands")]
FIG3_ROWS = [("paper", 0.85, 850, "paper's break, t* = 850", "#257de0"),
             ("understated", 0.85, 400, "risk understated 15%, t* = 400", "#f47230"),
             ("spillover", 1.75, 400, "spillover ×1.75 (joint only), t* = 400", "#00b894"),
             ("link", 0.0, 400, "ignores the link (joint only), t* = 400", "#f2a600")]


def fig3(lv=0.95):
    a = pd.read_csv(paths.DERIVED / "exp20" / "summary.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(len(FIG3_STEPS))
    for fam, s, t, label, col in FIG3_ROWS:
        h = a[np.isclose(a.level, lv) & (a.family == fam) & np.isclose(a.strength, s) & (a.t_star == t)].set_index("variant")
        y = [100 * h.loc[v, "after"] for v, _ in FIG3_STEPS]
        ax.plot(x, y, color=col, lw=1.8, marker="o", ms=5, mfc="white", mew=1.4, label=label)
        ax.text(x[-1] + 0.12, y[-1], f"{y[-1]:.0f}", fontsize=7.5, color=INK2, va="center")
        ax.text(x[0] - 0.12, y[0], f"{y[0]:.0f}", fontsize=7.5, color=INK2, va="center", ha="right")
    ax.set_xticks(x, [l for _, l in FIG3_STEPS], fontsize=7.5)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylabel("detected after the break (%)", fontsize=8, color=INK2)
    ax.axvspan(0.5, 4.5, color=SHADE, lw=0, zorder=0)
    ax.text(2.5, 2, "betting, in their structure (one detector on market misses, one on joint misses)", fontsize=7, color=INK2,
            ha="center")
    ax.set_ylim(0, 100)
    _style(ax)
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=2, bbox_to_anchor=(0, 1.22))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_ablation.{ext}", dpi=200)
    plt.close(fig)
    print("fig3 written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="1")
    a = ap.parse_args()
    if "1" in a.fig:
        fig1()
    if "2" in a.fig:
        fig2()
    if "3" in a.fig:
        fig3()


if __name__ == "__main__":
    main()
