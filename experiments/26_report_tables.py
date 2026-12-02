"""Experiment 26: the report's tables, written from the result files (report/tables/*.tex), so no number is copied by
hand. main.tex pulls each table body in with \\input.

  tab_paper.tex  Table 1: the paper's break (exp 19), detection after the break and median delay on common paths
  tab_map.tex    Table 2: scorecard at t* = 400, level 0.95 (exp 19)
  tab_banks.tex  Table 3: five banks (exp 21)
  tab_estim.tex  estimated parameters (exp 23): no-break false alarms and detection

Usage: python experiments/26_report_tables.py
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from src import evaluation as ev, paths, power_sims

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

OUT = paths.ROOT / "report" / "tables"
LV = 0.95
S19 = pd.read_csv(paths.DERIVED / "exp19" / "summary.csv")


def f1(x, M=2000):
    """Percent with one decimal, rounded half-up from the exact path count (x is a share of M paths)."""
    from decimal import ROUND_HALF_UP, Decimal
    M = int(M)
    k = int(round(float(x) * M))
    return str((Decimal(k) * 100 / Decimal(M)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def d0(x):
    """Days, rounded half-up (medians can end in .5), with a thousands separator."""
    from decimal import ROUND_HALF_UP, Decimal
    return f"{int(Decimal(str(float(x))).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"


def bold_max(vals, fmt=f1, skip=()):
    """Format a row, bolding the largest value among the e-detector columns (indices not in skip)."""
    cand = [v for i, v in enumerate(vals) if i not in skip]
    m = max(cand)
    return [(f"\\textbf{{{fmt(v)}}}" if i not in skip and np.isclose(v, m) else fmt(v)) for i, v in enumerate(vals)]


# =========================================================================== Table 1: the paper's break
def tab_paper():
    dets = ("theirs", "rate23", "sep", "all3")
    rows = [("$t^*=0$", 0, 0.85), ("$t^*=400$", 400, 0.85), ("$t^*=700$", 700, 0.85), ("$t^*=850$", 850, 0.85), ("$t^*=950$", 950, 0.85),
            ("$t^*=0$, $\\beta_{\\text{post}}=0.75$", 0, 0.75)]
    lines = []
    for label, t, bp in rows:
        days = b.load_days(power_sims.name(1, LV, t, bp, 2000, 2026), False)
        after = [float(np.mean(np.isfinite(days[d]) & (days[d] > t))) for d in dets]
        c = ev.common_delays({d: days[d] for d in dets}, t)
        dl = [d0(c[d]['delay_median']) for d in dets]
        lines.append(f"{label} & " + " & ".join(bold_max(after, skip=(0,))) + " & " + " & ".join(dl) + "\\\\")
    nb = S19[np.isclose(S19.level, LV) & (S19.family == "no_break") & (S19.t_star == 1000)].set_index("detector")
    lines.append("No break (false alarms) & " + " & ".join(f1(nb.loc[d, "any_alarm"], nb.loc[d, "M"]) for d in dets)
                 + " & & & & \\\\")
    return "\n".join(lines) + "\n"


# =========================================================================== Table 2: scorecard
MAP_ROWS = [("Risk understated by 10\\%", "rate", "understated", 0.9), ("Risk understated by 20\\%", "rate", "understated", 0.8),
            ("VaR only understated by 15\\%", "rate", "var_only", 0.85),
            ("Spillover: bank losses $1.5\\times$ on stress days", "joint only", "spillover", 1.5),
            ("Bank ignores the link ($\\hat\\rho=0$)", "joint only", "link", 0.0),
            ("Market--bank link strengthens only", "joint only", "contagion", 0.9),
            ("Calm/turbulent regimes, $\\times10$", "timing", "regime_u1", 10.0),
            ("Misses in bursts (25\\% in a burst)", "timing", "z_cluster", 0.25),
            ("Longer volatility spells ($\\alpha+\\beta=0.98$)", "timing", "spells", 0.98),
            ("Sharper reactions ($\\alpha=0.4$)", "timing", "sharper", 0.4),
            ("Static (historical-simulation) VaR", "timing", "slow", 0.0),
            ("Gaussian model in a $t_5$ market", "mixed", "tails", np.inf)]
BEST_FROM = {"rate23": "rate", "selfmix": "self-exc.", "sep": "separate"}   # the single bets defined in the report


def classify(x):
    return "not detectable" if x <= 0.15 else "weak" if x <= 0.35 else "detectable" if x <= 0.75 else "reliable"


def tab_map(t=400):
    g = S19[np.isclose(S19.level, LV) & (S19.t_star == t)]
    lines = []
    for label, kind, fam, s in MAP_ROWS:
        v = g[(g.family == fam) & np.isclose(g.strength, s)].set_index("detector").after
        best = max(BEST_FROM, key=lambda d: v[d])
        lines.append(f"{label} & {kind} & {f1(v['theirs'])} & {f1(v['all3'])} & {f1(v['sep'])} & "
                     f"{f1(v[best])} {BEST_FROM[best]} ({classify(v[best])})\\\\")
    return "\n".join(lines) + "\n"


# =========================================================================== Table 3: five banks
def tab_banks():
    t = pd.read_csv(paths.DERIVED / "exp21" / "summary.csv")
    g = t[np.isclose(t.level, LV)]
    dets = ("theirs", "struct_alg1", "struct_ville")
    rows = [("No break (false alarms)", "no_break", 0.0, 1000), ("Paper's break in every bank, $t^*=850$", "paper", 0.0, 850),
            ("Spillover $\\kappa=1.5$ in every bank, $t^*=400$", "spill_all", 1.5, 400),
            ("Spillover $\\kappa=1.5$ in bank 1 only, $t^*=400$", "spill_one", 1.5, 400),
            ("Spillover $\\kappa=2$ in bank 1 only, $t^*=400$", "spill_one", 2.0, 400)]
    lines = []
    for label, sc, k, ts in rows:
        h = g[(g.scenario == sc) & np.isclose(g.kappa, k) & (g.t_star == ts)].set_index("detector")
        v = [h.loc[d, "any_alarm" if sc == "no_break" else "after"] for d in dets]
        Ms = [h.loc[d, "M"] for d in dets]
        cells = [f1(x, m_) for x, m_ in zip(v, Ms)] if sc == "no_break" else bold_max(v, skip=(0, 2))
        lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    return "\n".join(lines) + "\n"


# =========================================================================== estimated parameters
def tab_estim():
    g = S19[np.isclose(S19.level, LV)]
    dets = ("theirs", "rate23", "sep", "all3", "all3_ville")
    lines = []
    for fam, label in (("true_null", "true parameters"),):
        h = g[g.family == fam]
        v = [h[h.detector == d].any_alarm.agg(["min", "max"]) for d in dets]
        lines.append(f"{label} (control) & " + " & ".join(f"{f1(a)}--{f1(c)}" for a, c in v) + "\\\\")
    for e in (2500, 1000, 500):
        h = g[(g.family == "est_null") & np.isclose(g.strength, e)].set_index("detector")
        lines.append(f"estimated on {e:,} days & " + " & ".join(f1(h.loc[d, "any_alarm"]) for d in dets) + "\\\\")
    lines.append("\\midrule")
    for e in (2500, 1000, 500):
        h = g[(g.family == "est_break") & np.isclose(g.strength, e) & (g.t_star == 850)].set_index("detector")
        lines.append(f"paper's break, $t^*=850$, {e:,} days & " + " & ".join(f1(h.loc[d, "after"]) for d in dets) + "\\\\")
    return "\n".join(lines) + "\n"


# =========================================================================== no end date (exp 14 rerun on the frozen set)
def tab_ned(t=500):
    fz = pd.read_csv(paths.DERIVED / "exp14_M1000_s2026_frozen_summary.csv")
    old = paths.DERIVED / "exp14_M1000_s2026_summary.csv"                # Sahil's 12-bet run, reproduced here
    sa = pd.read_csv(old) if old.exists() else None
    dets = ("theirs", "rate23", "all3", "selfmix")
    rows = [("paper", "paper's size ($\\times2.22$)"), ("medium", "medium ($\\times1.65$)"), ("small", "small ($\\times1.27$)"),
            ("tiny", "tiny ($\\times1.15$)"), ("cluster", "bursts, rate unchanged")]
    lines = []
    for sc, label in rows:
        g = fz[(fz.scenario == sc) & (fz.t_star == t) & (fz.threshold == "cal")].set_index("detector").delay_median
        v = [g[d] for d in dets]
        best = min(v[1:])
        cells = [d0(v[0])] + [(f"\\textbf{{{d0(x)}}}" if np.isclose(x, best) else d0(x)) for x in v[1:]]
        if sa is not None:
            h = sa[(sa.scenario == sc) & (sa.t_star == t) & (sa.threshold == "cal")].set_index("detector").delay_median
            cells.append(d0(h["rate"]))
        lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    return "\n".join(lines) + "\n"


# =========================================================================== ablation (exp 20): from theirs to ours
ABL_STEPS = [("theirs", "DH's detector (window statistic)"),
             ("sep_fix250_d250", "1. Bet instead, same 250-day window"),
             ("sep_w250_d250", "2. + start a new bettor every day"),
             ("sep_full_d250", "3. + remember everything (no window)"),
             ("sep_full_d1", "4. + alarms allowed before day 250"),
             ("joint23_full_d1", "5. + one bettor for both kinds of miss")]
ABL_COLS = [("paper", 0.85, 850), ("understated", 0.85, 400), ("spillover", 1.75, 400), ("link", 0.0, 400)]


def tab_ablation():
    a = pd.read_csv(paths.DERIVED / "exp20" / "summary.csv")
    vals = {}
    for fam, s, t in ABL_COLS:
        h = a[np.isclose(a.level, LV) & (a.family == fam) & np.isclose(a.strength, s) & (a.t_star == t)].set_index("variant")
        vals[fam] = [100 * h.loc[v, "after"] for v, _ in ABL_STEPS]
    lines = []
    for k, (_, label) in enumerate(ABL_STEPS):
        cells = []
        for fam, _, _ in ABL_COLS:
            v, prev = round(vals[fam][k]), round(vals[fam][k - 1])     # differences of the shown (rounded) values
            d = v - prev
            cells.append(f"{v}" if k == 0 else f"{v} ({'+' if d > 0 else ''}{d})")
        lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_paper", tab_paper), ("tab_map", tab_map), ("tab_banks", tab_banks), ("tab_estim", tab_estim), ("tab_ned", tab_ned), ("tab_ablation", tab_ablation)):
        (OUT / f"{name}.tex").write_text(fn())
        print(f"== {name}.tex\n{(OUT / f'{name}.tex').read_text()}")


if __name__ == "__main__":
    main()
