"""Experiment 19b: scenario map and dose-response from the exp 19 benchmark (data/derived/exp19/summary.csv).

Outputs (level 0.95 headline, 0.90 as well):
  scenario_map_a{lv}_t{t}.md   one row per scenario x strength: the screen's prediction (oracle evidence, nats per
                               1000 days, and verdict, SCENARIOS.md) next to every detector's after-break detection,
                               and on the paths all detectors catch: rate + self-exc. days sooner than theirs and
                               share firing first
  wins.csv / wins.md           per e-detector: path sets where its after-break detection is significantly above /
                               not different from / below theirs (McNemar on the paired after-break indicators,
                               p < 0.05), over every break path set (all families, t*, levels)
  figures/exp19_dose_a{lv}.png detection after the break vs break strength, one panel per failure type
                               (t* = 400; the paper's break-size panel is at t* = 0, the only break day of its grid);
                               the "none" point is the no-break false-alarm rate

Usage: python experiments/19b_scenario_map.py
"""
from __future__ import annotations

import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import evaluation as ev, paths

_spec = importlib.util.spec_from_file_location("exp19", paths.ROOT / "experiments" / "19_benchmark.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

OUT, LEVELS, IOTA = b.OUT, b.LEVELS, b.IOTA
SHOW = ("theirs", "rate23", "plugin", "selfmix", "allmix23", "sep")   # figure and main tables (rate bets: 23-bet grid)
TABLE = SHOW + ("all3", "rate", "allmix")                          # + the combined detector, the 12-bet versions
LABEL = dict(theirs="theirs (Joint)", rate23="rate mixture", plugin="plug-in", cluster="cluster", combined="combined",
             selfmix="self-exciting", allmix23="rate + self-exc.", rate="rate (12 bets)",
             allmix="rate (12) + self-exc.", sep="separate bettors", all3="combined")
STYLE = dict(theirs=dict(color="#6b6b6b", marker="o"), rate23=dict(color="#257de0", marker="s"),
             plugin=dict(color="#f47230", marker="^"), selfmix=dict(color="#00b894", marker="D"),
             allmix23=dict(color="#f2a600", marker="X"), sep=dict(color="#ee7fac", marker="v"))
HEAD = "allmix23"                                                  # the robust detector in the summary columns
T_STARS = (0, 400, 700, 800, 850, 950)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e6e3"

# family: (panel title, x label, strength meaning "no break", reverse x so that stronger is to the right)
FAMILY = {
    "paper": ("Persistence (paper's break)", "post-break GARCH/DCC β", 0.7, False),
    "sharper": ("Sharper reactions (exp 14)", "post-break GARCH α", 0.1, False),
    "spillover": ("Spillover (exp 16b)", "bank loss × κ on stress days", 1.0, False),
    "contagion": ("Correlation contagion (exp 16)", "post-break correlation", 0.5, False),
    "understated": ("Understated risk (exp 17)", "VaR and CoVaR × u", 1.0, True),
    "var_only": ("Understated VaR only (exp 17)", "VaR × u", 1.0, True),
    "link": ("Ignores the systemic link (exp 17)", "mean ρ̂", 0.5, True),
    "tails": ("Thin tails (exp 17)", "bank's ν (∞ = Gaussian)", 5.0, False),
    "regime_u1": ("Regimes, rates nominal (exp 15c)", "turbulent variance ×", 1.0, False),
    "regime_u0.95": ("Regimes + 5% shortfall (exp 15c)", "turbulent variance ×", 1.0, False),
    "regime_u0.9": ("Regimes + 10% shortfall (exp 15c)", "turbulent variance ×", 1.0, False),
    "regime_u0.85": ("Regimes + 15% shortfall (exp 15c)", "turbulent variance ×", 1.0, False),
    "regime_d50_u1": ("Regimes, 50-day spells (exp 15b)", "turbulent variance ×", 1.0, False),
    "regime_d20_u1": ("Regimes, 20-day spells (exp 15)", "turbulent variance ×", 1.0, False),
    "spells": ("Longer spells (exp 15)", "post-break α + β (α 0.15)", 0.8, False),
    "reactmem": ("Sharp and lasting shocks (exp 15)", "post-break α (α + β 0.98)", 0.1, False),
    "slow": ("Slow risk model (exp 15)", "bank's volatility model", -1.0, True),
    "regime_raw": ("Regimes, CoVaR not recalibrated (exp 15c)", "turbulent variance ×", 1.0, False),
    "z_cluster": ("Clustering only, simulated misses (Sahil)", "miss probability in a turbulent spell", 0.0, False),
    "z_rate": ("Rate break, simulated misses (Sahil)", "sector-miss rate ×", 1.0, False),
}
PANELS = ("paper", "sharper", "spillover", "understated", "var_only", "link", "tails", "regime_u1", "regime_u0.85",
          "regime_d50_u1", "spells", "slow", "regime_raw", "z_cluster", "z_rate")


def strength_label(fam, s):
    if fam == "tails":
        return "Gaussian" if not np.isfinite(s) else f"t{s:g}"
    if fam == "slow":
        return "correct" if s < 0 else "static" if s == 0 else f"EWMA {s:g}"
    return f"{s:g}"


# =========================================================================== the screen's prediction
def predictions() -> pd.DataFrame:
    """(family, strength, level) -> oracle nats per 1000 days and verdict, from the screen outputs."""
    D, rows = paths.DERIVED, []
    for r in pd.read_csv(D / "exp17_screen.csv").itertuples():
        rows.append((r.scenario, float(r.strength), r.level, r.oracle_nats, r.verdict))
    for r in pd.read_csv(D / "exp15c_screen.csv").itertuples():
        if r.market != "none":
            rows.append((f"regime_u{r.u:g}", float(r.k2), r.level, r.oracle_nats, r.verdict))
    for r in pd.read_csv(D / "exp16_spill_screen.csv").itertuples():
        rows.append(("spillover", float(r.kappa), r.level, r.oracle, r.verdict))
    for r in pd.read_csv(D / "exp16_budget.csv").dropna(subset=["rho_post"]).itertuples():
        rows.append(("contagion", float(r.rho_post), r.level, r.oracle_budget,
                     "too difficult" if r.oracle_budget < b_log_gamma() else "?"))
    ex15 = {"sharper_a0.40": ("sharper", 0.4), "spells_p0.95": ("spells", 0.95), "spells_p0.98": ("spells", 0.98),
            "react_mem_a0.25": ("reactmem", 0.25), "react_mem_a0.35": ("reactmem", 0.35),
            "slow_ewma0.97": ("slow", 0.97), "slow_ewma0.99": ("slow", 0.99), "slow_static": ("slow", 0.0),
            "regime_k3_d50": ("regime_d50_u1", 3.0), "regime_k5_d20": ("regime_d20_u1", 5.0)}
    for r in pd.read_csv(D / "exp15_screen.csv").itertuples():
        if r.key in ex15:
            rows.append((*ex15[r.key], r.level, r.oracle_nats, r.verdict))
    for r in pd.read_csv(D / "exp15b_regime.csv").itertuples():
        if r.variant == "joint" and r.dur == 50:
            rows.append(("regime_d50_u1", float(r.k2), r.level, r.oracle_nats, r.verdict))
    for lv, o in ((0.9, 33.9), (0.95, 33.4)):                    # SCENARIOS.md status table, exp 16 budget
        rows.append(("paper", 0.85, lv, o, "easy"))
    return pd.DataFrame(rows, columns=["family", "strength", "level", "oracle_nats", "verdict"])


def b_log_gamma():
    return 8.7


def attach(tab):
    pr = predictions()
    key = lambda d: list(zip(d.family, d.strength.round(4), d.level.round(2)))
    m = dict(zip(key(pr), zip(pr.oracle_nats, pr.verdict)))
    o = [m.get(k, (np.nan, "")) for k in key(tab)]
    return tab.assign(oracle_nats=[x[0] for x in o], verdict=[x[1] for x in o])


# =========================================================================== table
def scenario_map(tab, lv, t):
    g = tab[np.isclose(tab.level, lv) & (tab.t_star == t) & ~tab.family.isin(["no_break"])]
    piv = g.pivot_table(index=["family", "strength"], columns="detector", values="after", sort=False)[list(TABLE)]
    al = g[g.detector == HEAD].set_index(["family", "strength"])
    pr = g.drop_duplicates(["family", "strength"]).set_index(["family", "strength"])[["oracle_nats", "verdict"]]
    fams = [f for f in FAMILY if f in piv.index.get_level_values(0)]
    lines = [f"| scenario | strength | oracle nats | screen verdict | " + " | ".join(LABEL[d] for d in TABLE)
             + " | rate + self-exc. sooner (days) | fires first |",
             "|---|---|---|---|" + "---|" * len(TABLE) + "---|---|"]
    nb = tab[np.isclose(tab.level, lv) & (tab.family == "no_break") & (tab.t_star == 1000)].set_index("detector")
    lines.append("| no break (false alarms) | | | | " + " | ".join(f"{100 * nb.loc[d, 'any_alarm']:.1f}"
                                                               for d in TABLE) + " | | |")
    for fam in fams:
        sub = piv.loc[fam]
        order = sorted(sub.index, reverse=FAMILY[fam][3])
        for s in order:
            row = sub.loc[s]
            best = row[list(SHOW[1:])].max()
            cells = [(f"**{100 * row[d]:.1f}**" if d in SHOW[1:] and np.isclose(row[d], best) else f"{100 * row[d]:.1f}")
                     for d in TABLE]
            o, v = pr.loc[(fam, s)]
            a = al.loc[(fam, s)]
            soon = f"{a.sooner_than_theirs:+.0f}" if a.n_common >= 30 else "–"
            first = f"{100 * a.first_vs_theirs:.0f}%" if a.n_common >= 30 else "–"
            lines.append(f"| {FAMILY[fam][0]} | {strength_label(fam, s)} | "
                         f"{'' if np.isnan(o) else f'{o:.1f}'} | {v} | " + " | ".join(cells) + f" | {soon} | {first} |")
    head = (f"After-break detection (%) at level {lv:g}, break at t* = {t}, every detector at 10% false alarms "
            f"(2,000 paths per row; bold = best of the main e-detectors; rate bets = 23-bet grid, the 12-bet versions "
            f"are for reference). Oracle nats and screen verdict: the screen's evidence ceiling per 1,000 days and its "
            f"verdict, whose 8.7-nat cut-off proved far too strict for SR detectors (exp 19). Last two columns: rate + "
            f"self-exc. vs theirs on the paths every detector catches (– if fewer than 30).\n\n")
    return head + "\n".join(lines) + "\n"


def multi_t(tab, lv, det=HEAD):
    """theirs / det after-break detection (%) at every break day, one row per scenario x strength."""
    g = tab[np.isclose(tab.level, lv) & ~tab.family.isin(["no_break"]) & tab.detector.isin(["theirs", det])]
    piv = g.pivot_table(index=["family", "strength"], columns=["t_star", "detector"], values="after")
    cols = [t for t in T_STARS if (t, "theirs") in piv.columns]
    lines = ["| scenario | strength | " + " | ".join(f"t* {t}" for t in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for fam in [f for f in FAMILY if f in piv.index.get_level_values(0)]:
        sub = piv.loc[fam]
        for s in sorted(sub.index, reverse=FAMILY[fam][3]):
            cells = []
            for t in cols:
                a, o = sub.loc[s, (t, "theirs")], sub.loc[s, (t, det)]
                if np.isnan(a) or np.isnan(o):
                    cells.append("–")
                    continue
                cells.append(f"{100 * a:.0f} / **{100 * o:.0f}**" if o > a + 0.02 else
                             f"**{100 * a:.0f}** / {100 * o:.0f}" if a > o + 0.02 else f"{100 * a:.0f} / {100 * o:.0f}")
            lines.append(f"| {FAMILY[fam][0]} | {strength_label(fam, s)} | " + " | ".join(cells) + " |")
    head = (f"After-break detection (%), theirs / {LABEL[det]}, level {lv:g}, by break day t* (bold: ahead by more "
            f"than 2 points; every detector at 10% false alarms; 2,000 paths per cell).\n\n")
    return head + "\n".join(lines) + "\n"


ROB = ("theirs", "theirs_uc", "theirs_gini", "rate23", "rate23_ville", "allmix23", "allmix23_ville", "selfmix",
       "selfmix_ville", "sep", "sep_ville", "all3", "all3_ville")
ROB_LABEL = dict(theirs="theirs (UC + Gini)", theirs_uc="theirs: UC only", theirs_gini="theirs: Gini only",
                 rate23="rate, γ̂", rate23_ville="rate, γ = 10⁴", allmix23="rate + self-exc., γ̂",
                 allmix23_ville="rate + self-exc., γ = 10⁴", selfmix="self-exc., γ̂", selfmix_ville="self-exc., γ = 10⁴",
                 sep="separate, γ̂", sep_ville="separate, γ = 2·10⁴ each", all3="combined, γ̂",
                 all3_ville="combined, γ = 10⁴")
ROB_ROWS = [("paper", 0.85), ("understated", 0.85), ("understated", 0.8), ("var_only", 0.85), ("spillover", 1.5),
            ("spillover", 1.75), ("link", 0.0), ("tails", np.inf), ("regime_u1", 10.0), ("regime_d50_u1", 5.0),
            ("spells", 0.98), ("reactmem", 0.25), ("z_cluster", 0.25), ("z_rate", 1.27), ("sharper", 0.4)]


def robustness(tab, lv, t):
    """Their three variants vs our main detectors at the calibrated and the guaranteed threshold."""
    g = tab[np.isclose(tab.level, lv) & tab.detector.isin(ROB)]
    nb = g[(g.family == "no_break") & (g.t_star == 1000)].set_index("detector").any_alarm
    lines = ["| scenario | strength | " + " | ".join(ROB_LABEL[d] for d in ROB) + " |", "|---|---|" + "---|" * len(ROB),
             "| no break (false alarms) | | " + " | ".join(f"{100 * nb.get(d, np.nan):.1f}" for d in ROB) + " |"]
    for fam, st in ROB_ROWS:
        h = g[(g.family == fam) & np.isclose(g.strength, st) & (g.t_star == (0 if fam == "paper" and t != 400 else t))]
        if not len(h):
            continue
        v = h.set_index("detector").after
        best_t = max(v.get(d, -1) for d in ROB[:3])
        cells = [(f"**{100 * v[d]:.1f}**" if d in ROB[:3] and np.isclose(v[d], best_t) else f"{100 * v[d]:.1f}")
                 if d in v else "–" for d in ROB]
        lines.append(f"| {FAMILY[fam][0]} | {strength_label(fam, st)} | " + " | ".join(cells) + " |")
    head = (f"Robustness, level {lv:g}, break at t* = {t}: after-break detection (%) of their three variants (UC + "
            f"Gini at the published thresholds; UC only and Gini only at our Algorithm 1 thresholds, exp 14) and of our "
            f"main e-detectors at the calibrated γ̂ and at the guaranteed γ = n/ι = 10,000 (no simulation). Bold: their "
            f"best variant. First row: no-break false-alarm rates (UC only cannot reach 10%: its statistic is discrete).\n\n")
    return head + "\n".join(lines) + "\n"


def wins_vs(tab, ours, refs):
    """Per break path set: is `ours` significantly better / not different / worse than the best of `refs` there
    (the best reference picked per path set, which favours the references)?"""
    out = []
    br = tab[~tab.family.isin(["no_break", *b.ESTIM_ALL])].drop_duplicates("name")
    for r in br.itertuples():
        days = b.load_days(r.name, False)
        if ours not in days or not all(x in days for x in refs):
            continue
        aft = lambda d: np.isfinite(days[d]) & (days[d] > r.t_star)
        best = max(refs, key=lambda d: aft(d).mean())
        _, _, pv = ev.mcnemar(aft(best), aft(ours))
        diff = aft(ours).mean() - aft(best).mean()
        out.append("better" if pv < 0.05 and diff > 0 else "worse" if pv < 0.05 else "no difference")
    return pd.Series(out).value_counts().reindex(["better", "no difference", "worse"], fill_value=0)


def shortfall(tab, cands=("all3", "allmix23", "rate23", "sep", "selfmix"), specialists=("rate23", "sep", "selfmix")):
    """Per break path set: points of after-break detection below the best specialist there; summary per candidate."""
    g = tab[~tab.family.isin(["no_break", *b.ESTIM_ALL]) & tab.detector.isin(set(cands) | set(specialists))]
    piv = g.pivot_table(index="name", columns="detector", values="after")
    best = piv[list(specialists)].max(1)
    rows = []
    for c in cands:
        d = 100 * (best - piv[c])
        rows.append(dict(detector=LABEL.get(c, c), median=d.median(), q90=d.quantile(0.9), worst=d.max(),
                         within_5=(d <= 5).mean() * 100))
    return pd.DataFrame(rows)


def wins(tab):
    rows = []
    br = tab[~tab.family.isin(["no_break", *b.ESTIM_ALL])]
    for (name, t), g in br.groupby(["name", "t_star"]):
        days = b.load_days(name, False)
        r0 = np.isfinite(days["theirs"]) & (days["theirs"] > t)
        meta = g.iloc[0]
        for d in TABLE[1:]:
            r1 = np.isfinite(days[d]) & (days[d] > t)
            _, _, pv = ev.mcnemar(r0, r1)
            diff = r1.mean() - r0.mean()
            rows.append(dict(name=name, family=meta.family, strength=meta.strength, t_star=t, level=meta.level,
                             detector=d, diff=diff, p=pv,
                             result="better" if pv < 0.05 and diff > 0 else "worse" if pv < 0.05 else "no difference"))
    w = pd.DataFrame(rows)
    cnt = w.pivot_table(index="detector", columns="result", values="name", aggfunc="count", fill_value=0)
    cnt = cnt.reindex(columns=["better", "no difference", "worse"], fill_value=0).loc[list(TABLE[1:])]
    return w, cnt


# =========================================================================== figure
def _style_ax(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a96")
    ax.tick_params(colors=INK2, labelsize=8)


def dose_figure(tab, lv, f):
    nb = tab[np.isclose(tab.level, lv) & (tab.family == "no_break") & (tab.t_star == 1000)].set_index("detector")
    fig, axes = plt.subplots(5, 3, figsize=(11.5, 16), sharey=True)
    for ax, fam in zip(axes.flat, PANELS):
        title, xl, none, rev = FAMILY[fam]
        t = 0 if fam == "paper" else 400
        g = tab[np.isclose(tab.level, lv) & (tab.family == fam) & (tab.t_star == t)]
        xs = sorted(g.strength.unique(), reverse=rev)
        cat = [none] + xs
        pos = {s: i for i, s in enumerate(cat)}
        for d in SHOW:
            o = g[g.detector == d].set_index("strength").after
            y = [nb.loc[d, "any_alarm"]] + [o.loc[s] for s in xs]
            ax.plot(range(len(cat)), y, lw=2, ms=6, mfc="white", mew=1.6, label=LABEL[d], **STYLE[d])
        ax.axhline(IOTA, color="#9a9a96", ls=":", lw=1)
        ax.set_xticks(range(len(cat)), ["none"] + [strength_label(fam, s) for s in xs])
        ax.set_title(f"{title}, t* = {t}", fontsize=9, color=INK)
        ax.set_xlabel(xl, fontsize=8.5, color=INK2)
        ax.set_ylim(0, 1.02)
        _style_ax(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("detected after the break", fontsize=8.5, color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle(f"Detection after the break vs break strength (level {lv:g}; every detector at 10% false alarms; "
                 f"'none' = no-break false-alarm rate)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(f, dpi=140)
    plt.close(fig)


def main():
    tab = attach(pd.read_csv(OUT / "summary.csv"))
    for lv in LEVELS:
        for t in (400, 850):
            (OUT / f"scenario_map_a{lv:g}_t{t}.md").write_text(scenario_map(tab, lv, t))
        for det in ("allmix23", "rate23", "selfmix"):
            (OUT / f"by_tstar_{det}_a{lv:g}.md").write_text(multi_t(tab, lv, det))
        paths.FIGURES.mkdir(parents=True, exist_ok=True)
        dose_figure(tab, lv, paths.FIGURES / f"exp19_dose_a{lv:g}.png")
    w, cnt = wins(tab)
    w.to_csv(OUT / "wins.csv", index=False)
    md = ("Path sets where each e-detector's after-break detection is significantly above / not different from / "
          f"below theirs (McNemar p < 0.05), over {w.name.nunique()} break path sets (all families, t*, levels).\n\n"
          "| detector | better | no difference | worse |\n|---|---|---|---|\n"
          + "\n".join(f"| {LABEL[d]} | {r['better']} | {r['no difference']} | {r['worse']} |" for d, r in cnt.iterrows()))
    rob = []
    for ours, refs, what in (("allmix23", ("theirs",), "rate + self-exc. (γ̂) vs theirs"),
                             ("allmix23", ("theirs", "theirs_uc", "theirs_gini"), "rate + self-exc. (γ̂) vs their best variant"),
                             ("rate23", ("theirs", "theirs_uc", "theirs_gini"), "rate (γ̂) vs their best variant"),
                             ("sep", ("theirs",), "separate bettors (γ̂) vs theirs"),
                             ("sep", ("theirs", "theirs_uc", "theirs_gini"), "separate bettors (γ̂) vs their best variant"),
                             ("sep_ville", ("theirs",), "separate bettors (guaranteed) vs theirs"),
                             ("all3", ("theirs",), "combined (γ̂) vs theirs"),
                             ("all3", ("theirs", "theirs_uc", "theirs_gini"), "combined (γ̂) vs their best variant"),
                             ("all3_ville", ("theirs",), "combined (γ = 10⁴) vs theirs"),
                             ("allmix23_ville", ("theirs",), "rate + self-exc. (γ = 10⁴) vs theirs"),
                             ("rate23_ville", ("theirs",), "rate (γ = 10⁴) vs theirs"),
                             ("allmix23_ville", ("theirs", "theirs_uc", "theirs_gini"),
                              "rate + self-exc. (γ = 10⁴) vs their best variant")):
        c = wins_vs(tab, ours, refs)
        rob.append(f"| {what} | {c['better']} | {c['no difference']} | {c['worse']} |")
    md += ("\n\nRobustness: the same count against their best variant per path set (chosen after the fact, which "
           "favours them) and with our guaranteed threshold.\n\n| comparison | better | no difference | worse |\n"
           "|---|---|---|---|\n" + "\n".join(rob))
    for lv in LEVELS:
        (OUT / f"robustness_a{lv:g}_t400.md").write_text(robustness(tab, lv, 400))
    sf = shortfall(tab)
    md += ("\n\nShortfall below the best specialist (rate, separate or self-exciting) on each break path set, points of "
           "after-break detection:\n\n| detector | median | 90th percentile | worst | within 5 points (% of sets) |\n"
           "|---|---|---|---|---|\n" + "\n".join(f"| {r.detector} | {r.median:.1f} | {r.q90:.1f} | {r.worst:.1f} | "
                                                  f"{r.within_5:.0f}% |" for r in sf.itertuples()))
    (OUT / "wins.md").write_text(md + "\n")
    print((OUT / "scenario_map_a0.95_t400.md").read_text())
    print(md)
    worse = w[(w.result == "worse") & (w.detector == HEAD)]
    if len(worse):
        print("\nrate + self-exc. significantly worse than theirs:")
        print(worse[["family", "strength", "t_star", "level", "diff", "p"]].to_string(index=False))


if __name__ == "__main__":
    main()
