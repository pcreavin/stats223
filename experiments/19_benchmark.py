"""Experiment 19: one benchmark, every detector on every cached path set (K = 1, n = 1000, both levels).

Detectors (all held to a 10% false-alarm rate over days 1-1000):
  theirs    their Joint detector (UC + Gini, a = 0.5, m = 250) at their published Algorithm 1 thresholds
  rate, plugin, cluster, combined, selfmix, allmix   the learned e-detectors (src/edetectors.LEARNED, frozen HP)
  rate23, allmix23   the same with the 23-bet band grid (exp 13; also bets on "sector rate unchanged, joint up" and a
            lower sector rate) in place of the 12 rate bets: the main rate bet from exp 19 on (the 12 rate bets all
            raise the sector rate and lose on joint-only breaks)
e-detectors alarm from day 1 at gamma_hat = 90th percentile of max_{t <= 1000} M_t over B = 20,000 iid null band
paths (ecalibrate.null_Z, seed 11: the same null draws for every detector, as in exp 12a).

Path sets are found by name in data/derived/sims (registry below): the paper's break (power_sims), sharper
reactions (exp 14), contagion and spillover (exp 16 / 16b), forecaster breaks and regimes (exp 18). Alarm days are
cached per path set in data/derived/exp19/ (only detectors added since are computed).

Reported per path set and detector: false-alarm / detection rate by day 1000 (any alarm, the paper's definition),
detection after the break (alarm day > t*), median delay over the detector's own catches, and on the paths that
every detector catches after the break: median delay, days sooner than theirs, share firing strictly first.

Checks (M1, paper's break): B1 their alarm days from the bands equal the cached run lengths; B2 the rate
mixture's gamma_hat equals the exp 12a / exp 14 calibration; B3 after-break detection of theirs and the Extension 2
/ 3 detectors equals the published tables (EXTENSION.md 2.4.1b, EXTENSION3_RESULTS.md 3); B4 no-break false-alarm
rate within 3 SE of 10% for every e-detector.

Usage: python experiments/19_benchmark.py [--families paper,...] [--jobs 3] [--smoke] [--force]
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import data, ecalibrate as ec, edetectors as ed, evaluation as ev, monitoring, null_sims, oracle, paths, \
    sims_io

N, M_WIN, IOTA, LEVELS = 1000, 250, 0.1, (0.9, 0.95)
E_DETS = ed.LEARNED + ed.BAND_LEARNED
DETS = ("theirs",) + E_DETS
# robustness (exp 19, second pass): their UC-only (a = 1) and Gini-only (a = 0) variants at our Algorithm 1 thresholds
# (exp 14, B = 5000), and the main e-detectors at the guaranteed gamma = n / iota (Ville; no simulation)
THEIRS_VARIANTS = {"theirs_uc": 1.0, "theirs_gini": 0.0}
VILLE = ("rate23", "plugin", "selfmix", "allmix23", "all3")
# "sep": two separate bettors, one on the sector VaR misses (Bernoulli, rate x 1.5 / 2 / 3) and one on the joint misses
# (x 1.5 / 2 / 3 / 5), full memory, alarms from day 1, alarm when either crosses its threshold; thresholds from exp 20
# (sep_full_d1: both halves at the same null rate, 10% in total). sep_ville: each half at 2n / iota (Bonferroni + Ville).
SEP = ("sep", "sep_ville")
EXTRA = tuple(THEIRS_VARIANTS) + tuple(f"{d}_ville" for d in VILLE) + SEP
ALL = DETS + EXTRA
OUT = paths.DERIVED / "exp19"
SMOKE = dict(B=2000, M=300)

# name pattern -> family; groups lv, t, s (strength) and optionally scen / mkt
REGISTRY = [
    ("paper", r"^K1_a(?P<lv>[\d.]+)_b[\d.]+_t(?P<t>\d+)_bp(?P<s>[\d.]+)_bx1_M2000_n1000_m250_E5001_s2026$"),
    ("sharper", r"^exp14_K1_a(?P<lv>[\d.]+)_ap(?P<s>[\d.]+)_pers0\.8_om[\d.]+_t(?P<t>\d+)_M2000_n1000_E5001_s2026$"),
    ("contagion", r"^exp16_K1_a(?P<lv>[\d.]+)_rp(?P<s>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001_s2026$"),
    ("spillover", r"^exp16_spill_K1_a(?P<lv>[\d.]+)_kap(?P<s>[\d.]+)_sl0\.9_t(?P<t>\d+)_M2000_n1000_E5001_s2026$"),
    ("fc", r"^exp18_fc_(?P<scen>[a-z_]+?)(?P<s>[\d.]+|inf)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001_s2026$"),
    ("regime", r"^exp18_reg_regime_k(?P<s>\d+)_d100_u(?P<u>[\d.]+)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001"
               r"_s18000$"),
    ("garch", r"^exp18_garch_(?P<scen>spells|reactmem)(?P<s>[\d.]+)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001"
              r"_s2026$"),
    ("slow", r"^exp18_slow_(?P<scen>ewma|static)(?P<s>[\d.]+)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001_s2026$"),
    ("reg2", r"^exp18_reg2_regime_k(?P<s>\d+)_d(?P<d>\d+)_u1_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001_s\d+$"),
    ("regraw", r"^exp18_regraw_regime_k(?P<s>\d+)_d100_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_E5001_s18000$"),
    ("zclust", r"^exp18_zclust_pt(?P<s>[\d.]+)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_s2026$"),
    ("zrate", r"^exp18_zrate_(?P<scen>paper|medium|small|tiny)_K1_a(?P<lv>[\d.]+)_t(?P<t>\d+)_M2000_n1000_s2026$"),
    ("estim", r"^exp23_(?P<scen>est|true)_E(?P<s>\d+)_t(?P<t>none|\d+)_K1_a(?P<lv>[\d.]+)_M2000_n1000_s2026$"),
]
ESTIM_NULL = ("est_null", "true_null")                       # exp 23 no-break sets (false alarms, not detection)
ESTIM_ALL = ESTIM_NULL + ("est_break", "true_break")          # all exp 23 sets: reported separately, not in the counts
Z_RATE_LAM = dict(paper=2.22, medium=1.65, small=1.27, tiny=1.15)     # sector-miss multiplier (strength axis)


def registry(families) -> pd.DataFrame:
    rows = []
    for f in sorted((paths.DERIVED / "sims").glob("*.npz")):
        for fam, pat in REGISTRY:
            if fam not in families or not (m := re.match(pat, f.stem)):
                continue
            g = m.groupdict()
            family = {"fc": lambda: g["scen"], "regime": lambda: f"regime_u{float(g['u']):g}", "garch": lambda: g["scen"],
                      "slow": lambda: "slow", "reg2": lambda: f"regime_d{g['d']}_u1", "regraw": lambda: "regime_raw",
                      "zclust": lambda: "z_cluster", "zrate": lambda: "z_rate",
                      "estim": lambda: f"{g['scen']}_{'null' if g['t'] == 'none' else 'break'}"}.get(fam, lambda: fam)()
            t = N if g["t"] == "none" else int(g["t"])
            s = Z_RATE_LAM[g["scen"]] if fam == "zrate" else float(g["s"])
            no_break = (fam == "paper" and (t >= N or np.isclose(s, 0.7)))
            rows.append(dict(name=f.stem, family="no_break" if no_break else family, strength=s, t_star=t,
                             level=float(g["lv"])))
    return pd.DataFrame(rows).sort_values(["family", "level", "strength", "t_star"]).reset_index(drop=True)


# =========================================================================== detectors
def e_path(det, Z, p, lv):
    return ed.learned_path(det, Z, p)


def their_days(I_VaR, I_CoVaR, lv, a=None):
    """Their Joint detector: published thresholds (a = 0.5), or our Algorithm 1 thresholds for a in {1, 0} (exp 14)."""
    if a is None:
        row, a = null_sims.cv_rows(data.load_crit_values(), 1, lv)[0], 0.5
    else:
        cv = pd.read_csv(paths.DERIVED / "exp14_cv.csv")
        row = cv[np.isclose(cv.a, a) & np.isclose(cv.alpha, lv)].iloc[0]
    j = [monitoring.monitor_covar(I_VaR[s:s + 500], I_CoVaR[s:s + 500], row, M_WIN, a=a).joint
         for s in range(0, I_VaR.shape[0], 500)]
    return M_WIN - 1 + np.concatenate(j)


def _bern_L(I, pi, lams):
    I = np.asarray(I, bool)[..., None]
    q = np.asarray(lams, float) * pi
    return np.where(I, q / pi, (1 - q) / (1 - pi))


def _sr_mean(L):
    """Uniform average of full-memory SR paths, L [..., T, J] (the same operations as exp 20's sr_paths)."""
    M = np.empty(L.shape)
    m = np.zeros(L.shape[:-2] + L.shape[-1:])
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(L.shape[-2]):
            m = (1.0 + m) * L[..., t, :]
            M[..., t, :] = m
    return M.mean(-1)


def sep_days(I_VaR, I_CoVaR, lv):
    """{sep, sep_ville}: alarm days of the two-bettor detector at exp 20's thresholds and at 2n / iota per half."""
    cal = pd.read_csv(paths.DERIVED / "exp20" / f"gamma_B{ec.CAL_B}_s{ec.CAL_SEED}.csv")
    r = cal[(cal.variant == "sep_full_d1") & np.isclose(cal.level, lv)].iloc[0]
    Mv = _sr_mean(_bern_L(I_VaR, 1 - lv, ed.LAM_S))
    Mj = _sr_mean(_bern_L(I_CoVaR, (1 - lv) ** 2, ed.LAM_J))
    w = {"w": (1, N)}
    first = lambda gv, gj: np.fmin(ed.alarms(Mv, gv, w)["w"], ed.alarms(Mj, gj, w)["w"])
    return dict(sep=first(r.gamma_v, r.gamma_j), sep_ville=first(2 * N / IOTA, 2 * N / IOTA))


def calibrate(B, seed=ec.CAL_SEED, force=False) -> pd.DataFrame:
    """gamma_hat per e-detector and level (day 1-1000 window), cached; same null draws for every detector."""
    f = OUT / f"gamma_B{B}_s{seed}.csv"
    old = pd.read_csv(f) if f.exists() and not force else pd.DataFrame(columns=["detector", "level"])
    rows = [r for r in old.to_dict("records")]
    for lv in LEVELS:
        todo = [d for d in E_DETS if not ((old.detector == d) & np.isclose(old.level.astype(float), lv)).any()]
        if not todo:
            continue
        p, mx = oracle.p_null(lv), {d: [] for d in todo}
        t0 = time.time()
        for Z in ec.null_Z(lv, B, seed):
            for d in todo:
                mx[d].append(ed.window_max(e_path(d, Z, p, lv), {"day1": (1, N)})["day1"])
        for d in todo:
            x = np.concatenate(mx[d])
            rows.append(dict(detector=d, level=lv, gamma_hat=ec.gamma_hat(x, IOTA), se=ec.bootstrap_se(x, IOTA),
                             size_ville=float((x >= N / IOTA).mean()), B=B, seed=seed))
        print(f"  calibrated {', '.join(todo)} at level {lv:g} [{time.time() - t0:.0f}s]", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.DataFrame(rows)


def gamma_of(cal, det, lv):
    r = cal[(cal.detector == det) & np.isclose(cal.level.astype(float), lv)]
    return float(r.gamma_hat.iloc[0])


def days_path(name, smoke):
    return OUT / f"days_{name}{'_smoke' if smoke else ''}.npz"


def compute(job):
    """Alarm days [M] per detector for one path set, cached."""
    name, lv, cal, smoke, force = job
    f = days_path(name, smoke)
    days = {}
    if f.exists() and not force:
        with np.load(f) as z:
            days = {k: z[k] for k in z.files}
    todo = [d for d in ALL if d not in days]
    if not todo:
        return name, 0.0
    t0 = time.time()
    a, _ = sims_io.load_sim(name)
    m = SMOKE["M"] if smoke else None
    I_VaR, I_CoVaR = a["I_VaR"][:m], a["I_CoVaR"][:m]
    Z, p = ed.categories(I_VaR, I_CoVaR[:, 0]), oracle.p_null(lv)
    win = {"day1": (1, N)}
    for d in [d for d in todo if d.startswith("theirs")]:
        days[d] = their_days(I_VaR, I_CoVaR, lv, THEIRS_VARIANTS.get(d))
    if any(d in todo for d in SEP):
        days.update(sep_days(I_VaR, I_CoVaR[:, 0], lv))
    for d in E_DETS:                                  # one path per e-detector serves both thresholds
        need_cal, need_ville = d in todo, f"{d}_ville" in todo
        if not (need_cal or need_ville):
            continue
        path = e_path(d, Z, p, lv)
        if need_cal:
            days[d] = ed.alarms(path, gamma_of(cal, d, lv), win)["day1"]
        if need_ville:
            days[f"{d}_ville"] = ed.alarms(path, N / IOTA, win)["day1"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **days)
    return name, time.time() - t0


def load_days(name, smoke):
    with np.load(days_path(name, smoke)) as z:
        return {k: z[k] for k in z.files}


# =========================================================================== summaries
def summarise(reg, smoke) -> pd.DataFrame:
    rows = []
    for r in reg.itertuples():
        days = load_days(r.name, smoke)
        M = len(days["theirs"])
        common = ev.common_delays({d: days[d] for d in DETS}, r.t_star) if r.family != "no_break" else {}
        for d in ALL:
            s = ev.summarise(days[d], r.t_star, M)
            c = common.get(d, {})
            rows.append(dict(name=r.name, family=r.family, strength=r.strength, t_star=r.t_star, level=r.level,
                             detector=d, any_alarm=s["rejection"], any_se=s["se"], prebreak=s["prebreak_share"],
                             after=s["share_detected"], delay_median=s["delay_median"], delay_q1=s["delay_q1"],
                             delay_q3=s["delay_q3"], n_common=c.get("n_common", np.nan),
                             common_delay=c.get("delay_median", np.nan), sooner_than_theirs=c.get("sooner_than_ref",
                                                                                                  np.nan),
                             first_vs_theirs=c.get("first_vs_ref", np.nan), M=M))
    return pd.DataFrame(rows)


# EXTENSION.md 2.4.1b (theirs, rate, plugin, cluster, combined) and EXTENSION3_RESULTS.md 3 (selfmix, allmix):
# after-break detection, level 0.95, beta_post 0.85 unless given; key (t*, beta_post)
PUBLISHED = {
    (0, 0.85): dict(theirs=1.000, rate=1.000, plugin=1.000, cluster=1.000, combined=1.000, selfmix=1.000, allmix=1.000),
    (400, 0.85): dict(theirs=0.966, rate=0.974, plugin=0.984, cluster=0.986, combined=0.978, selfmix=0.974,
                      allmix=0.978),
    (700, 0.85): dict(theirs=0.820, rate=0.903, plugin=0.912, cluster=0.905, combined=0.912, selfmix=0.84, allmix=0.90),
    (800, 0.85): dict(theirs=0.549, rate=0.762, plugin=0.776, cluster=0.764, combined=0.776, selfmix=0.62, allmix=0.74),
    (850, 0.85): dict(theirs=0.352, rate=0.604, plugin=0.626, cluster=0.598, combined=0.620, selfmix=0.44, allmix=0.57),
    (900, 0.85): dict(theirs=0.170, rate=0.368, plugin=0.384, cluster=0.351, combined=0.382, selfmix=0.25, allmix=0.34),
    (950, 0.85): dict(theirs=0.040, rate=0.102, plugin=0.106, cluster=0.090, combined=0.110, selfmix=0.072,
                      allmix=0.092),
    (0, 0.80): dict(theirs=0.898, rate=0.978, plugin=0.958, cluster=0.958, combined=0.977, selfmix=0.92, allmix=0.97),
    (0, 0.75): dict(theirs=0.380, rate=0.522, plugin=0.474, cluster=0.474, combined=0.524, selfmix=0.31, allmix=0.47),
}
PUBLISHED_NULL = dict(theirs=0.104, rate=0.096, plugin=0.104, selfmix=0.092, allmix=0.089)   # t* = 1000, level 0.95


def _digits(x):
    """Half a unit in the last published digit (0.97 -> 0.005, 0.974 -> 0.0005)."""
    s = f"{x:.3f}".rstrip("0")
    return 0.5 * 10 ** -max(len(s.split(".")[1]) if "." in s else 0, 2)


def checks(reg, tab, cal, smoke) -> pd.DataFrame:
    out = []
    paper = reg[reg.family.isin(["paper", "no_break"]) & reg.name.str.startswith("K1_")]
    ok = True
    for r in paper.itertuples():
        a, _ = sims_io.load_sim(r.name)
        m = SMOKE["M"] if smoke else None
        ok &= np.array_equal(load_days(r.name, smoke)["theirs"], M_WIN - 1 + a["rl_covar"][:m, -1])
    out.append(("B1", f"their alarm days from the bands = cached run lengths ({len(paper)} paper sets)", "exact", ok))
    ref = pd.read_csv(paths.DERIVED / "ecal" / "gamma_B20000_s11_i0.1_3bbbd716.csv")
    for lv in LEVELS:
        if smoke:
            break
        g0 = float(ref[(ref.detector == "rate") & np.isclose(ref.level, lv) & (ref.window == "day1")].gamma_hat.iloc[0])
        g1 = gamma_of(cal, "rate", lv)
        out.append(("B2", f"rate gamma_hat = exp 12a calibration (level {lv:g})", f"{g1:.3f} vs {g0:.3f}",
                    abs(g1 - g0) < 1e-6 * g0))
    if not smoke:
        t95 = tab[np.isclose(tab.level, 0.95)]
        for (t, bp), pub in PUBLISHED.items():
            g = t95[(t95.t_star == t) & np.isclose(t95.strength, bp) & (t95.family == "paper")].set_index("detector")
            for d, v in pub.items():
                x = float(g.loc[d, "after"])
                out.append(("B3", f"after-break detection, t* {t}, β_post {bp:g}: {d}", f"{x:.4f} vs {v:g}",
                            abs(x - v) <= _digits(v) + 1e-9))
        g = t95[(t95.t_star == 1000) & (t95.family == "no_break")].set_index("detector")
        for d, v in PUBLISHED_NULL.items():
            x = float(g.loc[d, "any_alarm"])
            out.append(("B3", f"no-break false alarms (t* 1000): {d}", f"{x:.4f} vs {v:g}",
                        abs(x - v) <= _digits(v) + 1e-9))
    ref14 = pd.read_csv(paths.DERIVED / "exp14_summary.csv")
    ref14 = ref14[ref14.detector.isin(["theirs_a1", "theirs_a0"]) & (ref14.t_star != "none")]
    if not smoke and len(ref14):
        sh = tab[(tab.family == "sharper") & tab.detector.isin(list(THEIRS_VARIANTS))]
        key = {"theirs_a1": "theirs_uc", "theirs_a0": "theirs_gini"}
        diffs = []
        for r in ref14.itertuples():
            x = sh[(sh.detector == key[r.detector]) & np.isclose(sh.level, r.level) & np.isclose(sh.strength, r.alpha_post)
                   & (sh.t_star == int(float(r.t_star)))]
            if len(x):
                diffs.append(abs(float(x.any_alarm.iloc[0]) - r.rejection))
        if diffs:                                    # only when the exp 14 sets are in this run's registry
            out.append(("B5", f"their UC-only / Gini-only detection = exp 14 ({len(diffs)} cells)",
                        f"max |diff| {max(diffs):.4f}", max(diffs) < 1e-9))
    e20 = paths.DERIVED / "exp20"
    n7, ok7 = 0, True
    for r in reg.itertuples():
        f20 = e20 / f"days_{r.name}.npz"
        if f20.exists() and not smoke:
            with np.load(f20) as z:
                ok7 &= np.array_equal(z["sep_full_d1"], load_days(r.name, smoke)["sep"])
            n7 += 1
    out.append(("B7", f"separate bettors = exp 20 sep_full_d1 alarm days ({n7} path sets)", "exact", bool(n7) and ok7))
    nbv = tab[(tab.family == "no_break") & tab.detector.str.endswith("_ville")]
    out.append(("B6", f"guaranteed threshold: no-break false alarms <= 10% + 3 SE ({len(nbv)} rows)",
                f"max {nbv.any_alarm.max():.4f}", bool((nbv.any_alarm < IOTA + 3 * np.sqrt(IOTA * (1 - IOTA) / nbv.M)).all())))
    nb = tab[(tab.family == "no_break") & tab.detector.isin(E_DETS)]
    se = np.sqrt(IOTA * (1 - IOTA) / nb.M)
    z = (nb.any_alarm - IOTA) / se
    out.append(("B4", f"no-break false alarms within 3 SE of 10% ({len(nb)} detector x set rows)",
                f"max |z| = {np.abs(z).max():.2f}", bool((np.abs(z) < 3).all())))
    return pd.DataFrame(out, columns=["check", "what", "value", "pass"])


def headline(tab):
    """After-break detection (%) at level 0.95 on the paper's break, one column per detector."""
    g = tab[np.isclose(tab.level, 0.95) & tab.family.isin(["paper", "no_break"])]
    g = g.assign(key=np.where(g.family == "no_break", "no break t*" + g.t_star.astype(str) + " β" + g.strength.map(
        "{:g}".format), "t* " + g.t_star.astype(str) + ", β_post " + g.strength.map("{:g}".format)))
    val = np.where(g.family == "no_break", g.any_alarm, g.after)
    return (g.assign(v=(100 * val).round(1)).pivot_table(index="key", columns="detector", values="v", sort=False)
            [list(DETS)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="paper")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    fams = {"paper", "no_break"} | set(a.families.split(",")) if a.families != "all" else {x for x, _ in REGISTRY}
    reg = registry(fams)
    print(f"{len(reg)} path sets: {reg.family.value_counts().to_dict()}", flush=True)
    t0 = time.time()
    cal = calibrate(SMOKE["B"] if a.smoke else ec.CAL_B, force=a.force)
    jobs = [(r.name, r.level, cal, a.smoke, a.force) for r in reg.itertuples()]
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, (name, sec) in enumerate(pool.map(compute, jobs), 1):
            if sec:
                print(f"  [{k}/{len(jobs)}] {name}: {sec:.0f}s", flush=True)
    tab = summarise(reg, a.smoke)
    sfx = "_smoke" if a.smoke else ""
    tab.to_csv(OUT / f"summary{sfx}.csv", index=False)
    ck = checks(reg, tab, cal, a.smoke)
    ck.to_csv(OUT / f"checks{sfx}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_colwidth", 80, "display.max_rows", 500):
        print("\nthresholds (gamma_hat):")
        print(cal.pivot_table(index="detector", columns="level", values="gamma_hat").round(0).to_string())
        print("\nafter-break detection %, level 0.95 (no-break rows: false alarms):")
        print(headline(tab).to_string())
        print()
        print(ck.assign(result=np.where(ck["pass"], "PASS", "FAIL")).drop(columns="pass").to_string(index=False))
    print(f"\n{ck['pass'].sum()} PASS, {(~ck['pass']).sum()} FAIL of {len(ck)}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
