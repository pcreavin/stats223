"""MODEL ORACLE joint e-SR detector (K = 1): knows beta_post, not t* or the true state.

Each day it runs a second GARCH(1,1)/DCC filter on the observed returns with the POST-break parameters
(omega = 0.1, alpha_G = 0.1, beta_G = beta_post; alpha_Q = 0.1, beta_Q = beta_post), started exactly like the
forecaster's filter, and bets that model's band probabilities against the ISSUED (pre-break) forecasts
(src/oracle.model_oracle_q). The bet is predictable, so the SR statistic is a valid e-detector in every world.

Thresholds: default gamma = n / iota = 10,000 (Doob) and the simulated 0.9-quantile of max M_t over the window on
FRESH null paths (seed 2027, B = 5000), per beta_post and level, for the matched window (days 250..1000) and
days 1..1000. Compared with their Joint detector (saved run lengths) and the state oracle (exp 11 caches) on the
saved break paths (common random numbers). Checks A, G-K print PASS/FAIL.

beta_post = 0.70 (the pre-break value) makes the model oracle the forecaster itself (check I): q_t = p, M_t = t,
so it never alarms at gamma = 10,000 and has no meaningful calibrated threshold; it is reported as trivial.

Usage: python experiments/12b_model_oracle_k1.py --scenario t400_b085 --level 0.95 [--smoke]   # one scenario
       python experiments/12b_model_oracle_k1.py --grid [--jobs 3] [--force] [--plot-only]     # exp 11's grid
"""
import argparse
import importlib
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import edetectors as ed, oracle, paths, power_sims

e11 = importlib.import_module("11_oracle_k1")
N, M_WIN, IOTA, NU, GAMMA, BETA_PRE = e11.N, e11.M_WIN, e11.IOTA, e11.NU, e11.GAMMA, e11.BETA_PRE
CAL_B, CAL_SEED, CAL_Q = 5000, 2027, 1 - IOTA
T_CHECK = (1, 10, 50, 250, 500, 750, 1000)
N_EXAMPLES = 20
VERSIONS = {"mo_default": ("matched", None), "mo_cal_matched": ("matched", "matched"),
            "mo_cal_day1": ("day1", "day1")}            # detector: (alarm window, calibrated threshold or default)
OUT = paths.DERIVED / "edet"
LEVELS = e11.LEVELS
MO_BP = (0.75, 0.80, 0.85)                              # beta_post values with a non-trivial model oracle


def run_model(t_star, bp_dgp, bps, levels, M, seed, n_chunks, saved=None, gammas=None,
              draw_dim=power_sims.DRAW_DIM, check_I=False):
    """{(bp, level): (per-path results, checks, example paths)} for the model oracle with each bp in bps on the
    DGP (t_star, bp_dgp). gammas: {(bp, level, window): gamma} for the calibrated alarms (None: maxima only)."""
    filt = tuple(bps) + ((BETA_PRE,) if check_I else ())
    out = {(bp, lv): ({}, dict(A=True), {}) for bp in bps for lv in levels}
    for sl, tr in oracle.truth_chunks(t_star, bp_dgp, M, seed, n_chunks=n_chunks, beta_posts=filt,
                                      draw_dim=draw_dim):
        t0 = time.time()
        for lv in levels:
            p = oracle.p_null(lv)
            var, covar = oracle.forecasts(tr, lv, NU)
            iv, ic = oracle.indicators(tr, var, covar)
            Z = ed.categories(iv, ic[:, 0])
            if check_I and sl.start == 0:
                qI = oracle.model_oracle_q(tr, var, covar, BETA_PRE, NU)
                for bp in bps:
                    out[(bp, lv)][1].update(I_equal=bool(np.array_equal(tr["sig_mo"][BETA_PRE], tr["sig"])
                                                          and np.array_equal(tr["rho_mo"][BETA_PRE], tr["rho"])),
                                            I_maxdev=float(np.abs(qI - p).max()))
            for bp in bps:
                res, chk, ex = out[(bp, lv)]
                add = lambda k, v: res.setdefault(k, []).append(v)
                if saved is not None:
                    chk["A"] &= bool(np.array_equal(iv, saved[lv]["I_VaR"][sl])
                                     and np.array_equal(ic, saved[lv]["I_CoVaR"][sl]))
                q = oracle.model_oracle_q(tr, var, covar, bp, NU)
                L = ed.e_values(Z, q, p)
                Mp = ed.e_sr(Z, q, p, gamma=GAMMA, return_path=True)["M"]
                for w in ed.WINDOWS:
                    add(f"max_{w}", ed.window_max(Mp)[w])
                if gammas is not None:
                    for det, (w, cal) in VERSIONS.items():
                        add(f"alarm_{det}", ed.alarms(Mp, GAMMA if cal is None else gammas[(bp, lv, cal)])[w])
                pre = slice(0, t_star)
                klpq = oracle.kl(np.broadcast_to(p, q.shape), q)                   # KL(p || q_t), [m, n]
                add("logw_pre", np.log(L[:, pre]).sum(1))                         # log prod_{s <= t*} E_s
                add("klpq_pre", klpq[:, pre].sum(1))
                add("M_tstar", Mp[:, t_star - 1] if t_star else np.zeros(len(Z)))
                add("L_tc", L[:, np.array(T_CHECK) - 1])
                add("M_tc", Mp[:, np.array(T_CHECK) - 1])
                if t_star + 100 < N:                                                  # CHECK G (days t*+100..n)
                    post = slice(t_star + 100, N)
                    st, sm = tr["sig_true"][:, post], tr["sig_mo"][bp][:, post]
                    add("G_relX", np.median(np.abs(sm[..., 0] - st[..., 0]) / st[..., 0], 1))
                    add("G_relY", np.median(np.abs(sm[..., 1] - st[..., 1]) / st[..., 1], 1))
                    add("G_rho", np.median(np.abs(tr["rho_mo"][bp][:, post] - tr["rho_true"][:, post]), 1))
                if not ex:
                    ex.update(q=q[:N_EXAMPLES].astype(np.float32), Z=Z[:N_EXAMPLES], M=Mp[:N_EXAMPLES])
        print(f"  t*={t_star} bp_dgp={bp_dgp:g} paths {sl.start}..{sl.stop - 1}: {time.time() - t0:.0f}s", flush=True)
    return {k: ({n: np.concatenate(v) for n, v in res.items()}, chk, ex) for k, (res, chk, ex) in out.items()}


# --------------------------------------------------------------------------- calibration
def calib_path(bp, lv, B, seed, tag):
    return OUT / f"calib_mo_bp{bp:g}_a{lv:g}_B{B}_s{seed}{tag}.npz"


def calibrate(bps, levels, B, seed, n_chunks, tag=""):
    """Fresh null paths (no break, K = 1, draw_dim = 2): per (bp, level) window maxima and H statistics, cached."""
    todo = [bp for bp in bps if not all(calib_path(bp, lv, B, seed, tag).exists() for lv in levels)]
    if todo:
        print(f"calibration: B={B}, seed={seed}, beta_post={todo}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        for (bp, lv), (res, _, _) in run_model(N, 0.85, todo, levels, B, seed, n_chunks, draw_dim=2).items():
            np.savez_compressed(calib_path(bp, lv, B, seed, tag), **res)
    return {(bp, lv): dict(np.load(calib_path(bp, lv, B, seed, tag))) for bp in bps for lv in levels}


def thresholds(cal, B, seed, n_boot=1000):
    """gamma_cal = 0.9-quantile of the window max (alarm iff max >= gamma), bootstrap SE; default size in-sample."""
    rng = np.random.default_rng(0)
    rows = []
    for (bp, lv), r in cal.items():
        for w in ed.WINDOWS:
            x = r[f"max_{w}"]
            bs = np.quantile(x[rng.integers(0, x.size, (n_boot, x.size))], CAL_Q, axis=1)
            g = np.quantile(x, CAL_Q)
            rows.append(dict(beta_post=bp, level=lv, window=w, gamma_default=GAMMA, gamma_cal=g, gamma_cal_se=bs.std(),
                             log10_gamma_cal=np.log10(g), default_over_cal=GAMMA / g,
                             size_default_calset=(x >= GAMMA).mean(), B=x.size, seed=seed))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- analysis
def se(x):
    return x.std(ddof=1) / np.sqrt(x.size)


def null_stats(cal):
    """CHECK H on the calibration paths: mean E_t ~ 1, mean M_t ~ t; daily log-bet vs -KL(p || q_t)."""
    rows = []
    for (bp, lv), r in cal.items():
        for j, t in enumerate(T_CHECK):
            L, Mt = r["L_tc"][:, j], r["M_tc"][:, j]
            rows.append(dict(beta_post=bp, level=lv, t=t, mean_E=L.mean(), z_E=(L.mean() - 1) / se(L),
                             mean_M=Mt.mean(), mean_M_over_t=Mt.mean() / t, z_M=(Mt.mean() - t) / se(Mt)))
    tab = pd.DataFrame(rows)
    logbet = pd.DataFrame([dict(beta_post=bp, level=lv, mean_daily_logE=r["logw_pre"].mean() / N,
                                se=se(r["logw_pre"]) / N, minus_mean_daily_KL_p_q=-r["klpq_pre"].mean() / N)
                           for (bp, lv), r in cal.items()])
    return tab, logbet


def size_table(j_res, thr, M):
    """CHECK J on the independent null set (saved t* = 1000 paths)."""
    rows, g = [], thr.set_index(["beta_post", "level", "window"])
    for (bp, lv), (res, _, _) in j_res.items():
        for det, (w, cal) in VERSIONS.items():
            rate = np.isfinite(res[f"alarm_{det}"]).mean()
            se_j = np.sqrt(rate * (1 - rate) / M)
            se_cal = np.sqrt(CAL_Q * IOTA / g.loc[(bp, lv, w), "B"])
            ok = rate < IOTA if cal is None else abs(rate - IOTA) <= 3 * np.hypot(se_j, se_cal)
            rows.append(dict(beta_post=bp, level=lv, detector=det, window=w,
                             gamma=GAMMA if cal is None else g.loc[(bp, lv, cal), "gamma_cal"], size=rate, se=se_j,
                             result="PASS" if ok else "FAIL"))
    return pd.DataFrame(rows)


def analyse(t_star, bp, lv, res, chk, saved, state):
    M = res["logw_pre"].size
    theirs = M_WIN - 1 + saved["rl_covar"][:M, -1]
    days = {"theirs": theirs, "state_matched": state["alarm_matched"][:M], "state_day1": state["alarm_day1"][:M],
            **{det: res[f"alarm_{det}"] for det in VERSIONS}}
    key = dict(scenario=e11.scenario_name(t_star, bp), t_star=t_star, beta_post=bp, level=lv)
    tab = pd.DataFrame([dict(key, detector=k, **e11.summarise(v, t_star, M)) for k, v in days.items()])
    tests = []
    for det in VERSIONS:
        b, c, p_mc = e11.mcnemar(np.isfinite(theirs), np.isfinite(days[det]))
        pdl = e11.paired_delay(theirs, days[det], t_star)
        tests.append(dict(key, detector=det, mcnemar_theirs_only=b, mcnemar_mo_only=c, mcnemar_p=p_mc,
                          n_pairs=pdl["n_pairs"], delay_diff_median=pdl["diff_median"],
                          ci_median_lo=pdl["ci_median"][0], ci_median_hi=pdl["ci_median"][1],
                          delay_diff_mean=pdl["diff_mean"], ci_mean_lo=pdl["ci_mean"][0], ci_mean_hi=pdl["ci_mean"][1]))
    tests = pd.DataFrame(tests)
    pay = pd.DataFrame([dict(key, mean_logwealth_at_tstar=res["logw_pre"].mean(), se=se(res["logw_pre"]),
                             mean_minus_cum_KL_p_q=-res["klpq_pre"].mean(),
                             mean_daily_KL_p_q=res["klpq_pre"].mean() / t_star if t_star else np.nan,
                             median_M_tstar=np.median(res["M_tstar"]), state_oracle_M_tstar=t_star)])
    s = tab.set_index("detector")
    rows = [("A", "recomputed indicators == saved (exact)", str(chk["A"]), chk["A"])]
    if "G_relX" in res:
        g = {k: np.median(res[f"G_{k}"]) for k in ("relX", "relY", "rho")}
        rows.append(("G", "median |sig~ - sig_true|/sig_true (X; Y), |rho~ - rho| days t*+100..n (< 1e-3)",
                     f"{g['relX']:.1e}; {g['relY']:.1e}; {g['rho']:.1e}", max(g.values()) < 1e-3))
    if "I_equal" in chk:
        rows.append(("I", "beta_post = 0.70: filter == forecaster (exact); max |q_t - p| (< 1e-8)",
                     f"{chk['I_equal']}; {chk['I_maxdev']:.1e}", chk["I_equal"] and chk["I_maxdev"] < 1e-8))
    if e11.is_break(t_star, bp):
        mo, st = s.loc["mo_default"], s.loc["state_matched"]
        rows += [("K", "model(default) rejection <= state oracle (matched)",
                  f"{mo.rejection:.4f} vs {st.rejection:.4f}", bool(mo.rejection <= st.rejection)),
                 ("K", "model(default) median delay >= state oracle (matched)",
                  f"{mo.delay_median:.0f} vs {st.delay_median:.0f}",
                  bool(not np.isfinite(st.delay_median) or mo.delay_median >= st.delay_median))]
    checks = pd.DataFrame([dict(key, check=c, what=w, value=v, result="PASS" if ok else "FAIL")
                           for c, w, v, ok in rows])
    return tab, tests, checks, pay


# --------------------------------------------------------------------------- main
def single(args):
    t_star, bp = e11.parse_scenario(args.scenario)
    lv, t_all, nc = args.level, time.time(), 1 if args.smoke else None
    tag = "_smoke" if args.smoke else ""
    B = 500 if args.smoke else CAL_B
    print(f"model oracle: scenario t*={t_star}, beta_post={bp:g}, alpha=beta={lv:g}, M={args.M}{' (smoke)' * args.smoke}")

    cal = calibrate([bp], [lv], B, CAL_SEED, nc, tag)
    thr = thresholds(cal, B, CAL_SEED)
    gammas = {(r.beta_post, r.level, r.window): r.gamma_cal for r in thr.itertuples()}
    h_tab, logbet = null_stats(cal)

    saved = {lv: e11.load_saved(t_star, bp, lv, args.M, args.seed)}
    res, chk, ex = run_model(t_star, bp, [bp], [lv], args.M, args.seed, nc, saved, gammas, check_I=True)[(bp, lv)]
    saved_j = {lv: e11.load_saved(N, 0.85, lv, args.M, args.seed)}
    j_res = run_model(N, 0.85, [bp], [lv], args.M, args.seed, nc, saved_j, gammas)
    size = size_table(j_res, thr, j_res[(bp, lv)][0]["logw_pre"].size)
    with np.load(e11.cache_path(t_star, bp, lv, args.M, args.seed)) as z:
        state = {k: z[k] for k in ("alarm_matched", "alarm_day1")}
    tab, tests, checks, pay = analyse(t_star, bp, lv, res, chk, saved[lv], state)
    hpass = bool((h_tab.z_E.abs() < 4).all() and (h_tab.z_M.abs() < 4).all())
    checks = pd.concat([checks, pd.DataFrame([
        dict(check="H", what="null: |z| of mean E_t - 1 and mean M_t - t at t in T_CHECK (< 4)",
             value=f"max {h_tab.z_E.abs().max():.2f}; {h_tab.z_M.abs().max():.2f}", result="PASS" if hpass else "FAIL"),
        dict(check="J", what="size on saved t* = 1000 paths: calibrated ~ 10%, default < 10%",
             value="; ".join(f"{r.detector} {r.size:.3f}" for r in size.itertuples()),
             result="PASS" if (size.result == "PASS").all() else "FAIL"),
        dict(check="A(J)", what="recomputed null indicators == saved (exact)", value=str(j_res[(bp, lv)][1]["A"]),
             result="PASS" if j_res[(bp, lv)][1]["A"] else "FAIL")])], ignore_index=True)

    drop = ["scenario", "t_star", "beta_post", "level"]
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        print("\n=== thresholds (0.9-quantile of max M_t on fresh null paths) vs gamma = n/iota ===")
        print(thr.to_string(index=False))
        print("\n=== CHECK J: size on the independent null set (saved t* = 1000 paths) ===")
        print(size.to_string(index=False))
        print("\n=== CHECK H: null moments of E_t and M_t ===")
        print(h_tab.to_string(index=False))
        print("\n=== null daily log-bet: mean log E_t vs -mean KL(p || q_t) (calibration paths) ===")
        print(logbet.to_string(index=False))
        print("\n=== what the model oracle pays before the break (state oracle: log-wealth 0, M_t* = t*) ===")
        print(pay.drop(columns=drop).to_string(index=False))
        print("\n=== rejection rate by day 1000 and delays (alarm day - t*, alarms after t*) ===")
        print(tab.drop(columns=drop).to_string(index=False))
        print("\n=== paired tests vs theirs (McNemar; delay diff = model oracle - theirs, bootstrap 95% CI) ===")
        print(tests.drop(columns=drop).to_string(index=False))
    print("\n=== checks ===")
    print(checks[["check", "what", "value", "result"]].to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    stem = paths.DERIVED / f"exp12b_{args.scenario}_a{lv:g}{tag}"
    np.savez_compressed(OUT / f"exp12b_examples_{args.scenario}_a{lv:g}{tag}.npz", **ex, t_star=t_star, level=lv)
    thr.to_csv(OUT / f"thresholds_model_oracle{tag}.csv", index=False)
    for name, df in dict(summary=tab, tests=tests, checks=checks, size=size, null=h_tab, logbet=logbet,
                         prebreak=pay).items():
        df.to_csv(f"{stem}_{name}.csv", index=False)
    print(f"\nwrote {stem.name}_*.csv, edet/thresholds_model_oracle{tag}.csv; total {time.time() - t_all:.0f}s")


# --------------------------------------------------------------------------- grid
def load_state(t, bp, lv, M, seed):
    with np.load(e11.cache_path(t, bp, lv, M, seed)) as z:
        return {k: z[k] for k in ("alarm_matched", "alarm_day1")}


def job_path(t, bp_dgp, bp, lv, M, seed):
    return OUT / f"mo_{e11.scenario_name(t, bp_dgp)}_bp{bp:g}_a{lv:g}_M{M}_s{seed}.npz"


def _calib_job(bp):
    calibrate([bp], LEVELS, CAL_B, CAL_SEED, None)


def _scenario_job(args):
    """Model oracle on the saved paths of (t, bp_dgp) for each bp in bps and both levels; per-path cache."""
    t, bp_dgp, bps, gammas, M, seed, force = args
    if not force and all(job_path(t, bp_dgp, bp, lv, M, seed).exists() for bp in bps for lv in LEVELS):
        return
    saved = {lv: e11.load_saved(t, bp_dgp, lv, M, seed) for lv in LEVELS}
    out = run_model(t, bp_dgp, bps, LEVELS, M, seed, None, saved, gammas, check_I=e11.is_break(t, bp_dgp))
    for (bp, lv), (res, chk, ex) in out.items():
        np.savez_compressed(job_path(t, bp_dgp, bp, lv, M, seed), **res, **{f"chk_{k}": v for k, v in chk.items()},
                            **{f"ex_{k}": v for k, v in ex.items()})


def load_job(t, bp_dgp, bp, lv, M, seed):
    with np.load(job_path(t, bp_dgp, bp, lv, M, seed)) as z:
        return ({k: z[k] for k in z.files if not k.startswith(("chk_", "ex_"))},
                {k[4:]: z[k].item() for k in z.files if k.startswith("chk_")})


COLS = {"theirs": "grey", "state_matched": "#2a78d6", "mo_cal_matched": "#eb6834"}
LABELS = {"theirs": "theirs (Joint)", "state_matched": "state oracle (knows t*)",
          "mo_cal_matched": "model oracle (knows β_post), calibrated"}


def _plot(tab, path, kind):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for i, lv in enumerate(LEVELS):
        for j in range(2):
            ax = axes[i, j]
            g, x, title, xlabel = e11._panels(axes, tab, lv, j)
            if kind == "delay":
                g = g[[e11.is_break(t, b) for t, b in zip(g.t_star, g.beta_post)]]
            for det, dx in (("theirs", 0), ("state_matched", -1), ("mo_cal_matched", 1)):
                o = g[g.detector == det]
                off, col = dx * (8 if j == 0 else 0.004), COLS[det]
                if kind == "power":
                    y, yerr, lab = o.rejection, 2 * o.se, f"{LABELS[det]} ± 2 SE"
                else:
                    y = o.delay_median
                    yerr, lab = np.vstack([y - o.delay_q1, o.delay_q3 - y]), f"{LABELS[det]}: median, IQR"
                if det == "theirs":
                    ax.plot(o[x], y, "-o", color=col, lw=1.5, ms=3, label=LABELS[det])
                else:
                    ax.errorbar(o[x] + off, y, yerr=yerr, fmt="o", mfc="white", mec=col, ecolor=col, ms=5,
                                capsize=2, lw=1, label=lab)
            if kind == "power":
                ax.axhline(IOTA, color="grey", ls="--", lw=0.8, label="nominal size 10%")
            ax.set_title(f"{title}, α = β = {lv}", fontsize=9)
            ax.set_xlabel(xlabel)
        axes[i, 0].set_ylabel("rejection rate by day 1000" if kind == "power" else "delay (alarm day − t*)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def grid(args):
    stem = paths.DERIVED / f"exp12b_grid_M{args.M}_s{args.seed}"
    names = ("summary", "tests", "checks", "prebreak", "size", "thresholds", "null", "logbet")
    if not args.plot_only:
        t0 = time.time()
        OUT.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.jobs) as ex:
            list(ex.map(_calib_job, MO_BP))
        cal = {(bp, lv): dict(np.load(calib_path(bp, lv, CAL_B, CAL_SEED, ""))) for bp in MO_BP for lv in LEVELS}
        thr = thresholds(cal, CAL_B, CAL_SEED)
        thr.to_csv(OUT / "thresholds_model_oracle.csv", index=False)
        gammas = {(r.beta_post, r.level, r.window): r.gamma_cal for r in thr.itertuples()}
        print(f"calibration ready in {time.time() - t0:.0f}s", flush=True)
        jobs = [(t, bp, (bp,)) for t, bp in e11.GRID if e11.is_break(t, bp)] + [(N, 0.85, MO_BP)]
        with ProcessPoolExecutor(args.jobs) as ex:
            list(ex.map(_scenario_job, [(t, b, bps, gammas, args.M, args.seed, args.force) for t, b, bps in jobs]))
        print(f"model oracle runs ready in {time.time() - t0:.0f}s", flush=True)

        h_tab, logbet = null_stats(cal)
        j_res = {(bp, lv): load_job(N, 0.85, bp, lv, args.M, args.seed) + ({},) for bp in MO_BP for lv in LEVELS}
        size = size_table(j_res, thr, args.M)
        parts, triv = [], []
        for t, bp in e11.GRID:
            for lv in LEVELS:
                saved, state = e11.load_saved(t, bp, lv, args.M, args.seed), load_state(t, bp, lv, args.M, args.seed)
                if np.isclose(bp, BETA_PRE):                    # trivial model oracle: theirs and state oracle only
                    th = M_WIN - 1 + saved["rl_covar"][:args.M, -1]
                    key = dict(scenario=e11.scenario_name(t, bp), t_star=t, beta_post=bp, level=lv)
                    triv += [dict(key, detector=k, **e11.summarise(v, t, args.M)) for k, v in
                             (("theirs", th), ("state_matched", state["alarm_matched"]),
                              ("state_day1", state["alarm_day1"]))]
                    continue
                res, chk = load_job(t, bp if t < N else 0.85, bp, lv, args.M, args.seed)
                parts.append(analyse(t, bp, lv, res, chk, saved, state))
        tab, tests, checks, pay = (pd.concat([p[i] for p in parts], ignore_index=True) for i in range(4))
        tab = pd.concat([tab, pd.DataFrame(triv)], ignore_index=True)
        gl = []
        for (bp, lv), h in h_tab.groupby(["beta_post", "level"]):
            gl.append(dict(scenario="null", t_star=N, beta_post=bp, level=lv, check="H(E)",
                           what="null: max |z| of mean E_t - 1 (< 4)", value=f"{h.z_E.abs().max():.2f}",
                           result="PASS" if (h.z_E.abs() < 4).all() else "FAIL"))
            gl.append(dict(scenario="null", t_star=N, beta_post=bp, level=lv, check="H(M)",
                           what="null: max |z| of mean M_t - t (< 4; heavy-tailed)", value=f"{h.z_M.abs().max():.2f}",
                           result="PASS" if (h.z_M.abs() < 4).all() else "FAIL"))
        for r in size.itertuples():
            gl.append(dict(scenario="t1000_b085", t_star=N, beta_post=r.beta_post, level=r.level, check="J",
                           what=f"size {r.detector} (calibrated ~ 10%, default < 10%)", value=f"{r.size:.3f}",
                           result=r.result))
        checks = pd.concat([checks, pd.DataFrame(gl)], ignore_index=True)
        for name, df in zip(names, (tab, tests, checks, pay, size, thr, h_tab, logbet)):
            df.to_csv(f"{stem}_{name}.csv", index=False)
    tab, tests, checks, pay, size, thr, h_tab, logbet = (pd.read_csv(f"{stem}_{n}.csv") for n in names)

    f = lambda v: f"{v:.3f}"
    idx = ["level", "t_star", "beta_post"]
    dets = ["theirs", "state_matched", "mo_default", "mo_cal_matched", "mo_cal_day1"]
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 40):
        print("\n=== thresholds vs gamma = n/iota = 10,000 ===")
        print(thr[["beta_post", "level", "window", "gamma_cal", "gamma_cal_se", "default_over_cal",
                   "size_default_calset"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print("\n=== size on the saved t* = 1000 paths (CHECK J) ===")
        print(size.pivot_table(index=["level", "beta_post"], columns="detector", values="size").to_string(float_format=f))
        print("\n=== rejection rate by day 1000 ===")
        print(tab.pivot_table(index=idx, columns="detector", values="rejection")[dets].to_string(float_format=f))
        print("\n=== detected after t* (share) ===")
        print(tab.pivot_table(index=idx, columns="detector", values="share_detected")[dets].to_string(float_format=f))
        print("\n=== pre-break alarm share ===")
        print(tab.pivot_table(index=idx, columns="detector", values="prebreak_share")[dets].to_string(float_format=f))
        print("\n=== delays (alarm day - t*, alarms after t*): median [IQR] ===")
        d = tab[[e11.is_break(t, b) for t, b in zip(tab.t_star, tab.beta_post)]].assign(
            delay=lambda x: x.apply(lambda r: f"{r.delay_median:.0f} [{r.delay_q1:.0f}, {r.delay_q3:.0f}]", 1))
        print(d.pivot_table(index=idx, columns="detector", values="delay", aggfunc="first")[dets].to_string())
        print("\n=== paired delay difference vs theirs (median, bootstrap 95% CI) and McNemar p ===")
        tt = tests.assign(diff=lambda x: x.apply(
            lambda r: f"{r.delay_diff_median:.0f} ({r.ci_median_lo:.0f}, {r.ci_median_hi:.0f}); p={r.mcnemar_p:.2g}", 1))
        print(tt.pivot_table(index=idx, columns="detector", values="diff", aggfunc="first").to_string())
        print("\n=== what the model oracle pays before the break ===")
        print(pay[idx + ["mean_logwealth_at_tstar", "se", "mean_minus_cum_KL_p_q", "mean_daily_KL_p_q",
                         "median_M_tstar", "state_oracle_M_tstar"]].to_string(index=False, float_format=f))
        print("\n=== null daily log-bet (calibration paths) ===")
        print(logbet.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        bad = checks[checks.result == "FAIL"]
        print(f"\n=== checks: {len(checks) - len(bad)}/{len(checks)} PASS ===")
        if len(bad):
            print(bad[idx + ["check", "what", "value"]].to_string(index=False))
    paths.ensure_dirs()
    _plot(tab, paths.FIGURES / "exp12b_power.png", "power")
    _plot(tab, paths.FIGURES / "exp12b_delays.png", "delay")
    print(f"\nwrote {stem.name}_*.csv, figures/exp12b_power.png, exp12b_delays.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="t400_b085")
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="first seed chunk only (500 paths), B = 500")
    ap.add_argument("--grid", action="store_true", help="exp 11's grid, both levels")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    grid(args) if args.grid else single(args)


if __name__ == "__main__":
    main()
