"""BAND MIXTURE joint e-SR detector (K = 1): the first realistic e-detector, same information as theirs (0/1 misses).

Average of G = 23 constant-bet SR detectors on a fixed grid of miss-rate multipliers (src/edetectors.band_grid:
sector miss rate x r_v, bank miss rate given a sector miss x r_c, r_v in {0.7, 1, 1.25, 1.5, 2, 3},
r_c in {1, 1.5, 2, 3}, without the null (1, 1)); it does not know beta_post, t* or the state. Steps:
  (a) coverage: mean post-break band frequencies for beta_post in {0.75, 0.80, 0.85} on SEPARATE DGP paths
      (t* = 0, seed 2028) and the nearest grid point by KL(qbar || q_g);
  (b) calibration: the null is i.i.d. bands with probabilities p, so thresholds are the 0.9-quantile of the window
      max on i.i.d. categories (B = 20,000, seed 2027), for the mixture and each grid point; default gamma = n/iota;
  (c) the detectors on the saved break paths (indicators only): mixture (default / calibrated matched / calibrated
      day 1) and the grid oracle (the single grid point nearest the true qbar), vs theirs (saved Joint run
      lengths), the state oracle (exp 11 cache) and the model oracle (exp 12b summary);
  (d) size on the Milestone B null paths (M = 5000) and the saved t* = 1000 break-set paths (M = 2000).
Checks Cov, H, J, Bound print PASS/FAIL.

Usage: python experiments/13_band_mixture_k1.py --scenario t400_b085 --level 0.95 [--smoke]
"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd

from src import edetectors as ed, null_sims, oracle, paths, sims_io

e11 = importlib.import_module("11_oracle_k1")
N, M_WIN, IOTA, NU, GAMMA = e11.N, e11.M_WIN, e11.IOTA, e11.NU, e11.GAMMA
LEVELS = e11.LEVELS
CAL_B, CAL_SEED, CAL_Q, CAL_CHUNK = 20_000, 2027, 1 - IOTA, 1000
COV_M, COV_SEED, COV_BP = 500, 2028, (0.75, 0.80, 0.85)
NULL_M = 5000
T_CHECK = (1, 10, 50, 250, 500, 750, 1000)
T_H = 50       # check H uses t <= T_H: Var M_t grows like (sum_j q_j^2/p_j)^t (1.31^t for (3, 3) at 0.95), so for
               # larger t the sample mean is dominated by rare paths and its z-score is meaningless (shown only)
CHUNK = 500
DETECTORS = {"mix_default": ("mixture", "matched", None), "mix_cal_matched": ("mixture", "matched", "matched"),
             "mix_cal_day1": ("mixture", "day1", "day1"), "go_default": ("go", "matched", None),
             "go_cal_matched": ("go", "matched", "matched")}       # name: (detector, alarm window, calibrated?)
OUT = paths.DERIVED / "edet"


def grid(lv):
    return ed.band_grid(lv, lv)


def g_name(label):
    return f"g_{label[0]:g}_{label[1]:g}"


# --------------------------------------------------------------------------- (a) coverage
def coverage(M, tag):
    """Mean band frequencies over days 1..n of t* = 0 paths (seed COV_SEED), per (beta_post, level)."""
    f = OUT / f"coverage_band_mixture_M{M}_s{COV_SEED}{tag}.csv"
    if f.exists():
        return pd.read_csv(f)
    rows = []
    for bp in COV_BP:
        t0, freq = time.time(), {lv: [] for lv in LEVELS}
        for _, tr in oracle.truth_chunks(0, bp, M, COV_SEED, chunk=min(M, CHUNK)):
            for lv in LEVELS:
                iv, ic = oracle.indicators(tr, *oracle.forecasts(tr, lv, NU))
                freq[lv].append(np.eye(3)[ed.categories(iv, ic[:, 0])].mean(1))
        for lv in LEVELS:
            fr = np.concatenate(freq[lv])
            qbar, se = fr.mean(0), fr.std(0, ddof=1) / np.sqrt(len(fr))
            Q, labels = grid(lv)
            klg = oracle.kl(qbar, Q)
            g = int(np.argmin(klg))
            rv = (qbar[1] + qbar[2]) / (1 - lv)
            rc = qbar[2] / (qbar[1] + qbar[2]) / (1 - lv)
            rows.append(dict(beta_post=bp, level=lv, M=len(fr), q0=qbar[0], q1=qbar[1], q2=qbar[2], se_q1=se[1],
                             se_q2=se[2], r_v_hat=rv, r_c_hat=rc, nearest=g_name(labels[g]), nearest_r_v=labels[g][0],
                             nearest_r_c=labels[g][1], kl_nearest=klg[g], kl_p=oracle.kl(qbar, oracle.p_null(lv)),
                             inside=bool(min(ed.R_V) <= rv <= max(ed.R_V) and min(ed.R_C) <= rc <= max(ed.R_C))))
        print(f"  coverage beta_post={bp:g}: {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------- (b) calibration
def calib_path(lv, B, tag):
    return OUT / f"calib_band_mixture_a{lv:g}_B{B}_s{CAL_SEED}{tag}.npz"


def calibrate(B, tag):
    """Window maxima of the mixture and of every grid point on i.i.d. null bands (common uniforms across levels)."""
    out = {}
    for lv in LEVELS:
        f = calib_path(lv, B, tag)
        if not f.exists():
            t0, p = time.time(), oracle.p_null(lv)
            Q = grid(lv)[0]
            rng = np.random.default_rng(CAL_SEED)
            res = {}
            for s in range(0, B, CAL_CHUNK):
                U = rng.random((min(CAL_CHUNK, B - s), N))
                Z = ((U >= p[0]).astype(np.int8) + (U >= p[0] + p[1])).astype(np.int8)
                M_mix, M = ed.e_sr_mixture(Z, Q, p, return_components=True)
                mx_mix, mx_comp = ed.window_max(M_mix), ed.window_max(np.moveaxis(M, -1, -2))   # comp: [paths, G]
                for w in ed.WINDOWS:
                    res.setdefault(f"max_mix_{w}", []).append(mx_mix[w])
                    res.setdefault(f"max_comp_{w}", []).append(mx_comp[w])
                res.setdefault("Mmix_tc", []).append(M_mix[:, np.array(T_CHECK) - 1])
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, **{k: np.concatenate(v) for k, v in res.items()})
            print(f"  calibration level {lv:g}: B={B} in {time.time() - t0:.0f}s", flush=True)
        out[lv] = dict(np.load(f))
    return out


def thresholds(cal, n_boot=200):
    rows = []
    rng = np.random.default_rng(0)
    for lv, r in cal.items():
        labels = grid(lv)[1]
        B = r["max_mix_matched"].size
        idx = rng.integers(0, B, (n_boot, B))
        for w in ed.WINDOWS:
            for det, x in [("mixture", r[f"max_mix_{w}"])] + [(g_name(l), r[f"max_comp_{w}"][:, g])
                                                             for g, l in enumerate(labels)]:
                g = np.quantile(x, CAL_Q)
                rows.append(dict(detector=det, level=lv, window=w, gamma_default=GAMMA, gamma_cal=g,
                                 gamma_cal_se=np.quantile(x[idx], CAL_Q, axis=1).std(), log10_gamma_cal=np.log10(g),
                                 size_default_calset=(x >= GAMMA).mean(), B=B, seed=CAL_SEED))
    return pd.DataFrame(rows)


def null_moments(cal):
    """CHECK H: mean M_mix_t ~ t on the calibration paths."""
    rows = []
    for lv, r in cal.items():
        for j, t in enumerate(T_CHECK):
            x = r["Mmix_tc"][:, j]
            rows.append(dict(level=lv, t=t, mean_M=x.mean(), z_M=(x.mean() - t) / (x.std(ddof=1) / np.sqrt(x.size))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (c) detectors on saved paths
def run_detectors(I_VaR, I_CoVaR, lv, g_star, gam):
    """Alarm days per detector, plus log M^(g*) - log M_mix: max over days and at the mixture's alarm."""
    p, Q = oracle.p_null(lv), grid(lv)[0]
    res = {}
    for s in range(0, len(I_VaR), CHUNK):
        sl = slice(s, s + CHUNK)
        M_mix, M = ed.e_sr_mixture(ed.categories(I_VaR[sl], I_CoVaR[sl, 0]), Q, p, return_components=True)
        Mg = M[..., g_star]
        for det, (d, w, cal) in DETECTORS.items():
            res.setdefault(f"alarm_{det}", []).append(ed.alarms(M_mix if d == "mixture" else Mg,
                                                                gam[(d, w if cal else None)])[w])
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.log(Mg) - np.log(M_mix)
        res.setdefault("gap_max", []).append(np.nanmax(gap, 1))
        a = res["alarm_mix_cal_matched"][-1]
        res.setdefault("gap_at_alarm", []).append(np.where(
            np.isfinite(a), gap[np.arange(len(a)), np.where(np.isfinite(a), a, 1).astype(int) - 1], np.nan))
    return {k: np.concatenate(v) for k, v in res.items()}


def gammas_for(thr, lv, g_star_name):
    t = thr[thr.level == lv].set_index(["detector", "window"]).gamma_cal
    gam = {("mixture", None): GAMMA, ("go", None): GAMMA}
    for w in ed.WINDOWS:
        gam[("mixture", w)], gam[("go", w)] = t[("mixture", w)], t[(g_star_name, w)]
    return gam


def size_table(sets, B):
    rows = []
    se_cal = np.sqrt(CAL_Q * IOTA / B)
    for name, res in sets.items():
        for det, (_, _, cal) in DETECTORS.items():
            a = res[f"alarm_{det}"]
            rate = np.isfinite(a).mean()
            se = np.sqrt(rate * (1 - rate) / a.size)
            tol = 3 * np.hypot(se, se_cal)
            ok = rate < IOTA if cal is None else abs(rate - IOTA) <= tol
            rows.append(dict(null_set=name, detector=det, M=a.size, size=rate, se=se,
                             tolerance=np.nan if cal is None else tol, result="PASS" if ok else "FAIL"))
    return pd.DataFrame(rows)


def analyse(t_star, bp, lv, res, saved, state, mo_row):
    M = res["alarm_mix_default"].size
    theirs = M_WIN - 1 + saved["rl_covar"][:M, -1]
    days = {"theirs": theirs, **{det: res[f"alarm_{det}"] for det in DETECTORS}}
    if state is not None:
        days["state_matched"] = state["alarm_matched"][:M]
    key = dict(scenario=e11.scenario_name(t_star, bp), t_star=t_star, beta_post=bp, level=lv)
    tab = pd.DataFrame([dict(key, detector=k, **e11.summarise(v, t_star, M)) for k, v in days.items()])
    if mo_row is not None:
        tab = pd.concat([tab, pd.DataFrame([dict(mo_row, detector="model_cal_matched (exp 12b)")])], ignore_index=True)
    tests = []
    pairs = [("theirs", det) for det in DETECTORS] + [("go_default", "mix_default"),
                                                       ("go_cal_matched", "mix_cal_matched")]
    for ref, det in pairs:
        b, c, p_mc = e11.mcnemar(np.isfinite(days[ref]), np.isfinite(days[det]))
        pdl = e11.paired_delay(days[ref], days[det], t_star)
        tests.append(dict(key, detector=det, vs=ref, mcnemar_ref_only=b, mcnemar_det_only=c, mcnemar_p=p_mc,
                          n_pairs=pdl["n_pairs"], delay_diff_median=pdl["diff_median"],
                          ci_median_lo=pdl["ci_median"][0], ci_median_hi=pdl["ci_median"][1],
                          delay_diff_mean=pdl["diff_mean"], ci_mean_lo=pdl["ci_mean"][0], ci_mean_hi=pdl["ci_mean"][1]))
    return tab, pd.DataFrame(tests)


# --------------------------------------------------------------------------- main
def single(args):
    t_star, bp = e11.parse_scenario(args.scenario)
    lv, t_all = args.level, time.time()
    tag = "_smoke" if args.smoke else ""
    B, M_cov, M_null, M = (2000, 100, 500, 500) if args.smoke else (CAL_B, COV_M, NULL_M, args.M)
    print(f"band mixture: scenario t*={t_star}, beta_post={bp:g}, alpha=beta={lv:g}, M={M}{' (smoke)' * args.smoke}")

    cov = coverage(M_cov, tag)
    cal = calibrate(B, tag)
    thr = thresholds(cal)
    h_tab = null_moments(cal)
    labels = grid(lv)[1]
    crow = cov[(cov.level == lv) & np.isclose(cov.beta_post, bp)].iloc[0]
    g_star = labels.index((crow.nearest_r_v, crow.nearest_r_c))
    gam = gammas_for(thr, lv, crow.nearest)

    saved = e11.load_saved(t_star, bp, lv, args.M, args.seed)
    res = run_detectors(saved["I_VaR"][:M], saved["I_CoVaR"][:M], lv, g_star, gam)
    nb, _ = sims_io.load_sim(null_sims.name(1, lv, NULL_M, args.seed))
    j = e11.load_saved(N, 0.85, lv, args.M, args.seed)
    null_res = {f"Milestone B null (t*=n, M={M_null})": run_detectors(nb["I_VaR"][:M_null], nb["I_CoVaR"][:M_null],
                                                                      lv, g_star, gam),
                f"break set t*=1000 (M={M})": run_detectors(j["I_VaR"][:M], j["I_CoVaR"][:M], lv, g_star, gam)}
    size = size_table(null_res, B)

    sp = e11.cache_path(t_star, bp, lv, args.M, args.seed)
    state = dict(np.load(sp)) if sp.exists() else None
    mf = paths.DERIVED / f"exp12b_{args.scenario}_a{lv:g}_summary.csv"
    mo_row = None
    if mf.exists():
        m = pd.read_csv(mf)
        mo_row = m[m.detector == "mo_cal_matched"].iloc[0].drop("detector").to_dict()
    tab, tests = analyse(t_star, bp, lv, res, saved, state, mo_row)

    G = len(labels)
    zh = h_tab[(h_tab.level == lv) & (h_tab.t <= T_H)].z_M
    gap_all = max(np.nanmax(r["gap_max"]) for r in [res, *null_res.values()])
    cv = cov[cov.level == lv]
    checks = pd.DataFrame([
        dict(check="Cov", what="(r_v_hat, r_c_hat) inside the grid box, beta_post " + "/".join(f"{b:g}" for b in COV_BP),
             value="; ".join(f"({r.r_v_hat:.2f}, {r.r_c_hat:.2f})" for r in cv.itertuples()),
             result="PASS" if cv.inside.all() else "FAIL"),
        dict(check="H", what=f"null: |z| of mean M_mix_t - t at t <= {T_H} (< 4)",
             value=f"max {zh.abs().max():.2f}", result="PASS" if (zh.abs() < 4).all() else "FAIL"),
        dict(check="J", what="size on both null sets: calibrated ~ 10% (3 SE), default < 10%",
             value=f"{(size.result == 'PASS').sum()}/{len(size)}", result="PASS" if (size.result == "PASS").all() else "FAIL"),
        dict(check="Bound", what=f"max pathwise log M^(g*) - log M_mix <= log G = {np.log(G):.3f}",
             value=f"{gap_all:.3f}", result="PASS" if gap_all <= np.log(G) + 1e-9 else "FAIL")])
    learn = pd.DataFrame([dict(grid_oracle=crow.nearest, kl_qbar_gstar=crow.kl_nearest, log_G=np.log(G),
                               median_gap_at_mix_alarm=np.nanmedian(res["gap_at_alarm"]),
                               max_gap=np.nanmax(res["gap_max"]))])

    drop = ["scenario", "t_star", "beta_post", "level"]
    with pd.option_context("display.width", 230, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        print("\n=== (a) coverage: mean band frequencies on separate t* = 0 paths (seed 2028) vs grid ===")
        print(cov.to_string(index=False))
        print(f"\n=== (b) thresholds (0.9-quantile of window max, i.i.d. null bands, B={B}): mixture and g* ===")
        print(thr[(thr.level == lv) & thr.detector.isin(["mixture", crow.nearest])].to_string(index=False))
        print("\n=== CHECK H: null mean of M_mix_t ===")
        print(h_tab[h_tab.level == lv].to_string(index=False))
        print("\n=== (d) CHECK J: size ===")
        print(size.to_string(index=False))
        print("\n=== (c) rejection rate by day 1000 and delays (alarm day - t*, alarms after t*) ===")
        print(tab.drop(columns=drop).to_string(index=False))
        print("\n=== paired tests (McNemar; delay diff = detector - vs, bootstrap 95% CI) ===")
        print(tests.drop(columns=drop).to_string(index=False))
        print("\n=== learning cost: log M^(g*) - log M_mix (bounded by log G) ===")
        print(learn.to_string(index=False))
    print("\n=== checks ===")
    print(checks.to_string(index=False))

    stem = paths.DERIVED / f"exp13_{args.scenario}_a{lv:g}{tag}"
    np.savez_compressed(OUT / f"bm_{args.scenario}_a{lv:g}_M{M}_s{args.seed}{tag}.npz", **res, g_star=g_star)
    thr.to_csv(OUT / f"thresholds_band_mixture{tag}.csv", index=False)
    for name, df in dict(coverage=cov, thresholds=thr, size=size, summary=tab, tests=tests, checks=checks,
                         null=h_tab, learning=learn).items():
        df.to_csv(f"{stem}_{name}.csv", index=False)
    print(f"\nwrote {stem.name}_*.csv, edet/thresholds_band_mixture{tag}.csv; total {time.time() - t_all:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="t400_b085")
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="500 break/null paths, B = 2000, coverage on 100 paths")
    single(ap.parse_args())


if __name__ == "__main__":
    main()
