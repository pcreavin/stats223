"""Experiment 17: screen model-side ("forecaster") breaks: the market is unchanged, the bank's model goes wrong.

K = 1, DCC-GARCH-t5 market with the pre-break parameters throughout (no market break). Up to day 0 the bank issues
VaR/CoVaR from a filter with the true parameters (sigma-hat = sigma, rho-hat = rho after the 5001-day burn); from
day 0 it switches to a flawed model. Only the forecasts change. Scenarios (strength list starts with "none"):
  understated   VaR and CoVaR multiplied by u < 1                      u in 1, .95, .9, .85, .8, .75, .7
  var_only      VaR multiplied by u, CoVaR correct                      same u
  link          CoVaR from k * rho-hat_t, k = rho_bar / 0.5            rho_bar in 0.5, 0.4, 0.25, 0
  tails         VaR and CoVaR from t_nu_b (unit variance), nu_b = inf: normal quantile and bivariate-normal CoVaR
                                                                        nu_b in 5, 7, 10, inf
One market simulation (400 x 5000 days) shared by every row and both levels (common random numbers). Measures per
row: sector / joint rates, lag-1 ratios, evidence in nats per 1000 days (break at day 0): UC part KL(pi || p),
misses-only (exp 15 band_only_info, best bettor), oracle mean KL(q_t || p) and the model-implied UC KL(q-bar || p)
on the first 200 paths x 1000 days. Verdict as in SCENARIOS.md (exp 15 verdict()).

Usage: python experiments/17_forecaster_breaks.py [--stage screen|plot|all] [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
from scipy.interpolate import CubicSpline

from src import dgp, oracle, paths

_spec = importlib.util.spec_from_file_location("exp15", paths.ROOT / "experiments" / "15_clustering_screen.py")
exp15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp15)

LEVELS, NU, E = (0.9, 0.95), 5.0, 5001
N_PATHS, N_DAYS, OR_PATHS, OR_N = 400, 5000, 200, 1000
SMOKE = dict(n_paths=30, n_days=1000, or_paths=30, or_n=1000)
SEED = 17000
LOG_GAMMA, COMFORT = exp15.LOG_GAMMA, exp15.COMFORT
RHO_BAR = 0.5                                       # off-diagonal of Qbar: the mean level of the bank-sector link
CEILING = {0.9: 1.693, 0.95: 1.637}                 # exp 16: dependence-only joint ceiling, x nominal
TOL_ORACLE_NONE, TOL_JENSEN, TOL_FILTER = 1e-6, 1e-6, 1e-8

SCEN = {
    "understated": dict(label="1 understated risk (VaR and CoVaR × u)", xname="u",
                        strengths=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7),
                        story="the bank's model understates risk (short estimation window, optimistic calibration)"),
    "var_only": dict(label="2 understated VaR only (VaR × u)", xname="u",
                     strengths=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7),
                     story="the sector VaR model understates risk; the CoVaR model is right"),
    "link": dict(label="3 ignores the systemic link (ρ̂ shrunk)", xname="mean ρ̂",
                 strengths=(0.5, 0.4, 0.25, 0.0),
                 story="the bank models its own risk and ignores how it moves with the system"),
    "tails": dict(label="4 thin tails (bank assumes t_ν, ∞ = Gaussian)", xname="bank's ν",
                  strengths=(5.0, 7.0, 10.0, np.inf),
                  story="Gaussian / RiskMetrics-style model in a fat-tailed market"),
}
STRONGEST = {"understated": 0.7, "var_only": 0.7, "link": 0.0, "tails": np.inf}
C_UC, C_BAND, C_OR = "#257de0", "#f47230", "#00b894"           # validated categorical slots 1-3
C_SEC, C_JOINT = "#f2a600", "#ee7fac"                          # slots 4-5 (rates row)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e6e3"


def tag(smoke):
    return "_smoke" if smoke else ""


def fmt_strength(scen, s):
    if scen == "tails":
        return "∞" if not np.isfinite(s) else f"{s:g}"
    return f"{s:g}"


# =========================================================================== market (shared by all rows)
def simulate_market(m, n, seed):
    p = dgp.DGPParams(K=1, E=E, n=n, t_break=n, beta_post=0.7)          # t_break = n: no market break
    Y, S, R, St, Rt = dgp.simulate_and_filter(m, p, np.random.default_rng(seed), return_true=True)
    return dict(Y=Y, sig=S, rho=R[..., 0], sig_true=St, rho_true=Rt[..., 0])


def sub(tr, m, n):
    return {k: v[:m, :n] for k, v in tr.items()}


# =========================================================================== forecasters
def _joint_sf_normal(q, y, rho):
    r = np.sqrt(1 - rho * rho)
    f = lambda x: stats.norm.pdf(x) * stats.norm.sf((y - rho * x) / r)
    return integrate.quad(f, q, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200)[0]


@lru_cache(maxsize=None)
def covar_normal_table(level: float) -> CubicSpline:
    """Unit-variance bivariate-normal CoVaR c_N(rho): P(Z1 > z_level, Z2 > y) = (1 - level)^2, spline on a rho grid
    (cached to data/derived/covar_tables/)."""
    grid = np.linspace(-0.9995, 0.9995, 801)
    f = paths.DERIVED / "covar_tables" / f"normal_l{level:g}_g{grid.size}.npz"
    if f.exists():
        return CubicSpline(grid, np.load(f)["c"])
    q, target = stats.norm.ppf(level), (1 - level) ** 2
    c = np.array([optimize.brentq(lambda y: _joint_sf_normal(q, y, r) - target, -12, 12, xtol=1e-12) for r in grid])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, rho=grid, c=c)
    return CubicSpline(grid, c)


def forecasts(tr, lv, scen, s):
    """(VaR, CoVaR) issued by the bank's model; at "none" the expressions are those of oracle.forecasts."""
    sx, sy, rho = tr["sig"][..., 0], tr["sig"][..., 1], tr["rho"]
    var = sx * dgp.var_unit(lv, NU)
    covar = sy * dgp._c_of(rho, lv, lv, NU)
    if scen == "understated":
        return s * var, s * covar
    if scen == "var_only":
        return s * var, covar
    if scen == "link":
        k = s / RHO_BAR
        return var, sy * dgp._c_of(k * rho, lv, lv, NU)
    if scen == "tails":
        if s == NU:
            return var, covar
        if np.isfinite(s):
            return sx * dgp.var_unit(lv, s), sy * dgp._c_of(rho, lv, lv, s)
        return sx * stats.norm.ppf(lv), sy * covar_normal_table(lv)(rho)
    raise ValueError(scen)


def analytic_rho05(lv, scen, s):
    """Band probabilities at constant rho = 0.5 with sigma-hat = sigma (closed form up to quadrature)."""
    one = dict(sig=np.ones((1, 1, 2)), rho=np.full((1, 1), RHO_BAR))
    v, c = forecasts(one, lv, scen, s)
    sc = np.sqrt((NU - 2) / NU)
    return oracle.band_probs(v[0, 0] / sc, c[0, 0] / sc, RHO_BAR, NU)


# =========================================================================== one row
def evaluate(tr, tro, lv, scen, s):
    t0 = time.time()
    pn = oracle.p_null(lv)
    var, covar = forecasts(tr, lv, scen, s)
    Iv, Ic = exp15.indicators(tr, var, covar)
    Z = (Iv + Ic).astype(int)
    pi = np.array([(Z == j).mean() for j in range(3)])
    rv, rj = Iv.mean(1), Ic.mean(1)
    bo = exp15.band_only_info(Z, pn)
    # oracle on the first OR_PATHS x OR_N days
    vo, co = forecasts(tro, lv, scen, s)
    q = oracle.oracle_q(tro, vo, co, NU)
    qbar = q.mean((0, 1))
    Ivo, Ico = exp15.indicators(tro, vo, co)
    ds = (Ivo - (q[..., 1] + q[..., 2])).mean(1)                       # per-path simulated - model-implied
    dj = (Ico - q[..., 2]).mean(1)
    qa = analytic_rho05(lv, scen, s)
    row = dict(scenario=scen, label=SCEN[scen]["label"], strength=s, strength_label=fmt_strength(scen, s),
               is_none=(s == SCEN[scen]["strengths"][0]), level=lv,
               sector_rate=Iv.mean(), sector_rate_se=rv.std(ddof=1) / np.sqrt(rv.size), sector_nominal=1 - lv,
               joint_rate=Ic.mean(), joint_rate_se=rj.std(ddof=1) / np.sqrt(rj.size), joint_nominal=(1 - lv) ** 2,
               lag1_sector=exp15.lag_ratios(Iv, (1,))[0], lag1_joint=exp15.lag_ratios(Ic, (1,))[0],
               fano250=exp15.fano(Iv),
               uc_nats=1000 * float(oracle.kl(pi, pn)),
               **{f"band_{k}_nats": 1000 * v for k, v in bo.items() if k not in ("best", "best_by")},
               band_best_nats=1000 * bo["best"], band_best_by=bo["best_by"],
               oracle_nats=1000 * float(oracle.kl(q, pn).mean()), uc_model_nats=1000 * float(oracle.kl(qbar, pn)),
               q_sector_mean=qbar[1] + qbar[2], q_joint_mean=qbar[2],
               sub_sector_rate=Ivo.mean(), sub_joint_rate=Ico.mean(),
               z_sector=ds.mean() / (ds.std(ddof=1) / np.sqrt(ds.size)),
               z_joint=dj.mean() / (dj.std(ddof=1) / np.sqrt(dj.size)),
               q05_sector=qa[1] + qa[2], q05_joint=qa[2], kl05_nats=1000 * float(oracle.kl(qa, pn)),
               story=SCEN[scen]["story"])
    row["sector_x_nom"] = row["sector_rate"] / row["sector_nominal"]
    row["joint_x_nom"] = row["joint_rate"] / row["joint_nominal"]
    row["verdict"] = exp15.verdict(row["oracle_nats"], row["band_best_nats"])
    row["seconds"] = time.time() - t0
    ex = None
    if lv == 0.95 and s == STRONGEST[scen]:
        cnt = Ivo.sum(1)
        i0 = int(np.argsort(cnt, kind="stable")[len(cnt) // 2])
        v_ok, c_ok = forecasts(tro, lv, "understated", 1.0)
        ex = dict(var=vo[i0], covar=co[i0], var_true=v_ok[i0], covar_true=c_ok[i0],
                  ps=(q[i0, :, 1] + q[i0, :, 2]) / (1 - lv), pj=q[i0, :, 2] / (1 - lv) ** 2,
                  I_VaR=Ivo[i0], I_CoVaR=Ico[i0],
                  ps_all=((q[..., 1] + q[..., 2]) / (1 - lv)).ravel(), pj_all=(q[..., 2] / (1 - lv) ** 2).ravel(),
                  lag_s=np.array(exp15.lag_ratios(Iv, range(1, 31))), lag_j=np.array(exp15.lag_ratios(Ic, range(1, 31))))
    return row, ex


# =========================================================================== checks
def checks(df, tr, tro, smoke):
    out = []
    # C4: pre-break filter = truth
    e_sig = float(np.abs(tr["sig"] / tr["sig_true"] - 1).max())
    e_rho = float(np.abs(tr["rho"] - tr["rho_true"]).max())
    out.append(("C4", "filter = truth: max |σ̂/σ − 1|, max |ρ̂ − ρ|", f"{e_sig:.1e}, {e_rho:.1e}",
                e_sig < TOL_FILTER and e_rho < TOL_FILTER))
    for lv in LEVELS:
        # C1: none = dgp exactly
        v_ref, c_ref = oracle.forecasts(tr, lv, NU)
        vs = dgp.violation_sequences(tr["Y"], tr["sig"], tr["rho"][..., None], NU, lv, lv)
        for scen, d in SCEN.items():
            v, c = forecasts(tr, lv, scen, d["strengths"][0])
            dv = max(float(np.abs(v - v_ref).max()), float(np.abs(c - c_ref).max()))
            Iv, Ic = exp15.indicators(tr, v, c)
            same = np.array_equal(Iv, vs["I_VaR"]) and np.array_equal(Ic, vs["I_CoVaR"][:, 0])
            out.append(("C1", f"none = dgp forecasts and indicators exactly ({scen}, {lv})",
                        f"max |diff| {dv:.1e}, indicators equal {same}", dv == 0.0 and same))
        for r in df[np.isclose(df.level, lv) & df.is_none].itertuples():
            out.append(("C1", f"oracle evidence at none < {TOL_ORACLE_NONE} ({r.scenario}, {lv})",
                        f"{r.oracle_nats:.1e} nats/1000d (empirical UC {r.uc_nats:.3f}, sampling noise)",
                        r.oracle_nats < TOL_ORACLE_NONE))
    for r in df.itertuples():
        nm = f"{r.scenario} {r.strength_label}, {r.level}"
        out.append(("C2", f"sector rate vs model-implied, 3 SE ({nm})",
                    f"{r.sub_sector_rate:.5f} vs {r.q_sector_mean:.5f}, z = {r.z_sector:+.2f}", abs(r.z_sector) <= 3))
        out.append(("C2", f"joint rate vs model-implied, 3 SE ({nm})",
                    f"{r.sub_joint_rate:.5f} vs {r.q_joint_mean:.5f}, z = {r.z_joint:+.2f}", abs(r.z_joint) <= 3))
        out.append(("C3", f"oracle ≥ model-implied UC − {TOL_JENSEN} ({nm})",
                    f"{r.oracle_nats:.4f} vs {r.uc_model_nats:.4f}", r.oracle_nats >= r.uc_model_nats - TOL_JENSEN))
        out.append(("C3b", f"oracle ≥ empirical UC [flag only] ({nm})",
                    f"{r.oracle_nats:.3f} vs {r.uc_nats:.3f}", True if r.oracle_nats >= r.uc_nats else "FLAG"))
    for lv in LEVELS:
        r = df[(df.scenario == "link") & (df.strength == 0.0) & np.isclose(df.level, lv)].iloc[0]
        out.append(("C5", f"ρ̂ = 0: joint × nominal above the exp-16 ceiling {CEILING[lv]} ({lv})",
                    f"{r.joint_x_nom:.2f}", r.joint_x_nom > CEILING[lv]))
        r = df[(df.scenario == "tails") & ~np.isfinite(df.strength) & np.isclose(df.level, lv)].iloc[0]
        out.append(("C6", f"Gaussian: sector below nominal, joint above (analytic prediction) ({lv})",
                    f"sector × {r.sector_x_nom:.3f}, joint × {r.joint_x_nom:.3f}",
                    r.sector_x_nom < 1 and r.joint_x_nom > 1))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = [v if isinstance(v, str) else ("PASS" if v else "FAIL") for v in ck["pass"]]
    ck.to_csv(paths.DERIVED / f"exp17_checks{tag(smoke)}.csv", index=False)
    return ck


# =========================================================================== stages
def screen(smoke):
    cfg = SMOKE if smoke else dict(n_paths=N_PATHS, n_days=N_DAYS, or_paths=OR_PATHS, or_n=OR_N)
    t00 = time.time()
    tr = simulate_market(cfg["n_paths"], cfg["n_days"], SEED)
    tro = sub(tr, cfg["or_paths"], cfg["or_n"])
    print(f"[{time.time() - t00:5.0f}s] market simulated: {cfg['n_paths']} x {cfg['n_days']} days", flush=True)
    rows, gallery = [], {}
    for lv in LEVELS:
        for scen, d in SCEN.items():
            for s in d["strengths"]:
                row, ex = evaluate(tr, tro, lv, scen, s)
                rows.append(row)
                if ex is not None:
                    gallery[scen] = ex
                print(f"[{time.time() - t00:5.0f}s] {lv} {scen:11s} {row['strength_label']:>4s} "
                      f"sector ×{row['sector_x_nom']:.3f} joint ×{row['joint_x_nom']:.3f} "
                      f"lag1 {row['lag1_sector']:.2f}/{row['lag1_joint']:.2f} | UC {row['uc_nats']:.2f} "
                      f"band {row['band_best_nats']:.2f} oracle {row['oracle_nats']:.2f} "
                      f"(model UC {row['uc_model_nats']:.2f}) -> {row['verdict']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp17_screen{tag(smoke)}.csv", index=False)
    np.savez_compressed(paths.DERIVED / f"exp17_gallery{tag(smoke)}.npz",
                        **{f"{k}__{f}": v for k, ex in gallery.items() for f, v in ex.items()})
    ck = checks(df, tr, tro, smoke)
    report(df, ck, smoke)
    return df


def report(df, ck, smoke):
    pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_colwidth", 80)
    cols = ["level", "scenario", "strength_label", "sector_x_nom", "joint_x_nom", "lag1_sector", "lag1_joint",
            "uc_nats", "band_best_nats", "oracle_nats", "uc_model_nats", "kl05_nats", "verdict"]
    print("\n=== Screen (evidence in nats per 1000 days; alarm threshold log γ ≈ 8.7) ===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== Checks ===")
    bad = ck[ck.verdict != "PASS"]
    print(ck.groupby("id").verdict.value_counts().unstack(fill_value=0).to_string())
    if len(bad):
        print("\nnon-PASS:")
        print(bad[["id", "check", "value", "verdict"]].to_string(index=False))
    print(f"\n{int((ck.verdict == 'PASS').sum())} PASS, {int((ck.verdict == 'FLAG').sum())} FLAG, "
          f"{int((ck.verdict == 'FAIL').sum())} FAIL of {len(ck)}")
    # markdown rows for the catalogue note
    lines = []
    for lv in LEVELS:
        lines.append(f"\n**Level {lv}**\n| scenario | strength | sector ×nom | joint ×nom | lag 1 (sector / joint) "
                     "| UC | misses-only | oracle | verdict |\n|---|---|---|---|---|---|---|---|---|")
        for r in df[np.isclose(df.level, lv)].itertuples():
            lines.append(f"| {r.label} | {SCEN[r.scenario]['xname']} {r.strength_label} | {r.sector_x_nom:.2f} | "
                         f"{r.joint_x_nom:.2f} | {r.lag1_sector:.2f} / {r.lag1_joint:.2f} | {r.uc_nats:.1f} | "
                         f"{r.band_best_nats:.1f} | {r.oracle_nats:.1f} | {r.verdict} |")
    (paths.DERIVED / f"exp17_tables{tag(smoke)}.md").write_text("\n".join(lines) + "\n")


# =========================================================================== figures
def _style_ax(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9a9a96")
    ax.tick_params(colors=INK2, labelsize=8)


def plot(smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(paths.DERIVED / f"exp17_screen{tag(smoke)}.csv", keep_default_na=False)
    df["strength_label"] = df["strength_label"].astype(str)
    fig, axes = plt.subplots(3, 4, figsize=(17, 11.5), squeeze=False)
    for j, (scen, d) in enumerate(SCEN.items()):
        for i, lv in enumerate(LEVELS):
            g = df[(df.scenario == scen) & np.isclose(df.level, lv)]
            x = np.arange(len(g))
            ax = axes[i, j]
            for col, c, mk, nm in (("uc_nats", C_UC, "s", "UC (miss frequencies)"),
                                   ("band_best_nats", C_BAND, "o", "misses-only (best simple bettor)"),
                                   ("oracle_nats", C_OR, "D", "oracle (true band probabilities)")):
                ax.plot(x, g[col], color=c, lw=2, marker=mk, ms=8 if mk != "D" else 6.5, mec="white", mew=1.2,
                        label=nm, zorder=3 if col != "oracle_nats" else 2)
            ax.axhline(LOG_GAMMA, color=INK, ls=":", lw=1.2)
            ax.axhline(COMFORT, color="#9a9a96", ls="--", lw=1)
            ymax = max(22.0, 1.12 * float(np.nanmax(g[["uc_nats", "band_best_nats", "oracle_nats"]].values)))
            ax.set_ylim(0, ymax)
            ax.text(x[-1], LOG_GAMMA, "alarm 8.7", fontsize=7, color=INK2, ha="right", va="bottom")
            ax.text(x[-1], COMFORT, "comfortable 20", fontsize=7, color=INK2, ha="right", va="bottom")
            ax.set_xticks(x, g.strength_label)
            for r, xx in zip(g.itertuples(), x):
                if r.Index == g.index[-1]:
                    ax.annotate(r.verdict, (xx, r.oracle_nats), textcoords="offset points", xytext=(-4, 8),
                                ha="right", fontsize=7.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"α = β = {lv}\nevidence, nats per 1000 days", fontsize=8.5, color=INK2)
            if i == 0:
                ax.set_title(d["label"], fontsize=9.5, color=INK)
            _style_ax(ax)
        ax = axes[2, j]
        for lv, ls, mk in ((0.9, "-", "o"), (0.95, "--", "s")):
            g = df[(df.scenario == scen) & np.isclose(df.level, lv)]
            x = np.arange(len(g))
            ax.plot(x, g.sector_x_nom, color=C_SEC, ls=ls, lw=2, marker=mk, ms=7, mec="white",
                    label=f"sector miss rate, {lv}")
            ax.plot(x, g.joint_x_nom, color=C_JOINT, ls=ls, lw=2, marker=mk, ms=7, mec="white",
                    label=f"joint miss rate, {lv}")
        ax.axhline(1, color="#9a9a96", ls=":", lw=1.2)
        if scen == "link":
            for lv in LEVELS:
                ax.axhline(CEILING[lv], color=INK, ls=(0, (1, 2)), lw=0.9)
            ax.text(0, CEILING[0.9], "exp-16 ceiling for\ndependence-only breaks (1.64–1.69×)", fontsize=7,
                    color=INK2, va="bottom")
        ax.set_xticks(x, g.strength_label)
        ax.set_xlabel(d["xname"] + "  (left = correct model)", fontsize=8.5, color=INK2)
        if j == 0:
            ax.set_ylabel("miss rate ÷ nominal", fontsize=8.5, color=INK2)
        _style_ax(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(h, l, fontsize=7.5, frameon=False, loc="upper left")
    h, l = axes[2, 0].get_legend_handles_labels()
    axes[2, 0].legend(h, l, fontsize=7.5, frameon=False, loc="upper left")
    fig.text(0.5, 0.005, "K = 1, DCC-GARCH-t5 market unchanged; the bank switches to the flawed model at day 0. "
             "Evidence = expected log-growth of a betting detector per 1000 days (dotted: alarm threshold log γ ≈ "
             "8.7; dashed: 20). Where fewer than three lines show, they coincide (oracle ≈ UC: no timing "
             "structure).",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    f = paths.FIGURES / f"exp17_screen{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
    plt.close(fig)
    print(f"saved {f}")
    plot_gallery(smoke, df)


def plot_gallery(smoke, df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(paths.DERIVED / f"exp17_gallery{tag(smoke)}.npz")
    keys = [k for k in SCEN if f"{k}__var" in z.files]
    d1 = min(400, z[f"{keys[0]}__var"].size)
    days = np.arange(1, d1 + 1)
    fig, axes = plt.subplots(5, len(keys), figsize=(4.3 * len(keys), 14.5), sharey="row", squeeze=False)
    for j, k in enumerate(keys):
        g = lambda f: z[f"{k}__{f}"]
        r = df[(df.scenario == k) & np.isclose(df.level, 0.95)].iloc[-1]
        ax = axes[0, j]
        ax.plot(days, g("var_true")[:d1], color="#9a9a96", lw=1.2, label="correct VaR")
        ax.plot(days, g("var")[:d1], color=C_SEC, lw=1.4, ls="--", label="issued VaR")
        ax.plot(days, g("covar_true")[:d1], color="#52514e", lw=1.2, label="correct CoVaR")
        ax.plot(days, g("covar")[:d1], color=C_JOINT, lw=1.4, ls="--", label="issued CoVaR")
        ax.set_title(f"{SCEN[k]['label']}\n{SCEN[k]['xname']} = {r.strength_label}", fontsize=9, color=INK)
        ax = axes[1, j]
        ax.plot(days, g("ps")[:d1], color=C_SEC, lw=1.3, label="sector miss")
        ax.plot(days, g("pj")[:d1], color=C_JOINT, lw=1.3, label="joint miss")
        ax.axhline(1, color=INK, ls=":", lw=1.2)
        ax = axes[2, j]
        iv, ij = days[g("I_VaR")[:d1] == 1], days[g("I_CoVaR")[:d1] == 1]
        ax.eventplot([iv], lineoffsets=0.4, linelengths=0.5, colors=C_SEC, linewidths=1.4)
        ax.eventplot([ij], lineoffsets=1.0, linelengths=0.5, colors=INK, linewidths=1.4)
        ax.set_yticks([0.4, 1.0], ["sector miss", "joint miss"])
        ax.set_ylim(0, 1.6)
        ax.set_xlabel("day after the switch", fontsize=8, color=INK2)
        ax = axes[3, j]
        hi = max(np.quantile(z[f"{kk}__pj_all"], 0.995) for kk in keys) * 1.05
        bins = np.linspace(0, hi, 60)
        ax.hist(np.clip(g("ps_all"), 0, hi), bins=bins, density=True, color=C_SEC, alpha=0.8, label="sector")
        ax.hist(np.clip(g("pj_all"), 0, hi), bins=bins, density=True, color=C_JOINT, alpha=0.8, label="joint")
        ax.axvline(1, color=INK, ls=":", lw=1.3)
        ax.set_yscale("log")
        ax.text(0.97, 0.93, f"sector mean ×{g('ps_all').mean():.2f} (SD {g('ps_all').std():.3f})\n"
                f"joint mean ×{g('pj_all').mean():.2f} (SD {g('pj_all').std():.2f})", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK)
        ax.set_xlabel("true daily miss probability ÷ nominal", fontsize=8, color=INK2)
        ax = axes[4, j]
        ax.plot(range(1, 31), g("lag_s"), color=C_SEC, lw=2, marker="o", ms=4, mec="white", label="sector")
        ax.plot(range(1, 31), g("lag_j"), color=C_JOINT, lw=1.2, marker="o", ms=3, mec="white", alpha=0.8,
                label="joint (noisy: rare)")
        ax.axhline(1, color="#9a9a96", ls=":", lw=1.2)
        ax.text(0.97, 0.93, f"UC {r.uc_nats:.1f}, misses-only {r.band_best_nats:.1f}, oracle {r.oracle_nats:.1f}"
                f"\n{r.verdict}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
        ax.set_xlabel("days since a miss, k", fontsize=8, color=INK2)
        for rr in range(5):
            _style_ax(axes[rr, j])
            if rr < 3:
                axes[rr, j].set_xlim(1, d1)
    axes[0, 0].set_ylabel("loss threshold (sector VaR,\nbank CoVaR)", fontsize=8.5, color=INK2)
    axes[1, 0].set_ylabel("true miss probability\nthat day ÷ nominal", fontsize=8.5, color=INK2)
    axes[3, 0].set_ylabel("density (log)", fontsize=8.5, color=INK2)
    axes[4, 0].set_ylabel("P(miss | miss k days ago)\n÷ P(miss)", fontsize=8.5, color=INK2)
    for rr in (0, 1, 3, 4):
        axes[rr, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.text(0.5, 0.004, "Level 0.95, strongest setting per scenario, market unchanged. Rows 1–3: the path with the "
             "median number of sector misses (days 1–400). Row 4: all oracle days. Row 5: all days. Dotted: a correct "
             "model (ratio 1). Flat lines in rows 2 and 5 = no timing structure.", ha="center", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    f = paths.FIGURES / f"exp17_gallery{tag(smoke)}.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    print(f"saved {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "plot", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    t0 = time.time()
    if args.stage in ("screen", "all"):
        screen(args.smoke)
    if args.stage in ("plot", "all"):
        plot(args.smoke)
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
