"""Experiment 15c: regimes with one market for both levels, and the combined (rate + timing) scenario.

1. One market. In exp 15/15b the calm-regime multiplier was tuned separately per level, so the 0.90 and 0.95 runs
   were slightly different markets. Here each regime market is fixed once (calm multiplier = its exp 15b value,
   tuned at level 0.95, same seed) and the SAME simulated paths serve both levels. At each level the bank rescales
   its forecasts, VaR -> c_v VaR and CoVaR -> c_c CoVaR, with (c_v, c_c) set on the tuning paths so the VaR and
   joint rates are both exactly nominal (story: the bank recalibrates to pass count-based backtests; the market
   does not adapt to the bank).
2. Combined scenario. The bank's recalibration falls short by a factor u: forecasts u c_v VaR and u c_c CoVaR,
   u in {1, 0.95, 0.9, 0.85} (u = 1 is the pure timing scenario). The same u applied in an unbroken market
   (no regimes) gives a pure rate break for reference, so the timing and rate parts can be compared.
Markets: regimes x5 / x10 / x20 turbulent variance, 100-day spells (turbulent share 20%), and no regimes.
Measures as in exp 15b (nats per 1000 days, break at day 0): UC (rate-only), best simple misses-only bettor, regime
filter (misses only, knows the regime model), regime-known bettor, oracle.

Usage: python experiments/15c_regime_one_market.py [--stage screen|plot|all] [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import oracle, paths

_spec = importlib.util.spec_from_file_location("exp15b", Path(__file__).with_name("15b_regime_followup.py"))
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
ex = b.ex

LEVELS, NU, BURN = ex.LEVELS, ex.NU, ex.BURN
U_GRID = (1.0, 0.95, 0.9, 0.85)
MARKETS = ("none", "regime_k5_d100", "regime_k10_d100", "regime_k20_d100")
SMOKE_MARKETS = ("none", "regime_k10_d100")
NULL_SEED = 15990
TOL_UC = 1e-6                                                          # oracle >= UC tolerance, fixed in advance


def tag(smoke):
    return "_smoke" if smoke else ""


def market(key, cfg):
    """(spec, calm, seed, tuning paths, oracle paths); raw filter forecasts, no level applied yet."""
    if key == "none":
        s = dict(key="none", family="regime", k2=1.0, dur=100, label="no regimes (unbroken market)")
        calm, seed = 1.0, NULL_SEED
    else:
        s = next(x for x in b.setups(False) if x["key"] == key)
        seed = ex.SEED0 + 100 * s["idx"] + 1                            # exp 15b's level-0.95 seed
        calm = ex.tune(s, 0.95, cfg["tune_paths"], cfg["tune_n"], seed)
    tr = ex.sim_regime(s["k2"], calm, s["dur"], cfg["tune_paths"], cfg["tune_n"], seed, seed + 50_000)
    tro = ex.sim_regime(s["k2"], calm, s["dur"], cfg["or_paths"], ex.OR_N, seed + 777, seed + 777 + 50_000)
    return s, calm, seed, tr, tro


def apply(tr, lv, mv, mc):
    t = dict(tr)
    var0, covar0 = ex.base_forecasts(tr, lv)
    t["var"], t["covar"] = mv * var0, mc * covar0
    t["I_VaR"], t["I_CoVaR"] = ex.indicators(t, t["var"], t["covar"])
    return t


def measures(tr, tro, dur, pn):
    se = lambda g: float(g.std(ddof=1) / np.sqrt(g.size) * 1000)
    Iv, Ic = tr["I_VaR"][:, BURN:], tr["I_CoVaR"][:, BURN:]
    Z = (Iv + Ic).astype(int)
    pi = np.array([(Z == j).mean() for j in range(3)])
    bo = ex.band_only_info(Z, pn)
    Zt = (tr["I_VaR"] + tr["I_CoVaR"]).astype(int)
    Zo = (tro["I_VaR"] + tro["I_CoVaR"]).astype(int)
    st_tr, st_or = b.ext_states(tr["kappa"]), b.ext_states(tro["kappa"])
    e42 = b.emissions(Zt, st_tr, 2 * b.AGE_CAP, pn)
    e2 = b.emissions(Zt, tr["kappa"].astype(int), 2, pn)
    pred42 = b.forward_filter(Zo, b.transition(dur), e42)
    g42 = b.growth(Zo, pred42, pn)
    g2 = b.growth(Zo, b.forward_filter(Zo, b.transition(dur, aged=False), e2), pn)
    gk = b.growth(Zo, e42[st_or], pn)
    q = oracle.oracle_q(tro, tro["var"], tro["covar"], NU)
    go = np.sum(q * np.log(q / pn), -1)[:, BURN:].mean(1)
    rv, rj = tro["I_VaR"][:, BURN:].mean(1), tro["I_CoVaR"][:, BURN:].mean(1)
    qb = q[:, BURN:].reshape(-1, 3).mean(0)                             # mean true band probabilities
    uc_true = 1000 * float(np.sum(qb * np.log(qb / pn)))
    out = dict(var_rate=Iv.mean(), joint_rate=Ic.mean(),
               var_rate_fresh=rv.mean(), var_rate_fresh_se=rv.std(ddof=1) / np.sqrt(rv.size),
               joint_rate_fresh=rj.mean(), joint_rate_fresh_se=rj.std(ddof=1) / np.sqrt(rj.size),
               lag1=ex.lag_ratios(Iv, (1,))[0], lag20=ex.lag_ratios(Iv, (20,))[0],
               uc_nats=1000 * float(np.sum(pi * np.log(pi / pn))), uc_true_nats=uc_true,
               simple_nats=1000 * bo["best"], simple_by=bo["best_by"],
               filter2_nats=1000 * g2.mean(), filter_nats=1000 * g42.mean(), filter_se=se(g42),
               known_nats=1000 * gk.mean(), known_se=se(gk), oracle_nats=1000 * go.mean(), oracle_se=se(go),
               d_known_filter=1000 * (gk - g42).mean(), d_known_filter_se=se(gk - g42),
               d_oracle_known=1000 * (go - gk).mean(), d_oracle_known_se=se(go - gk),
               filter_pred_miss=(pred42[..., 1] + pred42[..., 2])[:, BURN:].mean(),
               filter_obs_miss=tro["I_VaR"][:, BURN:].mean())
    out["misses_only_nats"] = max(out["simple_nats"], out["filter_nats"], out["filter2_nats"])
    out["timing_share"] = 1 - out["uc_true_nats"] / out["oracle_nats"] if out["oracle_nats"] > 0 else np.nan
    out["verdict"] = ex.verdict(out["oracle_nats"], out["misses_only_nats"])
    return out


def screen(smoke):
    cfg = ex.SMOKE if smoke else dict(tune_paths=ex.TUNE_PATHS, tune_n=ex.TUNE_N, or_paths=ex.OR_PATHS)
    rows, t00 = [], time.time()
    for key in (SMOKE_MARKETS if smoke else MARKETS):
        s, calm, seed, tr0, tro0 = market(key, cfg)
        for lv in LEVELS:
            pn = oracle.p_null(lv)
            c_v, c_c = ex.slow_multipliers(tr0, lv)
            for u in U_GRID:
                tr, tro = apply(tr0, lv, u * c_v, u * c_c), apply(tro0, lv, u * c_v, u * c_c)
                row = dict(market=key, label=s["label"], k2=s["k2"], dur=s["dur"], calm=calm,
                           contrast=s["k2"] / calm, seed=seed, level=lv, u=u, c_v=c_v, c_c=c_c,
                           y_hash=hash(tr0["Y"][:2, :50].tobytes()), **measures(tr, tro, s["dur"], pn),
                           seconds=time.time() - t00)
                rows.append(row)
                print(f"[{time.time() - t00:5.0f}s] {key:16s} {lv} u {u:.2f} c_v {c_v:.4f} c_c {c_c:.4f} VaR "
                      f"{row['var_rate']:.4f} joint {row['joint_rate']:.5f} | UC {row['uc_nats']:.1f} simple "
                      f"{row['simple_nats']:.1f} filter {row['filter_nats']:.1f} known {row['known_nats']:.1f} "
                      f"oracle {row['oracle_nats']:.1f} timing share {row['timing_share']:.2f} -> {row['verdict']}",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp15c_screen{tag(smoke)}.csv", index=False)
    ck = checks(df, smoke)
    report(df, ck)


def checks(df, smoke):
    out = []
    old = None if smoke else pd.read_csv(paths.DERIVED / "exp15b_regime.csv")
    for key, g in df.groupby("market"):
        out.append(("C1", f"one market: same simulated paths at both levels ({key})", "hash equal",
                    g.y_hash.nunique() == 1))
        if old is not None and key != "none":
            o = old[(old.key == key) & np.isclose(old.level, 0.95) & (old.variant == "joint")].iloc[0]
            out.append(("C2", f"calm multiplier = exp 15b's level-0.95 value ({key})",
                        f"{g.calm.iloc[0]:.6f} vs {o.calm:.6f}", abs(g.calm.iloc[0] - o.calm) < 1e-9))
            r = g[np.isclose(g.level, 0.95) & (g.u == 1)].iloc[0]
            out.append(("C3", f"at 0.95, c_v ~ 1 since the market was tuned there ({key})", f"{r.c_v:.4f}",
                        abs(r.c_v - 1) < 0.02))
    for r in df.itertuples():
        t = f"({r.market}, {r.level}, u {r.u})"
        if r.u == 1:
            out.append(("R1", f"VaR and joint rates exactly nominal on the tuning paths {t}",
                        f"{r.var_rate:.5f}, {r.joint_rate:.5f}",
                        abs(r.var_rate - (1 - r.level)) < 2e-4 and abs(r.joint_rate - (1 - r.level) ** 2) < 1e-4))
            for nm, x, s, nom in (("VaR", r.var_rate_fresh, r.var_rate_fresh_se, 1 - r.level),
                                  ("joint", r.joint_rate_fresh, r.joint_rate_fresh_se, (1 - r.level) ** 2)):
                z = (x - nom) / s
                out.append(("R2", f"{nm} rate within 3 SE of nominal on fresh paths {t}", f"{x:.5f}, z = {z:+.2f}",
                            abs(z) <= 3))
            if r.market == "none":
                out.append(("R3", f"unbroken market at u = 1: oracle evidence ~ 0 {t}", f"{r.oracle_nats:.3f}",
                            r.oracle_nats < 0.1))
        out.append(("U1", f"oracle >= mean-rate (UC) evidence - {TOL_UC} {t}",
                    f"{r.oracle_nats:.3f} vs {r.uc_true_nats:.3f}", r.oracle_nats >= r.uc_true_nats - TOL_UC))
        if r.market == "none" and r.u < 1:
            out.append(("U2", f"unbroken market: no timing structure, oracle ~ UC (timing share < 0.02) {t}",
                        f"{r.timing_share:.4f}", r.timing_share < 0.02))
        if r.market != "none":
            out.append(("H1", f"filter <= regime-known + 3 SE {t}",
                        f"{r.d_known_filter:.2f} ± {r.d_known_filter_se:.2f}",
                        r.d_known_filter > -3 * r.d_known_filter_se))
            out.append(("H2", f"regime-known <= oracle + 3 SE {t}",
                        f"{r.d_oracle_known:.2f} ± {r.d_oracle_known_se:.2f}",
                        r.d_oracle_known > -3 * r.d_oracle_known_se))
            out.append(("H3", f"filter calibrated: predicted P(miss) within 5% of observed {t}",
                        f"{r.filter_pred_miss:.4f} vs {r.filter_obs_miss:.4f}",
                        abs(r.filter_pred_miss / r.filter_obs_miss - 1) <= 0.05))
    for (key, lv), g in df.groupby(["market", "level"]):
        g = g.sort_values("u", ascending=False)
        out.append(("U3", f"VaR rate rises as u falls ({key}, {lv})", ", ".join(f"{x:.4f}" for x in g.var_rate),
                    bool(np.all(np.diff(g.var_rate.values) > 0))))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = np.where(ck["pass"], "PASS", "FAIL")
    ck.to_csv(paths.DERIVED / f"exp15c_checks{tag(smoke)}.csv", index=False)
    return ck


def report(df, ck):
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 100)
    cols = ["market", "level", "u", "c_v", "c_c", "var_rate", "joint_rate", "lag1", "uc_nats", "simple_nats",
            "filter_nats", "known_nats", "oracle_nats", "timing_share", "verdict"]
    print("\n=== One market, combined scenario (nats per 1000 days; alarm threshold ≈ 8.7) ===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    print(f"\n{int((ck.verdict == 'PASS').sum())} PASS, {int((ck.verdict == 'FAIL').sum())} FAIL of {len(ck)}")


def plot(smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(paths.DERIVED / f"exp15c_screen{tag(smoke)}.csv")
    COL = {"none": "#9a9a96", "regime_k5_d100": "#2a78d6", "regime_k10_d100": "#eda100",
           "regime_k20_d100": "#1baf7a"}
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(13, 6.2), squeeze=False)
    for i, lv in enumerate(LEVELS):
        ax = axes[0, i]
        for key in [m for m in MARKETS if m in set(df.market)]:
            g = df[(df.market == key) & np.isclose(df.level, lv)].sort_values("u", ascending=False)
            x = g.var_rate / (1 - lv)
            lab = g.label.iloc[0].replace(" var, 100-day spells", " regimes").replace("regimes ×", "×")
            ax.plot(x, g.oracle_nats, "-o", color=COL[key], ms=5, mfc="white", mew=1.5, label=f"{lab}: oracle")
            ax.plot(x, g.misses_only_nats, "-D", color=COL[key], ms=4.5, alpha=0.85,
                    label=f"{lab}: best misses-only")
            ax.plot(x, g.uc_true_nats, ":", color=COL[key], lw=1.6, label=f"{lab}: rate only")
        ax.axhline(ex.LOG_GAMMA, color="#0b0b0b", ls=":", lw=1.2)
        ax.axhline(ex.COMFORT, color="#9a9a96", ls="--", lw=1)
        ax.set_ylim(0, 42)
        ax.set_xlabel("sector VaR miss rate ÷ nominal (bank's recalibration falls short: u = 1, 0.95, 0.9, 0.85)",
                      fontsize=8, color="#52514e")
        ax.set_ylabel("evidence per 1000 days, nats", fontsize=8, color="#52514e")
        ax.set_title(f"α = β = {lv}: dotted black = alarm threshold ≈ 8.7, dashed = 20", fontsize=9)
        ex._style_ax(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    f = paths.FIGURES / f"exp15c_combined{tag(smoke)}.png"
    fig.savefig(f, dpi=140)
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
