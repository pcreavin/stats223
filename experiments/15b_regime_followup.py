"""Experiment 15b: follow-up on the calm/turbulent regime family of exp 15.

Three additions to the exp 15 screen, regime family only (K = 1, both levels, break at day 0):
  1. Joint rate held at nominal too. The CoVaR forecast is multiplied by a constant c_c, set on the tuning paths so
     that P(bank > c_c CoVaR | sector VaR miss) = 1 - level (story: the bank also recalibrates its CoVaR to pass a
     joint backtest). With the VaR rate already tuned, all three band frequencies are then nominal and the UC part
     is ~0. Each setup is reported both "raw" (c_c = 1, as in exp 15) and "joint-tuned".
  2. Stronger contrasts: turbulent variance multiplier 15 and 20 (multiplier on the base GARCH variance; the calm
     multiplier is tuned so the VaR rate is nominal), spells of 50 and 100 days, turbulent share 20%.
  3. A regime filter: a misses-only bettor that knows the regime model. It runs a forward (hidden Markov) filter
     over hidden states (regime, days in regime capped at 21), with the true switching probabilities and band
     probabilities per state estimated on the tuning paths, and bets its one-step predictive band probabilities.
     It sees only the bands. Also a 2-state version (regime only), and the "regime-known" bettor that is told
     the current state (an upper bound for the filter). All evaluated out of sample on the oracle paths.
Expected log-growth of any bettor = oracle - E KL(q_t || bettor) <= oracle, so the oracle stays the ceiling.

Usage: python experiments/15b_regime_followup.py [--stage screen|plot|all] [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import oracle, paths

_spec = importlib.util.spec_from_file_location("exp15", Path(__file__).with_name("15_clustering_screen.py"))
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

LEVELS, NU, BURN = ex.LEVELS, ex.NU, ex.BURN
GRID = [(5, 50), (5, 100), (10, 50), (10, 100), (15, 50), (15, 100), (20, 50), (20, 100)]
SMOKE_GRID = [(10, 100), (20, 100)]
AGE_CAP = 21
PSEUDO = 5.0
VARIANTS = ("raw", "joint")


def setups(smoke):
    out = []
    for j, (k2, dur) in enumerate(SMOKE_GRID if smoke else GRID):
        key = f"regime_k{k2}_d{dur}"
        idx = next((i for i, s in enumerate(ex.SETUPS) if s["key"] == key), None)
        out.append(dict(key=key, family="regime", k2=float(k2), dur=dur, label=f"regimes ×{k2} var, {dur}-day spells",
                        idx=idx if idx is not None else len(ex.SETUPS) + j, in_exp15=idx is not None))
    return out


def tag(smoke):
    return "_smoke" if smoke else ""


# =========================================================================== hidden-state model
def ext_states(chain):
    """chain bool [m, n] (True = turbulent) -> extended state index regime * AGE_CAP + min(age, AGE_CAP) - 1."""
    m, n = chain.shape
    age = np.ones((m, n), int)
    for t in range(1, n):
        age[:, t] = np.where(chain[:, t] == chain[:, t - 1], age[:, t - 1] + 1, 1)
    return chain.astype(int) * AGE_CAP + np.minimum(age, AGE_CAP) - 1


def transition(dur, aged=True):
    stay = {0: 1 - 1 / (4 * dur), 1: 1 - 1 / dur}                      # calm, turbulent (as in ex.regime_chain)
    if not aged:
        return np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    S = 2 * AGE_CAP
    P = np.zeros((S, S))
    for r in (0, 1):
        for a in range(AGE_CAP):
            i = r * AGE_CAP + a
            P[i, r * AGE_CAP + min(a + 1, AGE_CAP - 1)] += stay[r]
            P[i, (1 - r) * AGE_CAP] += 1 - stay[r]
    return P


def stationary(P):
    pi = np.full(P.shape[0], 1 / P.shape[0])
    for _ in range(5000):
        pi = pi @ P
    return pi / pi.sum()


def emissions(Z, state, S, p):
    """P(Z = j | state) from counts (days >= BURN), with PSEUDO * p pseudo-counts."""
    cnt = np.zeros((S, 3))
    np.add.at(cnt, (state[:, BURN:].ravel(), Z[:, BURN:].ravel()), 1)
    cnt += PSEUDO * p
    return cnt / cnt.sum(1, keepdims=True)


def forward_filter(Z, P, e):
    """One-step predictive band probabilities [m, n, 3] from a forward filter started at the stationary law."""
    m, n = Z.shape
    pi = np.tile(stationary(P), (m, 1))
    pred = np.empty((m, n, 3))
    for t in range(n):
        pred[:, t] = pi @ e
        post = pi * e[:, Z[:, t]].T
        pi = (post / post.sum(1, keepdims=True)) @ P
    return pred


def growth(Z, pred, p):
    """Per-path mean log(pred(Z_t) / p(Z_t)) over days >= BURN (nats/day)."""
    lz = np.log(np.take_along_axis(pred, Z[..., None], -1)[..., 0] / p[Z])
    return lz[:, BURN:].mean(1)


# =========================================================================== per setup x level
def joint_multiplier(tr, lv):
    iv = tr["I_VaR"][:, BURN:].astype(bool)
    return float(np.quantile((tr["Y"][:, BURN:, 1] / tr["covar"][:, BURN:])[iv], lv))


def with_cc(tr, c_c):
    t = dict(tr)
    t["covar"] = c_c * tr["covar"]
    t["I_VaR"], t["I_CoVaR"] = ex.indicators(t, t["var"], t["covar"])
    return t


def screen_one(s, il, lv, cfg):
    t0 = time.time()
    seed = ex.SEED0 + 100 * s["idx"] + il                                 # = exp 15's seed for its setups
    calm = ex.tune(s, lv, cfg["tune_paths"], cfg["tune_n"], seed)
    tr0 = ex.simulate(s, lv, calm, cfg["tune_paths"], cfg["tune_n"], seed)
    c_c = joint_multiplier(tr0, lv)
    tro0 = ex.simulate(s, lv, calm, cfg["or_paths"], ex.OR_N, seed + 777)
    pn = oracle.p_null(lv)
    st_tr, st_or = ext_states(tr0["kappa"]), ext_states(tro0["kappa"])
    P42, P2 = transition(s["dur"]), transition(s["dur"], aged=False)
    rows, ex_paths = [], {}
    for var_name in VARIANTS:
        cc = 1.0 if var_name == "raw" else c_c
        tr, tro = with_cc(tr0, cc), with_cc(tro0, cc)
        Iv, Ic = tr["I_VaR"][:, BURN:], tr["I_CoVaR"][:, BURN:]
        Z = (Iv + Ic).astype(int)
        pi = np.array([(Z == j).mean() for j in range(3)])
        bo = ex.band_only_info(Z, pn)
        Zo = (tro["I_VaR"] + tro["I_CoVaR"]).astype(int)
        pio = np.array([(Zo[:, BURN:] == j).mean() for j in range(3)])
        q = oracle.oracle_q(tro, tro["var"], tro["covar"], NU)
        g_or = np.sum(q * np.log(q / pn), -1)[:, BURN:].mean(1)            # per-path expected log-growth
        Zt = (tr["I_VaR"] + tr["I_CoVaR"]).astype(int)
        e42 = emissions(Zt, st_tr, 2 * AGE_CAP, pn)
        e2 = emissions(Zt, tr0["kappa"].astype(int), 2, pn)
        pred42, pred2 = forward_filter(Zo, P42, e42), forward_filter(Zo, P2, e2)
        g42, g2 = growth(Zo, pred42, pn), growth(Zo, pred2, pn)
        g_known = growth(Zo, e42[st_or], pn)
        se = lambda g: float(g.std(ddof=1) / np.sqrt(g.size) * 1000)
        miss_pred = (pred42[..., 1] + pred42[..., 2])[:, BURN:]
        rv, rj = tro["I_VaR"][:, BURN:].mean(1), tro["I_CoVaR"][:, BURN:].mean(1)
        row = dict(key=s["key"], label=s["label"], k2=s["k2"], dur=s["dur"], level=lv, variant=var_name, seed=seed,
                   calm=calm, contrast=s["k2"] / calm, c_c=cc,
                   var_rate=Iv.mean(), joint_rate=Ic.mean(), joint_nominal=(1 - lv) ** 2,
                   var_rate_fresh=rv.mean(), var_rate_fresh_se=rv.std(ddof=1) / np.sqrt(rv.size),
                   joint_rate_fresh=rj.mean(), joint_rate_fresh_se=rj.std(ddof=1) / np.sqrt(rj.size),
                   **{f"lag{k}": v for k, v in zip(ex.LAGS, ex.lag_ratios(Iv))}, fano250=ex.fano(Iv),
                   uc_nats=1000 * float(np.sum(pi * np.log(pi / pn))),
                   uc_fresh_nats=1000 * float(np.sum(pio * np.log(pio / pn))),
                   simple_nats=1000 * bo["best"], simple_by=bo["best_by"],
                   filter2_nats=1000 * g2.mean(), filter2_se=se(g2),
                   filter_nats=1000 * g42.mean(), filter_se=se(g42),
                   known_nats=1000 * g_known.mean(), known_se=se(g_known),
                   oracle_nats=1000 * g_or.mean(), oracle_se=se(g_or),
                   d_known_filter=1000 * (g_known - g42).mean(), d_known_filter_se=se(g_known - g42),
                   d_oracle_known=1000 * (g_or - g_known).mean(), d_oracle_known_se=se(g_or - g_known),
                   d_filter_filter2=1000 * (g42 - g2).mean(), d_filter_filter2_se=se(g42 - g2),
                   filter_pred_miss=miss_pred.mean(), filter_obs_miss=tro["I_VaR"][:, BURN:].mean(),
                   seconds=time.time() - t0)
        row["misses_only_nats"] = max(row["simple_nats"], row["filter_nats"], row["filter2_nats"])
        row["verdict_simple"] = ex.verdict(row["oracle_nats"], row["simple_nats"])
        row["verdict"] = ex.verdict(row["oracle_nats"], row["misses_only_nats"])
        rows.append(row)
    return rows


def null_filter_check(cfg):
    """H5: with no regime effect (multipliers 1), the regime filter's out-of-sample growth is ~0 (<= 0 + 3 SE)."""
    lv, dur = 0.95, 50
    pn = oracle.p_null(lv)
    out = []
    for seed in (15901, 15902):
        trs = []
        for m, n, sd in ((cfg["tune_paths"], cfg["tune_n"], seed), (cfg["or_paths"], ex.OR_N, seed + 777)):
            tr = ex.sim_regime(1.0, 1.0, dur, m, n, sd, sd + 50_000)
            tr["var"], tr["covar"] = ex.base_forecasts(tr, lv)
            tr["I_VaR"], tr["I_CoVaR"] = ex.indicators(tr, tr["var"], tr["covar"])
            trs.append(tr)
        Zt = (trs[0]["I_VaR"] + trs[0]["I_CoVaR"]).astype(int)
        Zo = (trs[1]["I_VaR"] + trs[1]["I_CoVaR"]).astype(int)
        e42 = emissions(Zt, ext_states(trs[0]["kappa"]), 2 * AGE_CAP, pn)
        g = growth(Zo, forward_filter(Zo, transition(dur), e42), pn)
        out.append((1000 * g.mean(), 1000 * g.std(ddof=1) / np.sqrt(g.size)))
    return out


# =========================================================================== checks, report
def checks(df, smoke, null_res):
    out = []
    old = pd.read_csv(paths.DERIVED / "exp15_screen.csv") if not smoke else None
    for r in df.itertuples():
        tagr = f"({r.key}, {r.level}, {r.variant})"
        if r.variant == "raw" and old is not None:
            o = old[(old.key == r.key) & np.isclose(old.level, r.level)]
            if len(o):
                o = o.iloc[0]
                d = max(abs(float(o.tuned_value) - r.calm), abs(o.band_best_nats - r.simple_nats),
                        abs(o.oracle_nats - r.oracle_nats))
                out.append(("R1", f"raw variant reproduces exp 15 (calm multiplier, simple, oracle) {tagr}",
                            f"max |diff| {d:.1e}", d < 1e-4))
        if r.variant == "joint":
            out.append(("R2", f"VaR rate within ±{ex.TOL} of nominal (tuning paths) {tagr}", f"{r.var_rate:.5f}",
                        abs(r.var_rate - (1 - r.level)) <= ex.TOL))
            z = (r.joint_rate_fresh - r.joint_nominal) / r.joint_rate_fresh_se
            out.append(("R3", f"joint rate within 3 SE of nominal on fresh paths {tagr}",
                        f"{r.joint_rate_fresh:.5f} vs {r.joint_nominal:.4f}, z = {z:+.2f}", abs(z) <= 3))
            z = (r.var_rate_fresh - (1 - r.level)) / r.var_rate_fresh_se
            out.append(("R4", f"VaR rate within 3 SE of nominal on fresh paths {tagr}",
                        f"{r.var_rate_fresh:.5f}, z = {z:+.2f}", abs(z) <= 3))
            out.append(("R5", f"UC part < 0.05 nats on the tuning paths {tagr}", f"{r.uc_nats:.3f}",
                        r.uc_nats < 0.05))
        out.append(("H1", f"filter <= regime-known + 3 SE {tagr}",
                    f"known - filter = {r.d_known_filter:.2f} ± {r.d_known_filter_se:.2f}",
                    r.d_known_filter > -3 * r.d_known_filter_se))
        out.append(("H2", f"regime-known <= oracle + 3 SE {tagr}",
                    f"oracle - known = {r.d_oracle_known:.2f} ± {r.d_oracle_known_se:.2f}",
                    r.d_oracle_known > -3 * r.d_oracle_known_se))
        rel = abs(r.filter_pred_miss / r.filter_obs_miss - 1)
        out.append(("H3", f"filter calibrated: mean predicted P(miss) within 5% of observed {tagr}",
                    f"{r.filter_pred_miss:.4f} vs {r.filter_obs_miss:.4f}", rel <= 0.05))
    for i, (g, s) in enumerate(null_res):
        out.append(("H4", f"no regime effect: filter growth <= 0 + 3 SE (seed {i})", f"{g:.2f} ± {s:.2f}",
                    g <= 3 * s))
    ck = pd.DataFrame(out, columns=["id", "check", "value", "pass"])
    ck["verdict"] = np.where(ck["pass"], "PASS", "FAIL")
    ck.to_csv(paths.DERIVED / f"exp15b_checks{tag(smoke)}.csv", index=False)
    return ck


def report(df, ck):
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 100)
    cols = ["level", "variant", "key", "calm", "contrast", "c_c", "joint_rate", "lag1", "lag20", "uc_nats",
            "simple_nats", "filter2_nats", "filter_nats", "known_nats", "oracle_nats", "verdict_simple", "verdict"]
    print("\n=== Regime follow-up (nats per 1000 days; alarm threshold log γ ≈ 8.7) ===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== Checks ===")
    print(ck[["id", "check", "value", "verdict"]].to_string(index=False))
    print(f"\n{int((ck.verdict == 'PASS').sum())} PASS, {int((ck.verdict == 'FAIL').sum())} FAIL of {len(ck)}")


def screen(smoke):
    cfg = ex.SMOKE if smoke else dict(tune_paths=ex.TUNE_PATHS, tune_n=ex.TUNE_N, or_paths=ex.OR_PATHS)
    rows, t00 = [], time.time()
    for il, lv in enumerate(LEVELS):
        for s in setups(smoke):
            for r in screen_one(s, il, lv, cfg):
                rows.append(r)
                print(f"[{time.time() - t00:5.0f}s] {lv} {s['key']:16s} {r['variant']:5s} calm {r['calm']:.4f} "
                      f"c_c {r['c_c']:.4f} joint {r['joint_rate']:.5f} UC {r['uc_nats']:.2f} | simple "
                      f"{r['simple_nats']:.1f} filter2 {r['filter2_nats']:.1f} filter {r['filter_nats']:.1f} known "
                      f"{r['known_nats']:.1f} oracle {r['oracle_nats']:.1f} -> {r['verdict']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.DERIVED / f"exp15b_regime{tag(smoke)}.csv", index=False)
    ck = checks(df, smoke, null_filter_check(cfg))
    report(df, ck)


# =========================================================================== figure
def plot(smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(paths.DERIVED / f"exp15b_regime{tag(smoke)}.csv")
    COL = dict(simple="#9a9a96", filter="#eda100", oracle="#0b0b0b")
    fig, axes = plt.subplots(len(LEVELS), 2, figsize=(14, 4.4 * len(LEVELS) + 0.6), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, lv in enumerate(LEVELS):
        g = df[np.isclose(df.level, lv) & (df.variant == "joint")].reset_index(drop=True)
        graw = df[np.isclose(df.level, lv) & (df.variant == "raw")].set_index("key")
        ax = axes[i, 0]
        ys = np.arange(len(g))[::-1]
        for y, r in zip(ys, g.itertuples()):
            lo = max(min(r.simple_nats, r.filter_nats), 0.3)
            ax.plot([lo, r.oracle_nats], [y, y], color="#c9c8c4", lw=1.2)
            ax.plot(max(r.simple_nats, 0.3), y, "o", color=COL["simple"], ms=7, mec="white")
            ax.plot(max(r.filter_nats, 0.3), y, "D", color=COL["filter"], ms=7, mec="white")
            ax.plot(r.oracle_nats, y, "o", mfc="white", mec=COL["oracle"], mew=1.5, ms=7)
            rr = graw.loc[r.key]
            ax.plot(rr.oracle_nats, y, "|", color=COL["oracle"], ms=9, alpha=0.5)
            ax.text(r.oracle_nats * 1.18, y, f"{r.verdict}  (calm×{r.calm:.2f}, contrast {r.contrast:.0f}×)",
                    va="center", fontsize=7.3, color="#52514e")
        ax.axvline(ex.LOG_GAMMA, color="#0b0b0b", ls=":", lw=1.2)
        ax.axvline(ex.COMFORT, color="#9a9a96", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(1, 80)
        ax.set_yticks(ys, list(g.label), fontsize=8)
        ax.set_xlabel("evidence per 1000 days, nats.  grey: best simple misses-only bettor; diamond: regime filter "
                      "(misses only, knows the model); hollow: oracle (tick: oracle before joint tuning)",
                      fontsize=7.5, color="#52514e")
        ax.set_title(f"α = β = {lv}, VaR and joint rate both nominal: dotted = alarm threshold ≈ 8.7, dashed = 20",
                     fontsize=9, color="#0b0b0b")
        ex._style_ax(ax)
        ax = axes[i, 1]
        for dur, ls in ((50, "--"), (100, "-")):
            h = g[g.dur == dur].sort_values("k2")
            for col, c, mk in (("simple_nats", COL["simple"], "o"), ("filter_nats", COL["filter"], "D"),
                               ("oracle_nats", COL["oracle"], "o")):
                ax.plot(h.k2, h[col], ls=ls, color=c, marker=mk, ms=4.5,
                        mfc="white" if col == "oracle_nats" else c,
                        label=f"{col.split('_')[0]}, {dur}-day spells")
        ax.axhline(ex.LOG_GAMMA, color="#0b0b0b", ls=":", lw=1.2)
        ax.axhline(ex.COMFORT, color="#9a9a96", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xticks(sorted(df.k2.unique()))
        ax.set_xlabel("turbulent variance multiplier (on the base GARCH variance)", fontsize=8, color="#52514e")
        ax.set_ylabel("nats per 1000 days", fontsize=8, color="#52514e")
        ax.set_title("dose-response", fontsize=9, color="#0b0b0b")
        ex._style_ax(ax)
    axes[0, 1].legend(fontsize=6.8, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    f = paths.FIGURES / f"exp15b_regime{tag(smoke)}.png"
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
