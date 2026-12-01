"""Monitoring with no end date (Extension 4, K = 1).

With no horizon, false alarms are controlled by the average run length ARL0 = E[tau] when nothing is wrong (Lorden,
Pollak). Every detector here is calibrated to the same ARL0 by simulation; for the e-detectors, gamma = ARL0 also
guarantees ARL0 >= gamma with no simulation (M_t - t is a martingale under the null; optional stopping).

Detectors run over very long paths in time blocks, carrying their state (`_EStream`, `_TheirStream`), so no
[paths, days, 3] bet array is ever held in full. `run` returns, for every path, the first day the detector's
statistic crosses each value of a threshold grid; one pass serves a whole calibration grid.

  e-detectors  statistic M_t (rate, selfmix, allmix as in src/edetectors.learned_path); alarm when M_t >= gamma;
  theirs       R_t = max(VaR detector / c_VaR, CoVaR detector / c_SysRisk) with their stored moments and thresholds
               (window m = 250, first statistic on day m); alarm when R_t > s, i.e. both thresholds scaled by s
               (s = 1 is their 1,000-day calibration).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, edetectors as ed, monitoring, null_sims, oracle, paths, zbreaks

M_WIN = 250
E_DETECTORS = ("rate", "selfmix", "allmix")
DETECTORS = ("theirs",) + E_DETECTORS
STRICT = dict(theirs=True)                         # their rule: normalised > 1; ours: M_t >= gamma (sep: R_t >= s)


FROZEN = ("theirs", "rate23", "selfmix", "allmix23", "sep", "all3")   # the frozen detector set (2026-12-01)


class _EStream:
    """An e-detector continued block by block: rate / selfmix / allmix (12 rate bets), and the frozen rate23 /
    allmix23 / all3 (23-bet band grid; all3 adds the separate bets), with the same bets and weights as
    edetectors.learned_path."""

    def __init__(self, name: str, p, B: int):
        self.p = np.asarray(p, float)
        rate = list(ed.mixture_q(self.p)) if name in ("rate", "allmix") else \
            list(ed.band_grid_p(self.p)) if name in ("rate23", "allmix23", "all3") else []
        sep = list(ed.separate_q(self.p)) if name == "all3" else []
        self.qr = rate + sep
        self.grid = ed.SELF_GRID if name in ("selfmix", "allmix", "allmix23", "all3") else ()
        Jr, Js = len(rate), len(self.grid)
        if name in ("allmix", "allmix23"):
            self.w = [0.5 / Jr] * Jr + [0.5 / Js] * Js
        elif name == "all3":
            nv = len(ed.LAM_S)
            self.w = ([1 / 3 / Jr] * Jr + [1 / 6 / nv] * nv + [1 / 6 / (len(sep) - nv)] * (len(sep) - nv)
                      + [1 / 3 / Js] * Js)
        else:
            self.w = None
        Jr = len(self.qr)
        self.m = np.zeros((B, Jr + Js))
        self.st = [None] * Js
        self.t0 = 0

    def step(self, Z):
        qs = list(self.qr)
        for j, (d, l) in enumerate(self.grid):
            q, self.st[j] = ed.selfexcite_q(Z, self.p, d, l, ed.HP["self"]["kappa"], state=self.st[j],
                                           return_state=True)
            qs.append(q)
        r = ed.e_sr_mix(Z, qs, self.p, w=self.w, gamma=np.inf, windows={}, return_path=True, M0=self.m, t0=self.t0)
        self.m, self.t0 = r["M_last"], self.t0 + Z.shape[-1]
        return r["M"]

    def keep(self, k):
        self.m = self.m[k]
        self.st = [{n: v[k] for n, v in s.items()} if s is not None else None for s in self.st]


class _TheirStream:
    """Their Joint detector continued block by block (the last m - 1 days are carried as overlap)."""

    def __init__(self, level: float, B: int):
        self.row, _ = null_sims.cv_rows(data.load_crit_values(), 1, level)
        self.tv = np.zeros((B, 0), np.int8)
        self.tc = np.zeros((B, 0), np.int8)

    def step(self, Z):
        iv = np.concatenate([self.tv, (Z >= 1).astype(np.int8)], 1)
        ic = np.concatenate([self.tc, (Z == 2).astype(np.int8)], 1)
        R = np.full(Z.shape, -np.inf)
        if iv.shape[1] >= M_WIN:
            pth, thr = monitoring.covar_paths(iv, ic[:, None, :], self.row, M_WIN)
            r = (pth / thr).max(-1)                                  # windows ending at concatenated days m-1..
            off = M_WIN - 1 - self.tv.shape[1]                       # block index of the first window end
            R[:, max(off, 0):] = r[:, max(-off, 0):]
        self.tv, self.tc = iv[:, -(M_WIN - 1):], ic[:, -(M_WIN - 1):]
        return R

    def keep(self, k):
        self.tv, self.tc = self.tv[k], self.tc[k]


class _SepStream:
    """The separate bettors (sector x 1.5 / 2 / 3, joint x 1.5 / 2 / 3 / 5; full memory) continued block by block.
    Statistic R_t = max(M^V_t / gamma_V, M^J_t / gamma_J) with (gamma_V, gamma_J) the 1,000-day thresholds of exp 20
    (sep_full_d1); alarm when R_t >= s, so one scale s calibrates the pair to an ARL and keeps their ratio."""

    def __init__(self, level: float, B: int):
        self.p = oracle.p_null(level)
        q = list(ed.separate_q(self.p))
        nv = len(ed.LAM_S)
        self.qv, self.qj = q[:nv], q[nv:]
        cal = pd.read_csv(paths.DERIVED / "exp20" / "gamma_B20000_s11.csv")
        r = cal[(cal.variant == "sep_full_d1") & np.isclose(cal.level, level)].iloc[0]
        self.gv, self.gj = float(r.gamma_v), float(r.gamma_j)
        self.mv, self.mj = np.zeros((B, len(self.qv))), np.zeros((B, len(self.qj)))
        self.t0 = 0

    def step(self, Z):
        rv = ed.e_sr_mix(Z, self.qv, self.p, gamma=np.inf, windows={}, return_path=True, M0=self.mv, t0=self.t0)
        rj = ed.e_sr_mix(Z, self.qj, self.p, gamma=np.inf, windows={}, return_path=True, M0=self.mj, t0=self.t0)
        self.mv, self.mj, self.t0 = rv["M_last"], rj["M_last"], self.t0 + Z.shape[-1]
        return np.maximum(rv["M"] / self.gv, rj["M"] / self.gj)

    def keep(self, k):
        self.mv, self.mj = self.mv[k], self.mj[k]


def stream(name: str, B: int, level: float = 0.95):
    if name == "theirs":
        return _TheirStream(level, B)
    if name == "sep":
        return _SepStream(level, B)
    return _EStream(name, oracle.p_null(level), B)


def run(name: str, Z, grid, level: float = 0.95, block: int = 2000) -> np.ndarray:
    """First alarm day (1-based; inf = none by day Z.shape[1]) [B, G] for every threshold in `grid` (ascending).

    Z is [B, T] int8. A path stops being simulated once it has crossed the largest threshold."""
    grid = np.sort(np.asarray(grid, float))
    strict = STRICT.get(name, False)
    B, T = Z.shape
    first = np.full((B, grid.size), np.inf)
    cmax = np.full(B, -np.inf)
    act = np.arange(B)
    det = stream(name, B, level)
    with np.errstate(over="ignore", invalid="ignore"):
        for s in range(0, T, block):
            R = det.step(Z[act, s:s + block])
            rm = np.maximum.accumulate(np.concatenate([cmax[act, None], R], 1), 1)[:, 1:]
            hi = rm[:, -1]
            for k, g in enumerate(grid):
                todo = ~np.isfinite(first[act, k]) & ((hi > g) if strict else (hi >= g))
                if not todo.any():
                    continue
                hit = (rm[todo] > g) if strict else (rm[todo] >= g)
                first[act[todo], k] = s + hit.argmax(1) + 1
            cmax[act] = hi
            done = (hi > grid[-1]) if strict else (hi >= grid[-1])
            if done.any():
                act = act[~done]
                det.keep(~done)
            if act.size == 0:
                break
    return first


# --------------------------------------------------------------------------- calibration to an ARL
GRIDS = dict(e=np.unique(np.r_[np.geomspace(300, 12_000, 60), 10_000.0]),
             theirs=np.unique(np.r_[np.linspace(0.85, 1.35, 101), 1.0]),
             sep=np.unique(np.r_[np.geomspace(0.3, 4.0, 80), 1.0]))
ARL0, CAL_B, CAL_SEED, CAL_T = 10_000, 2000, 21, 80_000


def grid_for(name: str) -> np.ndarray:
    return GRIDS[name if name in ("theirs", "sep") else "e"]


def null_Z(B: int, T: int, seed: int, level: float = 0.95) -> np.ndarray:
    return zbreaks.rate_Z(B, T, T, 1.0, 1.0, level, seed)


def arl_curve(first: np.ndarray, T: int):
    """ARL per grid value (alarm-free paths counted at T: a lower bound) and the censored share."""
    cens = ~np.isfinite(first)
    return np.where(cens, T, first).mean(0), cens.mean(0)


def solve(grid, arl, target):
    """Threshold with ARL = target, by log-log interpolation of the (monotone) ARL curve."""
    arl = np.maximum.accumulate(arl)
    return float(np.exp(np.interp(np.log(target), np.log(arl), np.log(grid))))


def calibrate_arl(names=DETECTORS, target: float = ARL0, B: int = CAL_B, seed: int = CAL_SEED, T: int = CAL_T,
                  level: float = 0.95, n_boot: int = 200, force: bool = False) -> pd.DataFrame:
    """Threshold per detector with ARL0 = target on B null paths of up to T days; cached with the ARL curves."""
    tag = "" if tuple(names) == DETECTORS else "_" + "-".join(names)
    f = paths.DERIVED / "forever" / f"arl_{int(target)}_B{B}_s{seed}_T{T}_a{level:g}{tag}.csv"
    if f.exists() and not force:
        return pd.read_csv(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    Z = null_Z(B, T, seed, level)
    rows, curves = [], []
    rng = np.random.default_rng(seed + 1)
    for name in names:
        grid = grid_for(name)
        first = run(name, Z, grid, level)
        arl, cens = arl_curve(first, T)
        thr = solve(grid, arl, target)
        boot = [solve(grid, arl_curve(first[rng.integers(0, B, B)], T)[0], target) for _ in range(n_boot)]
        k = int(np.argmin(np.abs(np.log(grid) - np.log(thr))))
        rows.append(dict(detector=name, threshold=thr, se=float(np.std(boot, ddof=1)), censored_near=cens[k],
                         target=target, B=B, seed=seed, T=T, level=level))
        curves.append(pd.DataFrame(dict(detector=name, grid=grid, arl=arl, censored=cens,
                                        cdf_1000=np.mean(first <= 1000, 0), cdf_5000=np.mean(first <= 5000, 0),
                                        cdf_10000=np.mean(first <= 10_000, 0))))
        np.save(f.with_name(f"first_{name}_{f.stem}.npy"), first)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    pd.concat(curves).to_csv(f.with_name(f"curves_{f.name}"), index=False)
    return df


__all__ = ["run", "stream", "calibrate_arl", "null_Z", "arl_curve", "solve", "grid_for", "DETECTORS", "E_DETECTORS",
           "ARL0"]
