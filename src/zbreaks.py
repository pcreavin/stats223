"""Breaks simulated directly at the level of the daily band Z_t (Extension 3).

Before the break Z_t is iid p (exactly the null of Prop. 1), so every calibrated threshold stays valid there. After it,
`clustered_Z` switches to a two-state hidden Markov chain (calm / turbulent) whose STATIONARY miss rate and joint share
equal the null ones: misses are as frequent as the model claims on average, but they come in bursts. This isolates
clustering from the miss rate.
"""
from __future__ import annotations

import numpy as np

from . import oracle

SPELL, P_TURB = 20.0, 0.1          # mean turbulent spell (days) and stationary share of turbulent days


def regime_rates(level: float, pi_turb: float, p_turb: float = P_TURB) -> tuple[float, float]:
    """(miss prob. calm, miss prob. turbulent) with stationary miss rate 1 - beta."""
    pm = 1 - level
    pi_calm = (pm - p_turb * pi_turb) / (1 - p_turb)
    if not 0 <= pi_calm <= pm <= pi_turb <= 1:
        raise ValueError("need pi_turb in [1 - level, (1 - level) / p_turb]")
    return pi_calm, pi_turb


def clustered_Z(M: int, n: int, t_star: int, pi_turb: float, level: float = 0.95, seed: int = 0,
                spell: float = SPELL, p_turb: float = P_TURB, return_state: bool = False):
    """Z [M, n] (int8): iid p on days 1..t_star, then the clustered chain on days t_star+1..n (t_star = n: no break).

    Turbulent days persist with prob. 1 - 1/spell; calm days turn turbulent with the prob. that makes p_turb the
    stationary share; the chain starts from its stationary law at the break. Given a miss, it is a joint miss with
    prob. 1 - alpha in both regimes (alpha = beta = level), so only the timing of misses changes."""
    rng = np.random.default_rng(seed)
    p = oracle.p_null(level)
    r0 = p[2] / (p[1] + p[2])
    pi_calm, pi_turb = regime_rates(level, pi_turb, p_turb)
    stay = 1 - 1 / spell
    enter = p_turb * (1 - stay) / (1 - p_turb)
    U, V = rng.random((M, n)), rng.random((M, n))
    Z = np.searchsorted(np.cumsum(p)[:-1], U, side="right").astype(np.int8)        # the null, all days
    state = np.zeros((M, n), bool)
    s = rng.random(M) < p_turb
    W = rng.random((M, n))
    for t in range(t_star, n):
        if t > t_star:
            s = np.where(s, W[:, t] < stay, W[:, t] < enter)
        state[:, t] = s
        miss = U[:, t] < np.where(s, pi_turb, pi_calm)
        Z[:, t] = np.where(miss, np.where(V[:, t] < r0, 2, 1), 0)
    return (Z, state) if return_state else Z


def rate_q(level: float, lam_s: float, lam_j: float) -> np.ndarray:
    """Band odds with the sector-miss rate x lam_s and the joint-miss rate x lam_j."""
    p = oracle.p_null(level)
    ps, pj = (p[1] + p[2]) * lam_s, p[2] * lam_j
    return np.array([1 - ps, ps - pj, pj])


def rate_Z(M: int, n: int, t_star: int, lam_s: float, lam_j: float, level: float = 0.95, seed: int = 0,
           chunk: int = 5000) -> np.ndarray:
    """Z [M, n] (int8): iid p on days 1..t_star, then iid with inflated miss rates (rate_q). Drawn in time chunks so
    long horizons stay cheap; the same seed gives the same pre-break days for every (lam_s, lam_j)."""
    p, q = oracle.p_null(level), rate_q(level, lam_s, lam_j)
    Z = np.empty((M, n), np.int8)
    for c, s in enumerate(range(0, n, chunk)):
        e = min(s + chunk, n)
        U = np.random.default_rng([seed, c]).random((M, e - s))
        day = np.arange(s, e)
        Z[:, s:e] = np.where(day < t_star, np.searchsorted(np.cumsum(p)[:-1], U, side="right"),
                             np.searchsorted(np.cumsum(q)[:-1], U, side="right"))
    return Z


def clustered_Z_long(M: int, n: int, t_star: int, pi_turb: float, level: float = 0.95, seed: int = 0,
                     spell: float = SPELL, p_turb: float = P_TURB, chunk: int = 5000) -> np.ndarray:
    """Long-horizon version of clustered_Z with random numbers drawn in time chunks (memory stays small). Days
    1..t_star are identical to rate_Z with the same seed (common random numbers with the rate breaks)."""
    p = oracle.p_null(level)
    r0 = p[2] / (p[1] + p[2])
    pi_calm, pi_turb = regime_rates(level, pi_turb, p_turb)
    stay = 1 - 1 / spell
    enter = p_turb * (1 - stay) / (1 - p_turb)
    Z = rate_Z(M, n, n, 1.0, 1.0, level, seed, chunk)
    s = None
    for c, a in enumerate(range(t_star, n, chunk)):
        b = min(a + chunk, n)
        rng = np.random.default_rng([seed, 10_000 + c])
        U, V, W = rng.random((M, b - a)), rng.random((M, b - a)), rng.random((M, b - a))
        if s is None:
            s = rng.random(M) < p_turb
        for i in range(b - a):
            if a + i > t_star:
                s = np.where(s, W[:, i] < stay, W[:, i] < enter)
            miss = U[:, i] < np.where(s, pi_turb, pi_calm)
            Z[:, a + i] = np.where(miss, np.where(V[:, i] < r0, 2, 1), 0)
    return Z


__all__ = ["clustered_Z", "clustered_Z_long", "regime_rates", "rate_q", "rate_Z", "SPELL", "P_TURB"]
