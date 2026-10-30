"""Joint three-band e-Shiryaev-Roberts detector.

Bands Z_t in {0, 1, 2}: 0 = no sector VaR miss, 1 = sector miss with the bank within its CoVaR, 2 = joint miss.
Under correct forecasts P(Z_t = j | F_{t-1}) = p = (beta, (1-beta) alpha, (1-beta)(1-alpha)). Betting q_t
(predictable) gives the e-values L_t = q_t(Z_t) / p(Z_t), E[L_t | F_{t-1}] = 1 under the null, and the SR statistic
M_t = (1 + M_{t-1}) L_t = sum_{k <= t} prod_{s=k..t} L_s, M_0 = 0, so E[M_t] = t under the null. Alarm when
M_t >= gamma (gamma = n / iota gives ARL >= gamma by Ville / Pollak).

Band mixture (e_sr_mixture): constant alternatives q_g on a fixed grid of miss-rate multipliers (band_grid), combined
as an AVERAGE OF DETECTORS, M_mix_t = (1/G) sum_g M^(g)_t. Each M^(g) - t is a null martingale, so E M_mix_t = t and
M_mix is an e-detector; pathwise M_mix_t >= M^(g)_t / G, so it needs at most log G more evidence than the best grid
point. Averaging the daily BETS instead, (1/G) sum_g q_g(Z_t)/p(Z_t) = qbar(Z_t)/p(Z_t), is just one detector betting
the mean qbar: its log-growth is KL(q||p) - KL(q||qbar) per day, a loss paid every day instead of once.
"""
from __future__ import annotations

import numpy as np

WINDOWS = {"matched": (250, 1000), "day1": (1, 1000)}
R_V = (0.7, 1, 1.25, 1.5, 2, 3)          # sector miss rate x r_v
R_C = (1, 1.5, 2, 3)                     # bank miss rate given a sector miss x r_c


def categories(I_VaR, I_CoVaR) -> np.ndarray:
    """Z = I_VaR + I_CoVaR (int8); I_CoVaR is a joint miss, so it implies I_VaR."""
    I_VaR, I_CoVaR = np.asarray(I_VaR), np.asarray(I_CoVaR)
    if np.any(I_CoVaR > I_VaR):
        raise ValueError("I_CoVaR = 1 with I_VaR = 0")
    return (I_VaR + I_CoVaR).astype(np.int8)


def e_values(Z, q, p) -> np.ndarray:
    """L_t = q_t(Z_t) / p(Z_t); Z [..., T]; q constant (3,) or per-day [..., T, 3]."""
    Z, q, p = np.asarray(Z), np.asarray(q, float), np.asarray(p, float)
    qz = q[Z] if q.ndim == 1 else np.take_along_axis(q, Z[..., None].astype(np.intp), -1)[..., 0]
    return qz / p[Z]


def e_sr(Z, q, p, gamma: float = 1e4, windows: dict = WINDOWS, M0=0.0, t0: int = 0, return_path: bool = False):
    """SR recursion over the last axis of Z (days t0+1 .. t0+T, 1-based), vectorised over leading axes.

    Pass M0 = previous `M_last` and t0 = days already processed to continue over time chunks; combine the alarms
    of successive chunks with np.fmin (first chunk wins). Returns dict(alarm={window: first 1-based day in the
    window with M_t >= gamma, else inf}, M_last, gamma[, M = path])."""
    L = e_values(Z, q, p)
    T = L.shape[-1]
    M = np.empty(L.shape)
    m = np.broadcast_to(np.asarray(M0, float), L.shape[:-1]).copy()
    with np.errstate(over="ignore", invalid="ignore"):                # overflow to inf stays >= gamma
        for t in range(T):
            m = (1.0 + m) * L[..., t]
            M[..., t] = m
    days = t0 + 1 + np.arange(T)
    hit = M >= gamma
    alarm = {}
    for w, (lo, hi) in windows.items():
        h = hit & ((days >= lo) & (days <= hi))
        alarm[w] = np.where(h.any(-1), days[h.argmax(-1)], np.inf)
    out = dict(alarm=alarm, M_last=m, gamma=gamma)
    if return_path:
        out["M"] = M
    return out


def band_q(alpha: float, beta: float, r_v: float, r_c: float) -> np.ndarray:
    """q = (1 - r_v(1-beta), r_v(1-beta)(1 - r_c(1-alpha)), r_v(1-beta) r_c(1-alpha)); (1, 1) is the null p."""
    v = r_v * (1 - beta)
    return np.array([1 - v, v * (1 - r_c * (1 - alpha)), v * r_c * (1 - alpha)])


def band_grid(alpha: float, beta: float, r_v=R_V, r_c=R_C) -> tuple[np.ndarray, list]:
    """(Q [G, 3], labels [(r_v, r_c)]) over the grid without (1, 1); G = 23 for the default grid."""
    labels = [(v, c) for v in r_v for c in r_c if (v, c) != (1, 1)]
    return np.array([band_q(alpha, beta, v, c) for v, c in labels]), labels


def e_sr_mixture(Z, Q, p, return_components: bool = False):
    """Average of the G constant-bet SR detectors (module docstring) over the last axis of Z (days 1..T).

    Returns M_mix [..., T] (and the component paths [..., T, G] if asked); use window_max / first_alarm on either."""
    Z, Q, p = np.asarray(Z), np.asarray(Q, float), np.asarray(p, float)
    L = (Q / p).T[Z]                                                   # [..., T, G]
    M = np.empty(L.shape)
    m = np.zeros(L.shape[:-2] + L.shape[-1:])
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(L.shape[-2]):
            m = (1.0 + m) * L[..., t, :]
            M[..., t, :] = m
    M_mix = M.mean(-1)
    return (M_mix, M) if return_components else M_mix


def _in_window(T: int, window: str, t0: int = 0) -> np.ndarray:
    lo, hi = WINDOWS[window]
    days = t0 + 1 + np.arange(T)
    return (days >= lo) & (days <= hi)


def window_max(M, window: str) -> np.ndarray:
    """max of the SR path M [..., T] (days 1..T) over the alarm window; P(alarm) = P(window_max >= gamma)."""
    return np.where(_in_window(M.shape[-1], window), M, -np.inf).max(-1)


def first_alarm(M, gamma: float, window: str) -> np.ndarray:
    """First 1-based day in the window with M_t >= gamma (inf if none), as e_sr's alarm."""
    h = (M >= gamma) & _in_window(M.shape[-1], window)
    return np.where(h.any(-1), 1 + h.argmax(-1), np.inf)


__all__ = ["categories", "e_values", "e_sr", "window_max", "first_alarm", "WINDOWS", "R_V", "R_C", "band_q",
           "band_grid", "e_sr_mixture"]
