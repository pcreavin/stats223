"""Joint three-band e-Shiryaev-Roberts detector.

Bands Z_t in {0, 1, 2}: 0 = no sector VaR miss, 1 = sector miss with the bank within its CoVaR, 2 = joint miss.
Under correct forecasts P(Z_t = j | F_{t-1}) = p = (beta, (1-beta) alpha, (1-beta)(1-alpha)). Betting q_t
(predictable) gives the e-values L_t = q_t(Z_t) / p(Z_t), E[L_t | F_{t-1}] = 1 under the null, and the SR statistic
M_t = (1 + M_{t-1}) L_t = sum_{k <= t} prod_{s=k..t} L_s, M_0 = 0, so E[M_t] = t under the null. Alarm when
M_t >= gamma (gamma = n / iota gives ARL >= gamma by Ville / Pollak).

Learned bets (Extension 2) use only Z_1..Z_{t-1}, so they stay valid e-values:
  rate     average of SR processes over fixed alternatives with inflated miss rates (mixture_q, e_sr_mix);
  plugin   shrunk EWMA band frequencies (plugin_q);
  cluster  separate shrunk frequencies after a recent miss and otherwise (duration_q);
  combined 1/2 rate + 1/2 cluster (an average of SR processes is again one: E[M_t] = t under the null).

Band mixture (Extension 3; band_grid + e_sr_mixture, which also returns the per-bet paths): constant alternatives q_g on a fixed grid of miss-rate multipliers (band_grid), combined
as an AVERAGE OF DETECTORS, M_mix_t = (1/G) sum_g M^(g)_t. Each M^(g) - t is a null martingale, so E M_mix_t = t and
M_mix is an e-detector; pathwise M_mix_t >= M^(g)_t / G, so it needs at most log G more evidence than the best grid
point. Averaging the daily BETS instead, (1/G) sum_g q_g(Z_t)/p(Z_t) = qbar(Z_t)/p(Z_t), is just one detector betting
the mean qbar: its log-growth is KL(q||p) - KL(q||qbar) per day, a loss paid every day instead of once.

Self-exciting bets (clustering):
  selfmix  average of SR processes over self-exciting plug-ins (selfexcite_q), one per (delta, lam) in SELF_GRID;
  allmix   1/2 the rate mixture's fixed bets + 1/2 the self-exciting plug-ins (neither half tuned).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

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
    out = dict(alarm=alarms(M, gamma, windows, t0), M_last=m, gamma=gamma)
    if return_path:
        out["M"] = M
    return out


def _window_mask(T: int, windows: dict, t0: int = 0) -> tuple[dict, np.ndarray]:
    days = t0 + 1 + np.arange(T)
    return {w: (days >= lo) & (days <= hi) for w, (lo, hi) in windows.items()}, days


def alarms(M, gamma: float, windows: dict = WINDOWS, t0: int = 0) -> dict:
    """{window: first 1-based day in the window with M_t >= gamma, else inf}; M [..., T]."""
    masks, days = _window_mask(M.shape[-1], windows, t0)
    out = {}
    for w, inw in masks.items():
        h = (M >= gamma) & inw
        out[w] = np.where(h.any(-1), days[h.argmax(-1)], np.inf)
    return out


def window_max(M, windows: dict = WINDOWS, t0: int = 0) -> dict:
    """{window: max of M_t over the days in the window}; P(window_max >= gamma) is the alarm probability."""
    masks, _ = _window_mask(M.shape[-1], windows, t0)
    return {w: np.where(inw, M, -np.inf).max(-1) for w, inw in masks.items()}


def e_sr_mix(Z, qs, p, w=None, gamma: float = 1e4, windows: dict = WINDOWS, return_path: bool = False, M0=0.0,
             t0: int = 0):
    """Weighted average of SR processes, one per bet in `qs` (each constant (3,) or per-day [..., T, 3]); the alarm
    is on the average. Uniform weights by default. To continue over time blocks, pass the previous block's
    per-bettor `M_last` [..., J] as M0 and the days already processed as t0."""
    L = np.stack([e_values(Z, q, p) for q in qs], -1)                  # [..., T, J]
    J = L.shape[-1]
    w = np.full(J, 1.0 / J) if w is None else np.asarray(w, float)
    m = np.broadcast_to(np.asarray(M0, float), L.shape[:-2] + (J,)).copy()
    M = np.empty(L.shape[:-1])
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(L.shape[-2]):
            m = (1.0 + m) * L[..., t, :]
            M[..., t] = m @ w
    out = dict(alarm=alarms(M, gamma, windows, t0), M_last=m, gamma=gamma)
    if return_path:
        out["M"] = M
    return out


# --------------------------------------------------------------------------- learned bets
LAM_S, LAM_J = (1.5, 2.0, 3.0), (1.5, 2.0, 3.0, 5.0)


def mixture_q(p, lam_s=LAM_S, lam_j=LAM_J) -> np.ndarray:
    """Constant alternatives [J, 3]: sector-miss probability p1 + p2 scaled by lam_s, joint-miss probability p2 by
    lam_j; pairs that would make the middle band negative are dropped."""
    p = np.asarray(p, float)
    ps, pj = p[1] + p[2], p[2]
    return np.array([(1 - a * ps, a * ps - b * pj, b * pj) for a in lam_s for b in lam_j
                     if a * ps < 1 and a * ps >= b * pj])


def _one_sided(q, p):
    """Never bet less than p on a miss band (1, 2); band 0 takes the remainder."""
    q = q.copy()
    q[..., 1:] = np.maximum(q[..., 1:], p[1:])
    q[..., 0] = 1 - q[..., 1:].sum(-1)
    if np.any(q[..., 0] <= 0):
        raise ValueError("one-sided bet left no mass on band 0")
    return q


def plugin_q(Z, p, lam: float = 0.98, kappa: float = 50.0, one_sided: bool = True) -> np.ndarray:
    """q_t [..., T, 3] = (n_t + kappa p) / (N_t + kappa), n_t = sum_{s<t} lam^(t-1-s) onehot(Z_s) (q_1 = p)."""
    p = np.asarray(p, float)
    x = np.eye(3)[np.asarray(Z)]
    x = np.concatenate([np.zeros_like(x[..., :1, :]), x[..., :-1, :]], axis=-2)   # day t sees days < t
    n = signal.lfilter([1.0], [1.0, -lam], x, axis=-2)
    q = (n + kappa * p) / (n.sum(-1, keepdims=True) + kappa)
    return _one_sided(q, p) if one_sided else q


def duration_q(Z, p, h: int = 1, lam: float = 0.98, kappa: float = 50.0, one_sided: bool = True) -> np.ndarray:
    """State-dependent bet q_t [..., T, 3]: state s_t = 1{a miss (Z >= 1) on one of the days t-h .. t-1}. Each state
    keeps its own shrunk EWMA band frequencies, updated (and discounted by lam) only on days spent in that state, so
    under clustering the after-a-miss state learns to bet on more misses."""
    Z, p = np.asarray(Z), np.asarray(p, float)
    T = Z.shape[-1]
    c = np.concatenate([np.zeros(Z.shape[:-1] + (1,), np.int64), np.cumsum(Z >= 1, -1)], -1)
    idx = np.arange(T)
    state = (c[..., idx] - c[..., np.maximum(idx - h, 0)]) > 0               # misses on days t-h .. t-1
    x = np.eye(3)[Z]
    n0, n1 = np.zeros(Z.shape[:-1] + (3,)), np.zeros(Z.shape[:-1] + (3,))
    q = np.empty(Z.shape + (3,))
    for t in range(T):
        st = state[..., t, None]
        cur = np.where(st, n1, n0)
        q[..., t, :] = (cur + kappa * p) / (cur.sum(-1, keepdims=True) + kappa)
        n1 = np.where(st, lam * n1 + x[..., t, :], n1)
        n0 = np.where(st, n0, lam * n0 + x[..., t, :])
    return _one_sided(q, p) if one_sided else q


def selfexcite_q(Z, p, delta: float = 0.9, lam: float = 0.99, kappa: float = 50.0, kappa_r: float = 20.0,
                 return_fit: bool = False, state: dict | None = None, return_state: bool = False):
    """Self-exciting plug-in bet q_t [..., T, 3]: the chance of a miss rises with the recent miss share.

    x_t = recent miss share (EWMA of 1{Z_s >= 1}, s < t, decay delta, started at the null rate pm = p1 + p2) and
    feature f_t = (x_t - pm) / pm. P(miss) pi_t = sigmoid(a_t + b_t f_t), with (a, b) fitted on days s < t by
    recursive logistic regression: one Newton step per day, forgetting lam, and a prior worth kappa days at the null
    (a = logit pm, b = 0) that is kept at constant strength, so q_1 = p; b >= 0 (misses make misses more likely).
    The joint share among misses r_t is a shrunk EWMA (prior r0 = p2 / pm, weight kappa_r misses). Two-sided: on
    calm days it may bet fewer misses than p. return_fit=True also returns (a_t, b_t) [..., T, 2]. To run over time
    in blocks, pass the previous block's `state` (from return_state=True); the result equals one long run."""
    Z, p = np.asarray(Z), np.asarray(p, float)
    pm = p[1] + p[2]
    r0 = p[2] / pm
    shape, T = Z.shape[:-1], Z.shape[-1]
    vf = (1 - pm) / pm * (1 - delta) / (1 + delta)                     # null variance of f
    a0 = np.log(pm / (1 - pm))
    h0a, h0b = kappa * pm * (1 - pm), kappa * pm * (1 - pm) * vf       # prior precision of a, b
    if state is None:
        a, b = np.full(shape, a0), np.zeros(shape)
        Haa, Hab, Hbb = np.full(shape, h0a), np.zeros(shape), np.full(shape, h0b)
        x, n1, n2 = np.full(shape, pm), np.zeros(shape), np.zeros(shape)
    else:
        a, b, Haa, Hab, Hbb, x, n1, n2 = (state[k] for k in SELF_STATE)
    miss, joint = (Z >= 1).astype(float), (Z == 2).astype(float)
    q = np.empty(Z.shape + (3,))
    fit = np.empty(Z.shape + (2,)) if return_fit else None
    for t in range(T):
        f = (x - pm) / pm
        pi = 1.0 / (1.0 + np.exp(-(a + b * f)))
        pic = np.clip(pi, pm / 4, 0.5)
        r = np.clip((n2 + kappa_r * r0) / (n1 + kappa_r), r0 / 2, 0.5)
        q[..., t, 0], q[..., t, 1], q[..., t, 2] = 1 - pic, pic * (1 - r), pic * r
        if return_fit:
            fit[..., t, 0], fit[..., t, 1] = a, b
        y = miss[..., t]                                               # day t is used only from day t + 1 on
        w = pi * (1 - pi)
        Haa = lam * Haa + (1 - lam) * h0a + w
        Hab = lam * Hab + w * f
        Hbb = lam * Hbb + (1 - lam) * h0b + w * f * f
        ga = (y - pi) - (1 - lam) * h0a * (a - a0)
        gb = (y - pi) * f - (1 - lam) * h0b * b
        det = Haa * Hbb - Hab ** 2
        a = a + (Hbb * ga - Hab * gb) / det
        b = np.maximum(b + (Haa * gb - Hab * ga) / det, 0.0)
        x = delta * x + (1 - delta) * y
        n1 = lam * n1 + y
        n2 = lam * n2 + joint[..., t]
    out = (q,) + ((fit,) if return_fit else ()) + ((dict(zip(SELF_STATE, (a, b, Haa, Hab, Hbb, x, n1, n2))),)
                                                 if return_state else ())
    return out if len(out) > 1 else q


SELF_STATE = ("a", "b", "Haa", "Hab", "Hbb", "x", "n1", "n2")


SELF_GRID = tuple((d, l) for d in (0.7, 0.9, 0.97) for l in (0.99, 0.995))   # (delta, lam), fixed in advance
SELF_SINGLES = tuple(f"self{i}" for i in range(len(SELF_GRID)))            # one plug-in each: sensitivity only

LEARNED = ("rate", "plugin", "cluster", "combined", "selfmix", "allmix")
BAND_LEARNED = ("rate23", "allmix23", "all3")  # 23-bet band grid instead of the 12 rate bets (exp 19); all3: 1/3
                                               # pooled rate23 + 1/3 separate bets + 1/3 self-exciting
# FROZEN 2026-12-01: the detector set rate23, selfmix, allmix23, the separate bettors (19_benchmark.sep_days) and all3
# (equal weights 1/3 each; inside "separate" 1/6 sector, 1/6 joint; weights fixed when all3 was defined and never
# tuned). all3's three ingredients were chosen after the exp 19 specialists were seen; everything run after this date
# (exp 23 estimated parameters, the new-seed check, no end date) uses these definitions unchanged.
HP = dict(plugin=dict(lam=0.99, kappa=50.0), cluster=dict(h=1, lam=0.99, kappa=50.0),   # frozen: exp 12a --tune
          self=dict(kappa=50.0))                                                       # fixed, not tuned


def self_qs(Z, p, kappa: float = HP["self"]["kappa"]) -> list:
    """The SELF_GRID plug-in bets, each [..., T, 3]."""
    return [selfexcite_q(Z, p, d, l, kappa) for d, l in SELF_GRID]


def learned_path(name: str, Z, p, hp: dict | None = None) -> np.ndarray:
    """SR path M [..., T] of a learned detector (names in LEARNED); hp overrides HP."""
    hp = {k: dict(v, **(hp or {}).get(k, {})) for k, v in HP.items()}
    if name == "rate":
        return e_sr_mix(Z, list(mixture_q(p)), p, return_path=True)["M"]
    if name == "plugin":
        return e_sr(Z, plugin_q(Z, p, **hp["plugin"]), p, return_path=True)["M"]
    if name == "cluster":
        return e_sr(Z, duration_q(Z, p, **hp["cluster"]), p, return_path=True)["M"]
    if name == "combined":
        qs = list(mixture_q(p))
        J = len(qs)
        return e_sr_mix(Z, qs + [duration_q(Z, p, **hp["cluster"])], p,
                        w=[0.5 / J] * J + [0.5], return_path=True)["M"]
    if name == "selfmix":
        return e_sr_mix(Z, self_qs(Z, p, **hp["self"]), p, return_path=True)["M"]
    if name == "allmix":
        qs, ss = list(mixture_q(p)), self_qs(Z, p, **hp["self"])
        return e_sr_mix(Z, qs + ss, p, w=[0.5 / len(qs)] * len(qs) + [0.5 / len(ss)] * len(ss),
                        return_path=True)["M"]
    if name == "rate23":
        return e_sr_mix(Z, list(band_grid_p(p)), p, return_path=True)["M"]
    if name == "allmix23":
        qs, ss = list(band_grid_p(p)), self_qs(Z, p, **hp["self"])
        return e_sr_mix(Z, qs + ss, p, w=[0.5 / len(qs)] * len(qs) + [0.5 / len(ss)] * len(ss),
                        return_path=True)["M"]
    if name == "all3":
        qp, qs = list(band_grid_p(p)), list(separate_q(p))
        ss = self_qs(Z, p, **hp["self"])
        nv = len(LAM_S)
        w = ([1 / 3 / len(qp)] * len(qp) + [1 / 6 / nv] * nv + [1 / 6 / (len(qs) - nv)] * (len(qs) - nv)
             + [1 / 3 / len(ss)] * len(ss))
        return e_sr_mix(Z, qp + qs + ss, p, w=w, return_path=True)["M"]
    if name in SELF_SINGLES:
        d, l = SELF_GRID[SELF_SINGLES.index(name)]
        return e_sr(Z, selfexcite_q(Z, p, d, l, **hp["self"]), p, return_path=True)["M"]
    raise KeyError(name)


def band_q(alpha: float, beta: float, r_v: float, r_c: float) -> np.ndarray:
    """q = (1 - r_v(1-beta), r_v(1-beta)(1 - r_c(1-alpha)), r_v(1-beta) r_c(1-alpha)); (1, 1) is the null p."""
    v = r_v * (1 - beta)
    return np.array([1 - v, v * (1 - r_c * (1 - alpha)), v * r_c * (1 - alpha)])


def band_grid(alpha: float, beta: float, r_v=R_V, r_c=R_C) -> tuple[np.ndarray, list]:
    """(Q [G, 3], labels [(r_v, r_c)]) over the grid without (1, 1); G = 23 for the default grid."""
    labels = [(v, c) for v in r_v for c in r_c if (v, c) != (1, 1)]
    return np.array([band_q(alpha, beta, v, c) for v, c in labels]), labels


def band_grid_p(p) -> np.ndarray:
    """band_grid (23 bets) for the null band law p: 1 - beta = p1 + p2, 1 - alpha = p2 / (p1 + p2)."""
    p = np.asarray(p, float)
    return band_grid(1 - p[2] / (p[1] + p[2]), 1 - (p[1] + p[2]))[0]


def separate_q(p, lam_s=LAM_S, lam_j=LAM_J) -> np.ndarray:
    """The separate bettors as 3-band bets [len(lam_s) + len(lam_j), 3]: a bet on the sector miss alone (miss prob.
    x lam_s, bands 1 and 2 in their null proportion) pays lam_s on any miss; a bet on the joint miss alone (x lam_j,
    bands 0 and 1 in their null proportion) pays lam_j on a joint miss. Their e-values equal the Bernoulli bettors'."""
    p = np.asarray(p, float)
    ps, pj = p[1] + p[2], p[2]
    qv = [np.array([1 - a * ps, a * p[1], a * p[2]]) for a in lam_s]
    qj = [np.array([p[0] * (1 - b * pj) / (1 - pj), p[1] * (1 - b * pj) / (1 - pj), b * pj]) for b in lam_j]
    return np.array(qv + qj)


def e_sr_mixture(Z, Q, p, return_components: bool = False):
    """Average of the G constant-bet SR detectors (module docstring) over the last axis of Z (days 1..T).

    Returns M_mix [..., T] (and the component paths [..., T, G] if asked); use window_max / alarms on either."""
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


__all__ = ["categories", "e_values", "e_sr", "e_sr_mix", "alarms", "window_max", "mixture_q", "plugin_q",
           "duration_q", "selfexcite_q", "self_qs", "learned_path", "LEARNED", "HP", "SELF_GRID", "SELF_SINGLES",
           "WINDOWS", "R_V", "R_C", "band_q", "band_grid", "band_grid_p", "separate_q", "e_sr_mixture", "BAND_LEARNED"]
