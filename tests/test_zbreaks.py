import numpy as np

from src import zbreaks


def test_null_before_break_and_rate_kept_after():
    Z, s = zbreaks.clustered_Z(4000, 1000, 400, pi_turb=0.25, seed=1, return_state=True)
    pre, post = Z[:, :400], Z[:, 400:]
    assert not s[:, :400].any()
    for z in (pre, post):                                       # miss rate 5%, joint share 5% before AND after
        miss = (z >= 1).mean()
        assert abs(miss - 0.05) < 4 * np.sqrt(0.05 * 0.95 / z.size) * 5     # loose: post-break days are dependent
        assert abs((z == 2).sum() / (z >= 1).sum() - 0.05) < 0.01
    assert abs(s[:, 400:].mean() - zbreaks.P_TURB) < 0.01                    # stationary turbulent share


def test_misses_cluster_after_break():
    Z = zbreaks.clustered_Z(2000, 1000, 0, pi_turb=0.25, seed=2)
    m = Z >= 1
    p_after_miss = (m[:, 1:] & m[:, :-1]).sum() / m[:, :-1].sum()
    # P(miss | miss yesterday) = P(turb | miss) P(miss | turb next) + ...: 0.5 * 0.239 + 0.5 * 0.028 = 0.133
    pc, pt = zbreaks.regime_rates(0.95, 0.25)
    stay = 1 - 1 / zbreaks.SPELL
    enter = zbreaks.P_TURB * (1 - stay) / (1 - zbreaks.P_TURB)
    w = zbreaks.P_TURB * pt / 0.05
    theory = w * (stay * pt + (1 - stay) * pc) + (1 - w) * (enter * pt + (1 - enter) * pc)
    assert abs(p_after_miss - theory) < 0.01 and p_after_miss > 2.5 * m.mean()


def test_no_break_is_iid_null():
    Z = zbreaks.clustered_Z(2000, 500, 500, pi_turb=0.4, seed=3)
    m = Z >= 1
    p_after_miss = (m[:, 1:] & m[:, :-1]).sum() / m[:, :-1].sum()
    assert abs(p_after_miss - 0.05) < 0.01
