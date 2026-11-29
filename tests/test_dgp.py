import numpy as np
import pytest
from scipy import stats

from src import dgp, paths, sims_io

SMALL = dict(E=301, n=400, n_trans=100)


def test_unit_variance_t_marginals_and_correlation():
    # constant sigma^2 = 1 and R = Qbar, so Y = eps ~ unit-variance t_5 with correlation 0.5
    p = dgp.DGPParams(K=2, E=1, n=40_000, t_break=40_000, garch_pre=(1.0, 0.0, 0.0), dcc_pre=(0.0, 0.0))
    Y, S, R = dgp.simulate_and_filter(4, p, np.random.default_rng(0))
    y = Y.reshape(-1, 3)
    np.testing.assert_allclose(y.var(0), 1.0, rtol=0.04)
    c = np.corrcoef(y.T)
    np.testing.assert_allclose(c[np.triu_indices(3, 1)], 0.5, atol=0.015)
    np.testing.assert_allclose(S, 1.0)
    np.testing.assert_allclose(R, 0.5)
    # standardised margin is t_5: compare a tail probability
    assert np.mean(y[:, 0] * np.sqrt(5 / 3) > stats.t.ppf(0.99, 5)) == pytest.approx(0.01, abs=0.0015)


def test_garch_unconditional_variance():
    p = dgp.DGPParams(K=1, **SMALL)
    Y, S, _ = dgp.simulate_and_filter(200, p, np.random.default_rng(1))
    target = 0.1 / (1 - 0.1 - 0.7)
    assert (S ** 2).mean() == pytest.approx(target, rel=0.03)
    assert (Y ** 2).mean() == pytest.approx(target, rel=0.05)


@pytest.mark.parametrize("break_in_X", [False, True])
def test_break_index(break_in_X):
    t_star = 150
    null = dgp.DGPParams(K=2, t_break=SMALL["n"], **SMALL)
    brk = dgp.DGPParams(K=2, t_break=t_star, break_in_X=break_in_X, beta_post=0.85, **SMALL)
    Y0, S0, R0 = dgp.simulate_and_filter(3, null, np.random.default_rng(7))
    Y1, S1, R1 = dgp.simulate_and_filter(3, brk, np.random.default_rng(7))
    # out-of-sample days 1..t* (0-based < t*) are pre-break
    np.testing.assert_array_equal(Y0[:, :t_star], Y1[:, :t_star])
    # first post-break day: banks' variance changes; X's eps is unaffected by R (L[0,0] = 1), so Y_X
    # changes only when X's GARCH breaks too
    assert not np.allclose(Y0[:, t_star, 1:], Y1[:, t_star, 1:])
    assert np.allclose(Y0[:, t_star, 0], Y1[:, t_star, 0]) == (not break_in_X)
    # the filter always uses pre-break parameters: forecasts for day t*+1 only use data up to day t*
    np.testing.assert_array_equal(S0[:, :t_star + 1], S1[:, :t_star + 1])


# sha256 of simulate_and_filter output, recorded from the code before alpha_post/omega_post/dcc_break existed
GOLDEN = {False: "f54a7cdf1ae303f3fc0e23c39e2eaa3a6a84ff8e36e5cf6f9ed1e231fbbf27a8",
          True: "753201976d6d4343ee5b318635f1ee62e6701a8cc29edf3d153ed119771aa0ba"}


def _sha(out):
    import hashlib
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in out)).hexdigest()


@pytest.mark.parametrize("break_in_X", [False, True])
def test_default_params_bit_identical(break_in_X):
    p = dgp.DGPParams(K=1, E=50, n=60, t_break=30, break_in_X=break_in_X)
    assert p == dgp.DGPParams(K=1, E=50, n=60, t_break=30, break_in_X=break_in_X, alpha_post=None,
                              omega_post=None, dcc_break=True, rho_post=None,
                              spill_kappa=None, spill_level=None)
    assert _sha(dgp.simulate_and_filter(3, p, np.random.default_rng(1))) == GOLDEN[break_in_X]


@pytest.mark.parametrize("break_in_X", [False, True])
def test_rho_post_none_bit_identical(break_in_X):
    p = dgp.DGPParams(K=1, E=50, n=60, t_break=30, break_in_X=break_in_X, rho_post=None)
    assert _sha(dgp.simulate_and_filter(3, p, np.random.default_rng(1))) == GOLDEN[break_in_X]


def _contagion(rho_post, t_star=150, **kw):
    return dgp.DGPParams(K=1, t_break=t_star, beta_post=0.7, dcc_break=False, break_in_X=True, rho_post=rho_post,
                         **{**SMALL, **kw})


def test_rho_post_pre_identical_sector_unchanged():
    t_star = 150
    null = dgp.DGPParams(K=1, t_break=SMALL["n"], **SMALL)
    brk = _contagion(0.9, t_star)
    assert brk.garch_post == brk.garch_pre and brk.dcc_post == brk.dcc_pre
    Y0, S0, R0 = dgp.simulate_and_filter(3, null, np.random.default_rng(7))
    Y1, S1, R1 = dgp.simulate_and_filter(3, brk, np.random.default_rng(7))
    np.testing.assert_array_equal(Y0[:, :t_star], Y1[:, :t_star])
    np.testing.assert_array_equal(S0[:, :t_star + 1], S1[:, :t_star + 1])
    np.testing.assert_array_equal(R0[:, :t_star + 1], R1[:, :t_star + 1])
    # X's margin does not depend on R (L[0, 0] = 1): sector returns and forecasts identical on every day
    np.testing.assert_array_equal(Y0[..., 0], Y1[..., 0])
    np.testing.assert_array_equal(S0[..., 0], S1[..., 0])
    for lv in (0.9, 0.95):
        a = dgp.violation_sequences(Y0, S0, R0, 5.0, lv, lv)
        b = dgp.violation_sequences(Y1, S1, R1, 5.0, lv, lv)
        np.testing.assert_array_equal(a["I_VaR"], b["I_VaR"])
    assert not np.allclose(Y0[:, t_star:, 1], Y1[:, t_star:, 1])          # the bank's returns change


@pytest.mark.parametrize("rho_post", [0.65, 0.9])
def test_rho_post_correlation_moves(rho_post):
    t_star = 100
    Y, S, R, St, Rt = dgp.simulate_and_filter(200, _contagion(rho_post, t_star), np.random.default_rng(11),
                                              return_true=True)
    post = slice(t_star + 50, None)
    assert Rt[:, post].mean() == pytest.approx(rho_post, abs=0.03)       # true correlation moves to rho_post
    assert Rt[:, :t_star].mean() == pytest.approx(0.5, abs=0.03)
    e = Y / St                                                            # realised standardised shocks
    assert np.corrcoef(e[:, post, 0].ravel(), e[:, post, 1].ravel())[0, 1] == pytest.approx(rho_post, abs=0.03)
    # the filter (Qbar = 0.5) adapts only partly: forecast correlation rises but stays below the truth
    assert R[:, :t_star].mean() < R[:, post].mean() < Rt[:, post].mean() - 0.02


@pytest.mark.parametrize("break_in_X", [False, True])
def test_spill_none_bit_identical(break_in_X):
    p = dgp.DGPParams(K=1, E=50, n=60, t_break=30, break_in_X=break_in_X, spill_kappa=None, spill_level=None)
    assert _sha(dgp.simulate_and_filter(3, p, np.random.default_rng(1))) == GOLDEN[break_in_X]


def test_spill_needs_level():
    with pytest.raises(ValueError):
        dgp.DGPParams(K=1, spill_kappa=2.0)


def _spill(kappa, level=0.95, t_star=150, K=1):
    return dgp.DGPParams(K=K, t_break=t_star, beta_post=0.7, dcc_break=False, break_in_X=True, spill_kappa=kappa,
                         spill_level=level, **SMALL)


def test_spill_pre_identical_sector_unchanged():
    t_star = 150
    null = dgp.DGPParams(K=2, t_break=SMALL["n"], **SMALL)
    Y0, S0, R0, St0, Rt0 = dgp.simulate_and_filter(3, null, np.random.default_rng(7), return_true=True)
    Y1, S1, R1, St1, Rt1 = dgp.simulate_and_filter(3, _spill(2.0, K=2), np.random.default_rng(7), return_true=True)
    np.testing.assert_array_equal(Y0[:, :t_star], Y1[:, :t_star])
    np.testing.assert_array_equal(S0[:, :t_star + 1], S1[:, :t_star + 1])
    np.testing.assert_array_equal(R0[:, :t_star + 1], R1[:, :t_star + 1])
    np.testing.assert_array_equal(Y0[..., 0], Y1[..., 0])                # sector: every day
    np.testing.assert_array_equal(S0[..., 0], S1[..., 0])
    np.testing.assert_array_equal(Rt0, Rt1)                              # true DCC keeps the unscaled eps
    assert not np.allclose(Y0[:, t_star:, 1:], Y1[:, t_star:, 1:])


@pytest.mark.parametrize("level", [0.9, 0.95])
def test_spill_scales_bank_on_sector_stress_days(level):
    t_star, kappa = 150, 2.0
    null = dgp.DGPParams(K=1, t_break=SMALL["n"], **SMALL)
    Y0, S0, _, St0, _ = dgp.simulate_and_filter(20, null, np.random.default_rng(3), return_true=True)
    Y1, S1, _, St1, _ = dgp.simulate_and_filter(20, _spill(kappa, level, t_star), np.random.default_rng(3),
                                                return_true=True)
    eps_x = Y0[..., 0] / St0[..., 0]
    hit = eps_x > dgp.var_unit(level, 5.0)
    hit[:, :t_star] = False
    assert hit.sum() > 50
    # standardised bank shock: x kappa exactly on stress days after t*, unchanged otherwise
    np.testing.assert_allclose(Y1[..., 1] / St1[..., 1], Y0[..., 1] / St0[..., 1] * np.where(hit, kappa, 1.0),
                               rtol=1e-12)
    # the scaled return feeds the bank's true GARCH, and the forecaster's sd equals the true sd
    w, a, b = (0.1, 0.1, 0.7)
    np.testing.assert_allclose(St1[:, 1:, 1] ** 2, w + a * Y1[:, :-1, 1] ** 2 + b * St1[:, :-1, 1] ** 2, rtol=1e-12)
    np.testing.assert_allclose(S1[..., 1], St1[..., 1], rtol=1e-10)
    # stress days coincide with sector VaR misses of the forecaster
    iv = Y1[..., 0] > S1[..., 0] * dgp.var_unit(level, 5.0)
    assert np.array_equal(iv[:, t_star:], (eps_x > dgp.var_unit(level, 5.0))[:, t_star:])


def test_alpha_break_pre_identical_post_changed():
    t_star = 150
    null = dgp.DGPParams(K=1, t_break=SMALL["n"], **SMALL)
    brk = dgp.DGPParams(K=1, t_break=t_star, break_in_X=True, alpha_post=0.3, beta_post=0.5, omega_post=0.15,
                        dcc_break=False, **SMALL)
    assert brk.garch_post == (0.15, 0.3, 0.5) and brk.dcc_post == brk.dcc_pre
    Y0, S0, R0 = dgp.simulate_and_filter(3, null, np.random.default_rng(7))
    Y1, S1, R1 = dgp.simulate_and_filter(3, brk, np.random.default_rng(7))
    np.testing.assert_array_equal(Y0[:, :t_star], Y1[:, :t_star])
    np.testing.assert_array_equal(S0[:, :t_star + 1], S1[:, :t_star + 1])
    assert not np.allclose(Y0[:, t_star], Y1[:, t_star])        # both series break (break_in_X)


def test_k_subset_exact_with_shared_draws():
    big = dgp.DGPParams(K=10, **SMALL)
    small = dgp.DGPParams(K=2, **SMALL)
    Yb, Sb, Rb = dgp.simulate_and_filter(5, big, np.random.default_rng(3), draw_dim=11)
    Ys, Ss, Rs = dgp.simulate_and_filter(5, small, np.random.default_rng(3), draw_dim=11)
    np.testing.assert_allclose(Ys, Yb[..., :3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Ss, Sb[..., :3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Rs, Rb[..., :2], rtol=0, atol=1e-12)


def test_k_subset_same_law():
    big = dgp.DGPParams(K=10, **SMALL)
    small = dgp.DGPParams(K=2, **SMALL)
    Yb, _, Rb = dgp.simulate_and_filter(100, big, np.random.default_rng(4))
    Ys, _, Rs = dgp.simulate_and_filter(100, small, np.random.default_rng(5))
    assert (Ys[..., :3] ** 2).mean() == pytest.approx((Yb[..., :3] ** 2).mean(), rel=0.05)
    assert Rs.mean() == pytest.approx(Rb[..., :2].mean(), abs=0.01)


@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.5, 0.9])
@pytest.mark.parametrize("level", [0.9, 0.95])
def test_covar_c_root_and_table(rho, level):
    nu = 5.0
    c = dgp.covar_c(rho, level, level, nu)
    np.testing.assert_allclose(dgp.covar_c_vec(np.array([rho]), level, level, nu), c, rtol=0, atol=1e-9)
    np.testing.assert_allclose(dgp._c_of(np.array([rho + 1.3e-4]), level, level, nu),
                               dgp.covar_c(rho + 1.3e-4, level, level, nu), rtol=0, atol=1e-8)
    # the root really solves the defining equation (exceedance via scipy's bivariate t CDF)
    q, y = stats.t.ppf(level, nu), c * np.sqrt(nu / (nu - 2))
    F = stats.multivariate_t(loc=[0, 0], shape=[[1, rho], [rho, 1]], df=nu)
    p = F.cdf([np.inf, np.inf], lower_limit=[q, y], maxpts=10**7, random_state=0)
    assert p == pytest.approx((1 - level) ** 2, abs=1e-5)


def test_covar_c_vs_monte_carlo():
    nu, rho, lv = 5.0, 0.5, 0.9
    rng = np.random.default_rng(0)
    N = 2_000_000
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    T = (rng.standard_normal((N, 2)) @ L.T) * np.sqrt(nu / rng.chisquare(nu, N))[:, None]
    sd = np.sqrt(nu / (nu - 2))
    hit = (T[:, 0] > stats.t.ppf(lv, nu)) & (T[:, 1] > dgp.covar_c(rho, lv, lv, nu) * sd)
    se = np.sqrt(0.01 * 0.99 / N)
    assert abs(hit.mean() - 0.01) < 4 * se


def test_null_miss_rates():
    p = dgp.DGPParams(K=2)
    Y, S, R = dgp.simulate_and_filter(100, p, np.random.default_rng(9))
    for lv in (0.9, 0.95):
        ind = dgp.violation_sequences(Y, S, R, np.repeat(5.0, 4), lv, lv)
        N = ind["I_VaR"].size
        for key, pr in (("I_VaR", 1 - lv), ("I_VaR_Rev", 1 - lv),
                        ("I_CoVaR", (1 - lv) ** 2), ("I_CoVaR_Rev", (1 - lv) ** 2)):
            x = ind[key]
            se = np.sqrt(pr * (1 - pr) / x.size)
            assert abs(x.mean() - pr) < 4 * se, (lv, key, x.mean(), pr)
        assert not np.any(ind["I_CoVaR"] > ind["I_VaR"][:, None, :])        # CoVaR hit implies VaR hit
        assert not np.any(ind["I_CoVaR_Rev"] > ind["I_VaR_Rev"])
        assert N == 100 * 1000


def test_simulate_indicators_chunking_deterministic():
    p = dgp.DGPParams(K=2, **SMALL)
    a = dgp.simulate_indicators(7, p, [0.9], seed=1, chunk=3)
    b = dgp.simulate_indicators(7, p, [0.9], seed=1, chunk=3)
    for k in a[0.9]:
        np.testing.assert_array_equal(a[0.9][k], b[0.9][k])
    sub = dgp.subset_K(a[0.9], 1)
    assert sub["I_CoVaR"].shape == (7, 1, SMALL["n"]) and sub["I_VaR"].shape == (7, SMALL["n"])


def test_sims_io_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SIMS", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    name = sims_io.config_name(K=2, level=0.95, t_star=1000, beta_post=0.85, break_in_X=False, M=3, seed=1)
    assert name == "K2_a0.95_b0.95_t1000_bp0.85_bx0_M3_n1000_m250_E5001_s1"
    arr = dict(I_VaR=np.zeros((3, 10), np.int8), rl=np.array([[1.0, np.inf]]))
    sims_io.save_sim(name, arr, dict(K=2, level=0.95))
    assert sims_io.exists(name)
    back, meta = sims_io.load_sim(name)
    np.testing.assert_array_equal(back["rl"], arr["rl"])
    assert back["I_VaR"].dtype == np.int8 and meta["K"] == 2
    assert [m["name"] for m in sims_io.list_sims(level=0.95)] == [name]
    assert sims_io.list_sims(level=0.9) == []


def test_alt_filters_leave_output_unchanged_and_reproduce_forecaster():
    p = dgp.DGPParams(K=1, t_break=150, break_in_X=True, beta_post=0.85, **SMALL)
    base = dgp.simulate_and_filter(4, p, np.random.default_rng(5), draw_dim=11, return_true=True)
    pre, post = (p.garch_pre, p.dcc_pre), (p.garch_post, p.dcc_post)
    *out, alt = dgp.simulate_and_filter(4, p, np.random.default_rng(5), draw_dim=11, return_true=True,
                                        alt_filters=[pre, post])
    for a, b in zip(base, out):
        np.testing.assert_array_equal(a, b)                       # no extra draws, same arithmetic
    np.testing.assert_array_equal(alt[0][0], base[1])             # pre-break parameters: the forecaster itself
    np.testing.assert_array_equal(alt[0][1], base[2])
    # post-break parameters track the true volatility after the break (start-up transient decays like 0.85^k)
    rel = np.abs(alt[1][0][:, 250:] - base[3][:, 250:]) / base[3][:, 250:]
    assert np.median(rel) < 1e-3
