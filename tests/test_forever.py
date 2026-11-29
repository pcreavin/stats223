import numpy as np
import pytest

from src import data, edetectors as ed, forever, monitoring, null_sims, oracle, zbreaks

P = oracle.p_null(0.95)


def _Z(seed, M=40, T=1000):
    return zbreaks.rate_Z(M, T, 400, 2.0, 3.0, 0.95, seed)            # null, then a rate break: alarms happen


@pytest.mark.parametrize("name", forever.E_DETECTORS)
@pytest.mark.parametrize("block", [137, 1000])
def test_blockwise_e_detector_equals_full_run(name, block):
    Z = _Z(1)
    det = forever.stream(name, Z.shape[0])
    M = np.concatenate([det.step(Z[:, s:s + block]) for s in range(0, Z.shape[1], block)], 1)
    np.testing.assert_allclose(M, ed.learned_path(name, Z, P), rtol=1e-12)


@pytest.mark.parametrize("block", [300, 1000])
def test_blockwise_theirs_equals_full_run(block):
    Z = _Z(2)
    det = forever.stream("theirs", Z.shape[0])
    R = np.concatenate([det.step(Z[:, s:s + block]) for s in range(0, Z.shape[1], block)], 1)
    row, _ = null_sims.cv_rows(data.load_crit_values(), 1, 0.95)
    pth, thr = monitoring.covar_paths((Z >= 1).astype(np.int8), (Z == 2).astype(np.int8)[:, None, :], row, 250)
    np.testing.assert_array_equal(R[:, 249:], (pth / thr).max(-1))
    assert np.all(R[:, :249] == -np.inf)
    # s = 1 reproduces their monitoring's Joint alarm day (m - 1 + run length)
    ind = dict(I_VaR=(Z >= 1).astype(np.int8), I_CoVaR=(Z == 2).astype(np.int8)[:, None, :])
    rl = null_sims.run_lengths(ind, data.load_crit_values(), 1, 0.95)["rl_covar"][:, -1]
    np.testing.assert_array_equal(forever.run("theirs", Z, [1.0], block=block)[:, 0], 249 + rl)


@pytest.mark.parametrize("name", ["rate", "theirs"])
def test_run_first_passage_matches_full_path(name):
    Z = _Z(3)
    grid = [1.2, 1.5, 3.0] if name == "theirs" else [50.0, 500.0, 5000.0]
    first = forever.run(name, Z, grid, block=250)
    if name == "theirs":
        det = forever.stream(name, Z.shape[0])
        S, hit = det.step(Z), lambda S, g: S > g
    else:
        S, hit = ed.learned_path(name, Z, P), lambda S, g: S >= g
    for k, g in enumerate(grid):
        h = hit(S, g)
        np.testing.assert_array_equal(first[:, k], np.where(h.any(1), h.argmax(1) + 1, np.inf))


def test_rate_Z_rates():
    Z = zbreaks.rate_Z(2000, 2000, 1000, 2.0, 4.0, 0.95, seed=4)
    pre, post = Z[:, :1000], Z[:, 1000:]
    assert abs((pre >= 1).mean() - 0.05) < 0.002 and abs((pre == 2).mean() - 0.0025) < 0.0005
    assert abs((post >= 1).mean() - 0.10) < 0.003 and abs((post == 2).mean() - 0.01) < 0.001
