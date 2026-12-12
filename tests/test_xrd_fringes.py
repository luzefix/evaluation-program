"""Laue fringes and superlattice satellites (core/xrd/fringes.py) on synthetic scans."""

import numpy as np
import pytest

from evalprog.core.xrd import fringes as F
from evalprog.core.xrd.peaks import ka2_position, pseudo_voigt


@pytest.mark.parametrize("n, l, sigma, seed", [(40, 2, 0.5, 0), (20, 1, 0.5, 1), (80, 1, 1.0, 2),
                                                (150, 1, 2.0, 3), (60, 2, 1.0, 4)])
def test_fringe_spacing_gives_thickness(n, l, sigma, seed):
    x, y = F.synth_laue_scan(c=3.95, n_cells=n, l=l, sigma_n=sigma, seed=seed)
    la = F.laue_fringe_analysis(x, y, lattice=3.95)
    assert la.thickness == pytest.approx(n * 3.95, rel=0.04)
    assert la.n_cells == pytest.approx(n, rel=0.04)
    assert la.positions.size >= 4


def test_fringes_next_to_substrate_peak():
    x, y = F.synth_laue_scan(c=4.02, n_cells=50, l=2, seed=5)
    tt_sub = 46.47                                         # STO (002) next to the film
    lam = pseudo_voigt(x, tt_sub, 2e5, 0.02, 0.5) + pseudo_voigt(x, ka2_position(tt_sub), 1e5, 0.02, 0.5)
    y = y + np.random.default_rng(1).poisson(lam)
    exclude = [(tt_sub - 0.15, ka2_position(tt_sub) + 0.15)]
    la = F.laue_fringe_analysis(x, y, exclude=exclude, lattice=4.02)
    assert la.thickness == pytest.approx(50 * 4.02, rel=0.05)
    fit = F.fit_laue(x, y, l=2, exclude=exclude)
    assert fit.params["c"] == pytest.approx(4.02, abs=0.002)
    assert fit.params["N"] == pytest.approx(50, abs=1.5)


def test_laue_model_fit():
    x, y = F.synth_laue_scan(c=3.95, n_cells=40, l=2, sigma_n=0.5, seed=0)
    fit = F.fit_laue(x, y, l=2)
    assert fit.success
    assert fit.params["c"] == pytest.approx(3.95, abs=5e-4)
    assert fit.params["N"] == pytest.approx(40, abs=1)
    assert fit.params["t"] == pytest.approx(158, rel=0.03)
    assert "t =" in fit.describe()


def test_strip_ka2_removes_replica():
    x = np.arange(44, 48, 0.002)
    y = pseudo_voigt(x, 46.0, 1000, 0.02, 0.5) + pseudo_voigt(x, ka2_position(46.0), 500, 0.02, 0.5)
    y1 = F.strip_ka2(x, y)
    i2 = np.argmin(np.abs(x - ka2_position(46.0)))
    assert y1[i2] < 20 and y1.max() == pytest.approx(1000, rel=0.02)


def test_satellites_period_and_sl0():
    na, da, nb, db, nrep = 8, 3.905, 4, 3.95, 10
    x, y = F.synth_superlattice_scan(n_a=na, d_a=da, n_b=nb, d_b=db, n_rep=nrep, l=2)
    period = na * da + nb * db
    pos, lh = F.find_satellites(x, y, period=period * 1.05, n_max=3)
    sat = F.satellite_analysis(pos, heights=lh, l=2, spacing=1 / (period * 1.05))
    assert sat.period == pytest.approx(period, rel=0.03)
    c_mean = period / (na + nb)
    assert sat.mean_spacing == pytest.approx(c_mean, abs=0.005)
    assert 0 in sat.orders and sat.orders.min() < 0 < sat.orders.max()
    sug = F.suggest_layer_numbers(period, da, db, tol=0.005)
    assert (na, nb) in [(a, b) for a, b, _, _ in sug]


def test_satellite_analysis_exact_positions():
    L, c = 50.0, 3.9
    s0 = 2 / c
    n = np.array([-2, -1, 0, 1, 3])
    tt = F.tt_from_s(s0 + n / L)
    sat = F.satellite_analysis(tt, sl0=tt[2], l=2)
    assert sat.period == pytest.approx(L, rel=1e-6)
    assert sat.mean_spacing == pytest.approx(c, rel=1e-6)
    assert list(sat.orders) == list(n)


def test_superlattice_model_fit():
    x, y = F.synth_superlattice_scan(n_a=8, d_a=3.905, n_b=4, d_b=3.95, n_rep=10, f_ratio=1.6, l=2)
    fit = F.fit_superlattice(x, y, n_a=8, n_b=4, n_rep=10, d_a=3.88, d_b=3.99, l=2)
    assert fit.params["d_a"] == pytest.approx(3.905, abs=0.002)
    assert fit.params["d_b"] == pytest.approx(3.95, abs=0.003)
    assert fit.params["f_ratio"] == pytest.approx(1.6, rel=0.05)
    assert fit.params["period"] == pytest.approx(8 * 3.905 + 4 * 3.95, rel=1e-3)


def test_laue_function_limits():
    s = np.array([0.0, 1 / 3.9, 0.5 / 3.9])
    v = F.laue_function(s, 10, 3.9)
    assert v[0] == pytest.approx(1) and v[1] == pytest.approx(1) and v[2] == pytest.approx(0, abs=1e-12)
    # A-only superlattice equals a single film of the same number of cells
    ss = np.linspace(0.24, 0.27, 50)
    sl = F.superlattice_intensity(ss, 3, 3.9, 2, 3.9, 4, 1.0)
    np.testing.assert_allclose(sl, F.laue_function(ss, 20, 3.9), rtol=1e-9, atol=1e-12)
