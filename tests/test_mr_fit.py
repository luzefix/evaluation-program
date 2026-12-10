import numpy as np
import pytest

from evalprog.core import mr_fit as mf


def test_two_band_recovers_parameters():
    B = np.linspace(-9, 9, 361)
    rxx, rxy = mf.two_band_rho(B, [2e26, 5e25], [0.02, 0.15], ("h", "e"))
    fit = mf.fit_two_band(B, rxx, B, rxy, ("h", "e"))
    assert fit.n == pytest.approx([2e26, 5e25], rel=1e-3)
    assert fit.mu == pytest.approx([0.02, 0.15], rel=1e-3)


def test_one_band_hall_sign():
    B = np.linspace(-5, 5, 101)
    rxx, rxy = mf.two_band_rho(B, [1e27], [0.01], ("e",))
    assert rxy[-1] < 0 and rxx == pytest.approx(np.full_like(B, 1 / (1e27 * mf.E * 0.01)))


def test_hln_recovers_wal():
    B = np.linspace(-2, 2, 401)
    t = 20e-9
    rho = t / (t / 1e-6 + mf.hln(B, -0.5, 150e-9) * mf.G0)
    fit = mf.fit_hln(B, rho, t, bmax=1.0)
    assert fit.alpha == pytest.approx(-0.5, abs=1e-3)
    assert fit.l_phi_nm == pytest.approx(150, rel=1e-3)


def test_kohler_mr_zero_at_zero_field():
    B = np.linspace(-1, 1, 21)
    x, mr, rho0 = mf.kohler(B, 1.0 + 0.1 * B ** 2)
    assert mr[0] == 0 and rho0 == 1.0 and mr[-1] == pytest.approx(0.1)
