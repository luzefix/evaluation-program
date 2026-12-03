"""MPMS evaluation: background, loop parameters, Curie-Weiss, ordering temperature (synthetic data)."""
import numpy as np
import pytest

from evalprog.core.mpms import analysis as a


def _loop(hc=500.0, slope=-1e-6, bias=0.0):
    H = np.concatenate([np.linspace(7e4, -7e4, 300), np.linspace(-7e4, 7e4, 300)])
    up = np.r_[np.zeros(300, bool), np.ones(300, bool)]
    m = np.where(up, np.tanh((H - hc - bias) / 800), np.tanh((H + hc - bias) / 800)) + slope * H
    return H, m, np.where(up, "up", "down")


def test_background_and_loop():
    H, m, br = _loop(slope=-1e-6)
    bg = a.linear_background(H, m, 4e4)
    assert bg.slope == pytest.approx(-1e-6, rel=1e-3)
    assert bg.ms == pytest.approx(1.0, abs=1e-3)
    r = a.loop_parameters(H, a.subtract_background(H, m, bg), br)
    assert r.hc == pytest.approx(500, abs=15)
    assert abs(r.h_exchange_bias) < 5
    assert r.ms == pytest.approx(1.0, abs=0.02)
    assert 0.4 < r.squareness < 0.7


def test_background_needs_both_sides():
    H = np.linspace(0, 7e4, 100)
    with pytest.raises(ValueError):
        a.linear_background(H, H * 1e-6, 4e4)


def test_reference_subtraction():
    x = np.linspace(0, 10, 50)
    out = a.subtract_reference(x, 2 * x, x, x, 1.0)
    assert np.allclose(out, x)
    with pytest.raises(ValueError):
        a.subtract_reference(x, x, x + 100, x)


def test_curie_weiss():
    T = np.linspace(100, 300, 100)
    r = a.curie_weiss_fit(T, 2.0 / (T + 30) + 1e-4, (120, 300))
    assert r.C == pytest.approx(2.0, rel=1e-3) and r.theta == pytest.approx(-30, abs=0.1)
    assert r.chi0 == pytest.approx(1e-4, rel=1e-2)


def test_transition_temperature():
    T = np.linspace(2, 100, 200)
    r = a.transition_temperature(T, 1 / (1 + np.exp((T - 50) / 3)), 2.0)
    assert r.tc_inflection == pytest.approx(50, abs=1.5)
