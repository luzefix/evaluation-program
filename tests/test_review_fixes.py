"""Bugs found in the run-through of 2026-12-26 (as in the lab: growth ... database)."""

import numpy as np

from evalprog.core.lsq import inv_normal
from evalprog.core.xrd.peaks import has_ka2


def test_inv_normal_keeps_small_columns():
    """Amplitudes in µV next to a time constant in s: pinv of J^T J dropped the small direction."""
    t = np.linspace(0, 3000, 400)
    J = np.c_[np.exp(-t / 600), 1e-7 * t * np.exp(-t / 600) / 600 ** 2, np.ones_like(t)]
    scale = np.array([1, 1e-7, 1])
    ref = np.linalg.inv((J / scale).T @ (J / scale)) / np.outer(scale, scale)
    assert np.allclose(inv_normal(J), ref, rtol=1e-6)
    assert inv_normal(np.c_[t, 0 * t])[1, 1] == 0


def _pattern(ratio):
    l1, l2 = 1.540598, 1.544426
    x = np.arange(20, 110, 0.01)
    y = np.full_like(x, 20.0)
    for n, a in ((1, 1e5), (2, 8e4), (3, 3e4)):
        for lam, r in ((l1, 1.0), (l2, ratio)):
            c = 2 * np.degrees(np.arcsin(n * lam / 2 / 3.905))
            y += a * r / (1 + ((x - c) / 0.02) ** 2)
    return x, np.random.default_rng(1).poisson(y).astype(float), l1, l2


def test_ka2_is_recognised():
    for ratio, expected in ((0.5, True), (0.0, False)):
        x, y, l1, l2 = _pattern(ratio)
        assert has_ka2(x, y, wavelength=l1, wavelength2=l2, ratio=0.5) is expected
