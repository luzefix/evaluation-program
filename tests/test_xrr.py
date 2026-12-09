import numpy as np
import pytest

from evalprog.core import xrr


def test_formula_and_sld():
    assert xrr.parse_formula("La0.7Sr0.3MnO3") == pytest.approx({"La": 0.7, "Sr": 0.3, "Mn": 1, "O": 3})
    assert xrr.parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert xrr.sld("Si", 2.33) * 1e6 == pytest.approx(19.7, abs=0.2)


def test_bare_substrate_fresnel():
    q = np.linspace(0.2, 0.4, 5)
    s = xrr.sld("Si", 2.33)
    R = xrr.parratt(q, [0, s], [0, 0], [], [0.0])
    qc = 4 * np.sqrt(np.pi * s)
    assert R == pytest.approx((qc ** 2 / (4 * q ** 2)) ** 2, rel=0.05)   # R ≈ (qc/2q)^4 far above qc


def test_kiessig_and_fit_recover_thickness():
    true = xrr.Model([xrr.Layer("f", "SrRuO3", 6.3, 238.0, 4.0), xrr.Layer("s", "SrTiO3", 5.12, 0, 2.5)],
                     I0=3e6, bkg=3)
    tt = np.linspace(0.05, 6, 1500)
    y = true.intensity(tt)
    D, dD, _ = xrr.kiessig_thickness(tt, y, true.wavelength, 0.8, 5.5, 4 * np.sqrt(np.pi * xrr.sld("SrRuO3", 6.3)))
    assert D == pytest.approx(238, abs=3)
    m = xrr.Model([xrr.Layer("f", "SrRuO3", 6.0, D, 2.0), xrr.Layer("s", "SrTiO3", 5.12, 0, 4.0)], I0=2e6, bkg=1)
    free = {n: xrr.default_bounds(n, m.get(n)) for n in ("I0", "bkg", "f.rho", "f.d", "f.sigma", "s.sigma")}
    r = xrr.fit(m, tt, y, free, 0.35, 5.5)
    assert m.layers[0].d == pytest.approx(238, abs=0.5) and r.chi2 < 1e-6
