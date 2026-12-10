import numpy as np
import pytest

from evalprog.core import xrr


def test_formula_and_sld():
    assert xrr.parse_formula("La0.7Sr0.3MnO3") == pytest.approx({"La": 0.7, "Sr": 0.3, "Mn": 1, "O": 3})
    assert xrr.parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert xrr.sld("Si", 2.33) * 1e6 == pytest.approx(20.1, abs=0.2)       # Henke f1 = 14.26 at Cu Ka1
    assert xrr.sld_complex("Si", 2.33).imag < 0                            # absorption


def test_setup_defaults():
    d = xrr.setup_defaults({"mirror": "W/Si", "hybrid": False, "slit_height_mm": 0.1, "slit_distance_mm": 140,
                            "receiving_mm": 0.165, "radius_mm": 240})
    assert d["ka2"] and 0.1 < d["beam_mm"] < 0.2 and 0.04 < d["res"] < 0.06


def test_bare_substrate_fresnel():
    q = np.linspace(0.2, 0.4, 5)
    s = xrr.sld("Si", 2.33)
    R = xrr.parratt(q, [0, s], [], [0.0])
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


def test_weights():
    tt = np.linspace(0.2, 5, 200)
    y = 1e6 * np.exp(-tt)
    for mode in xrr.WEIGHTS:
        assert xrr.weights(tt, y, mode).mean() == pytest.approx(1.0)
    w = xrr.weights(tt, y, "low", edge=1.5, factor=5)
    assert w[0] / w[-1] == pytest.approx(5, rel=1e-3)
    assert xrr.weights(tt, y, "counts")[0] > xrr.weights(tt, y, "counts")[-1]


def test_weight_range_and_user_materials(tmp_path, monkeypatch):
    tt = np.linspace(0.2, 5, 481)
    w = xrr.weights(tt, np.ones_like(tt), "low", edge=2.0, factor=4, start=1.0)
    assert w[np.argmin(abs(tt - 1.5))] / w[0] == pytest.approx(4, rel=1e-3)
    assert w[0] == pytest.approx(w[-1])
    monkeypatch.setattr(xrr, "user_materials_path", lambda: tmp_path / "m.json")
    xrr.save_user_material("CSIO", "Ca0.5Sr0.5IrO3", 8.4)
    assert xrr.all_materials()["CSIO"] == ("Ca0.5Sr0.5IrO3", 8.4)
