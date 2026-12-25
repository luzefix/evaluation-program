"""EDX / EELS analysis of the TEM tab (core only, synthetic spectra)."""

import numpy as np
import pytest

from evalprog.core.tem import edx as E
from evalprog.core.tem import eels as L
from evalprog.core.tem import spectra as S


# ------------------------------------------------------------------ synthetic data
def gauss(x, x0, fwhm, area):
    s = fwhm / 2.3548
    ds = float(np.median(np.diff(x)))
    return area * ds / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - x0) / s) ** 2)


def edx_spectrum(areas: dict, seed=0, noise=True):
    """10 eV channels, 0–20 keV: bremsstrahlung-like background + element families."""
    e = np.arange(0.0, 20000.0, 10.0)
    y = 25.0 * np.exp(-e / 4000.0) * (1 + 3 * np.exp(-e / 700.0))
    st = E.Settings()
    for (sym, fam), area in areas.items():
        T = E.templates(e, [(sym, fam)], st)[:, 0]
        y = y + area * T
    if noise:
        y = np.random.default_rng(seed).poisson(y).astype(float)
    return S.Spectrum(e, y, "synthetic", "EDX")


def eels_spectrum(seed=1, noise=True, with_zlp=True):
    """0.5 eV channels, -50 … 700 eV: ZLP (1 eV), plasmon (20 eV), power-law background and
    C K (284 eV) / O K (532 eV) edges."""
    e = np.arange(-50.0, 700.0, 0.5)
    y = np.zeros_like(e)
    if with_zlp:
        y += gauss(e, 0.0, 1.0, 1.0e6) + gauss(e, 20.0, 8.0, 0.3e6)
    bg = np.where(e > 150, 1.35e9 * np.maximum(e, 1.0) ** -3.0, 0.0)
    y += bg
    for on, a in ((284.0, 40.0), (532.0, 20.0)):
        y += np.where(e >= on, a * (np.maximum(e, 1.0) / on) ** -3.5, 0.0)
    if noise:
        y = np.random.default_rng(seed).poisson(y).astype(float)
    return S.Spectrum(e, y, "synthetic", "EELS")


# ------------------------------------------------------------------ files and helpers
def test_load_msa_and_text(tmp_path):
    p = tmp_path / "a.msa"
    p.write_text("#FORMAT      : EMSA/MAS Spectral Data File\n#TITLE       : test\n#NPOINTS     : 4\n"
                 "#XUNITS      : keV\n#SIGNALTYPE  : EDS\n#BEAMKV      : 200\n#SPECTRUM    :\n"
                 "0.0, 1\n0.01, 2\n0.02, 3\n0.03, 4\n#ENDOFDATA   :\n")
    sp = S.load_msa(p)
    assert sp.kind == "EDX" and sp.meta["E0_kV"] == 200
    np.testing.assert_allclose(sp.e_ev, [0, 10, 20, 30])
    q = tmp_path / "b.csv"
    q.write_text("energy,counts\n" + "\n".join(f"{i * 0.01:.2f},{i}" for i in range(20)))
    t = S.load_spectrum_file(q)
    assert t.kind == "EDX" and t.e_ev[1] == pytest.approx(10.0)


def test_snip_keeps_peaks_out_of_the_background():
    x = np.arange(1000.0)
    y = 200.0 * np.exp(-x / 400.0) + 400.0 * np.exp(-0.5 * ((x - 500) / 6.0) ** 2)
    bg = S.snip(y, 40)
    assert bg[500] < 0.3 * y[500]
    assert bg[100] == pytest.approx(200.0 * np.exp(-100 / 400.0), rel=0.1)


def test_power_law_fit():
    e = np.arange(100.0, 300.0, 1.0)
    y = 1e9 * e ** -3.0
    lnA, r, cov = S.fit_power_law(e, y, 120, 280)
    assert r == pytest.approx(3.0, abs=1e-6)
    assert np.exp(lnA) == pytest.approx(1e9, rel=1e-4)


# ------------------------------------------------------------------ EDX
def test_parse_elements_and_k():
    assert E.parse_elements("Sr, Ti K, o") == [("Sr", "L"), ("Ti", "K"), ("O", "K")]
    assert E.parse_k_factors("Sr=1.8, ti=1.0") == {"Sr": 1.8, "Ti": 1.0}
    with pytest.raises(ValueError):
        E.parse_elements("Xx")
    with pytest.raises(ValueError):
        E.parse_elements("Sr M")


def test_fwhm_mn():
    assert float(E.fwhm_ev(5898.7, 130.0)) == pytest.approx(130.0)
    assert float(E.fwhm_ev(1000.0, 130.0)) < 130.0 < float(E.fwhm_ev(10000.0, 130.0))


def test_fit_known_elements():
    areas = {("Sr", "L"): 12000.0, ("Ti", "K"): 20000.0, ("O", "K"): 8000.0}
    spec = edx_spectrum(areas)
    res = E.evaluate(spec, [("Sr", "L"), ("Ti", "K"), ("O", "K")], E.Settings())
    got = {f.symbol: f for f in res.elements}
    for (sym, _), area in areas.items():
        assert got[sym].net == pytest.approx(area, rel=0.2)
        assert got[sym].sig > 5
    assert {c.symbol for c in res.composition} == {"Sr", "Ti", "O"}
    assert sum(c.at for c in res.composition) == pytest.approx(100.0)
    assert sum(c.wt for c in res.composition) == pytest.approx(100.0)


def test_detect_elements():
    spec = edx_spectrum({("Fe", "K"): 30000.0, ("Cu", "K"): 15000.0, ("Si", "K"): 9000.0})
    found = {s for s, _ in E.detect(spec, E.Settings())}
    assert {"Fe", "Cu", "Si"} <= found
    assert len(found) <= 8                      # no flood of false elements


def test_cliff_lorimer_and_calibration():
    nets = {"Sr": 1000.0, "Ti": 500.0}
    at = E.atomic_fractions(nets)                # k = 1: n_i ∝ I_i / A_i
    assert at["Sr"] + at["Ti"] == pytest.approx(1.0)
    ratio = (1000.0 / E.ELEMENTS["Sr"].mass) / (500.0 / E.ELEMENTS["Ti"].mass)
    assert at["Sr"] / at["Ti"] == pytest.approx(ratio)
    # Sr and Ti 1:1 in the reference -> calibrated factors give 1:1 back
    k = E.calibrate_k(nets, {"Sr": 1.0, "Ti": 1.0})
    at2 = E.atomic_fractions(nets, k)
    assert at2["Sr"] == pytest.approx(0.5)
    st = E.Settings(k=k)
    fits = [E.ElementFit("Sr", "L", 1000.0, 30.0, []), E.ElementFit("Ti", "K", 500.0, 25.0, [])]
    comp = E.quantify(fits, st)
    assert comp[0].at == pytest.approx(50.0)


def test_exclude_from_quantification():
    fits = [E.ElementFit("O", "K", 800.0, 30.0, []), E.ElementFit("Ti", "K", 500.0, 25.0, [])]
    comp = E.quantify(fits, E.Settings(exclude=("O",)))
    assert [c.symbol for c in comp] == ["Ti"] and comp[0].at == pytest.approx(100.0)


def test_element_map_and_profile():
    e = np.arange(0.0, 10000.0, 10.0)
    ny, nx = 4, 20
    data = np.zeros((len(e), ny, nx))
    ti = E.templates(e, [("Ti", "K")], E.Settings())[:, 0]
    sr = E.templates(e, [("Sr", "L")], E.Settings())[:, 0]
    amp_ti = np.where(np.arange(nx) >= 10, 500.0, 0.0)       # Ti in the right half
    amp_sr = np.where(np.arange(nx) < 10, 500.0, 0.0)        # Sr in the left half
    bg = 5.0
    data += bg
    data += ti[:, None, None] * amp_ti[None, None, :] + sr[:, None, None] * amp_sr[None, None, :]
    cube = S.Cube(e, data, 1.0, 1.0, "synthetic", "EDX")
    m_ti = E.element_map(cube, "Ti", "K")
    assert m_ti[:, 15].mean() == pytest.approx(500.0, rel=0.1)
    assert abs(m_ti[:, 3].mean()) < 25.0
    m_sr = E.element_map(cube, "Sr", "L")
    scan = E.composition_profile({"Ti": m_ti, "Sr": m_sr}, 1.0, 0.0, None, None, E.Settings())
    assert scan.at["Sr"][2] > 80 and scan.at["Sr"][-3] < 20
    assert scan.at["Ti"][-3] > 80


def test_cube_spectrum_roi():
    data = np.ones((8, 5, 6))
    data[:, :, 3:] = 2.0
    cube = S.Cube(np.arange(8.0), data, 1.0, 1.0)
    assert cube.spectrum().pixels == 30
    sp = cube.spectrum((3.0, 6.0, 0.0, 5.0))
    assert sp.pixels == 15 and sp.y[0] == pytest.approx(30.0)


# ------------------------------------------------------------------ EELS
def test_parse_edges():
    ed = L.parse_edges("O K, Ti L, c")
    assert [e.label for e in ed] == ["C K", "Ti L", "O K"]
    assert L.find_edge("Si").shell == "K"                   # lowest edge above 150 eV
    with pytest.raises(ValueError):
        L.parse_edges("Xx K")
    assert L.parse_floats("O K=1.5, Ti=2") == {"O K": 1.5, "Ti L": 2.0}


def test_zero_loss_and_thickness():
    spec = eels_spectrum(noise=False)
    z = L.zero_loss(spec)
    assert z.ok
    assert z.position == pytest.approx(0.0, abs=0.2)
    assert z.fwhm == pytest.approx(1.0, abs=0.15)
    t = L.thickness_ratio(spec, z, cutoff_ev=140.0)
    assert t == pytest.approx(np.log(1.3), abs=0.03)
    assert L.plasmon_peak(spec, z) == pytest.approx(20.0, abs=1.5)


def test_core_loss_only_has_no_zero_loss():
    spec = eels_spectrum(with_zlp=False).sliced(200.0, 700.0)
    z = L.zero_loss(spec)
    assert z is None or not z.ok
    assert np.isnan(L.thickness_ratio(spec, z))


def test_malis_lambda():
    lam = L.malis_lambda(200.0, 10.0, {"Si": 1.0})
    assert 80 < lam < 200
    assert np.isnan(L.malis_lambda(200.0, 10.0, {"Xx": 1.0}))


def test_edges_integration():
    spec = eels_spectrum(noise=False)
    st = L.Settings(delta_ev=60.0, cutoff_ev=140.0)
    res = L.evaluate(spec, [L.find_edge("C", "K"), L.find_edge("O", "K")], st)
    got = {r.edge.symbol: r for r in res.edges}
    for sym, on, a in (("C", 284.0, 40.0), ("O", 532.0, 20.0)):
        e = np.arange(on - 1.0, on + 60.0 + 1e-9, 0.5)
        truth = float((a * (e / on) ** -3.5)[e >= on].sum())
        assert got[sym].intensity == pytest.approx(truth, rel=0.03)
        if sym == "C":
            assert got[sym].r == pytest.approx(3.0, abs=0.05)
        else:      # O: its pre-edge window also holds the C K tail (E^-3.5), so the local exponent lies between
            assert 3.0 < got[sym].r < 3.5
    assert res.zlp.ok and res.t_over_lambda == pytest.approx(np.log(1.3), abs=0.05)
    assert sum(c.at for c in res.composition) == pytest.approx(100.0)
    assert np.isfinite(res.lam_nm) and np.isfinite(res.thickness_nm)


def test_edge_detection_with_noise():
    spec = eels_spectrum()
    st = L.Settings(delta_ev=60.0)
    found = {e.symbol for e, _ in L.detect_edges(spec, st)}
    assert {"C", "O"} <= found
    res = L.evaluate(spec, None, L.Settings(cutoff_ev=140.0))
    assert {"C", "O"} <= {r.edge.symbol for r in res.edges}
    assert all(r.sig > 3 for r in res.edges)


def test_calibrate_kappa_reproduces_reference():
    spec = eels_spectrum(noise=False)
    st = L.Settings(delta_ev=60.0, cutoff_ev=140.0)
    res = L.evaluate(spec, [L.find_edge("C", "K"), L.find_edge("O", "K")], st)
    kappa = L.calibrate_kappa(res.edges, st, {"C": 1.0, "O": 1.0})
    st2 = L.Settings(delta_ev=60.0, cutoff_ev=140.0, kappa=kappa)
    comp = {c.label: c.at for c in L.evaluate(spec, [L.find_edge("C", "K"), L.find_edge("O", "K")], st2).composition}
    assert comp["C"] == pytest.approx(50.0, abs=1.0)


def test_maps_and_thickness_map():
    spec = eels_spectrum(noise=False)
    ny, nx = 2, 5
    scale = np.linspace(1.0, 2.0, nx)
    data = np.transpose(np.stack([[spec.y * s for s in scale] for _ in range(ny)]), (2, 0, 1))   # (nE, ny, nx)
    cube = S.Cube(spec.e_ev, data, 1.0, 1.0, "synthetic", "EELS")
    t = L.thickness_map(cube, 140.0)
    np.testing.assert_allclose(t, np.log(1.3), atol=0.03)
    st = L.Settings(delta_ev=60.0)
    m = L.edge_map(cube, L.find_edge("C", "K"), st)
    assert m.shape == (ny, nx)
    np.testing.assert_allclose(m[0] / m[0, 0], scale, rtol=0.03)


# ------------------------------------------------------------------ found with real files
def test_dual_eels_shift_and_thickness_from_low_loss():
    low = eels_spectrum(noise=False)
    core = eels_spectrum(noise=False, with_zlp=False).sliced(200.0, 700.0)
    r = L.evaluate(core.shifted(-3.0), L.parse_edges("O K"), low=low.shifted(-3.0))
    assert r.low_shift == pytest.approx(3.0, abs=0.1)
    assert np.isfinite(r.t_over_lambda)
    assert r.edges[0].onset_meas == pytest.approx(532.0, abs=2.0)


def test_dead_channels():
    y = np.full(100, 1.0e5)
    y[40] = 3.0e4
    assert list(S.dead_channels(y)) == [40]


def test_l_line_satellites_are_not_other_elements():
    spec = edx_spectrum({("La", "L"): 60000.0, ("O", "K"): 20000.0}, noise=False)
    e = spec.e_ev
    # La Lβ2 / Lγ1 at 5.38 / 5.79 keV and a strong M group at 0.83 keV
    spec.y = spec.y + gauss(e, 5384.0, 150.0, 9000.0) + gauss(e, 5789.0, 150.0, 5000.0)
    found = {s for s, _ in E.detect(spec, E.Settings())}
    assert {"La", "O"} <= found and not found & {"Cr", "Mn"}
