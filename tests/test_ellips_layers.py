import numpy as np
import pytest

from evalprog.core.ellipsometry import fresnel_psi_delta
from evalprog.core.ellipsometry import layers as L


def test_bare_substrate_equals_fresnel():
    st = L.Stack(L.const(2.38, 0.3))
    p, d = st.psi_delta(632.8, 65.0)
    p0, d0 = fresnel_psi_delta(complex(2.38, 0.3), 65.0)
    assert float(p) == pytest.approx(p0, abs=1e-9)
    assert float(d) == pytest.approx(d0, abs=1e-9)


def test_zero_thickness_and_period():
    sub = L.const(1.766)
    film = L.Layer("film1", 0.0, L.const(2.1, 0.0))
    p0, d0 = L.Stack(sub, [film]).psi_delta(632.8, 65.0)
    pb, db = L.Stack(sub).psi_delta(632.8, 65.0)
    assert float(p0) == pytest.approx(float(pb), abs=1e-9)
    # transparent film repeats after lambda / (2 n cos(theta_f))
    n = 2.1
    ct = np.sqrt(1 - (np.sin(np.radians(65)) / n) ** 2)
    per = 632.8 / (2 * n * ct)
    a = L.Stack(sub, [L.Layer("film1", 37.0, L.const(n))]).psi_delta(632.8, 65.0)
    b = L.Stack(sub, [L.Layer("film1", 37.0 + per, L.const(n))]).psi_delta(632.8, 65.0)
    assert float(a[0]) == pytest.approx(float(b[0]), abs=1e-6)
    assert float(L.wrap(a[1] - b[1])) == pytest.approx(0, abs=1e-6)


def test_fit_recovers_d_n_k_from_spectrum():
    true = L.Stack(L.const(1.766), [L.Layer("film1", 85.0, L.const(2.3, 0.15))], rough_nm=2.0)
    wl = np.linspace(400, 800, 41)
    ang = np.r_[np.full(41, 65.0)]
    ang2 = np.r_[ang, np.full(41, 70.0)]
    wl2 = np.r_[wl, wl]
    p, d = true.psi_delta(wl2, ang2)
    data = L.PsiDeltaData(wl2, ang2, p, d)
    start = L.Stack(L.const(1.766), [L.Layer("film1", 70.0, L.const(2.2, 0.05))], rough_nm=2.0)
    r = L.fit_global(start, data, ["film1.d", "film1.n", "film1.k"], "film1.d", (0, 200))
    assert r.values["film1.d"] == pytest.approx(85.0, abs=0.1)
    assert r.values["film1.n"] == pytest.approx(2.3, abs=0.01)
    assert r.values["film1.k"] == pytest.approx(0.15, abs=0.01)


def test_growth_fit_and_trace():
    true = L.Stack(L.const(1.766), [L.Layer("film1", 0.0, L.const(2.4, 0.3))])
    t = np.linspace(0, 400, 120)
    rate = 0.2
    pm, dm = [], []
    w = true.copy()
    for ti in t:
        w.set("film1.d", rate * ti)
        a, b = w.psi_delta(632.8, 65.0)
        pm.append(float(a))
        dm.append(float(b))
    pm, dm = np.array(pm), np.array(dm)
    start = L.Stack(L.const(1.766), [L.Layer("film1", 0.0, L.const(2.2, 0.2))])
    g = L.fit_growth(start, t, pm, dm, 632.8, 65.0, "film1", ("n", "k"), rate_guess=0.15)
    assert g.rate_nm_s == pytest.approx(rate, rel=0.02)
    assert g.fit.values["film1.n"] == pytest.approx(2.4, abs=0.02)
    tr = L.thickness_trace(true, t, pm, dm, 632.8, 65.0, "film1", d_max=120)
    assert tr.d[-1] == pytest.approx(rate * t[-1], abs=0.3)


def test_table_reader(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("wavelength angle psi delta\n500,0 65 30,5 120,1\n600,0 65 31,0 110,0\n")
    d = L.load_psi_delta_table(p)
    assert d.psi[0] == pytest.approx(30.5)
    assert d.wl_nm[1] == 600.0
