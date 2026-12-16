"""MPMS AC susceptibility: reader, grouping, units, peaks, Mydosh / Arrhenius / Vogel-Fulcher, Cole-Cole."""
import numpy as np
import pytest

from evalprog.core.mpms import ac
from evalprog.core.mpms.io import read_mpms_dat
from evalprog.core.mpms.units import SampleGeometry

FREQS = [1.0, 10.0, 100.0, 1000.0]
F0, EA, T0 = 1e12, 60.0, 8.0                      # Vogel-Fulcher "truth"


def tp_of(f):
    return T0 - EA / np.log(f / F0)               # f = F0 exp(-EA/(T-T0))


def _chi(T, f):
    tp = tp_of(f)
    chi_r = 1.0 / (1 + ((T - tp) / 4.0) ** 2)     # cusp-like peak at tp
    chi_i = 0.1 * np.exp(-((T - tp) / 3.0) ** 2)
    return chi_r, chi_i


def _write(path, h_dc=100.0, amp=2.0):
    cols = ["Comment", "Time Stamp (sec)", "Temperature (K)", "Magnetic Field (Oe)", "Frequency (Hz)",
            "Amplitude (Oe)", "M' (emu)", "M'' (emu)", "M' Std. Err. (emu)", "M'' Std. Err. (emu)"]
    lines = ["[Header]", "TITLE,AC test", "BYAPP,MPMS3,1.0", "INFO,12.5,SAMPLE_MASS", "[Data]", ",".join(cols)]
    t = 0
    for f in FREQS:
        for T in np.linspace(2, 30, 41):
            cr, ci = _chi(T, f)
            t += 1
            lines.append(f",{t},{T:.4f},{h_dc},{f},{amp},{cr * amp:.8g},{ci * amp:.8g},1e-9,1e-9")
    path.write_text("\n".join(lines), encoding="latin-1")


def _series_direct():
    out = []
    for f in FREQS:
        T = np.linspace(2, 30, 400)
        cr, ci = _chi(T, f)
        out.append(ac.ACSeries("T", f, T, cr, ci, None, None, T, np.full_like(T, 100.0), np.full_like(T, f),
                               np.full_like(T, 1.0)))
    return out


def test_reader_and_grouping(tmp_path):
    p = tmp_path / "x.ac.dat"
    _write(p)
    d = read_mpms_dat(p)
    assert d.option == "AC" and ac.has_ac(d)
    assert d.columns["m_real"] == "M' (emu)" and d.columns["m_imag"] == "M'' (emu)"
    assert d.columns["m_real_err"] == "M' Std. Err. (emu)" and d.columns["m_imag_err"] == "M'' Std. Err. (emu)"
    ser = ac.build_series(d, "T", 100.0)
    assert [s.group for s in ser] == FREQS
    assert all(s.n == 41 and np.all(np.diff(s.x) > 0) for s in ser)
    assert ac.build_series(d, "T", 5000.0) == []
    assert ac.distinct(d, "field").tolist() == [100.0]
    fser = ac.build_series(d, "f", 100.0)                    # T sweep -> every T has 4 frequencies
    assert len(fser) == 41 and all(s.n == 4 for s in fser)


def test_chi_units():
    s = _series_direct()[0]
    s.amp[:] = 2.0
    g = SampleGeometry(mass_mg=10.0, volume_cm3=0.002)
    r, i, *_ = ac.chi_convert(s, "chi (emu/Oe)", g)
    assert np.allclose(r, s.mr / 2.0)
    r2, *_ = ac.chi_convert(s, "chi (emu/(g Oe))", g)
    assert np.allclose(r2, r / 0.010)
    rv, *_ = ac.chi_convert(s, "chi (SI volume, dimensionless)", g)
    assert np.allclose(rv, r / 0.002 * 4 * np.pi)
    rm, *_ = ac.chi_convert(s, "chi (emu/(mol Oe))", g, molar_mass=100.0)
    assert np.allclose(rm, r2 * 100.0)
    rmsi, *_ = ac.chi_convert(s, "chi (m³/mol)", g, molar_mass=100.0)
    assert np.allclose(rmsi, rm * 4 * np.pi * 1e-6)
    with pytest.raises(ValueError):
        ac.chi_convert(s, "chi (emu/(g Oe))", SampleGeometry())
    s.amp[:] = np.nan
    with pytest.raises(ValueError):
        ac.chi_convert(s, "chi (emu/Oe)", g)
    assert np.allclose(ac.chi_convert(s, "chi (emu/Oe)", g, amp_oe=4.0)[0], s.mr / 4.0)


def test_peaks_mydosh_and_fits():
    ser = _series_direct()
    tp = np.array([ac.find_peak(s.x, s.mr, (3, 29)).t_peak for s in ser])
    assert tp == pytest.approx([tp_of(f) for f in FREQS], abs=0.05)
    m = ac.mydosh(FREQS, tp)
    slope = np.polyfit(np.log10(FREQS), tp, 1)[0]
    assert m.slope == pytest.approx(slope) and m.phi == pytest.approx(slope / tp.mean())
    vf = ac.vogel_fulcher_fit(FREQS, tp)
    assert vf.t0 == pytest.approx(T0, abs=0.3) and vf.ea_k == pytest.approx(EA, rel=0.05)
    assert vf.r2 > 0.9999
    ar = ac.arrhenius_fit(FREQS, tp)
    assert ar.r2 < vf.r2 or ar.r2 > 0.99
    # exact Arrhenius data
    fa = np.array(FREQS)
    ta = 40.0 / np.log(1e10 / fa)
    a = ac.arrhenius_fit(fa, ta)
    assert a.f0 == pytest.approx(1e10, rel=1e-6) and a.ea_k == pytest.approx(40.0, rel=1e-6)
    assert a.tau0 == pytest.approx(1 / (2 * np.pi * 1e10), rel=1e-6)
    with pytest.raises(ValueError):
        ac.vogel_fulcher_fit(FREQS[:3], tp[:3])


def test_peak_at_edge():
    T = np.linspace(2, 30, 50)
    with pytest.raises(ValueError):
        ac.find_peak(T, -T, (2, 30))


def test_cole_cole_roundtrip():
    f = np.logspace(-1, 4, 25)
    true = ac.ColeColeResult(chi_s=0.2, chi_t=1.5, tau=2e-3, alpha=0.3)
    cr, ci = ac.cole_cole_curve(true, f)
    assert ci.max() > 0
    r = ac.cole_cole_fit(f, cr, ci)
    assert r.tau == pytest.approx(2e-3, rel=1e-3) and r.alpha == pytest.approx(0.3, abs=1e-3)
    assert r.chi_t == pytest.approx(1.5, rel=1e-3) and r.chi_s == pytest.approx(0.2, abs=1e-3)
    with pytest.raises(ValueError):
        ac.cole_cole_fit(f[:3], cr[:3], ci[:3])


def test_at_temperature():
    ser = _series_direct()
    f, cr, ci = ac.at_temperature(ser, 10.0)
    assert list(f) == FREQS
    assert cr[0] == pytest.approx(_chi(10.0, 1.0)[0], rel=1e-3)
    assert ac.at_temperature(ser, 500.0)[0].size == 0
