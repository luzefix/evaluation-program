"""Heat capacity: reader, low-T fit, Debye background, entropy, Schottky, transitions (synthetic data)."""

import numpy as np
import pytest

from evalprog.core.heatcap import analysis as hca
from evalprog.core.heatcap.io import read_hc_dat, split_by_field

R = hca.R_GAS


def _write_ppms(path, T, B_oe, mass_mg=5.0, add=None):
    """Minimal PPMS HC file (µJ/K, as MultiVu writes it)."""
    samp = (5.0e-3 * T + 2.0e-5 * T ** 3 + 4.0e-3 * np.exp(-0.5 * ((T - 12) / 0.3) ** 2)) * 1e6  # µJ/K
    addn = (1.0e-6 * T ** 2 + 3e-8 * T ** 3) * 1e6 if add is None else add
    lines = ["[Header]", "TITLE,Heat Capacity", f"INFO,{mass_mg},SAMPLE_MASS", "[Data]",
             "Time Stamp (sec),Temperature (K),Magnetic Field (Oe),Sample Temp (Kelvin),Samp HC (µJ/K),"
             "Samp HC Err (µJ/K),Addenda HC (µJ/K),Total HC (µJ/K),Total HC Err (µJ/K)"]
    for i, (t, b, s, a) in enumerate(zip(T, B_oe, samp, addn)):
        lines.append(f"{i},{t:.5f},{b:.1f},{t:.5f},{s:.6f},{0.01 * s:.6f},{a:.6f},{s + a:.6f},{0.01 * (s + a):.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def test_reader_units_and_fields(tmp_path):
    T = np.concatenate([np.linspace(2, 20, 30), np.linspace(2, 20, 30)])
    B = np.concatenate([np.zeros(30), np.full(30, 90000.0)])
    p = tmp_path / "hc.dat"
    _write_ppms(p, T, B)
    d = read_hc_dat(p)
    assert d.n == 60 and d.unit == "µJ/K"
    assert d.sample.mass_mg == 5.0
    assert d.C_sample[0] == pytest.approx((5.0e-3 * 2 + 2.0e-5 * 8) * 1, rel=1e-3)   # J/K
    groups = split_by_field(d.B_T)
    assert [round(b, 3) for b, _ in groups] == [0.0, 9.0] and all(len(i) == 30 for _, i in groups)
    # total = sample + addenda
    assert np.allclose(d.C_total, d.C_sample + d.C_addenda)


def test_low_T_fit_gamma_theta():
    T = np.linspace(1.5, 8, 40)
    gamma, beta = 0.012, 2.0e-4        # J/(mol K²), J/(mol K⁴)
    C = gamma * T + beta * T ** 3
    r = hca.fit_low_T(T, C, 8.0, n_atoms=5)
    assert r["gamma"] == pytest.approx(gamma, rel=1e-6)
    assert r["beta"] == pytest.approx(beta, rel=1e-6)
    assert r["theta_D"] == pytest.approx((12 * np.pi ** 4 * 5 * R / (5 * beta)) ** (1 / 3), rel=1e-6)
    assert r["N_EF"] == pytest.approx(0.4244 * 12, rel=2e-3)          # 0.4244 states/(eV f.u.) per mJ/(mol K²)


def test_debye_limits():
    # high T: Dulong-Petit 3nR; low T: (12π⁴/5) n R (T/θ)³
    assert hca.debye_C(1000.0, 200.0, 1)[0] == pytest.approx(3 * R, rel=2e-3)
    t = 2.0
    assert hca.debye_C(t, 400.0, 2)[0] == pytest.approx(12 * np.pi ** 4 / 5 * 2 * R * (t / 400.0) ** 3, rel=1e-3)
    assert hca.einstein_C(1000.0, 200.0, 1)[0] == pytest.approx(3 * R, rel=1e-2)


def test_background_fit_recovers_theta():
    T = np.geomspace(2, 300, 80)
    C = 0.01 * T + hca.debye_C(T, 350.0, 4)
    r = hca.fit_background(T, C, hca.BACKGROUND_MODELS[0], [(2, 300)], n_atoms=4)
    assert r["ok"] and r["theta_D"] == pytest.approx(350.0, rel=5e-3) and r["gamma"] == pytest.approx(0.01, rel=2e-2)


def test_entropy_and_magnetic_entropy():
    T = np.linspace(0.2, 40, 400)
    C = 0.02 * T                                    # C/T = const: S = γT
    Ts, S, S0 = hca.entropy(T, C, "gamma")
    assert S[-1] == pytest.approx(0.02 * 40, rel=1e-3)
    sch = hca.schottky(T, 5.0, 1.0)
    out = hca.magnetic_entropy(T, sch, np.zeros_like(T), 0.2, 40, 1.0, 0.5)
    assert out["fraction"] == pytest.approx(1.0, rel=0.03)          # two-level Schottky releases R ln 2


def test_schottky_fit():
    T = np.linspace(0.5, 15, 120)
    C = hca.schottky(T, 6.0, 0.8)
    r = hca.fit_schottky(T, C, 0.5, 15)
    assert r["ok"] and r["delta"] == pytest.approx(6.0, rel=1e-3) and r["n"] == pytest.approx(0.8, rel=1e-3)


def test_transitions():
    T = np.linspace(2, 30, 400)
    peak = 3 * np.exp(-0.5 * ((T - 12) / 0.4) ** 2)
    C = (0.01 * T ** 2 + peak) * T
    found = hca.detect_transitions(T, C, 0.8, 0.05)
    assert found and found[0]["kind"] == "peak" and found[0]["T"] == pytest.approx(12, abs=0.3)
    # step in C/T (superconductor-like) at 7 K
    y = np.where(T < 7.0, 0.05 + 0.5, 0.05) + 0.001 * T
    r = hca.jump_analysis(T, y * T, 7.0, flank_K=3.0, gap_K=0.5)
    assert r["ok"] and r["Tc"] == pytest.approx(7.0, abs=0.1) and r["dC_over_T"] == pytest.approx(0.5, rel=0.02)
