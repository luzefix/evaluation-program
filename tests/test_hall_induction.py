"""Hall decomposition (tanh channels) and inductance correction, on synthetic data only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytest

from evalprog.core import hall_fit as hf
from evalprog.core import harmonics as hh
from evalprog.core import induction as ind

from synth import write_lockin_sweep


@pytest.fixture
def sweep(tmp_path):
    p = tmp_path / "hall.txt"
    write_lockin_sweep(p, T=10.0, seed=3)
    s = hh.Settings(geometry="xy", t_um=0.02, make_plots=False, write_files=False)
    return hh.process_path(p, s, log=lambda m: None)[0]


def test_parse_windows_and_bounds():
    assert hf.parse_windows("0.4, 1.2; -1.2,-0.4") == [(0.4, 1.2), (-1.2, -0.4)]
    assert hf.parse_windows("") == []
    with pytest.raises(ValueError):
        hf.parse_windows("1, 2, 3")
    b = hf.parse_bounds("1:Hc=0.1,0.5; 2:A=-1e-8,1e-8; R0=-1e-9,1e-9")
    assert b == {(1, "Hc"): (0.1, 0.5), (2, "A"): (-1e-8, 1e-8), (0, "R0"): (-1e-9, 1e-9)}
    with pytest.raises(ValueError):
        hf.parse_bounds("Hc=0.1,0.5")       # channel missing
    with pytest.raises(ValueError):
        hf.parse_bounds("1:w=0.5,0.1")      # lower > upper


def test_branch_data_uses_evalprog_antisym(sweep):
    H, y, unit = hf.branch_data(sweep, hh.RE1, "up", "R")
    assert unit == "Ω"
    assert np.all(np.diff(H) > 0)
    v = sweep.vloop[sweep.vloop[hh.BRANCH] == "up"]
    ref = v[f"{hh.RE1}_antisym"].to_numpy() / sweep.current_A
    assert np.allclose(np.sort(y), np.sort(ref[np.isfinite(ref)]))
    Hd, yd, _ = hf.branch_data(sweep, hh.RE1, "down", "R")
    # anti_down(B) = -anti_up(-B)
    assert np.allclose(yd, -y[::-1], atol=1e-9)


def test_one_channel_recovers_synthetic_parameters(sweep):
    # synth: R = r0 + mr·B² + 2e-6 Ω/Oe·B + 0.05·tanh((B − 1000 Oe)/500 Oe) on the up sweep
    H, y, _ = hf.branch_data(sweep, hh.RE1, "up", "R")
    f = hf.fit_branch(H, y, hf.make_mask(H, []), 1, n_starts=10)
    R0, A, Hc, w = f.p
    assert R0 == pytest.approx(2e-6 * 1e4, rel=1e-3)
    assert A == pytest.approx(0.05, rel=1e-2)
    assert Hc == pytest.approx(0.1, abs=2e-3)
    assert w == pytest.approx(0.05, rel=2e-2)
    assert f.N == len(H) and f.k == 4


def test_stages_warm_start_tight_and_window(sweep):
    H, y, _ = hf.branch_data(sweep, hh.RE1, "up", "R")
    f1 = hf.fit_branch(H, y, hf.make_mask(H, []), 1, n_starts=5)
    win = [(0.05, 0.3)]
    f2 = hf.fit_branch(H, y, hf.make_mask(H, win), 2, n_starts=5, p_init=f1.p, tight=0.2)
    assert f2.n == 2 and f2.N < f1.N
    assert not hf.comparable([f1, f2])
    # previous channel bounded tightly around its old values
    assert f2.lo[1] == pytest.approx(f1.p[1] * 0.8) and f2.hi[1] == pytest.approx(f1.p[1] * 1.2)
    assert f2.lo[3] == pytest.approx(f1.p[3] / 1.2) and f2.hi[3] == pytest.approx(f1.p[3] * 1.2)
    # user bounds override (absolute)
    f3 = hf.fit_branch(H, y, hf.make_mask(H, []), 1, n_starts=3, bounds={(1, "Hc"): (0.2, 0.5)})
    assert 0.2 <= f3.p[2] <= 0.5
    assert "Hc1" in f3.at_bound
    assert any("bound" in w for w in hf.warnings_for(f3))


def test_export_fits(sweep, tmp_path):
    H, y, unit = hf.branch_data(sweep, hh.RE1, "up", "R")
    f = hf.fit_branch(H, y, hf.make_mask(H, [(0.05, 0.3)]), 1, n_starts=3)
    f.exclude = [(0.05, 0.3)]
    paths = hf.export_fits(sweep, hh.RE1, "up", H, y, unit, [f], dpi=50)
    assert all(Path(p).exists() for p in paths)


def test_correct_inverts_phase_and_capacitance():
    f = np.full(50, 1000.0)
    R = np.linspace(10, 12, 50)
    L = np.linspace(1e-6, 2e-6, 50)
    w = 2 * np.pi * f
    Z_true = R + 1j * w * L
    phi, C = 7.5, 2e-9
    Z_meas = 1.0 / (1.0 / (Z_true * np.exp(1j * np.radians(phi))) + 1j * w * C)
    zc = ind.correct(Z_meas.real, Z_meas.imag, f, phi, C)
    assert np.allclose(zc, Z_true, rtol=1e-9)
    # purely resistive reference: phase is recovered
    Zr = 5.0 * np.exp(1j * np.radians(phi)) * np.ones(10)
    assert ind.phase_from_reference(Zr.real, Zr.imag, f[:10], 0.0, np.ones(10, bool)) == pytest.approx(phi)


def test_corrected_on_sweep_matches_evalprog_sym(sweep):
    df = ind.corrected(sweep, 0.0, 0.0)
    assert df.attrs["f_Hz"] == pytest.approx(317.0)
    up = df[df[hh.BRANCH] == "up"]
    v = sweep.vloop[sweep.vloop[hh.BRANCH] == "up"]
    assert np.allclose(up["R [Ohm]_sym"], v[f"{hh.RE1}_sym"] / sweep.current_A, equal_nan=True)
    assert np.allclose(up["L [H]_raw"], 0.0)
    # a pure rotation by 90° moves R into Im Z
    df90 = ind.corrected(sweep, -90.0, 0.0)
    assert np.allclose(df90["ImZ [Ohm]_raw"], df["R [Ohm]_raw"], equal_nan=True)


def test_resistive_file_is_not_divided_by_a_current_again(sweep):
    """Old LabVIEW files hold Ohm already (current only derived from the settings line)."""
    res = sweep
    assert res.current_A
    re_c, _ = ind.harmonic_cols(res, 1)
    v_raw = res.vloop[f"{re_c}_raw"].to_numpy(float)
    z = ind.raw_impedance(res, 1000.0)
    assert np.allclose(z["X"], v_raw / res.current_A)
    res.resistive = True
    z = ind.raw_impedance(res, 1000.0)
    assert np.allclose(z["X"], v_raw)


def test_split_loop_starting_below_the_top_and_from_the_bottom():
    import pandas as pd
    top = np.concatenate([np.linspace(59500, -60000, 2100), np.linspace(-60000, 60000, 2100)])
    for B, down_first in ((top, True), (-top, False)):
        df = pd.DataFrame({hh.FIELD_COL: B})
        down, up, _ = hh.split_loop(df, 50.0, 20)
        assert down[hh.FIELD_COL].iloc[0] > down[hh.FIELD_COL].iloc[-1]      # down really runs downwards
        assert up[hh.FIELD_COL].iloc[0] < up[hh.FIELD_COL].iloc[-1]
        assert len(down) > 2000 and len(up) > 2000
