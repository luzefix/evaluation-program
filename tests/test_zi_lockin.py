import numpy as np
import pytest

from evalprog.core import harmonics as hh
from evalprog.core import zi_lockin
from evalprog.core.rt.io import load_rt

from synth import write_zi_h5, zi_loop_table


@pytest.fixture
def zi_files(tmp_path):
    df = zi_loop_table()
    h5 = tmp_path / "20261128_loop.h5"
    write_zi_h5(h5, df)
    csv = tmp_path / "20261128_loop_copy.csv"
    df.to_csv(csv, index=False, na_rep="nan")
    return df, h5, csv


def test_detect_and_devices(zi_files):
    _, h5, csv = zi_files
    assert zi_lockin.is_zi_file(h5) and zi_lockin.is_zi_file(csv)
    devs = zi_lockin.devices(h5)
    assert [d["serial"] for d in devs] == ["DEV1", "DEV2"]
    assert devs[1]["current"] == ("DEV1", 3) and devs[1]["role"] == "xy"
    # CSV without .h5 next to it: default mapping (d0..d2 voltage, d3 of DEV1 = current)
    devs = zi_lockin.devices(csv)
    assert [d["serial"] for d in devs] == ["DEV1", "DEV2"] and devs[0]["current"] == ("DEV1", 3)


@pytest.mark.parametrize("which", ["h5", "csv"])
def test_harmonics_segments(zi_files, which):
    df, h5, csv = zi_files
    path = h5 if which == "h5" else csv
    segs = hh.read_segments(path)
    # 2 lock-ins × 2 excitation currents
    assert len(segs) == 4
    assert [g["device"] for g in segs] == ["DEV1", "DEV1", "DEV2", "DEV2"]
    s0 = segs[0]["df"]
    assert s0[hh.FIELD_COL].max() == pytest.approx(2e4)       # T → Oe
    assert segs[0]["header"]["I"] == pytest.approx(2.5e-6, rel=1e-3)
    assert segs[1]["header"]["I"] == pytest.approx(1.25e-6, rel=1e-3)
    # idle and settling rows dropped: R = V/I without the 1.5× settling values
    R = s0[hh.RE1] / s0["Re I [A]"]
    B = s0[hh.FIELD_COL] / 1e4
    assert np.allclose(R, 48.0 * (1 + 0.01 * B ** 2), rtol=1e-3)


def test_process_path_per_device(zi_files, tmp_path):
    _, h5, _ = zi_files
    s = hh.Settings()
    s.restart = "each"
    res = hh.process_path(h5, s, log=lambda *a: None)
    names = [r.path.stem for r in res]
    assert any("DEV1_xx" in n for n in names) and any("DEV2_xy" in n for n in names)
    assert len(res) == 4
    assert (tmp_path / "output").is_dir()


def test_rt_reader(zi_files):
    _, h5, csv = zi_files
    for p in (h5, csv):
        d = load_rt(p)
        assert d.source.startswith("Lock-in program")
        names = d.channel_names
        assert "DEV1_R1 [Ohm]" in names and "DEV2_rho1 [Ohm m]" in names
        assert d.field_oe.max() == pytest.approx(2e4)
        assert len(d.temperature) == 2 * 120 * 3            # 2 currents × 120 fields × 3 averaging rows


def test_lockin_labview_unchanged(tmp_path):
    # a LabVIEW file is not mistaken for the new format
    p = tmp_path / "labview.txt"
    p.write_text("1.000,_Harm_,317.000,_Hz_,0.3,_V_,I=,0.00003282\n1\t2\t3\n", encoding="latin-1")
    assert not zi_lockin.is_zi_file(p)


def test_rh_up_down_quantities(zi_files):
    _, h5, _ = zi_files
    res = hh.process_path(h5, hh.Settings(make_plots=False, write_files=False), log=lambda m: None)[0]
    for q in hh.RH_QUANTITIES:
        v, label = hh.harmonic_quantity(res.down_raw, res.value_cols, 1, q)
        assert len(v) == len(res.down_raw) and q[0].lower() in label.lower()
    x, _ = hh.harmonic_quantity(res.up_raw, res.value_cols, 1, "X")
    r, _ = hh.harmonic_quantity(res.up_raw, res.value_cols, 1, "R")
    assert np.all(r >= np.abs(x) - 1e-30)
    from matplotlib.figure import Figure
    fig = Figure()
    hh.plot_rh(fig, res, [1, 2, 3], "R")
    assert len(fig.axes) == 3


import re as _re


def re_dxy(c):
    return bool(_re.match(r"^DEV\d+_d\d+_[xy]$", c))


def test_steps_file_detection_and_attach(tmp_path):
    df = zi_loop_table()
    cont = tmp_path / "m.csv"
    df.to_csv(cont, index=False, na_rep="nan")
    cols = [c for c in df.columns if c not in ("phase",)]
    st = df[df.get("phase", 0) != 2].iloc[::5][cols].copy()
    st.insert(0, "n_rows", 5)
    for c in [c for c in st.columns if c.startswith("DEV") and re_dxy(c)]:
        st[c + "_sem"] = 1e-9
    st.to_csv(tmp_path / "m_steps.csv", index=False)
    assert zi_lockin.is_steps_file(tmp_path / "m_steps.csv") and not zi_lockin.is_steps_file(cont)
    assert zi_lockin.steps_path(cont) == tmp_path / "m_steps.csv"
    res = hh.process_path(cont, hh.Settings(make_plots=False, write_files=False), log=lambda m: None)[0]
    assert res.steps is not None and len(res.steps.down_raw) < len(res.down_raw)
    from matplotlib.figure import Figure
    fig = Figure()
    hh.plot_rh(fig, res, [1], "X", show="both")
    assert len(fig.axes[0].lines) == 4
    err = hh.harmonic_error(res.steps.down_raw, res.steps.value_cols, 1, "R")
    assert err is not None and np.allclose(err, 1e-9)
    fig2 = Figure()
    hh.plot_rh(fig2, res, [1], "theta", show="steps", errorbars=True)
    assert len(fig2.axes[0].collections) >= 1


def test_rt_setup_resistivity(zi_files):
    """Chosen demodulators -> rho in µOhm cm; MR uses w t / L, Hall uses t."""
    df, h5, _ = zi_files
    setups = zi_lockin.default_rt_setups(h5)
    assert [s.measurement for s in setups] == ["MR", "Hall"]
    assert setups[0].voltage == "DEV1_d0" and setups[1].current == "DEV1_d3"
    setups[0].thickness_nm, setups[0].width_um, setups[0].length_um = 50.0, 100.0, 500.0
    setups[1].thickness_nm = 50.0
    d = load_rt(h5, delay=False, setups=setups, log=lambda *a: None)
    assert len(d.channels) == 2
    mr, hall = d.channels
    assert mr.unit == "uOhm cm" and "ρxx" in mr.name and "ρxy" in hall.name
    good = df[df["phase"].isin((1, 3))]
    R0 = 48.0 * (1 + 0.01 * good["H_T"].to_numpy() ** 2)
    k = 100e-6 * 50e-9 / 500e-6 * 1e8
    assert np.allclose(mr.values, R0 * k, rtol=1e-3)
    # missing dimensions: falls back to R in Ohm
    setups[0].thickness_nm = 0.0
    d = load_rt(h5, delay=False, setups=setups, log=lambda *a: None)
    assert d.channels[0].unit == "Ohm"


@pytest.mark.parametrize("harmonic", [1, 2])
def test_single_demodulator(tmp_path, harmonic):
    """One demodulator per lock-in: its column follows the stored harmonic, the others are missing
    (not 0) and the current comes from the series resistor."""
    import json
    import h5py
    df = zi_loop_table()
    df = df[[c for c in df.columns if not (c.startswith("DEV2") or "_d1_" in c or "_d2_" in c or "_d3_" in c)]]
    df["DEV1_I_ser_A"] = 2e-6
    h5 = tmp_path / "20261226_single.h5"
    write_zi_h5(h5, df)
    with h5py.File(h5, "a") as f:
        f.attrs["lockin_settings"] = json.dumps({"DEV1": [{"harmonic": harmonic, "timeconstant": 0.03, "order": 4}]})
    (dev, frame, _), = zi_lockin.harmonics_frames(h5, hh.ALL_COLUMNS, delay=True)
    assert dev["harmonics"] == [harmonic] and dev["current"] == ("DEV1", 99)
    have = [c for c in hh.ALL_COLUMNS[5:11] if c in frame]
    assert have == list(hh.ALL_COLUMNS[3 + 2 * harmonic:5 + 2 * harmonic])
    assert np.allclose(frame[hh.ALL_COLUMNS[11]], 2e-6)
    res = hh.process_path(h5, hh.Settings(write_files=False, make_plots=False), log=print)
    assert res and all(hh.harmonic_of(c) in (harmonic, 0) for r in res for c in r.value_cols)
    setups = zi_lockin.default_rt_setups(h5)
    assert setups[0].current == "DEV1_d99"
    assert zi_lockin.rt_resistivity(h5, setups)["channels"]
    assert zi_lockin.quickscan(h5)["currents"]
