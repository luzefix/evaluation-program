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
