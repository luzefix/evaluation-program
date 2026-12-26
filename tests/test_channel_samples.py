"""Two samples in one R(T) file, checks before saving, RRR of a superconductor, raw file copy."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from evalprog.core.rt import analysis as rta
from evalprog.core.rt.io import load_rt
from evalprog.db import push, quality
from evalprog.db.naming import assign_channels, channel_number, channel_samples
from evalprog.db.store import Database, Measurement, Result


def write_qd(path, units=("Ohm", "Ohm")):
    T = np.linspace(300, 2, 400)
    r1 = 400 + 0.2 * T
    r3 = (20 + 0.1 * T) / (1 + np.exp(-(T - 30) / 0.4))        # superconductor, Tc = 30 K
    k = [1.0 if u == "Ohm" else 1e-3 for u in units]
    head = ["[Header]", "BYAPP, Resistivity, 2.1, 1.0"]
    for n in (1, 3):
        head += [f"INFO, 1, Sample{n} Cross Section", f"INFO, 1, Sample{n} Length"]
    cols = ["Comment", "Time Stamp (sec)", "Temperature (K)", "Magnetic Field (Oe)",
            f"Bridge 1 Resistivity ({units[0]})", f"Bridge 3 Resistivity ({units[1]})",
            "Bridge 1 Resistance (Ohms)", "Bridge 3 Resistance (Ohms)"]
    rows = [f",{i},{t},0,{a * k[0]},{b * k[1]},{a},{b}" for i, (t, a, b) in enumerate(zip(T, r1, r3))]
    path.write_text("\n".join(head + ["[Data]", ",".join(cols)] + rows), encoding="latin-1")
    return path


@pytest.mark.parametrize("name, measured, want", [
    ("R_T_Ch1_cio38_Ch2_LSCO56_300_2K.dat", {1, 3}, {1: "CIO38", 3: "LSCO56"}),
    ("R_T_Ch1_CIO39_Ch2_CIO40_300_2K.dat", {1, 3}, {1: "CIO39", 3: "CIO40"}),
    ("R_T_300K_2K_CH1_CIO2_CH3_CIO3.dat", {1, 3}, {1: "CIO2", 3: "CIO3"}),
    ("R_T_Ch1_LSCO37_Ch2_LSCO38_300_2K_2.dat", {1, 2}, {1: "LSCO37", 2: "LSCO38"}),
    ("R(T)_CH1_SRO95__CH3_SIO9_3K_300K.dat", {1, 2}, {1: "SRO95", 2: "SIO9"}),
    ("R_T_Ch1_LSCO54_Ch2_LSCO55_300_2K.dat", {3}, {3: "LSCO55"}),
    ("R_T_Ch1_CIO30_Ch3_CIO32_300_2K.dat", {3}, {3: "CIO32"}),
    ("R(T)_300K-2K_10uA_Ch1_SIO16_1uA_Ch3_SRTO1.dat", {1, 3}, {1: "SIO16", 3: "SRTO1"}),
    ("SROSTO24_Ch1_SIO3_Ch3_R(T)_300-2K.dat", {1, 3}, {1: "SROSTO24", 3: "SIO3"}),
    ("R_T_300K_2K_CH1_SROSIO17_CH2_SROSIO6_Ch3_SROSIO15.dat", {1, 2, 3},
     {1: "SROSIO17", 2: "SROSIO6", 3: "SROSIO15"}),
])
def test_channels_from_file_name(name, measured, want):
    for known in (None, ["CIO3", "LSCO56", "SIO1", "CIO39"]):
        assert assign_channels(channel_samples("H:\\R(T)\\" + name, known), measured) == want


def test_reader_and_rrr(tmp_path):
    d = load_rt(write_qd(tmp_path / "a.dat", ("Ohm", "Ohm-m")))
    c = {x.name: x for x in d.channels}
    assert (c["Bridge 1 Resistivity (Ohm)"].kind, c["Bridge 1 Resistivity (Ohm)"].unit) == ("R", "Ohm")
    assert d.meta["default_geometry"] == ["Bridge 3 Resistivity (Ohm-m)"]
    assert channel_number("Resistance Ch2 (Ohms)") == 2 and channel_number("DEV30985_R1 [Ohm]") is None
    R = c["Bridge 3 Resistance (Ohms)"].values
    r = rta.superconducting_transition(d.temperature, R)
    v, lo = rta.rrr_normal(d.temperature, R, r)
    assert 30 < lo < 50 and v == pytest.approx(50 / (20 + 0.1 * lo), rel=0.03)
    assert rta.rrr(d.temperature, R) > quality.RRR_MAX


def test_warnings(tmp_path):
    def w(tech, *res, **settings):
        return quality.warnings_for(Measurement("X1", tech, settings=settings, results=list(res)))
    assert w("XRD", Result("eps_zz", -71.0, None, "%", "LSCO")) and not w("XRD", Result("eps_zz", 1.2, None, "%"))
    assert w("XRR", Result("roughness", 1e-11, 0.0, "nm", "film")) and w("XRR", at_bound=["film2.d"])
    assert not w("XRR", Result("roughness", 0.5, 0.01, "nm", "film"), Result("density", 5.12, None, "", "substrate"))
    assert w("R(T)", Result("RRR (300 K)", 15711.0)) and not w("R(T)", Result("RRR (300 K)", 2.5))
    db = Database(tmp_path / "q.sqlite")
    good = db.save_measurement(Measurement("X1", "XRD", "a", results=[Result("eps_zz", 1.0)]))
    bad = db.save_measurement(Measurement("X1", "XRD", "b", results=[Result("eps_zz", 61.7)]))
    assert set(quality.flagged(db)) == {bad} and good != bad


def test_copy_raw(tmp_path):
    a = write_qd(tmp_path / "a.dat")
    (tmp_path / "other").mkdir()
    b = tmp_path / "other" / "a.dat"
    b.write_text("something else")
    t = push.FolderTransport(tmp_path / "drive")
    raw = tmp_path / "drive" / "CIO" / "CIO39" / "RT" / "raw"
    for _ in range(2):
        push.copy_raw(t, "CIO39", "R(T)", a)
    push.copy_raw(t, "CIO39", "R(T)", b)
    assert sorted(f.name for f in raw.iterdir()) == ["a.dat", "a_2.dat"]
    assert (raw / "a.dat").read_bytes() == a.read_bytes() and a.exists()
    assert push.copy_raw(t, "CIO39", "R(T)", raw / "a.dat") is None
    db = Database(tmp_path / "p.sqlite")                 # the later push finds the same copy
    db.save_measurement(Measurement("CIO39", "R(T)", str(a)))
    rep = push.push_sample(db, "CIO39", t, overview=False)
    assert not [c for c in rep.copied if c[0] == "raw data"]


def test_each_channel_saved_under_its_sample(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("EVALPROG_DB", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("EVALPROG_ARCHIVE_ROOT", str(tmp_path / "drive"))
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    from evalprog.gui import db_widgets, rt_tab
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: pytest.fail(f"question: {a[2]}"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: pytest.fail(f"information: {a[2]}"))
    monkeypatch.setattr("evalprog.gui.substrate_prompt.ask_new_sample", lambda *a, **k: None)
    db = db_widgets.current_db()
    for n in ("CIO38", "LSCO56"):
        db.ensure_sample(n)
    db_widgets._invalidate_names()
    tab = rt_tab.RTTab()
    tab.add_file(str(write_qd(tmp_path / "R_T_Ch1_cio38_Ch2_LSCO56_300_2K.dat")))
    for row, name in ((1, "LSCO56"), (0, "CIO38"), (3, "LSCO56")):
        tab.list.setCurrentRow(row)
        assert tab.db.sample() == name
        tab._auto_analyse()
        tab.db.on_save()
    got = {(r[0], r[1]) for r in db.con.execute("SELECT s.name, m.label FROM measurements m JOIN samples s "
                                                "ON s.id = m.sample_id")}
    assert got == {("CIO38", "Bridge 1 Resistivity (Ohm)"), ("LSCO56", "Bridge 3 Resistivity (Ohm)"),
                   ("LSCO56", "Bridge 3 Resistance (Ohms)")}
    rrr = [r[0] for r in db.con.execute("SELECT r.value FROM results r JOIN measurements m ON m.id = r.measurement_id "
                                        "JOIN samples s ON s.id = m.sample_id WHERE s.name = 'LSCO56' AND r.key LIKE 'RRR%'")]
    assert len(rrr) == 2 and all(1 < v < 3 for v in rrr)
    # a corrected name counts for this channel only
    tab.db.ed_sample.setText("LSCO57")
    tab.db._on_name()
    tab.list.setCurrentRow(0)
    assert tab.db.sample() == "CIO38"
    copies = [tmp_path / "drive" / s / n / "RT" / "raw" for s, n in (("CIO", "CIO38"), ("LSCO", "LSCO56"))]
    end = time.time() + 20
    while time.time() < end and (not all(c.is_dir() and any(c.glob("*.dat")) for c in copies)
                                 or tab.db._raw_queue or tab.__dict__.get("_async_jobs")):
        app.processEvents()
        time.sleep(0.02)
    assert all(len(list(c.glob("*.dat"))) == 1 for c in copies)
    assert db.con.execute("SELECT COUNT(*) FROM files WHERE role = 'raw data copy'").fetchone()[0] == 3
