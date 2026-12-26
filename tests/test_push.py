import os

import numpy as np

from evalprog.db import push
from evalprog.db.store import Curve, Database, Measurement, Result


def _setup(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    data = tmp_path / "data"
    data.mkdir()
    raw = data / "CIO9_xrd.xy"
    raw.write_text("1 2\n3 4\n")
    exp = data / "CIO9_xrd_fit.png"
    exp.write_bytes(b"PNG")
    out = data / "output"
    (out / "sub").mkdir(parents=True)
    (out / "sub" / "a.txt").write_text("a")
    m = Measurement("CIO9", "XRD", raw_path=str(raw), results=[Result("c mean", 3.9, 0.01, "Å", "CIO")],
                    curves=[Curve("pattern", np.arange(3.0), np.arange(3.0) ** 2, "2θ (°)", "I")],
                    files=[("figure", str(exp)), ("output folder", str(out)),
                           ("elabFTW entry", "https://elab.test/experiments.php?id=1"),
                           ("export", str(data / "gone.csv"))])
    db.save_measurement(m)
    db.set_params("CIO9", {"T_Dep": 720}, units={"T_Dep": "°C"}, source="elabFTW")
    return db, raw, exp


def test_push_sample(tmp_path):
    db, raw, exp = _setup(tmp_path)
    root = tmp_path / "chair"
    t = push.FolderTransport(root)
    rep = push.push_sample(db, "CIO9", t)
    base = root / "CIO" / "CIO9"
    assert (base / "XRD" / "raw" / "CIO9_xrd.xy").read_text() == "1 2\n3 4\n"
    assert (base / "XRD" / "evaluated" / "CIO9_xrd_fit.png").read_bytes() == b"PNG"
    assert (base / "XRD" / "evaluated" / "data_output" / "sub" / "a.txt").read_text() == "a"
    assert (base / "XRD" / "CIO9_xrd_results.csv").exists() and (base / "XRD" / "CIO9_xrd_curves.csv").exists()
    assert "T_Dep" in (base / "sample_info.csv").read_text(encoding="utf-8-sig")
    assert "https://elab.test" in (base / "links.txt").read_text()
    assert (base / push.MANIFEST).exists() and (root / "CIO" / "CIO_overview.csv").exists()
    assert [p for _, p in rep.missing] == [str(tmp_path / "data" / "gone.csv")]
    assert rep.measurements == 1 and not rep.errors

    # second push: nothing new
    rep2 = push.push_sample(db, "CIO9", t)
    assert rep2.copied == [] and rep2.unchanged == len(rep.copied)

    # changed raw file is updated, a foreign file of the same name is kept
    raw.write_text("changed\n")
    os.utime(raw, (raw.stat().st_atime, raw.stat().st_mtime + 10))
    (base / "XRD" / "evaluated" / "CIO9_xrd_fit.png").unlink()
    (base / "XRD" / "evaluated" / "CIO9_xrd_fit.png").write_bytes(b"by hand")
    push.push_sample(db, "CIO9", t)
    assert (base / "XRD" / "raw" / "CIO9_xrd.xy").read_text() == "changed\n"
    # the manifest still maps the name to our source, so it is refreshed (same source)
    assert (base / "XRD" / "evaluated" / "CIO9_xrd_fit.png").read_bytes() == b"PNG"


def test_name_clash_between_sources(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    a, b = tmp_path / "a", tmp_path / "b"
    for d, txt in ((a, "A"), (b, "B")):
        d.mkdir()
        (d / "data.dat").write_text(txt)
        db.save_measurement(Measurement("LSCO5", "R(T)", raw_path=str(d / "data.dat"), label=txt))
    t = push.FolderTransport(tmp_path / "chair")
    push.push_sample(db, "LSCO5", t)
    raw = tmp_path / "chair" / "LSCO" / "LSCO5" / "RT" / "raw"
    assert sorted(f.read_text() for f in raw.iterdir()) == ["A", "B"]
    assert sorted(f.name for f in raw.iterdir()) == ["data.dat", "data_2.dat"]
    push.push_sample(db, "LSCO5", t)                     # stable names on re-push
    assert len(list(raw.iterdir())) == 2


def test_results_new_version_only_when_changed(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    m = Measurement("CIO9", "XRD", raw_path="x/CIO9_xrd.xy", results=[Result("c", 3.9)])
    db.save_measurement(m)
    t = push.FolderTransport(tmp_path / "chair")
    push.push_sample(db, "CIO9", t)
    push.push_sample(db, "CIO9", t)
    m.results = [Result("c", 4.0)]
    db.save_measurement(m, replace=True)
    push.push_sample(db, "CIO9", t)
    names = sorted(f.name for f in (tmp_path / "chair" / "CIO" / "CIO9" / "XRD").iterdir() if f.is_file())
    assert names == ["CIO9_xrd_results.csv", "CIO9_xrd_results_v2.csv"]
