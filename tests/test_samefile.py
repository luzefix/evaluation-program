"""The same raw file under another path or for another sample (evalprog.db.samefile)."""
import shutil

from evalprog.db import samefile
from evalprog.db.store import Database, Measurement


def _m(sample, path, **k):
    return Measurement(sample=sample, technique="XRD", raw_path=str(path), label="", **k)


def test_same_file_from_another_path(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    a, b, c = (tmp_path / d / "scan.xy" for d in "abc")
    for p in (a, b, c):
        p.parent.mkdir()
    a.write_text("1 2\n")
    shutil.copy(a, b)
    c.write_text("3 4\n")                                # same name, other measurement
    old = db.save_measurement(_m("S1", a))
    assert samefile.earlier(db, [_m("S1", a)]) == []     # replaced by its path anyway
    assert samefile.earlier(db, [_m("S1", c)]) == []
    assert [x[1:] for x in samefile.earlier(db, [_m("S1", b)])] == [(old, "S1")]
    assert [x[1:] for x in samefile.earlier(db, [_m("S2", b)])] == [(old, "S1")]
    assert samefile.earlier(db, [_m("S1", a), _m("S1", b)]) == []     # both loaded: two entries

    db.add_files(old, [("elabFTW entry", "https://x/1"), ("output", str(a))])
    with db.batch():
        db.relink_measurement(old, str(b), "S2")
        new = db.save_measurement(_m("S2", b), replace=True)
    assert db.con.execute("SELECT COUNT(*) FROM measurements").fetchone()[0] == 1
    assert db.measurement(new)["sample"] == "S2"
    assert [r for r, _p in db.files(new)] == ["output"]


def test_old_file_gone(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    gone = tmp_path / "usb"
    db.save_measurement(_m("S1", gone / "20261215_233843_S1.h5"))
    db.save_measurement(_m("S1", gone / "scan.xy", measured_at="2026-12-01"))
    assert len(samefile.earlier(db, [_m("S1", tmp_path / "20261215_233843_S1.h5")])) == 1
    assert len(samefile.earlier(db, [_m("S1", tmp_path / "scan.xy", measured_at="2026-12-01")])) == 1
    assert samefile.earlier(db, [_m("S1", tmp_path / "scan.xy", measured_at="2026-12-02")]) == []
