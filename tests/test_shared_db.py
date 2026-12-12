"""Shared database: write lock, conflicts, migration with backup, offline copy + outbox.

Everything runs on temporary files; the real database is never touched."""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from evalprog.db import lock as lk
from evalprog.db import shared
from evalprog.db.store import (SCHEMA_VERSION, ConflictError, Curve, Database, Measurement, ReadOnlyError,
                               Result)

SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(autouse=True)
def _local_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(shared, "LOCAL_BACKUPS", tmp_path / "backups")


def _m(sample="CIO1", raw="a.xy", v=1.0, label=""):
    return Measurement(sample=sample, technique="XRD", raw_path=raw, label=label,
                       results=[Result("c", v, 0.01, "Å")],
                       curves=[Curve("scan", np.arange(5.0), np.arange(5.0) ** 2)], files=[("export", "x.png")])


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --------------------------------------------------------------------- lock
def test_lock_exclusive_and_reentrant(tmp_path):
    a = lk.WriteLock(tmp_path / "d.sqlite", wait=0.3)
    b = lk.WriteLock(tmp_path / "d.sqlite", wait=0.3)
    with a:
        with a:                                    # nested in the same thread
            assert lk.read_lock(tmp_path / "d.sqlite")["user"] == lk.user_tag()
        assert lk.lock_path(tmp_path / "d.sqlite").exists()
        with pytest.raises(lk.LockBusy):
            with b:
                pass
    assert not lk.lock_path(tmp_path / "d.sqlite").exists()
    with b:
        pass


def test_stale_lock_is_broken(tmp_path):
    p = lk.lock_path(tmp_path / "d.sqlite")
    p.write_text('{"user": "ghost@pc", "token": "x"}')
    old = time.time() - 3600
    os.utime(p, (old, old))
    with lk.WriteLock(tmp_path / "d.sqlite", wait=2):
        assert lk.read_lock(tmp_path / "d.sqlite")["user"] == lk.user_tag()
    assert not p.exists()


def test_release_keeps_foreign_lock(tmp_path):
    a = lk.WriteLock(tmp_path / "d.sqlite")
    with a:
        lk.lock_path(tmp_path / "d.sqlite").write_text('{"token": "someone-else"}')   # taken over
    assert lk.lock_path(tmp_path / "d.sqlite").exists()


WORKER = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from evalprog.db.store import Curve, Database, Measurement, Result
db = Database(sys.argv[2])
for i in range(int(sys.argv[4])):
    db.save_measurement(Measurement(sample=f"S{i % 3}", technique="R(T)", raw_path=f"{sys.argv[3]}_{i}.dat",
                                    results=[Result("rho", float(i))],
                                    curves=[Curve("rt", np.arange(200.0), np.random.rand(200))]))
    db.update_sample(f"S{i % 3}", notes=f"{sys.argv[3]} {i}")
db.close()
"""


def test_parallel_writers(tmp_path):
    """Four programs save into the same file at the same time: nothing is lost or damaged."""
    path = tmp_path / "shared.sqlite"
    Database(path).close()
    script = tmp_path / "w.py"
    script.write_text(WORKER)
    n, procs = 25, []
    for k in range(4):
        procs.append(subprocess.Popen([sys.executable, str(script), SRC, str(path), f"pc{k}", str(n)],
                                      stderr=subprocess.PIPE, text=True))
    errs = [p.communicate(timeout=300)[1] for p in procs]
    assert all(p.returncode == 0 for p in procs), errs
    db = Database(path)
    assert db.check() == "ok"
    assert db.counts()["measurements"] == 4 * n
    assert db.counts()["curves"] == 4 * n
    assert not lk.lock_path(path).exists()


# ----------------------------------------------------------- conflicts etc.
def test_conflict_detected(tmp_path):
    p = tmp_path / "d.sqlite"
    a, b = Database(p), Database(p)
    a.save_measurement(_m())
    seen = a.get_sample("CIO1")["updated"]
    time.sleep(1.1)                                  # 'updated' has 1 s resolution
    b.update_sample("CIO1", notes="from the other PC")
    with pytest.raises(ConflictError, match="changed by"):
        a.update_sample("CIO1", expected_updated=seen, notes="mine")
    a.update_sample("CIO1", notes="mine")            # overwrite on purpose
    assert b.get_sample("CIO1")["notes"] == "mine"
    assert a.get_sample("CIO1")["updated_by"] == lk.user_tag()


def test_data_version_sees_other_writer(tmp_path):
    p = tmp_path / "d.sqlite"
    a, b = Database(p), Database(p, readonly=True)
    v = b.data_version()
    assert b.data_version() == v
    a.save_measurement(_m())
    assert b.data_version() != v


def test_newer_schema_opens_read_only(tmp_path):
    p = tmp_path / "d.sqlite"
    db = Database(p)
    db.set_meta("schema_version", SCHEMA_VERSION + 1)
    db.close()
    db = Database(p)
    assert db.readonly and "newer version" in db.readonly_reason
    with pytest.raises(ReadOnlyError):
        db.save_measurement(_m())
    assert db.counts()["measurements"] == 0


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3
    p = tmp_path / "old.sqlite"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE samples (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, "
                      "sample_type TEXT NOT NULL DEFAULT 'thin film', material TEXT, substrate TEXT, "
                      "orientation TEXT, thickness_nm REAL, parent TEXT, notes TEXT, elab_kind TEXT, "
                      "elab_id INTEGER, elab_modified TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);")
    con.close()
    db = Database(p)
    db.save_measurement(_m())
    assert db.get_sample("CIO1")["updated_by"] == lk.user_tag()
    assert db.measurement(1)["saved_by"] == lk.user_tag()


# ---------------------------------------------------------------- migrate
def test_migrate_copies_with_backup_and_keeps_source(tmp_path):
    src = tmp_path / "local" / "evalprog.sqlite"
    db = Database(src)
    db.save_measurement(_m())
    db.set_params("CIO1", {"T_Dep": 720}, units={"T_Dep": "°C"})
    db.close()
    before = _sha(src)
    target = tmp_path / "drive" / "_evalprog_database" / "evalprog.sqlite"
    rep = shared.migrate(src, target)
    assert rep.copied and rep.backup.exists() and target.exists()
    assert _sha(src) == before                       # never changed
    t = Database(target)
    assert t.check() == "ok" and t.counts()["measurements"] == 1
    assert list(target.parent.glob(".*tmp*")) == []


def test_migrate_never_overwrites_but_merges(tmp_path):
    src, target = tmp_path / "mine.sqlite", tmp_path / "drive" / "evalprog.sqlite"
    a = Database(src)
    a.save_measurement(_m("CIO1", "a.xy"))
    a.save_measurement(_m("CIO2", "b.xy"))
    a.update_sample("CIO2", material="CaIrO3")
    a.close()
    b = Database(target)
    b.save_measurement(_m("LSCO5", "c.xy"))         # the student's measurement
    b.update_sample("LSCO5", notes="hers")
    b.close()
    rep = shared.migrate(src, target)
    assert not rep.copied and rep.merged.measurements == 2
    t = Database(target)
    assert sorted(t.sample_names()) == ["CIO1", "CIO2", "LSCO5"]
    assert t.get_sample("LSCO5")["notes"] == "hers"
    assert t.get_sample("CIO2")["material"] == "CaIrO3"
    assert len(t.curves(t.find_measurement("CIO1", "XRD", "a.xy"))) == 1
    t.close()
    rep = shared.migrate(src, target)                # twice: nothing doubled
    assert rep.merged.measurements == 0 and rep.merged.skipped == 2


# ------------------------------------------------------- offline + outbox
def test_offline_copy_and_outbox(tmp_path, monkeypatch):
    path = tmp_path / "drive" / "evalprog.sqlite"
    db = Database(path)
    db.save_measurement(_m("CIO1", "a.xy"))
    shared.refresh_cache(path)
    db.close()
    monkeypatch.setattr(shared, "is_network_path", lambda p: True)
    monkeypatch.setattr(shared, "reachable", lambda p, timeout=4.0: False)
    off = shared.open_database(path)
    assert isinstance(off, shared.OfflineDatabase) and off.readonly
    assert off.sample_names() == ["CIO1"]
    with pytest.raises(ReadOnlyError):
        off.update_sample("CIO1", notes="x")
    off.save_measurement(_m("CIO9", "new.xy"), replace=True)
    assert shared.pending(path) == 1
    # the drive is back
    db = Database(path)
    rep = shared.flush_outbox(db)
    assert rep.measurements == 1 and shared.pending(path) == 0
    assert "CIO9" in db.sample_names()
    assert shared.flush_outbox(db) is None


def test_offline_without_copy_still_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "is_network_path", lambda p: True)
    monkeypatch.setattr(shared, "reachable", lambda p, timeout=4.0: False)
    off = shared.open_database(tmp_path / "nowhere" / "evalprog.sqlite")
    assert off.offline and off.sample_names() == []


def test_daily_backup_once(tmp_path):
    path = tmp_path / "drive" / "evalprog.sqlite"
    Database(path).save_measurement(_m())
    b = shared.daily_backup(path)
    assert b is not None and b.exists()
    assert shared.daily_backup(path) is None


def test_sync_claim(tmp_path):
    db = Database(tmp_path / "d.sqlite")
    assert shared.claim_sync(db) is None
    db.set_meta("elab_sync_running", "other@pc|" + time.strftime("%Y-%m-%dT%H:%M:%S"))
    assert shared.claim_sync(db) == "other@pc"
    shared.release_sync(db)
    assert shared.claim_sync(db) is None
