"""Sample database shared by several people (e.g. on the chair drive).

Design (see docs/SHARED_DATABASE.md):

* The database stays one SQLite file, e.g. ``\\\\server\\share\\LUS\\_evalprog_database\\evalprog.sqlite``.
  Several computers open it at the same time and read it directly.
* Every write takes a short lock file (:mod:`evalprog.db.lock`) in addition to SQLite's own
  locking, and the file is used in rollback-journal mode (never WAL over the network).
* :class:`~evalprog.db.store.Database` raises a ``ConflictError`` when a sample that is being
  edited was changed by someone else in the meantime.
* Each computer keeps a read-only copy of the shared file (:func:`refresh_cache`). When the drive
  cannot be reached the program opens that copy read-only (:class:`OfflineDatabase`); measurements
  saved meanwhile go into a local *outbox* and are added to the shared file when the drive is
  back (:func:`flush_outbox`).
* A dated backup of the shared file is made once a day next to it (:func:`daily_backup`).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from evalprog.materials import USER_DIR

from . import samefile
from .store import Curve, Database, Measurement, Result, _unpack, is_network_path

DB_NAME = "evalprog.sqlite"
SHARED_FOLDER = "_evalprog_database"      # inside the archive root on the chair drive
BACKUP_FOLDER = "backups"
KEEP_BACKUPS = 14
LOCAL_BACKUPS = USER_DIR / "backups"
CACHE_DIR = USER_DIR / "shared_cache"


# ------------------------------------------------------------------ helpers
def default_shared_path(archive_root) -> Path:
    """<archive root>/_evalprog_database/evalprog.sqlite, as UNC path when the root lies on a
    mapped drive (the drive letter may differ on other computers)."""
    from .archive import unc_path
    return Path(unc_path(archive_root)) / SHARED_FOLDER / DB_NAME


def reachable(path, timeout: float = 4.0) -> bool:
    """Does the folder of ``path`` exist? Gives up after ``timeout`` s (a lost network drive
    can block for half a minute)."""
    out = []
    t = threading.Thread(target=lambda: out.append(Path(path).parent.is_dir()), daemon=True)
    t.start()
    t.join(timeout)
    return bool(out and out[0])


def _key(db_path) -> str:
    return hashlib.sha1(str(db_path).lower().encode("utf-8")).hexdigest()[:12]


def cache_path(db_path) -> Path:
    """Local read-only copy of a shared database."""
    return CACHE_DIR / f"{Path(db_path).stem}_{_key(db_path)}.sqlite"


def outbox_path(db_path) -> Path:
    """Measurements saved while the shared database could not be reached."""
    return CACHE_DIR / f"outbox_{_key(db_path)}.sqlite"


def _copy(db: Database, target: Path, strict: bool = False):
    """Consistent copy of ``db`` to ``target`` without ever leaving a half-written ``target``:
    written to a temporary name next to it and checked; the caller renames it into place.
    ``strict`` also compares the row counts (only for a database nobody else writes to)."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        db.copy_to(tmp)
        chk = Database(tmp, readonly=True)
        try:
            ok, n = chk.check(), chk.counts()
        finally:
            chk.close()
        if ok != "ok":
            raise RuntimeError(f"copy of {db.path} is damaged: {ok}")
        if strict and n != db.counts():
            raise RuntimeError(f"copy of {db.path} is incomplete: {n} instead of {db.counts()}")
        return tmp
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------ migrate
@dataclass
class MigrateReport:
    target: Path
    backup: Path | None = None
    copied: bool = False
    merged: "MergeReport | None" = None

    def __str__(self):
        out = []
        if self.copied:
            out.append(f"database copied to {self.target}")
        if self.merged is not None:
            out.append(f"merged into {self.target}: {self.merged}")
        if self.backup:
            out.append(f"backup of your database: {self.backup}")
        return "; ".join(out) or "nothing to do"


def backup_local(db_path) -> Path | None:
    """Dated copy of a (local) database in ~/.evaluation_program/backups."""
    src = Path(db_path)
    if not src.exists():
        return None
    db = Database(src, readonly=True)
    try:
        target = LOCAL_BACKUPS / f"{src.stem}_{datetime.now():%Y-%m-%d_%H%M%S}.sqlite"
        tmp = _copy(db, target, strict=True)
    finally:
        db.close()
    os.replace(tmp, target)
    return target


def migrate(src_path, target_path, merge_if_exists: bool = True) -> MigrateReport:
    """Move the database ``src_path`` to ``target_path`` (e.g. on the chair drive).

    * a backup of ``src_path`` is made first; ``src_path`` itself is never changed;
    * if ``target_path`` does not exist the database is copied there (checked copy, renamed into
      place in one step, so nobody ever sees a half-copied file);
    * if it exists already it is never overwritten: with ``merge_if_exists`` the samples and
      measurements of ``src_path`` that it lacks are added to it (see :func:`merge_into`).
    """
    src_path, target_path = Path(src_path), Path(target_path)
    rep = MigrateReport(target_path)
    if not src_path.exists():
        return rep
    if src_path.resolve() == target_path.resolve():
        return rep
    rep.backup = backup_local(src_path)
    src = Database(src_path, readonly=True)
    try:
        if not target_path.exists():
            tmp = _copy(src, target_path, strict=True)
            try:
                os.rename(tmp, target_path)        # fails if someone created it meanwhile
                rep.copied = True
                return rep
            except FileExistsError:
                tmp.unlink(missing_ok=True)
        if merge_if_exists:
            dst = Database(target_path)
            try:
                rep.merged = merge_into(src, dst)
            finally:
                dst.close()
    finally:
        src.close()
    return rep


# -------------------------------------------------------------------- merge
@dataclass
class MergeReport:
    samples: list = field(default_factory=list)
    params: int = 0
    measurements: int = 0
    skipped: int = 0
    failed: list = field(default_factory=list)

    def __str__(self):
        s = (f"{len(self.samples)} new sample(s), {self.params} parameter(s), "
             f"{self.measurements} measurement(s) added, {self.skipped} already there")
        return s + (f", {len(self.failed)} failed" if self.failed else "")


def _measurement_from(db: Database, mid: int) -> Measurement:
    d = db.measurement(mid)
    res = [Result(r["key"], r["value"] if r["value"] == r["value"] and r["value"] is not None else r["text"],
                  None if r["error"] != r["error"] else r["error"], r["unit"] or "", r["label"] or "")
           for _, r in d["results"].iterrows()]
    curves = []
    for r in db.con.execute("SELECT name, x_label, y_label, data FROM curves WHERE measurement_id = ?", (mid,)):
        x, y = _unpack(r["data"])
        curves.append(Curve(r["name"], x, y, r["x_label"], r["y_label"]))
    s = db.get_sample(d["sample"]) or {}
    return Measurement(sample=d["sample"], technique=d["technique"], raw_path=d["raw_path"],
                       label=d["label"] or "", measured_at=d["measured_at"], settings=d["settings"],
                       results=res, curves=curves, notes=d["notes"] or "", sample_type=s.get("sample_type"),
                       files=db.files(mid), saved_at=d["saved_at"], saved_by=d.get("saved_by"))


def _same_exists(dst: Database, m: Measurement) -> bool:
    return dst.con.execute(
        "SELECT 1 FROM measurements x JOIN samples s ON s.id = x.sample_id WHERE s.name = ? AND x.technique = ? "
        "AND IFNULL(x.raw_path, '') = ? AND IFNULL(x.label, '') = ? AND x.saved_at = ?",
        (m.sample, m.technique, m.raw_path or "", m.label or "", m.saved_at)).fetchone() is not None


def merge_into(src: Database, dst: Database, replace: dict | None = None) -> MergeReport:
    """Add what ``src`` has and ``dst`` lacks. Nothing in ``dst`` is overwritten or deleted:

    * samples missing in ``dst`` are created with all their fields; existing samples only get
      fields that are empty in ``dst``;
    * parameters are added if ``dst`` has no value for that key;
    * measurements are added unless ``dst`` holds the same one (sample, technique, raw file, label
      and save time). ``replace`` maps measurement ids of ``src`` to the 'replace earlier
      evaluation' choice made when they were saved (outbox).
    """
    rep = MergeReport()
    replace = replace or {}
    from .store import SAMPLE_FIELDS
    extra = ["elab_kind", "elab_id", "elab_modified"]
    for s in src.con.execute("SELECT * FROM samples ORDER BY id").fetchall():
        s = dict(s)
        d = dst.get_sample(s["name"])
        fields = {k: s.get(k) for k in SAMPLE_FIELDS + extra if k != "name" and s.get(k) not in (None, "")}
        if d is None:
            dst.ensure_sample(s["name"], fields.pop("sample_type", None), **fields)
            rep.samples.append(s["name"])
        else:
            fill = {k: v for k, v in fields.items() if d.get(k) in (None, "") and k != "sample_type"}
            if fill:
                dst.update_sample(s["name"], **fill)
        have = set(dst.get_params(s["name"])["key"])
        for p in src.con.execute("SELECT key, value, unit, source FROM sample_params WHERE sample_id = ?",
                                 (s["id"],)).fetchall():
            if p["key"] not in have:
                dst.set_params(s["name"], {p["key"]: p["value"]}, source=p["source"] or "manual",
                               units={p["key"]: p["unit"] or ""})
                rep.params += 1
    for (mid,) in src.con.execute("SELECT id FROM measurements ORDER BY saved_at, id").fetchall():
        try:
            m = _measurement_from(src, mid)
            if _same_exists(dst, m):
                rep.skipped += 1
                continue
            if replace.get(mid, False):        # the same file, evaluated earlier from another path
                for _m, old, sample in samefile.earlier(dst, [m]):
                    if sample.lower() == m.sample.lower():
                        dst.relink_measurement(old, m.raw_path, sample)
            dst.save_measurement(m, replace=bool(replace.get(mid, False)))
            rep.measurements += 1
        except Exception as exc:
            rep.failed.append((mid, str(exc)))
    return rep


# --------------------------------------------------------- offline / outbox
class OfflineDatabase(Database):
    """Read-only local copy of a shared database that cannot be reached right now.

    :meth:`save_measurement` keeps the measurement in the local outbox; everything else that
    writes raises :class:`ReadOnlyError`."""

    offline = True

    def __init__(self, shared_path, since: str = ""):
        self.shared_path = Path(shared_path)
        self.since = since
        reason = (f"The shared database {self.shared_path} cannot be reached. Showing the copy from "
                  f"{since or 'the last start'} (read-only). Measurements you save are kept on this "
                  "computer and added automatically when the drive is back.")
        super().__init__(cache_path(shared_path), readonly=True, reason=reason)

    def save_measurement(self, m: Measurement, replace: bool = False) -> int:
        box = Database(outbox_path(self.shared_path))
        try:
            mid = box.save_measurement(m, replace=False)
            box.set_meta(f"replace:{mid}", "1" if replace else "0")
            box.set_meta("target", str(self.shared_path))
            return mid
        finally:
            box.close()

    def reopen(self) -> Database:
        return Database(self.path, readonly=True, reason=self.readonly_reason)


def pending(db_path) -> int:
    """Number of measurements in the outbox of ``db_path``."""
    p = outbox_path(db_path)
    if not p.exists():
        return 0
    try:
        box = Database(p, readonly=True)
        try:
            return box.con.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
        finally:
            box.close()
    except sqlite3.Error:
        return 0


def flush_outbox(db: Database) -> MergeReport | None:
    """Add the measurements saved while offline to the (reachable) shared database ``db``."""
    p = outbox_path(db.path)
    if not p.exists():
        return None
    box = Database(p)
    try:
        rep_flags = {int(k.split(":", 1)[1]): v == "1" for k, v in
                     box.con.execute("SELECT key, value FROM meta WHERE key LIKE 'replace:%'")}
        rep = merge_into(box, db, replace=rep_flags)
    finally:
        box.close()
    if not rep.failed:
        done = p.with_name(p.stem + f"_added_{datetime.now():%Y-%m-%d_%H%M%S}.sqlite")
        os.replace(p, done)              # kept for a while as a record; never re-added
    return rep


def refresh_cache(db_path) -> Path:
    """Update this computer's read-only copy of the shared database (in a background thread)."""
    src = Database(db_path, readonly=True)
    try:
        target = cache_path(db_path)
        tmp = _copy(src, target)
    finally:
        src.close()
    os.replace(tmp, target)
    meta = target.with_suffix(".json")
    meta.write_text(json.dumps({"source": str(db_path), "copied": datetime.now().isoformat(timespec="seconds")}),
                    encoding="utf-8")
    return target


def cache_time(db_path) -> str:
    try:
        return json.loads(cache_path(db_path).with_suffix(".json").read_text(encoding="utf-8"))["copied"]
    except (OSError, ValueError, KeyError):
        return ""


def daily_backup(db_path, keep: int = KEEP_BACKUPS) -> Path | None:
    """Once a day: <folder of the database>/backups/<name>_<date>.sqlite; keeps the newest ``keep``.
    Whoever opens the database first on a day makes it; the others find it there."""
    db_path = Path(db_path)
    folder = db_path.parent / BACKUP_FOLDER
    target = folder / f"{db_path.stem}_{datetime.now():%Y-%m-%d}.sqlite"
    if target.exists():
        return None
    src = Database(db_path, readonly=True)
    try:
        tmp = _copy(src, target)
    finally:
        src.close()
    try:
        os.rename(tmp, target)
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        return None
    old = sorted(folder.glob(f"{db_path.stem}_????-??-??.sqlite"))[:-keep]
    for f in old:
        try:
            f.unlink()
        except OSError:
            pass
    return target


# --------------------------------------------------------------------- open
def open_database(path) -> Database:
    """Open the database at ``path``; for a shared one that cannot be reached, the local copy
    (read-only, with outbox; empty if this computer never reached it)."""
    path = Path(path)
    if not is_network_path(path):
        return Database(path)
    if reachable(path):
        try:
            return Database(path)
        except sqlite3.Error:
            if not cache_path(path).exists():
                raise
    if not cache_path(path).exists():          # never reached yet: empty copy, saves go to the outbox
        Database(cache_path(path)).close()
        return OfflineDatabase(path, "never (no copy on this computer yet)")
    return OfflineDatabase(path, cache_time(path))


def claim_sync(db: Database, minutes: float = 30) -> str | None:
    """Mark the elabFTW sync as running (shared database: only one computer syncs at a time).
    Returns who else is syncing right now, or None after taking the claim."""
    from .lock import user_tag
    me = user_tag()
    with db.lock:
        cur = db.get_meta("elab_sync_running")
        if cur:
            who, _, since = cur.partition("|")
            try:
                age = (datetime.now() - datetime.fromisoformat(since)).total_seconds() / 60
            except ValueError:
                age = minutes
            if who != me and age < minutes:
                return who
        db.set_meta("elab_sync_running", f"{me}|{datetime.now().isoformat(timespec='seconds')}")
    return None


def release_sync(db: Database):
    with db.lock:
        db.con.execute("DELETE FROM meta WHERE key = 'elab_sync_running'")
        db.con.commit()


__all__ = ["default_shared_path", "reachable", "migrate", "merge_into", "open_database", "OfflineDatabase",
           "flush_outbox", "pending", "refresh_cache", "daily_backup", "backup_local", "claim_sync",
           "release_sync"]
