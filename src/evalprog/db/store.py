"""Local SQLite database of samples, synthesis parameters and measurements.

Layout (all tables are created on first use)::

    samples        one row per sample (thin film, bulk crystal, lamella, ...)
    sample_params  free key/value parameters of a sample (synthesis, from elabFTW or typed in)
    measurements   one row per saved analysis (technique, raw file, settings)
    results        scalar results of a measurement (key, label, value, error, unit)
    curves         x/y data of a measurement for overlays (stored as compressed npz)

Results and parameters are stored as key/value rows, so new quantities need no
schema change. :meth:`Database.table` pivots everything into one flat
:class:`pandas.DataFrame` (one row per measurement) for filtering and sorting.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import io
import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from evalprog.materials import USER_DIR

from . import columns as cols
from .lock import WriteLock, user_tag

DEFAULT_PATH = USER_DIR / "evalprog.sqlite"

SAMPLE_TYPES = ["thin film", "bulk crystal", "lamella", "powder", "other"]
TECHNIQUES = ["XRD", "XRC", "RSM", "R(T)", "R(H)", "R(φ)", "AFM", "TEM", "EBSD", "MPMS", "Heat capacity", "Noise", "Relaxation", "f-Scan", "IV", "other"]

# sample columns that the GUI exposes; film-specific ones are optional (NULL)
# characterization of a sample (structure; bulk literature lattice parameters in Angstrom);
# empty fields are shown with the defaults of materials/data/structures.json
CHAR_FIELDS = ["structure_type", "crystal_system", "space_group", "bulk_a", "bulk_b", "bulk_c",
               "growth_method", "cap_layer"]
CHAR_TYPES = {"bulk_a": "REAL", "bulk_b": "REAL", "bulk_c": "REAL"}
SAMPLE_FIELDS = ["name", "sample_type", "material", "substrate", "orientation", "thickness_nm",
                 "parent", "notes", "series"] + CHAR_FIELDS

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    sample_type  TEXT NOT NULL DEFAULT 'thin film',
    material     TEXT,
    substrate    TEXT,
    orientation  TEXT,
    thickness_nm REAL,
    parent       TEXT,
    notes        TEXT,
    series       TEXT,
    structure_type TEXT,
    crystal_system TEXT,
    space_group  TEXT,
    bulk_a       REAL,
    bulk_b       REAL,
    bulk_c       REAL,
    growth_method TEXT,
    cap_layer    TEXT,
    elab_kind    TEXT,
    elab_id      INTEGER,
    elab_modified TEXT,
    created      TEXT NOT NULL,
    updated      TEXT NOT NULL,
    updated_by   TEXT
);
CREATE TABLE IF NOT EXISTS sample_params (
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    key       TEXT NOT NULL,
    value     TEXT,
    num       REAL,
    unit      TEXT,
    source    TEXT NOT NULL DEFAULT 'manual',
    PRIMARY KEY (sample_id, key)
);
CREATE TABLE IF NOT EXISTS measurements (
    id          INTEGER PRIMARY KEY,
    sample_id   INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    technique   TEXT NOT NULL,
    raw_path    TEXT,
    label       TEXT,
    measured_at TEXT,
    saved_at    TEXT NOT NULL,
    settings    TEXT,
    notes       TEXT,
    saved_by    TEXT
);
CREATE TABLE IF NOT EXISTS results (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    key   TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    value REAL,
    text  TEXT,
    error REAL,
    unit  TEXT,
    PRIMARY KEY (measurement_id, key, label)
);
CREATE TABLE IF NOT EXISTS curves (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    name    TEXT NOT NULL,
    x_label TEXT,
    y_label TEXT,
    data    BLOB NOT NULL,
    PRIMARY KEY (measurement_id, name)
);
CREATE TABLE IF NOT EXISTS files (
    measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    path  TEXT NOT NULL,
    role  TEXT,
    added TEXT,
    PRIMARY KEY (measurement_id, path)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS ix_meas_sample ON measurements(sample_id);
CREATE INDEX IF NOT EXISTS ix_res_key ON results(key);
"""

# fixed columns of Database.table(); everything else is a result or parameter
# version of the table layout; a program that finds a newer one opens the database read-only
SCHEMA_VERSION = 2
# columns added after the first version: (table, column, type)
# Adding columns keeps the schema version: programs of older versions ignore them and can
# still write (they name the columns they insert). A copy of the file is made before.
_ADDED = [("samples", "series", "TEXT"), ("samples", "updated_by", "TEXT"), ("measurements", "saved_by", "TEXT")] + \
    [("samples", c, CHAR_TYPES.get(c, "TEXT")) for c in CHAR_FIELDS]


class ReadOnlyError(RuntimeError):
    """Write to a database that is open read-only (drive unreachable, newer program version)."""


class ConflictError(RuntimeError):
    """The entry was changed by someone else since it was read."""


def _writes(fn):
    """Run a writing method under the database's write lock (see evalprog.db.lock)."""
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        if self.readonly:
            raise ReadOnlyError(self.readonly_reason or "The database is open read-only.")
        with self.lock:
            return fn(self, *a, **k)
    return wrapper


def is_network_path(path) -> bool:
    """True for UNC paths and mapped network drives (Windows)."""
    s = str(path)
    if s.startswith(("\\\\", "//")):
        return True
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        try:
            import ctypes
            return ctypes.windll.kernel32.GetDriveTypeW(s[:2] + "\\") == 4     # DRIVE_REMOTE
        except Exception:
            return False
    return False


def _ro_uri(path) -> str:
    """SQLite URI that opens ``path`` read-only (also UNC paths: empty URI authority)."""
    from urllib.parse import quote
    p = str(Path(path).absolute()).replace("\\", "/")
    p = quote(p, safe="/:")
    return ("file:" + "//" + p if p.startswith("//") else "file:///" + p) + "?mode=ro"


# computed from material, substrate and orientation (materials database)
MISMATCH_COLUMN = "mismatch (%)"
BASE_COLUMNS = ["id", "sample", "sample_type", "technique", "label", "measured_at", "saved_at",
                "material", "substrate", "orientation", "thickness_nm"] + CHAR_FIELDS + \
               [MISMATCH_COLUMN, "raw_path", "files"]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


_PM = re.compile(r"^\s*([-+−]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*(?:±|\+/-|\+-)\s*\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?\s*$")


_NO_VALUE = ("unknown", "unbekannt", "?", "-", "–", "n/a")     # in a column of numbers: no value


def _fill_num(par: pd.DataFrame) -> pd.DataFrame:
    """Sample parameters written with an uncertainty ('39.878 ± 0.038') are stored as text: their
    number for tables, sorting and axes. The text with the uncertainty stays in the database."""
    miss = par["num"].isna() & par["value"].astype(str).str.contains("±|\\+/-|\\+-", regex=True)
    if miss.any():
        par["num"] = par["num"].astype(float)
        for i in par.index[miss]:
            m = _PM.match(str(par.at[i, "value"]))
            if m:
                par.at[i, "num"] = float(m.group(1).replace(",", ".").replace("−", "-"))
    return par


def _num(v):
    """float(v) if v is a finite number (or numeric string), else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass
class Result:
    key: str
    value: float | str | None
    error: float | None = None
    unit: str = ""
    label: str = ""          # e.g. phase / reflection; keeps several peaks apart


@dataclass
class Curve:
    name: str
    x: np.ndarray
    y: np.ndarray
    x_label: str = "x"
    y_label: str = "y"
    single: bool = False     # store as float32 (7 digits; halves the size of noisy data)
    # how the Comparison uses the saved curve (see evalprog.db.evaluated; kept in the settings of
    # the measurement, so the table layout is unchanged and older entries / versions still work)
    kind: str = ""           # quantity, same text for every file, e.g. 'M (emu/g)' ('' = name)
    part: str = ""           # section of the file, e.g. '2 K, loop', if one entry holds several
    main: bool = False       # the evaluated curve(s) of the measurement
    fit_of: str = ""         # name of the curve this one is the fit / model of (drawn dashed)
    axes: str = ""           # '', 'logy', 'logx' or 'loglog'
    params: dict = field(default_factory=dict)   # colour parameters: key -> (value, unit)
    steps: list = field(default_factory=list)    # what was done to the data of this curve, in order


@dataclass
class Measurement:
    """Everything an analysis tab hands to :meth:`Database.save_measurement`."""

    sample: str
    technique: str
    raw_path: str | None = None
    label: str = ""
    measured_at: str | None = None
    settings: dict = field(default_factory=dict)
    results: list[Result] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)
    notes: str = ""
    sample_type: str | None = None   # used only when the sample is created
    files: list = field(default_factory=list)   # (role, path) of evaluated / exported files
    saved_at: str | None = None      # kept when copying between databases; else now
    saved_by: str | None = None
    steps: list = field(default_factory=list)   # evaluations (fits, ...) in order, see evalprog.db.evaluated.step


def _pack(x, y, single=False) -> bytes:
    buf = io.BytesIO()
    dt = np.float32 if single else float
    np.savez_compressed(buf, x=np.asarray(x, dt), y=np.asarray(y, dt))
    return buf.getvalue()


def _unpack(blob: bytes):
    with np.load(io.BytesIO(blob)) as z:
        return z["x"].astype(float), z["y"].astype(float)


class Database:
    """One connection to a database file.

    ``readonly`` opens the file without write access (writes raise :class:`ReadOnlyError`).
    A database on a network drive (e.g. shared on the chair drive) is opened in the classic
    rollback-journal mode (WAL needs shared memory and does not work across computers), and
    every write additionally takes the lock file of :mod:`evalprog.db.lock`.
    """

    def __init__(self, path: str | Path | None = None, readonly: bool = False, reason: str = ""):
        self.path = Path(path) if path else DEFAULT_PATH
        self.readonly = bool(readonly)
        self.readonly_reason = reason
        self.network = is_network_path(self.path)
        self.lock = WriteLock(self.path)
        self._batch = False
        if self.readonly:
            self.con = sqlite3.connect(_ro_uri(self.path), uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(str(self.path))
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.execute("PRAGMA busy_timeout = 30000")      # another computer may be writing
        # keep read pages between transactions: SQLite re-reads them only when the file was
        # changed, so reloading the table does not fetch the whole file over the network again
        self.con.execute("PRAGMA cache_size = -131072")       # 128 MB
        if self.readonly:
            return
        if self.network:
            mode = self.con.execute("PRAGMA journal_mode").fetchone()[0]
            if str(mode).lower() == "wal":
                self.con.execute("PRAGMA journal_mode = DELETE")
            self.con.execute("PRAGMA synchronous = FULL")
        self.migration_note = ""
        with self.lock:
            missing = [(t, c, typ) for t, c, typ in _ADDED
                       if c not in {r[1] for r in self.con.execute(f"PRAGMA table_info({t})")}]
            if missing and self._has_samples():
                # database of an older program version: copy it before the layout changes
                try:
                    self.migration_note = f"backup before adding columns: {self._backup_before_migration()}"
                except Exception as exc:
                    missing = []
                    self.migration_note = f"columns not added, backup failed: {exc}"
            backed_up = bool(missing)
            self.con.executescript(SCHEMA)
            for table, col, typ in _ADDED:
                if col in {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}:
                    continue
                if not backed_up and self._has_samples():
                    continue                              # backup failed: leave the layout as it is
                self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
            ver = self.con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            ver = int(ver[0]) if ver and str(ver[0]).isdigit() else 1
            if ver < SCHEMA_VERSION:
                self.con.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)",
                                 (str(SCHEMA_VERSION),))
            self.con.commit()
        if ver > SCHEMA_VERSION:
            self.readonly = True
            self.readonly_reason = ("The database was written by a newer version of the program. "
                                    "Update the program to save into it.")

    def _has_samples(self) -> bool:
        try:
            return self.con.execute("SELECT 1 FROM samples LIMIT 1").fetchone() is not None
        except sqlite3.OperationalError:          # new, empty file
            return False

    def _backup_before_migration(self) -> Path:
        """Copy to <folder of the database>/backups/<name>_before-columns_<time>.sqlite
        (not removed by the daily backup rotation)."""
        target = self.path.parent / "backups" / f"{self.path.stem}_before-columns_{datetime.now():%Y-%m-%d_%H%M%S}.sqlite"
        self.copy_to(target)
        return target

    def sample_columns(self) -> set[str]:
        return {r[1] for r in self.con.execute("PRAGMA table_info(samples)")}

    def close(self):
        self.con.close()

    def reopen(self) -> "Database":
        """A new connection to the same file (sqlite connections belong to one thread)."""
        return Database(self.path, readonly=self.readonly, reason=self.readonly_reason)

    def data_version(self) -> int:
        """Changes whenever *another* connection (another computer, a background thread)
        has committed a change since the last call; cheap enough to poll."""
        return int(self.con.execute("PRAGMA data_version").fetchone()[0])

    def check(self) -> str:
        """'ok' or the problems SQLite finds in the file."""
        return "; ".join(r[0] for r in self.con.execute("PRAGMA quick_check"))

    def counts(self) -> dict:
        return {t: self.con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("samples", "sample_params", "measurements", "results", "curves", "files")}

    def copy_to(self, path):
        """Consistent copy of the whole database (works while it is open)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        dst = sqlite3.connect(str(path))
        try:
            self.con.backup(dst)
        finally:
            dst.close()

    # ----------------------------------------------------------------- meta
    def get_meta(self, key, default=None):
        r = self.con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r[0] if r else default

    @_writes
    def set_meta(self, key, value):
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, str(value)))

    # -------------------------------------------------------------- samples
    def sample_names(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT name FROM samples ORDER BY name")]

    def get_sample(self, name: str) -> dict | None:
        r = self.con.execute("SELECT * FROM samples WHERE name = ?", (name,)).fetchone()
        return dict(r) if r else None

    def ensure_sample(self, name: str, sample_type: str | None = None, **fields) -> int:
        """Return the id of sample ``name``, creating it if necessary."""
        name = name.strip()
        if not name:
            raise ValueError("Sample name is empty")
        s = self.get_sample(name)
        if s is not None:
            return s["id"]
        return self._insert_sample(name, sample_type, **fields)

    @_writes
    def _insert_sample(self, name, sample_type=None, **fields) -> int:
        s = self.get_sample(name)           # created by someone else meanwhile
        if s is not None:
            return s["id"]
        now = _now()
        cols = {"name": name, "sample_type": sample_type or "thin film", "created": now, "updated": now,
                "updated_by": user_tag()}
        have = self.sample_columns()
        cols.update({k: v for k, v in fields.items() if k in SAMPLE_FIELDS + ["elab_kind", "elab_id",
                                                                             "elab_modified"] and k in have})
        with self._tx():
            cur = self.con.execute(
                f"INSERT INTO samples ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                list(cols.values()))
        return cur.lastrowid

    @_writes
    def update_sample(self, name: str, expected_updated: str | None = None, **fields):
        """Change fields of a sample. With ``expected_updated`` (its 'updated' time when it was
        read) a :class:`ConflictError` is raised if someone else changed it in between."""
        allowed = set(SAMPLE_FIELDS + ["elab_kind", "elab_id", "elab_modified"]) & self.sample_columns()
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        if expected_updated is not None:
            self._check_unchanged(name, expected_updated)
        fields["updated"] = _now()
        fields["updated_by"] = user_tag()
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.con:
            self.con.execute(f"UPDATE samples SET {sets} WHERE name = ?", [*fields.values(), name])

    def _check_unchanged(self, name, expected_updated):
        s = self.get_sample(name)
        if s is None:
            raise ConflictError(f"Sample {name} was renamed or deleted by someone else meanwhile.")
        if s["updated"] != expected_updated:
            raise ConflictError(f"Sample {name} was changed by {s.get('updated_by') or 'someone else'} "
                                f"at {s['updated']} while you were editing it.")

    def _touch(self, sid):
        self.con.execute("UPDATE samples SET updated = ?, updated_by = ? WHERE id = ?", (_now(), user_tag(), sid))

    @_writes
    def rename_sample(self, old: str, new: str):
        """Rename, or merge into ``new`` if that sample already exists."""
        new = new.strip()
        src, dst = self.get_sample(old), self.get_sample(new)
        if src is None or not new or old == new:
            return
        with self.con:
            if dst is None or dst["id"] == src["id"]:
                self.con.execute("UPDATE samples SET name = ?, updated = ?, updated_by = ? WHERE id = ?",
                                 (new, _now(), user_tag(), src["id"]))
            else:
                self.con.execute("UPDATE measurements SET sample_id = ? WHERE sample_id = ?",
                                 (dst["id"], src["id"]))
                self.con.execute("INSERT OR IGNORE INTO sample_params SELECT ?, key, value, num, unit, source "
                                 "FROM sample_params WHERE sample_id = ?", (dst["id"], src["id"]))
                self.con.execute("DELETE FROM samples WHERE id = ?", (src["id"],))

    @_writes
    def delete_sample(self, name: str):
        with self.con:
            self.con.execute("DELETE FROM samples WHERE name = ?", (name,))

    def samples_frame(self) -> pd.DataFrame:
        """One row per sample with its parameters as extra columns."""
        df = pd.read_sql_query("SELECT * FROM samples ORDER BY name", self.con)
        par = _fill_num(pd.read_sql_query("SELECT sample_id, key, value, num FROM sample_params", self.con))
        if len(par):
            par["v"] = par["num"].where(par["num"].notna(), par["value"])
            wide = par.pivot_table(index="sample_id", columns="key", values="v", aggfunc="first")
            df = df.merge(wide, left_on="id", right_index=True, how="left")
        return df

    # ----------------------------------------------------------- parameters
    @_writes
    def set_params(self, sample: str, params: dict, source: str = "manual", units: dict | None = None,
                   replace_source: bool = False):
        """Store key/value parameters of a sample. ``replace_source`` first removes
        all parameters of this source (used by the elabFTW sync)."""
        sid = self.ensure_sample(sample)
        units = units or {}
        with self.con:
            if replace_source:
                self.con.execute("DELETE FROM sample_params WHERE sample_id = ? AND source = ?",
                                 (sid, source))
            for k, v in params.items():
                if v is None or str(v).strip() == "":
                    self.con.execute("DELETE FROM sample_params WHERE sample_id = ? AND key = ?", (sid, k))
                    continue
                self.con.execute("INSERT OR REPLACE INTO sample_params VALUES (?, ?, ?, ?, ?, ?)",
                                 (sid, k, str(v), _num(v), units.get(k, ""), source))
            self._touch(sid)

    def get_params(self, sample: str) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT p.key, p.value, p.unit, p.source FROM sample_params p JOIN samples s ON s.id = p.sample_id "
            "WHERE s.name = ? ORDER BY p.key", self.con, params=(sample,))

    @contextlib.contextmanager
    def batch(self):
        """Several writes as one step (lock and commit once, all or nothing); matters on a network drive."""
        if self.readonly or self._batch:
            yield
            return
        with self.lock:
            self._batch = True
            try:
                with self.con:
                    yield
            finally:
                self._batch = False

    def _tx(self):
        return contextlib.nullcontext() if self._batch else self.con

    # --------------------------------------------------------- measurements
    @_writes
    def save_measurement(self, m: Measurement, replace: bool = False) -> int:
        """Insert a measurement. With ``replace`` an earlier entry with the same sample,
        technique, raw file and label is overwritten (re-analysis of the same file)."""
        sid = self.ensure_sample(m.sample, m.sample_type)
        keep_files = []
        with self._tx():
            if replace:
                keep_files = self.con.execute(
                    "SELECT f.role, f.path FROM files f JOIN measurements m ON m.id = f.measurement_id "
                    "WHERE m.sample_id = ? AND m.technique = ? AND IFNULL(m.raw_path, '') = ? AND "
                    "IFNULL(m.label, '') = ?", (sid, m.technique, m.raw_path or "", m.label or "")).fetchall()
                self.con.execute(
                    "DELETE FROM measurements WHERE sample_id = ? AND technique = ? AND "
                    "IFNULL(raw_path, '') = ? AND IFNULL(label, '') = ?",
                    (sid, m.technique, m.raw_path or "", m.label or ""))
            cur = self.con.execute(
                "INSERT INTO measurements (sample_id, technique, raw_path, label, measured_at, saved_at, "
                "settings, notes, saved_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, m.technique, m.raw_path, m.label, m.measured_at, m.saved_at or _now(),
                 json.dumps(m.settings, default=str), m.notes, m.saved_by or user_tag()))
            mid = cur.lastrowid
            for r in m.results:
                num = _num(r.value)
                txt = None if num is not None or r.value is None else str(r.value)
                self.con.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 (mid, r.key, r.label or "", num, txt, _num(r.error), r.unit))
            for c in m.curves:
                self.con.execute("INSERT OR REPLACE INTO curves VALUES (?, ?, ?, ?, ?)",
                                 (mid, c.name, c.x_label, c.y_label, _pack(c.x, c.y, c.single)))
            # same transaction: a second commit costs as much as the first on a network drive
            self._insert_files(mid, [tuple(f) for f in keep_files] + list(m.files))
        return mid

    def _insert_files(self, mid: int, files):
        for role, path in files:
            if path:
                p = str(path) if str(path).startswith(("http://", "https://")) else str(Path(path))
                self.con.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)",
                                 (int(mid), p, role, _now()))

    @_writes
    def add_files(self, mid: int, files):
        """Attach evaluated / exported files: iterable of (role, path)."""
        with self.con:
            self._insert_files(mid, files)

    def files(self, mid: int) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.con.execute(
            "SELECT role, path FROM files WHERE measurement_id = ? ORDER BY added", (int(mid),))]

    def find_measurement(self, sample: str, technique: str, raw_path: str | None, label: str = ""):
        r = self.con.execute(
            "SELECT m.id FROM measurements m JOIN samples s ON s.id = m.sample_id WHERE s.name = ? AND "
            "m.technique = ? AND IFNULL(m.raw_path, '') = ? AND IFNULL(m.label, '') = ?",
            (sample, technique, raw_path or "", label or "")).fetchone()
        return r[0] if r else None

    @_writes
    def delete_measurement(self, mid: int):
        with self.con:
            self.con.execute("DELETE FROM measurements WHERE id = ?", (int(mid),))

    @_writes
    def relink_measurement(self, mid: int, raw_path: str, sample: str):
        """Give an entry the path the raw file was opened from now and, if it was saved for another
        sample, that sample (its lab book links stay behind: they lead to the other sample)."""
        with self._tx():
            sid = self.ensure_sample(sample)
            old = self.con.execute("SELECT sample_id FROM measurements WHERE id = ?", (int(mid),)).fetchone()
            if old is not None and old[0] != sid:
                self.con.execute("DELETE FROM files WHERE measurement_id = ? AND role LIKE 'elabFTW%'", (int(mid),))
            self.con.execute("UPDATE measurements SET sample_id = ?, raw_path = ? WHERE id = ?",
                             (sid, raw_path, int(mid)))

    @_writes
    def set_measurement_sample(self, mid: int, sample: str):
        sid = self.ensure_sample(sample)
        with self.con:
            self.con.execute("UPDATE measurements SET sample_id = ? WHERE id = ?", (sid, int(mid)))

    def measurement(self, mid: int) -> dict:
        r = self.con.execute("SELECT m.*, s.name AS sample FROM measurements m JOIN samples s "
                             "ON s.id = m.sample_id WHERE m.id = ?", (int(mid),)).fetchone()
        if r is None:
            raise KeyError(mid)
        d = dict(r)
        d["settings"] = json.loads(d["settings"] or "{}")
        d["results"] = pd.read_sql_query("SELECT key, label, value, text, error, unit FROM results "
                                         "WHERE measurement_id = ?", self.con, params=(int(mid),))
        return d

    def curve_names(self, mid: int) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT name FROM curves WHERE measurement_id = ?", (int(mid),))]

    def curves(self, mid: int) -> list[Curve]:
        out = []
        for r in self.con.execute("SELECT name, x_label, y_label, data FROM curves WHERE measurement_id = ?",
                                  (int(mid),)):
            x, y = _unpack(r["data"])
            out.append(Curve(r["name"], x, y, r["x_label"], r["y_label"]))
        return out

    # ------------------------------------------------------------ flat view
    def table(self, with_params: bool = True, all_samples: bool = False) -> pd.DataFrame:
        """One row per measurement: base columns, then the main results
        (``'<technique> <key> (unit)'``, e.g. ``XRD c mean (Å)``), the detail results
        (``'<technique> <key> [<label>] (unit)'``) and the sample parameters (``syn: ...``).

        ``df.attrs`` holds the column groups: ``main``, ``detail``, ``syn_key``, ``syn``.
        ``all_samples``: also one row (``id`` empty) for every sample without measurements,
        e.g. synthesized samples from the lab book.
        """
        have = self.sample_columns()
        char = ", ".join(f"s.{c}" if c in have else f"NULL AS {c}" for c in CHAR_FIELDS)
        base = pd.read_sql_query(
            "SELECT m.id, s.name AS sample, s.sample_type, m.technique, m.label, m.measured_at, m.saved_at, "
            f"s.material, s.substrate, s.orientation, s.thickness_nm, {char}, NULL AS \"{MISMATCH_COLUMN}\", "
            "m.raw_path, s.id AS sample_id FROM samples s "
            + ("LEFT JOIN" if all_samples else "JOIN") + " measurements m ON s.id = m.sample_id ORDER BY m.saved_at",
            self.con)
        base = fill_structure_defaults(base)
        res = pd.read_sql_query("SELECT r.measurement_id, m.technique, r.key, r.label, r.value, r.text, r.unit "
                                "FROM results r JOIN measurements m ON m.id = r.measurement_id", self.con)
        main_cols, detail_cols = [], []
        if len(res):
            res["unit"] = res["unit"].fillna("")
            res["label"] = res["label"].fillna("")
            res["rank"] = [cols.main_rank(t, k, lab) for t, k, lab in zip(res["technique"], res["key"], res["label"])]
            res["main"] = res["rank"].notna()
            # single reflections ('phase (h k l)') are details when the measurement also has the
            # value averaged over the reflections ('phase')
            has_mean = set(zip(res["measurement_id"], res["key"], res["label"]))
            per_peak = [m and "(" in lab and (mid, k, lab.split(" (")[0]) in has_mean
                        for m, lab, mid, k in zip(res["main"], res["label"], res["measurement_id"], res["key"])]
            res.loc[per_peak, "main"] = False
            res.loc[per_peak, "rank"] = None
            # the phase / reflection label of main values is only kept if a measurement has several
            nlab = res[res["main"] & (res["label"] != "")].groupby("measurement_id")["label"].nunique()
            res["col"] = [cols.column_name(t, k, lab, u, m, nlab.get(mid, 0) > 1)
                          for t, k, lab, u, m, mid in zip(res["technique"], res["key"], res["label"],
                                                          res["unit"], res["main"], res["measurement_id"])]
            res["v"] = res["value"].astype(object).where(res["value"].notna(), res["text"])
            wide = res.pivot_table(index="measurement_id", columns="col", values="v", aggfunc="first")
            order = res.drop_duplicates("col").copy()
            order["t"] = [cols.TECH_ORDER.index(t) if t in cols.TECH_ORDER else 99 for t in order["technique"]]
            m = order[order["main"]].sort_values(["t", "rank", "col"])
            main_cols = list(m["col"])
            detail_cols = sorted(order.loc[~order["main"], "col"], key=str.lower)
            base = base.merge(wide[main_cols + detail_cols], left_on="id", right_index=True, how="left")
        syn_key, syn = [], []
        if with_params:
            par = _fill_num(pd.read_sql_query("SELECT sample_id, key, value, num, unit FROM sample_params", self.con))
            if len(par):
                par["v"] = par["num"].astype(object).where(par["num"].notna(), par["value"])
                units = par[par["unit"].fillna("") != ""].groupby("key")["unit"].agg(lambda s: s.mode().iloc[0])
                par["col"] = [cols.syn_column(k, units.get(k, "")) for k in par["key"]]
                wide = par.pivot_table(index="sample_id", columns="col", values="v", aggfunc="first")
                syn_key = [cols.syn_column(k, units.get(k, "")) for k in cols.KEY_SYNTHESIS]
                syn_key = [c for c in syn_key if c in wide.columns]
                syn = sorted([c for c in wide.columns if c not in syn_key], key=str.lower)
                base = base.merge(wide[syn_key + syn], left_on="sample_id", right_index=True, how="left")
        nf = pd.read_sql_query("SELECT measurement_id, COUNT(*) AS n FROM files GROUP BY measurement_id", self.con)
        base.insert(len(BASE_COLUMNS) - 1, "files", base["id"].map(dict(zip(nf["measurement_id"], nf["n"])))
                    .fillna(0).astype(int))
        base = base.drop(columns="sample_id")
        for c in base.columns[len(BASE_COLUMNS):]:
            conv = pd.to_numeric(base[c], errors="coerce")
            text = base[c][conv.isna() & base[c].notna()]
            if conv.notna().any() and text.astype(str).str.strip().str.lower().isin(_NO_VALUE).all() or not len(text):
                base[c] = conv
        base.attrs.update(main=main_cols, detail=detail_cols, syn_key=syn_key, syn=syn)
        return base


def fill_structure_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Empty characterization fields from the materials database (by material), and the
    lattice mismatch to the substrate. Values typed in for a sample are kept."""
    from evalprog.materials.structure import lattice_mismatch, structure_info
    if df.empty or "material" not in df.columns:
        return df
    df = df.copy()
    keys = df[["material", "substrate", "orientation"]].astype(object).where(
        df[["material", "substrate", "orientation"]].notna(), None)
    info = {m: structure_info(m) for m in keys["material"].unique()}
    for c in CHAR_FIELDS:
        if c not in df.columns:
            continue
        default = keys["material"].map(lambda m: info.get(m, {}).get(c))
        if c in CHAR_TYPES:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(pd.to_numeric(default, errors="coerce"))
        else:
            df[c] = df[c].astype(object).where(df[c].notna() & (df[c].astype(str) != ""), default)
    if MISMATCH_COLUMN in df.columns:
        trip = list(dict.fromkeys(zip(keys["material"], keys["substrate"], keys["orientation"])))
        mm = {t: lattice_mismatch(*t) for t in trip}
        df[MISMATCH_COLUMN] = pd.to_numeric(pd.Series([mm[t] for t in zip(keys["material"], keys["substrate"],
                                                                          keys["orientation"])],
                                                      index=df.index, dtype=object), errors="coerce")
    return df


_DB: Database | None = None


def get_db(path: str | Path | None = None) -> Database:
    """Shared database instance (re-opened when ``path`` changes)."""
    global _DB
    if path is not None and _DB is not None and Path(path) != _DB.path:
        _DB.close()
        _DB = None
    if _DB is None:
        _DB = Database(path)
    return _DB
