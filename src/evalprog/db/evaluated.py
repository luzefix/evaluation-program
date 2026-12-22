"""Saved evaluations: analysis steps, evaluated curves and their use in the Comparison.

*Save to database* stores next to the results and curves of a measurement **how** they were made:
the analysis steps in order, each with its parameters, and for every curve what it is (quantity,
section of the file, fit of which curve). All of it is one entry ``_evaluation`` in the settings of
the measurement::

    {"version": 1,
     "steps":  [{"step": "resistivity", "params": {"t_nm": 20.0, ...}}, ...],
     "curves": {"<curve name>": {"kind": ..., "part": ..., "main": true, "steps": [...]}, ...}}

The steps of a curve are what was done to its data (subtractions, conversion with the geometry,
branch ...); two curves are comparable if these agree. The steps of the measurement are the
evaluations made with the curves (fits, transition temperatures ...).

The table layout of the database is unchanged. Entries saved by older versions have no
``_evaluation``; they stay readable and count as 'saved without steps'. No Qt in this module.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

KEY = "_evaluation"
VERSION = 1
_DERIVED = re.compile(r"_(dev\d+(?:_[a-z]+)?|part\d+)$", re.I)      # see core.harmonics.real_path


# ------------------------------------------------------------------ steps
def _plain(v):
    """JSON types only (numpy numbers, tuples, paths ... converted; NaN -> None)."""
    if v is None or isinstance(v, (bool, str, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    if hasattr(v, "tolist"):
        return _plain(v.tolist())
    return str(v)


def step(name: str, **params) -> dict:
    """One analysis step; empty parameters are left out."""
    p = {k: _plain(v) for k, v in params.items()}
    return {"step": name, "params": {k: v for k, v in p.items() if v is not None and v != "" and v != [] and v != {}}}


def _value_text(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.5g}"
    if isinstance(v, list):
        return "[" + ", ".join(_value_text(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_value_text(x)}" for k, x in v.items()) + "}"
    return str(v)


def step_text(s: dict) -> str:
    p = ", ".join(f"{k} = {_value_text(v)}" for k, v in (s.get("params") or {}).items())
    return s.get("step", "?") + (f" ({p})" if p else "")


def steps_text(steps, sep: str = " → ") -> str:
    return sep.join(step_text(s) for s in steps or [])


def step_names(steps) -> tuple:
    """Kinds of processing without the values: two curves are comparable if these agree."""
    return tuple(s.get("step", "?") for s in steps or [])


# ------------------------------------------------------------------ writing
_CURVE_FIELDS = ("kind", "part", "main", "fit_of", "axes", "params", "steps")


def record(m) -> dict:
    """The ``_evaluation`` entry of a :class:`~evalprog.db.store.Measurement`."""
    curves = {}
    for c in m.curves:
        curves[c.name] = {f: _plain(getattr(c, f)) for f in _CURVE_FIELDS if getattr(c, f)}
    if curves and not any(d.get("main") for d in curves.values()):
        first = next((n for n, d in curves.items() if not d.get("fit_of")), next(iter(curves)))
        curves[first]["main"] = True
    return {"version": VERSION, "steps": _plain(m.steps), "curves": curves}


def attach(m):
    """Puts steps and curve descriptions into the settings of ``m`` (call right before saving)."""
    m.settings = dict(m.settings or {}, **{KEY: record(m)})
    return m


# ------------------------------------------------------------------ reading
@dataclass
class Entry:
    """A saved measurement without its data."""

    id: int
    sample: str
    technique: str
    raw_path: str
    label: str
    saved_at: str
    evaluation: dict | None = None        # None: saved by an older version, no steps
    files: tuple = ()                     # further raw files evaluated together with raw_path (noise)

    @property
    def key(self) -> tuple:
        """Identifies one save (row ids are used again after overwriting)."""
        return self.id, self.saved_at

    @property
    def steps(self) -> list:
        return (self.evaluation or {}).get("steps") or []

    @property
    def curves(self) -> dict:
        return (self.evaluation or {}).get("curves") or {}

    def all_steps(self) -> list:
        """What was done to the evaluated curves, then the evaluations; each text once."""
        ss = [s for d in self.curves.values() if d.get("main") for s in d.get("steps") or []] + self.steps
        return list({step_text(s): s for s in ss}.values())

    @property
    def when(self) -> str:
        return str(self.saved_at or "")[:16].replace("T", " ")

    def mains(self) -> list:
        """(curve name, section of the file) of the evaluated curves."""
        return [(n, d.get("part", "")) for n, d in self.curves.items() if d.get("main")]

    def kinds(self) -> list:
        return list(dict.fromkeys(d.get("kind") or n for n, d in self.curves.items() if not d.get("fit_of")))


def entries(db, techniques) -> list[Entry]:
    """All saved measurements of ``techniques``, oldest first."""
    techniques = list(dict.fromkeys(techniques))
    if not techniques:
        return []
    out = []
    for r in db.con.execute(
            "SELECT m.id, s.name AS sample, m.technique, m.raw_path, m.label, m.saved_at, m.settings "
            "FROM measurements m JOIN samples s ON s.id = m.sample_id "
            f"WHERE m.technique IN ({', '.join('?' * len(techniques))}) ORDER BY m.saved_at, m.id", techniques):
        ev, files = None, ()
        if r["settings"] and (f'"{KEY}"' in r["settings"] or '"files"' in r["settings"]):
            try:
                st = json.loads(r["settings"])
                ev, files = st.get(KEY), st.get("files")
            except (ValueError, AttributeError):
                ev, files = None, ()
            files = tuple(f for f in files if isinstance(f, str)) \
                if isinstance(files, list) and r["technique"] == "Noise" else ()   # elsewhere: all loaded files
        out.append(Entry(r["id"], r["sample"], r["technique"], r["raw_path"] or "", r["label"] or "",
                         r["saved_at"] or "", ev if isinstance(ev, dict) else None, files))
    return out


def norm_path(p) -> str:
    """Comparable form of a raw file path (no access to the drive)."""
    return os.path.normcase(os.path.abspath(str(p))) if p else ""


def file_of(raw: str) -> str:
    """Normalised path of the file behind a saved ``raw_path``: one lock-in ('<file>_DEV123_xx.h5'),
    one section ('<file>_part2.dat') or one group of a file ('<file>.h5:run1')."""
    n = norm_path(raw)
    if n.find(":", 2) > 0:                           # IV: '<file>.h5:<group>' (2: skip 'C:')
        n = n[:n.find(":", 2)]
    root, ext = os.path.splitext(n)
    return _DERIVED.sub("", root) + ext


class Index:
    """Saved measurements by raw file; the newest one of a file and label counts."""

    def __init__(self, items: list[Entry]):
        self.items = items
        self.by_raw: dict[str, list[Entry]] = {}
        self.by_file: dict[str, list[Entry]] = {}
        for e in items:
            if e.raw_path:
                self.by_raw.setdefault(norm_path(e.raw_path), []).append(e)
                for n in {file_of(e.raw_path)} | {norm_path(p) for p in e.files}:
                    self.by_file.setdefault(n, []).append(e)

    def find(self, raw_path, label: str | None = None) -> list[Entry]:
        """Entries of a file (``label`` None: of all its curves), oldest first."""
        n = norm_path(raw_path)
        if label is None:
            return self.by_file.get(n) or self.by_raw.get(n) or []
        return [e for e in self.by_raw.get(n, []) if e.label == label]

    def newest(self, raw_path, label: str | None = None) -> Entry | None:
        es = self.find(raw_path, label)
        return es[-1] if es else None


# ------------------------------------------------------------------ is the evaluation still the saved one?
def _same_value(a, b, rel: float) -> bool:
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=rel, abs_tol=0.0) or a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_value(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k], rel) for k in a)
    return a == b


def _result_map(rows) -> dict:
    """(key, label) -> value of (key, label, value, text) rows as the database stores them."""
    return {(k, lab or ""): (t if v is None else v) for k, lab, v, t in rows if not (v is None and t is None)}


def results_of(m) -> dict:
    from .store import _num
    rows = []
    for r in m.results:
        n = _num(r.value)
        rows.append((r.key, r.label, n, None if n is not None or r.value is None else str(r.value)))
    return _result_map(rows)


def saved_results(db, mid: int) -> dict:
    return _result_map([(r["key"], r["label"], _plain(r["value"]), r["text"]) for r in db.con.execute(
        "SELECT key, label, value, text FROM results WHERE measurement_id = ?", (int(mid),))])


def unchanged(entry: Entry, results: dict, m) -> bool:
    """Is the evaluation ``m`` (steps and results) still the saved one?"""
    if entry.evaluation is None:
        return True                    # nothing to compare with
    now = json.loads(json.dumps(record(m), default=str))
    if not _same_value(entry.steps, now["steps"], 1e-6):
        return False
    a = {n: d.get("steps") or [] for n, d in entry.curves.items()}
    b = {n: d.get("steps") or [] for n, d in now["curves"].items()}
    return _same_value(a, b, 1e-6) and _same_value(results, results_of(m), 1e-3)


# ------------------------------------------------------------------ comparison
@dataclass
class Processing:
    """Which curves of a comparison went through which steps."""

    groups: dict = field(default_factory=dict)       # step names -> curve names

    def add(self, name: str, steps):
        self.groups.setdefault(step_names(steps), []).append(name)

    def warning(self) -> str:
        """'' if every curve went through the same kinds of steps, else what differs."""
        if len(self.groups) < 2:
            return ""
        common = set.intersection(*(set(g) for g in self.groups))
        txt = []
        for g, names in self.groups.items():
            extra = [s for s in g if s not in common]
            who = names[0] if len(names) == 1 else f"{len(names)} curves ({names[0]}, …)"
            txt.append(f"{who}: {', '.join(extra) if extra else 'without ' + ', '.join(self._others(common, g))}")
        return "differently processed curves – " + "; ".join(txt)

    def _others(self, common, g) -> list:
        return list(dict.fromkeys(s for h in self.groups for s in h if s not in common and s not in g)) or ["-"]
