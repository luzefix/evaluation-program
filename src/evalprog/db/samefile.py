"""Earlier entries of the same raw file that was opened from another path (USB stick, network
drive, local copy), or that was saved for another sample.

An entry belongs to the same file if technique, label and file name agree and

* the normalised path is the same, or
* the content is the same (the old path or the copy on the chair drive can still be read), or
* the old file cannot be reached any more, and the file name holds the start time of the
  measurement (``20261215_233843_…``) or both have the same measurement time.

A file of the same name with other content is a different measurement."""
from __future__ import annotations

import filecmp
import os
import re
from pathlib import Path

from .evaluated import norm_path

_STAMP = re.compile(r"(?<!\d)20\d{6}[_-]\d{6}(?!\d)")


def _name(raw) -> str:
    return re.split(r"[\\/]", str(raw or ""))[-1].lower()


def _disk(raw) -> Path | None:
    """The file on the disk behind a saved path (also '<file>_DEV123_xx.h5', '<file>.h5:run1')."""
    from evalprog.core.harmonics import real_path
    s = str(raw)
    i = s.find(":", 2)
    p = real_path(s[:i] if i > 0 else s)
    try:
        return p if p.is_file() else None
    except OSError:
        return None


def _same_content(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def is_same(db, m, row) -> bool:
    """Is ``row`` (see :func:`earlier`) an entry of the raw file of the measurement ``m``?"""
    if norm_path(row["raw_path"]) == norm_path(m.raw_path):
        return True
    new = _disk(m.raw_path)
    old = _disk(row["raw_path"])
    if old is None:
        stem = Path(_name(row["raw_path"])).stem
        for role, path in db.files(row["id"]):
            c = Path(path)
            # the name of the copy is the one of the file, without '_DEV123_xx' of a single lock-in
            if role == "raw data copy" and c.is_file() and stem.startswith(c.stem.lower()):
                old = c
                break
    if new is not None and old is not None:
        return _same_content(new, old)
    return bool(_STAMP.search(_name(m.raw_path))
                or (m.measured_at and str(m.measured_at) == str(row["measured_at"] or "")))


def earlier(db, ms) -> list[tuple]:
    """``(m, entry id, sample of the entry)`` for the measurements that have no entry with their own
    sample and path yet, but one of the same file with another path or another sample. An entry of
    the same sample is preferred, then the newest."""
    ms = [m for m in ms if m.raw_path]
    techs = list(dict.fromkeys(m.technique for m in ms))
    if not techs:
        return []
    rows = db.con.execute(
        "SELECT m.id, s.name AS sample, m.technique, m.raw_path, m.label, m.measured_at FROM measurements m "
        "JOIN samples s ON s.id = m.sample_id WHERE IFNULL(m.raw_path, '') <> '' AND "
        f"m.technique IN ({', '.join('?' * len(techs))}) ORDER BY m.saved_at DESC, m.id DESC", techs).fetchall()
    by_key: dict[tuple, list] = {}
    for r in rows:
        by_key.setdefault((r["technique"], r["label"] or "", _name(r["raw_path"])), []).append(r)
    current = {(m.technique, m.label or "", norm_path(m.raw_path)) for m in ms}
    out, taken = [], set()
    for m in ms:
        key = (m.technique, m.label or "")
        rs = by_key.get((*key, _name(m.raw_path)), [])
        own = [r for r in rs if r["sample"].lower() == m.sample.lower()]
        if any(r["raw_path"] == m.raw_path for r in own):
            continue
        for r in own + [r for r in rs if r not in own]:
            here = norm_path(r["raw_path"])
            # a second file of that name loaded in the same tab has its own entry
            if r["id"] in taken or (here != norm_path(m.raw_path) and (*key, here) in current):
                continue
            if is_same(db, m, r):
                out.append((m, r["id"], r["sample"]))
                taken.add(r["id"])
                break
    return out
