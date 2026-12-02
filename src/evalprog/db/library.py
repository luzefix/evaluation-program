"""Sample library of the lab book (eLabFTW), written by the lock-in measurement program.

The library is one entry per user (e.g. "Probenbibliothek Ludwig"). Its first table has the columns
Probe | kontaktiert | Breite (µm) | Länge (µm) | Dicke (nm) | Substrat | Kontaktierung | Orientierung | Notiz.
The complete wiring and crystal orientation of every row are in the *metadata* of the entry (JSON)::

    metadata["lockin_samples"]["<Probe>|<kontaktiert>"] =
        {template, pins, breakout, spacings_um, total_um, bdir, crystal}

with ``crystal = {system, a, b, c, normal, xdir, bplane, rotaxis, note}`` and ``bdir`` = "+z" / "-z" / "x"
(field out of the sample plane or along the sample x / y axis, see ``core.crystal``).

This module only *reads* (current and field direction in crystal coordinates -> ``Orientation``).
"""

from __future__ import annotations

import json
import re

from . import elab

META_KEY = "lockin_samples"
LIBRARY_TITLE = re.compile(r"probenbibliothek|sample library|probenliste", re.I)


def find_libraries(client: elab.Client) -> list:
    """Entries that look like a sample library: list of (kind, id, title), newest id last."""
    out = []
    for kind in ("experiments", "items"):
        for e in client.entities(kind):
            if LIBRARY_TITLE.search(str(e.get("title") or "")):
                out.append((kind, int(e["id"]), str(e.get("title"))))
    return out


def _meta(entity: dict) -> dict:
    m = entity.get("metadata") or {}
    if isinstance(m, str):
        try:
            m = json.loads(m) if m.strip() else {}
        except ValueError:
            m = {}
    return m if isinstance(m, dict) else {}


_COLS = (("contacted", ("kontaktiert", "contacted")), ("wiring_txt", ("kontaktierung", "wiring")),
         ("crystal_txt", ("orientierung", "orientation")), ("name", ("probe", "sample", "name")),
         ("width_um", ("breite", "width")), ("length_um", ("länge", "laenge", "length")),
         ("thickness_nm", ("dicke", "thickness")), ("substrate", ("substrat", "substrate")),
         ("note", ("notiz", "note", "bemerkung", "kommentar")))


def _col(head: str):
    h = head.lower().strip()
    for key, pats in _COLS:
        if any(h.startswith(p) for p in pats):
            return key
    return None


def parse_library(entity: dict) -> list:
    """Rows of the library table with the metadata of each row (``crystal``, ``bdir``, wiring).
    Each row: dict(name, contacted, wiring_txt, crystal_txt, note, crystal, bdir, meta)."""
    p = elab._Tables()
    p.feed(entity.get("body") or "")
    meta = _meta(entity).get(META_KEY) or {}
    for t in p.tables:
        if not t:
            continue
        cols = [_col(c) for c in t[0]]
        if "name" not in cols:
            continue
        rows = []
        for r in t[1:]:
            d = {k: v for k, v in zip(cols, r) if k}
            if not d.get("name"):
                continue
            m = meta.get(f"{d['name'].strip()}|{d.get('contacted', '').strip()}") or {}
            d["meta"] = m
            d["crystal"] = m.get("crystal") or {}
            d["bdir"] = m.get("bdir") or "+z"
            rows.append(d)
        return rows
    return []


def load_library(client: elab.Client, kind: str, eid: int) -> list:
    return parse_library(client.entity(kind, eid))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _contains(filename_norm: str, name_norm: str) -> bool:
    """Sample name in the file name; a name ending in a digit must not continue with a digit
    (CIO1 must not match CIO13)."""
    if not name_norm:
        return False
    pat = re.escape(name_norm) + (r"(?!\d)" if name_norm[-1].isdigit() else "")
    return re.search(pat, filename_norm) is not None


def match_rows(rows: list, filename: str) -> list:
    """Library rows whose sample name occurs in a file name (case-insensitive, longest name wins),
    most recently contacted first."""
    low = _norm(filename)
    hits = [r for r in rows if _contains(low, _norm(r["name"]))]
    if not hits:
        return []
    best = max(len(_norm(r["name"])) for r in hits)
    hits = [r for r in hits if len(_norm(r["name"])) == best]
    return sorted(hits, key=lambda r: r.get("contacted", ""), reverse=True)
