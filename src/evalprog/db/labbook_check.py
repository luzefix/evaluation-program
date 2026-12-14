"""Consistency check of a lab book entry against the database (no Qt, no network).

Compares the rows that the program wrote into an entry (their Refs, see ``LABBOOK_STYLE.md`` 5.3) with
the measurements of the sample in the database (which remember the Ref of every export as the file
role 'elabFTW row'). Reports rows nobody knows, rows that vanished from the entry, rows without
figure, evaluations that are newer in the database than in the entry, and empty cells of the
summary table that the database could fill.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from . import labbook, labbook_config as cfg

ROW_ROLE = "elabFTW row"
SLACK = timedelta(minutes=10)      # the database entry is saved right after the export


def row_refs(db, mid: int, entry_id: int | None = None) -> list:
    """Refs of the exports of measurement ``mid`` (only those into entry ``entry_id`` if given)."""
    out = []
    for role, path in db.files(mid):
        if role != ROW_ROLE or "#" not in path:
            continue
        link, ref = path.rsplit("#", 1)
        hit = re.search(r"[?&]id=(\d+)", link)
        if entry_id is None or (hit and int(hit.group(1)) == int(entry_id)):
            out.append(ref)
    return out


def _stamp(ref: str):
    hit = re.search(r"/(\d{8})-(\d{4})-", ref)
    try:
        return datetime.strptime(hit.group(1) + hit.group(2), "%Y%m%d%H%M") if hit else None
    except ValueError:
        return None


def check_entry(db, sample: str, body: str, entry_id: int | None = None) -> list:
    """List of (level, text) findings; level is 'warn' or 'info'. Empty list: all consistent."""
    out = []
    mids = [r[0] for r in db.con.execute(
        "SELECT m.id FROM measurements m JOIN samples s ON s.id = m.sample_id WHERE s.name = ? "
        "ORDER BY m.technique, m.label", (sample,))]
    known = {}                                           # Ref -> measurement dict
    unsent = []
    meas = {}
    for mid in mids:
        m = db.measurement(mid)
        meas[mid] = m
        refs = row_refs(db, mid, entry_id)
        for r in refs:
            known[r] = m
        if not refs:
            unsent.append(f"{m['technique']} {m.get('label') or ''}".strip())
    info = labbook.ref_info(body)
    ours = {r: i for r, i in info.items() if r.startswith("ap/")}
    for ref, i in ours.items():
        if ref not in known:
            out.append(("warn", f"Zeile „{i['title']}“ (Ref {ref}) steht im Eintrag, aber keine Messung der "
                                "Datenbank kennt sie (Messung gelöscht oder ohne Verknüpfung gesendet)."))
        elif not i["figure"]:
            out.append(("warn", f"Zeile „{i['title']}“ (Ref {ref}) hat keine Abbildung."))
    for ref, m in known.items():
        if ref not in info:
            out.append(("warn", f"{m['technique']} {m.get('label') or ''}: Ref {ref} fehlt im Eintrag "
                                "(Zeile von Hand gelöscht?)."))
        else:
            when, saved = _stamp(ref), (m.get("saved_at") or "")[:16]
            try:
                newer = when is not None and saved and datetime.fromisoformat(saved.replace(" ", "T")) > when + SLACK
            except ValueError:
                newer = False
            if newer:
                out.append(("warn", f"{m['technique']} {m.get('label') or ''}: in der Datenbank neuer "
                                    f"({saved}) als die Zeile im Labbook ({when:%Y-%m-%d %H:%M}), "
                                    "Auswertung erneut senden."))
    gaps = labbook.summary_gaps(body)
    if gaps:
        out += [("info", f"Summary-Tabelle: leer sind {', '.join(gaps)}.")]
        rules = cfg.THIN_FILM["summary"]
        have = []
        for m in meas.values():
            for pat, col, *_ in rules.get(m["technique"], []):
                if col in gaps and any(labbook._match(k, pat) for k in m["results"]["key"]):
                    have.append(f"{col} aus {m['technique']} ({pat})")
        if have:
            out.append(("info", "Die Datenbank hätte Werte dafür: " + "; ".join(dict.fromkeys(have)) + "."))
    if unsent:
        out.append(("info", f"{len(unsent)} Messung(en) ohne Labbook-Zeile in diesem Eintrag: "
                            + ", ".join(unsent[:8]) + (" …" if len(unsent) > 8 else "")))
    return out
