"""New thin-film growths whose substrate and precursors are not subtracted yet: what they would take.

Nothing here writes. :func:`candidates` finds the samples in the database, :func:`review` reads the
growth table of one entry and lists what can be booked and what cannot be read (with the text of
the entry), so that the question in :mod:`evalprog.gui.growth_booking` can show both.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import precursors as P
from . import resources as R

# comment on the lab book entry that keeps the decision with the entry itself (seen by every PC)
MARK = "[evalprog stock]"
MARK_NO = f"{MARK} do not subtract: nothing of this growth is taken from the stock."
MARK_YES = f"{MARK} subtract: substrate and precursors of this growth are taken from the stock."


def entry_mark(client, kind: str, eid: int) -> bool | None:
    """The decision written at the entry (the last comment counts): subtract yes / no, None without."""
    out = None
    for c in sorted(client.get_json(f"{kind}/{int(eid)}/comments") or [], key=lambda c: c.get("id", 0)):
        text = c.get("comment") or ""
        if MARK in text:
            out = "do not subtract" not in text
    return out


def set_entry_mark(client, kind: str, eid: int, subtract: bool):
    """Write the decision as a comment at the entry, unless it says so already."""
    if entry_mark(client, kind, eid) is subtract:
        return
    client._request("POST", f"{kind}/{int(eid)}/comments",
                    json.dumps({"comment": MARK_YES if subtract else MARK_NO}).encode("utf-8"), "application/json")


RE_MASS = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mg)?")


@dataclass
class Candidate:
    sample: str
    date: str
    elab_id: int
    kind: str = "experiments"
    substrate: str = ""          # substrate as the database has it (fallback if the table has none)


@dataclass
class Line:
    slot: str                    # 'Prec1', 'L2 Prec2', 'substrate'
    name: str                    # name in the entry
    item_id: int | None          # stock item; None: not recognised
    amount: float | None         # mg or pieces; None: not readable
    text: str = ""               # text of the entry, shown with a problem
    problems: list[str] = field(default_factory=list)


@dataclass
class Review:
    sample: str
    date: str
    lines: list[Line]
    elab_id: int = 0
    kind: str = "experiments"


def _booked(stock) -> set[str]:
    return {k for it in stock for k in it.booked}


def candidates(db, stock: list[R.StockItem], start: str | None = None) -> list[Candidate]:
    """Samples from elabFTW with growth parameters, dated from the start of booking on (or without
    a date), that have something not booked and not excluded."""
    st = R.load_settings(db)
    skip, done, off = R.substrate_skip(st), _booked(stock), set(st["no_booking"])
    con = db.con
    params: dict[int, dict] = {}
    for r in con.execute("SELECT sample_id, key, value FROM sample_params"):
        params.setdefault(r["sample_id"], {})[r["key"]] = r["value"]
    out = []
    for s in con.execute("SELECT id, name, substrate, elab_id, elab_kind FROM samples WHERE elab_id IS NOT NULL"):
        p = params.get(s["id"]) or {}
        slots = [k for k, v in p.items() if v and (R.RE_PREC.match(k) or re.match(r"^(.* )?Prec\d+ m$", k))]
        slots = {k.removesuffix(" m") for k in slots}
        if p.get("Substrate") or slots:
            slots.add("substrate")
        date = str(p.get("elab: date") or "")[:10]
        if s["name"] in off or (date and date < (start or R.BOOKING_START)):
            continue
        if any(R.booking_key(s["name"], x) not in done | skip for x in slots):
            out.append(Candidate(s["name"], date, int(s["elab_id"]), s["elab_kind"] or "experiments",
                                 str(p.get("Substrate") or s["substrate"] or "")))
    return sorted(out, key=lambda c: (c.date, c.sample))


def _mass(text: str) -> tuple[float | None, str]:
    """(mass in mg, '') or (None, what is wrong) from the text of a precursor cell."""
    if not re.search(r"\bm\b[^:]*:", text):
        return None, "no mass"
    tail = text.rsplit(":", 1)[-1].strip()
    if tail in ("", "mg"):
        return None, "no mass"
    m = RE_MASS.fullmatch(tail)
    if not m or float(m.group(1).replace(",", ".")) <= 0:
        return None, f"mass '{tail}' not readable"
    return float(m.group(1).replace(",", ".")), ""


def review(cand: Candidate, body: str, stock: list[R.StockItem], settings: dict) -> Review:
    """What the growth of one entry takes and is not booked yet."""
    skip, done = R.substrate_skip(settings), _booked(stock)
    alias, by_id = settings["alias"], {s.id: s for s in stock}
    lines = []
    for layer, _mat, cells, has_mat in P._layers(body):
        if not has_mat:
            continue
        for text, _s, _e, inner in cells:
            m = P.RE_PREC_CELL.match(text)
            if not m:
                continue
            slot = f"{layer}Prec{int(m.group(2))}"
            chem, cid, parsed, _ideal = P._parse_cell(text, inner)
            chem = re.split(r"\bm\b[^:]*:", chem)[0].strip()    # an unreadable mass stays in the name
            key = R.booking_key(cand.sample, slot)
            if (not chem and parsed is None) or key in done or key in skip:
                continue
            item = by_id.get(cid) or by_id.get(alias.get(R.alias_key("chem", chem))) or R.match_chemical(chem, stock)
            mass, why = _mass(text)
            problems = [why] if why else []
            if item is None:
                problems.insert(0, f"'{chem}' is not in the stock" if chem else "no chemical given")
            lines.append(Line(slot, chem, item.id if item else None, mass, text, problems))
    key = R.booking_key(cand.sample, "substrate")
    sample_done = any(k == key for k in done)
    if not sample_done and key not in skip:
        sid, title = P.substrate_of(body)
        title = title or cand.substrate
        item = by_id.get(sid) or by_id.get(alias.get(R.alias_key("sub", title)))
        if item is None and title:
            item = R.match_substrate([title], stock)
        problems = [] if item else [f"substrate '{title}' is not in the stock" if title else "no substrate given"]
        lines.append(Line("substrate", title, item.id if item else None, 1.0, title, problems))
    if lines and not cand.date:
        lines[0].problems.append("the entry has no date")
    return Review(cand.sample, cand.date, lines, cand.elab_id, cand.kind)
