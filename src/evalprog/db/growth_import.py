"""Growth data from the header of a PyraMAD ellipsometry file -> lab book (elabFTW).

The deposition PC may have no network, so the file alone carries everything
(:mod:`evalprog.core.ellipsometry.header`). :func:`plan` works on the text of an entry (or of the
template 'MAD Sample') and changes two things only:

* cells of the growth table (material, precursors with masses, solvent volume, deposition volume),
  written and read back by :func:`evalprog.db.precursors.apply_edits`. Filled cells are kept unless
  ``overwrite``; differences are reported;
* an own block 'Synthese (PyraMAD)' below that table with solutions, syringe assignment and layer
  sequence. A second import replaces the block.

:func:`write` does this for a new or an existing entry. Nothing else in the entry is touched.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from evalprog.core.ellipsometry.header import GrowthHeader, HeaderLayer, Precursor
from evalprog.core.growth import material_formula

from . import elab, labbook
from . import labbook_config as lcfg
from . import precursors as P
from . import resources as R
from .naming import guess_sample

HEADING = "Synthese (PyraMAD)"
END_MARK = "PyraMAD-Import"
PREFIX = {"1": "", "2": "L2 ", "3": "L3 ", "cap": "cap "}        # header layer -> prefix in the growth table

_GAP = labbook._GAP
_HEAD_RE = re.compile(rf"<h2[^>]*>{_GAP}{re.escape(HEADING)}{_GAP}</h2>", re.I)
# from the heading to the rule after the stamp line, never across another h2
_BLOCK_RE = re.compile(rf"<h2[^>]*>{_GAP}{re.escape(HEADING)}{_GAP}</h2>(?:(?!<h2\b).)*?{END_MARK}(?:\s|&nbsp;|</[^>]+>)*<hr\s*/?>",
                       re.S | re.I)


def layer_name(key: str) -> str:
    return {"cap": "Cap", "": "?"}.get(key, key)


# ------------------------------------------------------------ chemicals
def _same_words(a: str, b: str) -> bool:
    ta, tb = R.tokens(a), R.tokens(b)
    return bool(ta and tb) and R._covers(ta, tb) and R._covers(tb, ta)


def match_chemical(name: str, chems: list[P.Resource]) -> P.Resource | None:
    """The chemical with this title, else the only one with the same words (oxidation states ignored)."""
    name = re.sub(r"^chemicals\s+-\s+", "", (name or "").strip(), flags=re.I)
    if not name:
        return None
    exact = [c for c in chems if c.title.strip().lower() == name.lower()]
    if exact:
        return exact[0]
    hits = [c for c in chems if _same_words(c.title, name)]
    return hits[0] if len(hits) == 1 else None


def match_all(h: GrowthHeader, chems: list[P.Resource]) -> dict[tuple[str, int], P.Resource | None]:
    """(layer, index of the precursor) -> chemical or None."""
    return {(lay.layer, i): match_chemical(p.name, chems) for lay in h.layers for i, p in enumerate(lay.precursors)}


# ------------------------------------------------------------ own block
def _fmt(v) -> str:
    return "" if v is None else f"{v:.10g}"


def _cell(text) -> str:
    # ':' and '=' would make elab.parse_body read a cell as a growth parameter
    return html.escape(str(text if text is not None else "").replace(":", "\u2236").replace("=", "\uff1d"))


def _table(head: list[str], rows: list[list[str]]) -> str:
    """``rows``: ready HTML cells. No head may start with 'Material' or 'Capping' (layer rows for parse_body)."""
    out = ['<table border="1" style="border-collapse: collapse;"><tbody>',
           "<tr>" + "".join(f"<td><strong>{_cell(h)}</strong></td>" for h in head) + "</tr>"]
    out += ["<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows]
    return "\n".join(out) + "\n</tbody></table>"


def _precursor_text(p: Precursor) -> str:
    t = p.name + (f", {_fmt(p.mass_mg)} mg" if p.mass_mg is not None else ", Einwaage fehlt")
    return _cell(t + (f" (Lot {p.lot})" if p.lot else ""))


def block_html(h: GrowthHeader, source: str = "", now: datetime | None = None) -> str:
    esc = html.escape
    out = [f"<h2>{HEADING}</h2>"]
    line = [f"<strong>{k}:</strong> {esc(v)}" for k, v in
            (("Probe", h.sample), ("Substrat", h.substrate), ("Datum", h.date)) if v]
    if line:
        out.append("<p>" + " · ".join(line) + "</p>")
    if h.layers:
        out.append("<p><strong>Lösungen und Spritzenzuordnung</strong></p>")
        out.append(_table(["Schicht", "Spritze", "Verbindung", "Präkursoren", "Lösungsmittel", "c (mol/l)"], [
            [_cell(layer_name(x.layer)), _cell(x.syringe), _cell(x.material),
             "<br />".join(_precursor_text(p) for p in x.precursors),
             _cell(", ".join(t for t in (x.solvent, f"{_fmt(x.volume_ml)} ml" if x.volume_ml else "") if t)),
             _cell(_fmt(x.conc_mol_l))] for x in h.layers]))
    if any(st.steps for st in h.stacks):
        out.append("<p><strong>Schichtfolge</strong> (geplantes Rezept beim Start der Ellipsometrie, "
                   "kein Protokoll der tatsächlichen Deposition)</p>")
        rows = []
        for st in h.stacks:
            for i, s in enumerate(st.steps):
                rows.append([_cell(x) for x in (
                    f"{st.number} {st.name}".strip() if i == 0 else "", st.repeats if i == 0 else "", i + 1,
                    layer_name(s.layer), s.syringe, s.material, _fmt(s.volume_ul), _fmt(s.speed_sps),
                    _fmt(s.pause_ms / 1000 if s.pause_ms is not None else None), s.count)])
        out.append(_table(["Block", "Wiederholungen", "Schritt", "Schicht", "Spritze", "Verbindung", "V (µl)",
                           "Speed (sps)", "Pause (s)", "Anzahl"], rows))
        tot = [f"Schicht {layer_name(x.layer)}: {_fmt(v)} µl" for x in h.layers
               if (v := h.total_volume(x.layer)) is not None]
        if tot:
            out.append("<p>Geplantes Gesamtvolumen: " + esc(", ".join(tot)) + "</p>")
    src = f"Datei: {esc(source)} · " if source else ""
    out.append(f"<p><em>{src}Stand {now or datetime.now():%Y-%m-%d %H:%M}, {labbook.PROGRAM}, {END_MARK}</em></p>")
    out.append("<hr />")
    return "\n".join(out)


def _growth_table_end(body: str) -> int | None:
    """End of the growth table (the one :func:`precursors.growth_table` reads)."""
    for tm, rows in zip(P.RE_TABLE.finditer(body), P._cells(body)):
        if rows and rows[0] and rows[0][0][0].lower() == "parameter" and len(rows) > 1:
            continue
        texts = [c[0] for r in rows for c in r]
        if any(P.RE_PREC_CELL.match(t) or t.lower().startswith("material") for t in texts):
            return tm.end()
    return None


def put_block(body: str, block: str) -> str:
    """Body with the own block replaced, or inserted below the growth table (else below the head block
    'Übersicht', else at the top)."""
    m = _BLOCK_RE.search(body)
    if m:
        return body[:m.start()] + block + body[m.end():]
    if _HEAD_RE.search(body):
        raise RuntimeError(f"The entry has a block '{HEADING}' whose last line ('… {END_MARK}' and the rule below) "
                           "was changed by hand. Delete or rename that block in elabFTW, then import again.")
    at = _growth_table_end(body)
    if at is None:
        ov = labbook._OV_RE.search(body)
        at = ov.end() if ov else 0
    return body[:at] + ("\n" if at else "") + block + "\n" + body[at:]


# ------------------------------------------------------------ growth table
@dataclass
class Plan:
    body: str
    changes: list[str] = field(default_factory=list)     # cells that are written
    notes: list[str] = field(default_factory=list)       # kept / skipped / not found: for the user to check
    links: list[int] = field(default_factory=list)       # chemicals to link
    replaces: bool = False                               # an earlier import block is replaced


def _empty(v) -> bool:
    return v in (None, "")


def _same_material(a: str, b: str) -> bool:
    a, b = str(a).split()[0], str(b).split()[0]
    fa, fb = material_formula(a), material_formula(b)
    return a.lower() == b.lower() or (fa is not None and fa == fb)


def _r(v):
    return None if v is None else round(float(v), 3)     # the cells are written with 3 decimals


class _Layer:
    """Collects the edits of one row of the growth table."""

    def __init__(self, name: str, overwrite: bool, notes: list):
        self.name, self.over, self.notes, self.edits = name, overwrite, notes, []

    def note(self, text: str):
        self.notes.append(f"{self.name}: {text}")

    def value(self, cell: P.Cell, key: str, new, what: str):
        """``new`` if it has to be written into the cell, else None (same, missing or kept)."""
        old = (cell.values or {}).get(key)
        if _empty(new):
            return None
        if _empty(old) or not isinstance(old, (int, float)):
            same = False
        else:
            same = abs(old - new) < 1e-6
        if same:
            return None
        if not _empty(old) and not self.over:
            self.note(f"{what}: lab book has {_fmt(old) if isinstance(old, float) else old}, file has {_fmt(new)} "
                      "(lab book kept)")
            return None
        return new

    def add(self, cell: P.Cell, vals: dict, chem: P.Resource | None = None):
        vals = {k: v for k, v in vals.items() if v is not None}
        if not vals and chem is None:
            return
        if not cell.editable:
            self.note(f"cell '{cell.label or cell.text[:30]}' cannot be edited here (e.g. an 'ideal' mass); "
                      "change it in elabFTW")
            return
        self.edits.append(P.Edit(cell.row, cell.col, cell.text, vals, chem))


def _is_chem(cell: P.Cell, p: Precursor, res: P.Resource | None) -> bool:
    v = cell.values or {}
    if res is not None and v.get("chem_id"):
        return v["chem_id"] == res.id
    return _same_words(v.get("chem") or "", res.title if res else p.name)


def _precursor_edits(L: _Layer, cells: list[P.Cell], lay: HeaderLayer, chems: dict):
    free = list(cells)
    todo = []
    for i, p in enumerate(lay.precursors):              # cells that already hold this chemical
        res = chems.get((lay.layer, i))
        c = next((c for c in free if not _empty(c.values.get("chem")) and _is_chem(c, p, res)), None)
        if c is None:
            todo.append((i, p, res))
            continue
        free.remove(c)
        L.add(c, {"mass": L.value(c, "mass", _r(p.mass_mg), f"{c.label} mass (mg)")})
    for i, p, res in todo:
        c = next((c for c in free if _empty(c.values.get("chem"))), None)
        if c is None and L.over and res is not None:
            c = next(iter(free), None)
        if c is None:
            L.note(f"no free precursor cell for {p.name}"
                   + ("; the filled cells hold other chemicals (kept)" if free else ""))
            continue
        free.remove(c)
        if res is None:
            L.note(f"{c.label}: '{p.name}' is not chosen from the elabFTW chemicals; only the mass is written into "
                   "the cell, the name is in the import block")
        L.add(c, {"mass": L.value(c, "mass", _r(p.mass_mg), f"{c.label} mass (mg)")}, res)
    for p in lay.precursors:
        if p.mass_mg is None:
            L.note(f"{p.name}: no mass in the file")


def _layer_edits(row: list[P.Cell], lay: HeaderLayer, h: GrowthHeader, chems: dict, overwrite: bool, notes: list):
    L = _Layer(f"Layer {layer_name(lay.layer)}", overwrite, notes)
    mat = next((c for c in row if c.kind == "kv" and c.label.lower() == "material"), None)
    old = (mat.values or {}).get("value") if mat is not None else None
    if lay.material:
        if mat is None:
            L.note("the material cell cannot be read; material not written")
        elif _empty(old):
            L.add(mat, {"value": lay.material})
        elif not _same_material(old, lay.material):
            if not overwrite:
                L.note(f"lab book has material '{old}', file has '{lay.material}'. The whole layer is left as it is.")
                return []
            L.add(mat, {"value": lay.material})
    _precursor_edits(L, [c for c in row if c.kind == "prec"], lay, chems)

    sol = next((c for c in row if c.kind == "solvent"), None)
    if lay.volume_ml:
        if sol is None:
            L.note("no solvent cell; volume only in the import block")
        elif lay.solvent and not _same_words(sol.values.get("chem") or "", lay.solvent):
            L.note(f"the solvent in the lab book is {sol.values.get('chem')}, in the file {lay.solvent}. "
                   "Not written; change the solvent in elabFTW")
        else:
            L.add(sol, {"volume": L.value(sol, "volume", _r(lay.volume_ml), "solvent volume (ml)")})

    dep = next((c for c in row if c.kind == "dep"), None)
    vol = h.total_volume(lay.layer)
    if vol:
        if dep is None:
            L.note("no Dep cell; volume only in the import block")
        elif not h.is_contiguous(lay.layer):
            # the thickness estimate (core.growth) takes 'Dep' as the volume of ONE continuous film
            L.note("deposited several times, alternating with other layers: Dep cell not written, "
                   "see the layer sequence in the import block")
        else:
            sps = h.speed(lay.layer)
            if sps is None:
                L.note("steps with different speeds: sps not written into the Dep cell")
            L.add(dep, {"volume": L.value(dep, "volume", _r(vol), "Dep volume (µl)"),
                        "sps": L.value(dep, "sps", _r(sps), "Dep speed (sps)")})
    return L.edits


def plan(body: str, h: GrowthHeader, chems: dict | None = None, overwrite: bool = False,
         source: str = "", now: datetime | None = None) -> Plan:
    """What an import changes in ``body``. ``chems``: result of :func:`match_all`, possibly corrected."""
    body = body or ""
    notes = list(h.warnings)
    rows = {}
    for r in P.growth_table(body):
        if r and any(c.text.lower().startswith("material") for c in r):
            rows.setdefault(r[0].layer, r)
    edits = []
    if not rows:
        notes.append("The entry has no growth table (template 'MAD Sample'); only the import block is written.")
    else:
        for lay in h.layers:
            row = rows.get(PREFIX[lay.layer])
            if row is None:
                notes.append(f"Layer {layer_name(lay.layer)}: no such row in the growth table; only in the import block")
            else:
                edits += _layer_edits(row, lay, h, chems or {}, overwrite, notes)
    if not any(st.steps for st in h.stacks):
        notes.append("The file has no layer sequence (was the deposition file created after the ellipsometry "
                     "was started?).")
    new, changes, links = P.apply_edits(body, edits, overwrite) if edits else (body, [], [])
    out = put_block(new, block_html(h, source, now))
    if elab.parse_body(out) != elab.parse_body(new):     # the block must not add or change growth parameters
        raise RuntimeError("The import block would change how the growth parameters of this entry are read; "
                           "nothing was written.")
    return Plan(out, changes, notes, links, bool(_HEAD_RE.search(body)))


# ------------------------------------------------------------ elabFTW
@dataclass
class Target:
    id: int
    title: str
    date: str = ""
    category: str = ""

    @property
    def label(self) -> str:
        return f"#{self.id}  {self.title}" + (f"  ({self.date})" if self.date else "")


def _target(e: dict) -> Target:
    return Target(int(e["id"]), elab._clean(e.get("title") or ""), str(e.get("date") or ""),
                  e.get("category_title") or "")


def sample_of(title: str) -> str:
    """Sample name in an entry title, as the sync reads it ('CIO38_STO(001)' -> 'CIO38')."""
    return guess_sample(elab._clean(title).replace("(", " ("))


def find_entries(client: elab.Client, title: str) -> list[Target]:
    """Experiments with this title or of the same sample; same title first."""
    title = elab._clean(title)
    sample = sample_of(title)
    words = re.findall(r"[^\W_]+", title)
    q = sample or max(words, key=len, default="")        # plain word: brackets are search syntax in elabFTW
    if not q:
        return []
    out = []
    for e in client._get("experiments", limit=100, q=q) or []:
        t = _target(e)
        if t.title.lower() == title.lower() or (sample and sample_of(t.title) == sample):
            out.append(t)
    return sorted(out, key=lambda t: (t.title.lower() != title.lower(), -t.id))


def template(client: elab.Client) -> tuple[int, str]:
    """(id, main text) of the template for new thin-film entries."""
    name = lcfg.THIN_FILM["template"]
    for t in client._get("experiments_templates") or []:
        if (t.get("title") or "").strip().lower() == name.lower():
            tid = int(t["id"])
            return tid, t.get("body") or client._get(f"experiments_templates/{tid}").get("body") or ""
    raise RuntimeError(f"The template '{name}' was not found in elabFTW (is it shared with this user?).")


@dataclass
class Result:
    eid: int
    plan: Plan
    entity: dict
    created: bool
    warnings: list[str] = field(default_factory=list)


def _fill(client: elab.Client, eid: int, h: GrowthHeader, chems, overwrite, source, expected_modified) -> Result:
    ent = client._get(f"experiments/{int(eid)}")
    if ent.get("locked"):
        raise PermissionError("The entry is locked in elabFTW.")
    if expected_modified and ent.get("modified_at") and ent["modified_at"] != expected_modified:
        raise RuntimeError("The entry was changed in elabFTW since the preview; make a new preview.")
    p = plan(ent.get("body") or "", h, chems, overwrite, source)
    client._request("PATCH", f"experiments/{int(eid)}", json.dumps({"body": p.body}).encode("utf-8"),
                    "application/json")
    have = {int(x["entityid"]) for x in ent.get("items_links") or [] if x.get("entityid") is not None}
    errs = [f"chemical #{cid} was not linked to the entry" for cid in dict.fromkeys(p.links)
            if cid not in have and not client.link_entries("experiments", eid, "items", cid)]
    return Result(int(eid), p, client._get(f"experiments/{int(eid)}"), False, errs)


def write(client: elab.Client, h: GrowthHeader, eid: int | None, title: str = "", chems: dict | None = None,
          overwrite: bool = False, source: str = "", expected_modified: str | None = None) -> Result:
    """Import into experiment ``eid``, or into a new one from the template (``eid`` None, needs ``title``)."""
    if eid is not None:
        return _fill(client, eid, h, chems, overwrite, source, expected_modified)
    if not title.strip():
        raise ValueError("A new entry needs a title (sample name).")
    tid, body = template(client)
    plan(body, h, chems, overwrite, source)              # fails here rather than after the entry exists
    day = h.date if re.fullmatch(r"\d{4}-\d\d-\d\d", h.date) else None
    new = client.create_experiment(title.strip(), template=tid, date=day)
    try:
        res = _fill(client, new, h, chems, overwrite, source, None)
    except Exception as exc:
        raise RuntimeError(f"The new entry #{new} was created, but filling it failed: {exc}\n"
                           f"Import again and choose entry #{new} as target.") from exc
    res.created = True
    if not lcfg.is_thin_film(res.entity.get("category_title")):
        res.warnings.append(f"the entry has not the category '{lcfg.THIN_FILM['category']}': the sync leaves it out "
                            "until it is set in elabFTW")
    return res
