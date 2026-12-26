"""Weighed precursors of thin-film samples: read, complete and write them in elabFTW.

The 'Thin Film Growth' template keeps the precursors of a layer in table cells like::

    <strong>Prec1</strong>: <a href="database.php?mode=view&amp;id=241">Chemicals - Copper(II) acac</a>
    <br><strong>m</strong>: 15,7 mg

(an unused cell is ``Prec1: m: mg``). :func:`slots` finds these cells (same layer numbering
as :func:`evalprog.db.elab.parse_body`: first layer plain, then ``L2``, ``L3``, capping layer
``cap``), :func:`fill` rewrites single cells, :func:`write` changes an entry and links the
chemicals as resources. Only the precursor cells are touched, the rest of the text stays
byte for byte.

The list of chemicals (elabFTW resources) is cached in ``~/.evaluation_program/elab_resources.json``;
:func:`refresh_cache` (run in the background at program start) updates it.
"""

from __future__ import annotations

import html
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime

from evalprog.materials import USER_DIR

from . import elab

CACHE_PATH = USER_DIR / "elab_resources.json"
CHEM_CATEGORY = "Chemicals"

RE_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)
RE_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
RE_CELL = re.compile(r"<t([dh])\b[^>]*>(.*?)</t\1>", re.S | re.I)
RE_PREC_CELL = re.compile(r"^(Prec(\d+))\s*:", re.I)
RE_HREF_ID = re.compile(r"""href\s*=\s*["'][^"']*?[?&](?:amp;)?id=(\d+)""", re.I)


# ------------------------------------------------------------- resources
@dataclass
class Resource:
    id: int
    title: str
    category: str = ""
    tags: str = ""          # elabFTW tags, joined with '|'

    @property
    def label(self) -> str:
        return f"{self.title}  (#{self.id})"


def fetch_resources(client: elab.Client) -> list[Resource]:
    """All resources (items) the key can read."""
    out = []
    for it in client.entities("items"):
        try:
            out.append(Resource(int(it["id"]), elab._clean(it.get("title") or ""), it.get("category_title") or "",
                                it.get("tags") or ""))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def save_cache(resources: list[Resource], path=None):
    p = path or CACHE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"fetched": datetime.now().isoformat(timespec="seconds"),
            "items": [r.__dict__ for r in resources]}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_cache(path=None) -> tuple[list[Resource], str]:
    """(resources, fetched-at) from the cache; ([], '') if there is none."""
    p = path or CACHE_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return [Resource(int(d["id"]), d["title"], d.get("category", ""), d.get("tags", "")) for d in data.get("items", [])], \
            data.get("fetched", "")
    except (OSError, ValueError, KeyError, TypeError):
        return [], ""


def refresh_cache(cfg: dict | None = None, path=None) -> list[Resource]:
    cfg = cfg or elab.load_config()
    res = fetch_resources(elab.Client(cfg))
    save_cache(res, path)
    return res


def refresh_in_background(on_done=None) -> threading.Thread | None:
    """Update the cache in a daemon thread (program start). Errors are ignored (offline etc.);
    ``on_done(resources_or_None, error_or_None)`` is called from that thread."""
    try:
        cfg = elab.load_config()
    except Exception:
        return None
    if not elab.is_configured(cfg):
        return None

    def run():
        try:
            r = refresh_cache(cfg)
            err = None
        except Exception as exc:          # offline, key revoked, ... -> keep the old cache
            r, err = None, exc
        if on_done:
            on_done(r, err)

    th = threading.Thread(target=run, name="elab-resources", daemon=True)
    th.start()
    return th


def chemicals(resources: list[Resource]) -> list[Resource]:
    return sorted([r for r in resources if r.category == CHEM_CATEGORY], key=lambda r: r.title.lower())


# a precursor without the tag 'Precursor' is recognised by its name (metal-organic salts)
RE_PRECURSOR_NAME = re.compile(r"acetylaceton|\bacac\b|\bthd\b|\btmhd\b", re.I)


def precursors(resources: list[Resource]) -> list[Resource]:
    """The chemicals that are precursors: tagged 'Precursor' in elabFTW, or acetylacetonates."""
    return [r for r in chemicals(resources)
            if "precursor" in r.tags.lower().split("|") or RE_PRECURSOR_NAME.search(r.title)]


# ------------------------------------------------------------ the cells
@dataclass
class Slot:
    layer: str            # '' (first layer), 'L2 ', 'L3 ', 'cap '
    n: int                # Prec<n>
    material: str = ""    # material of the layer ('' = layer unused)
    chem: str = ""        # chemical (link text without category)
    chem_id: int | None = None
    mass: float | None = None   # weighed mass in mg
    ideal: bool = False   # cell has an 'ideal' mass as well (kept as it is when only the chemical changes)

    @property
    def key(self) -> str:
        return f"{self.layer}Prec{self.n}"

    @property
    def layer_name(self) -> str:
        return {"": "layer 1", "cap ": "capping layer"}.get(self.layer, "layer " + self.layer.strip()[1:])

    @property
    def missing(self) -> list[str]:
        out = []
        if not self.chem:
            out.append("chemical")
        if self.mass is None:
            out.append("mass")
        return out


def _cell_text(inner: str) -> str:
    p = elab._Tables()
    p.feed(f"<table><tr><td>{inner}</td></tr></table>")
    try:
        return p.tables[0][0][0]
    except IndexError:
        return ""


def _cells(body: str):
    """Yield (row_index_in_layer_logic, cells) where cells = [(text, inner_start, inner_end, inner)]."""
    for tm in RE_TABLE.finditer(body or ""):
        t0 = tm.start()
        rows = []
        for rm in RE_ROW.finditer(tm.group(0)):
            r0 = t0 + rm.start(1)
            cells = []
            for cm in RE_CELL.finditer(rm.group(1)):
                inner = cm.group(2)
                s = r0 + cm.start(2)
                cells.append((_cell_text(inner), s, s + len(inner), inner))
            rows.append(cells)
        yield rows


def _layers(body: str):
    """Rows with their layer prefix, as in elab.parse_body: yields (prefix, material, cells)."""
    layer = 0
    for rows in _cells(body):
        if rows and rows[0] and rows[0][0][0].lower() == "parameter":
            continue
        for cells in rows:
            if not cells:
                continue
            texts = [c[0] for c in cells]
            has_mat = any(t.lower().startswith("material") for t in texts)
            if has_mat:
                layer += 1
            if texts[0].lower().startswith("capping"):
                pre = "cap "
            elif has_mat and layer > 1:
                pre = f"L{layer} "
            else:
                pre = ""
            mat = ""
            for t in texts:
                if m := re.match(r"^material\s*:\s*(.*)$", t, re.I):
                    mat = m.group(1).strip()
            yield pre, mat, cells, has_mat


def _parse_cell(text: str, inner: str):
    m = elab.RE_PREC.match(text)
    if m:
        chem = m.group(2).strip()
        nums = re.findall(r"\d+(?:[.,]\d+)?", m.group(3))
        mass = elab._num(nums[-1]) if nums else None
        ideal = "ideal" in m.group(3).lower()
    else:            # 'Prec1: X' without the mass part
        chem = re.sub(r"^Prec\d+\s*:\s*", "", text, flags=re.I).strip()
        mass, ideal = None, False
    ids = RE_HREF_ID.findall(inner)
    return chem, (int(ids[0]) if ids and chem else None), mass, ideal


def slots(body: str) -> list[Slot]:
    """All precursor cells of the entry, in document order."""
    out = []
    for pre, mat, cells, has_mat in _layers(body):
        if not has_mat:
            continue
        for text, _s, _e, inner in cells:
            m = RE_PREC_CELL.match(text)
            if not m:
                continue
            chem, cid, mass, ideal = _parse_cell(text, inner)
            out.append(Slot(pre, int(m.group(2)), mat, chem, cid, mass, ideal))
    return out


def _fmt_mass(mg: float) -> str:
    s = f"{mg:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")          # the lab book is written with a decimal comma


def cell_html(n: int, chem: Resource | None, chem_text: str, mass) -> str:
    if chem is not None:
        cat = html.escape(chem.category or CHEM_CATEGORY)
        c = (f'<a href="database.php?mode=view&amp;id={int(chem.id)}">{cat} - {html.escape(chem.title)}</a>')
    else:
        c = html.escape(chem_text or "")
    m = _fmt_mass(mass) if mass is not None else ""
    return f"<strong>Prec{n}</strong>: {c}<br /><strong>m</strong>: {m} mg"


@dataclass
class Fill:
    key: str                         # Slot.key, e.g. 'Prec2', 'L2 Prec1', 'cap Prec1'
    chem: Resource | None = None     # None = keep the chemical in the cell
    mass: float | None = None        # None = keep the mass in the cell


def fill(body: str, fills: list[Fill], overwrite: bool = False) -> tuple[str, list[str], list[int]]:
    """Put chemicals/masses into the precursor cells. Values already in a cell are kept unless
    ``overwrite``. Returns (new body, list of changes, ids of chemicals to link)."""
    want = {f.key: f for f in fills}
    edits, changes, links = [], [], []
    for pre, _mat, cells, has_mat in _layers(body):
        if not has_mat:
            continue
        for text, s, e, inner in cells:
            m = RE_PREC_CELL.match(text)
            if not m:
                continue
            key = f"{pre}Prec{int(m.group(2))}"
            f = want.get(key)
            if f is None:
                continue
            chem, cid, mass, ideal = _parse_cell(text, inner)
            new_chem = f.chem if f.chem is not None and (overwrite or not chem) else None
            new_mass = f.mass if f.mass is not None and (overwrite or mass is None) else None
            if new_chem is None and new_mass is None:
                continue
            if ideal and new_mass is not None:
                raise ValueError(f"{key}: the cell has an 'ideal' mass as well; change it in elabFTW.")
            if new_chem is None:
                if ideal:   # only the mass part would change: not possible without losing 'ideal'
                    continue
                # keep the existing chemical (link) as it is
                head = re.split(r"<strong>\s*m\s*</strong>|\bm\s*:", inner, maxsplit=1, flags=re.I)[0]
                head = re.sub(r"(<br\s*/?>|\s|&nbsp;|\xa0)+$", "", head)
                new_inner = f"{head}<br /><strong>m</strong>: {_fmt_mass(new_mass)} mg"
            else:
                if ideal:
                    raise ValueError(f"{key}: the cell has an 'ideal' mass as well; change it in elabFTW.")
                new_inner = cell_html(int(m.group(2)), new_chem, "", new_mass if new_mass is not None else mass)
                links.append(new_chem.id)
            edits.append((s, e, new_inner))
            what = []
            if new_chem is not None:
                what.append(f"chemical {new_chem.title}" + (f" (was {chem})" if chem else ""))
            if new_mass is not None:
                what.append(f"m = {_fmt_mass(new_mass)} mg" + (f" (was {_fmt_mass(mass)})" if mass is not None else ""))
            changes.append(f"{key}: " + ", ".join(what))
    for s, e, new_inner in sorted(edits, reverse=True):
        body = body[:s] + new_inner + body[e:]
    return body, changes, links


# ------------------------------------------------------- growth table
# The whole growth table of the template as a grid, so a dialog can show it like the lab book.
# Cell kinds: 'prec' (chemical + mass), 'dep' (volume µl + sps), 'solvent' (ml + chemical link),
# 'eq' (T_Dep = 900 °C), 'kv' (Material: LSCO), 'text' (read-only).
HEADER_KEYS = {"solution", "stack", "repetitions", "capping layer?", "capping layer", "overview", "data in"}


@dataclass
class Cell:
    row: int
    col: int
    kind: str
    text: str                       # cell text as read (to detect changes by others)
    layer: str = ""                 # '' / 'L2 ' / 'cap ' (rows of a layer)
    label: str = ""                 # 'Prec1', 'Dep', 'T_Dep', 'Material', ...
    unit: str = ""
    values: dict = None             # prec: chem, chem_id, mass; dep: volume, sps; solvent: volume, chem;
                                    # eq/kv: value
    used: bool = False              # the row belongs to a layer with a material
    editable: bool = True

    @property
    def empty_fields(self) -> list[str]:
        return [k for k, v in (self.values or {}).items() if k != "chem_id" and v in (None, "")]


def _split_outside_tags(inner: str, ch: str):
    """Split ``inner`` at the first ``ch`` that is not inside a tag; None if there is none."""
    depth = 0
    for i, c in enumerate(inner):
        if c == "<":
            depth += 1
        elif c == ">":
            depth = max(0, depth - 1)
        elif c == ch and depth == 0:
            return inner[:i], inner[i + 1:]
    return None


def _classify(text: str, inner: str, col: int) -> tuple[str, str, str, dict, bool]:
    if RE_PREC_CELL.match(text):
        chem, cid, mass, ideal = _parse_cell(text, inner)
        return "prec", re.match(r"^(Prec\d+)", text, re.I).group(1), "mg", \
            {"chem": chem, "chem_id": cid, "mass": mass}, not ideal
    if m := elab.RE_DEP.match(text):
        return "dep", "Dep", "µl", {"volume": elab._num(m.group(1)), "sps": elab._num(m.group(2))}, True
    if (m := elab.RE_SOL.match(text)) and re.match(r"^(?:\s|&nbsp;|\xa0|<[^>]+>|[\d.,])*ml\b", inner, re.I):
        return "solvent", "Solvent", "ml", {"volume": elab._num(m.group(1)), "chem": m.group(2)}, True
    if col == 0 or not text or "<a " in inner.lower() or "<img" in inner.lower():
        return "text", "", "", {}, False
    if m := elab.RE_EQ.match(text):
        label = m.group(1).replace(" ", "")
        raw = (m.group(2) or "").strip()
        return "eq", label, m.group(3).strip(), {"value": elab._num(raw) if raw else None}, \
            bool(_split_outside_tags(inner, "="))
    if m := elab.RE_KV.match(text):
        k, v = m.group(1).strip(), m.group(2).strip()
        if k.lower() in HEADER_KEYS:
            return "text", "", "", {}, False
        n = elab._num(v)
        return "kv", k, "", {"value": n if n is not None else (v or None)}, bool(_split_outside_tags(inner, ":"))
    return "text", "", "", {}, False


def _growth_rows(body: str):
    """The growth table: list of rows of (Cell, inner_start, inner_end, inner). Empty if none.
    Layer prefixes as in :func:`evalprog.db.elab.parse_body` (:func:`elab.row_prefixes`)."""
    tables = [rows for rows in _cells(body) if not (rows and rows[0] and rows[0][0][0].lower() == "parameter" and len(rows) > 1)]
    prefixes = iter(elab.row_prefixes([[[c[0] for c in r] for r in rows] for rows in tables]))
    for rows in tables:
        pres = [next(prefixes) if cells else "" for cells in rows]
        texts = [c[0] for r in rows for c in r]
        if not any(RE_PREC_CELL.match(t) or t.lower().startswith("material") for t in texts):
            continue
        out = []
        for i, (cells, pre) in enumerate(zip(rows, pres)):
            tx = [c[0] for c in cells]
            has_mat = any(t.lower().startswith("material") for t in tx)
            mat = next((re.sub(r"^material\s*:\s*", "", t, flags=re.I) for t in tx
                        if t.lower().startswith("material")), "")
            used = bool(mat.strip()) if has_mat else True
            row = []
            for j, (text, s, e, inner) in enumerate(cells):
                kind, label, unit, values, editable = _classify(text, inner, j)
                row.append((Cell(i, j, kind, text, pre, label, unit, values, used, editable), s, e, inner))
            out.append(row)
        return out
    return []


def growth_table(body: str) -> list[list[Cell]]:
    """The growth table of an entry as rows of :class:`Cell` (empty list if the entry has none)."""
    return [[c for c, *_ in r] for r in _growth_rows(body)]


@dataclass
class Edit:
    row: int
    col: int
    text: str                       # Cell.text as read
    values: dict                    # new values (only the ones to set), e.g. {"mass": 15.7}
    chem: Resource | None = None    # prec: new chemical
    clear: tuple = ()               # values to remove, e.g. ("mass",) or ("chem",); only with overwrite


def _num_html(v) -> str:
    return _fmt_mass(float(v))


def _replace_value(right: str, val: str) -> str:
    """'  900 °C' -> ' <val> °C' (keeps the unit HTML)."""
    lead = re.match(r"^(?:\s|&nbsp;|\xa0)*", right).end()
    rest = right[lead:]
    if m := re.match(r"[-+]?\d+(?:[.,]\d+)?", rest):
        rest = rest[m.end():]
    if rest and not re.match(r"^(\s|&nbsp;|\xa0|<br)", rest):
        rest = " " + rest
    return f" {val}{rest}"


def _new_inner(cell: Cell, inner: str, ed: Edit) -> str:
    v = {**(cell.values or {}), **{k: x for k, x in ed.values.items() if x not in (None, "")},
         **{k: None for k in ed.clear}}
    if cell.kind == "prec":
        n = int(cell.label[4:])
        if "chem" in ed.clear and ed.chem is None:
            return cell_html(n, None, "", v.get("mass"))
        if ed.chem is None:
            head = re.split(r"<strong>\s*m\s*</strong>|\bm\s*:", inner, maxsplit=1, flags=re.I)[0]
            head = re.sub(r"(<br\s*/?>|\s|&nbsp;|\xa0)+$", "", head)
            m = _fmt_mass(v["mass"]) if v.get("mass") is not None else ""
            return f"{head}<br /><strong>m</strong>: {m} mg"
        return cell_html(n, ed.chem, "", v.get("mass"))
    if cell.kind == "dep":
        f = lambda x: _num_html(x) if x is not None else ""   # noqa: E731
        return f"<strong>Dep</strong>: {f(v.get('volume'))} µl in {f(v.get('sps'))} sps"
    if cell.kind == "solvent":
        m = re.match(r"^(?:\s|&nbsp;|\xa0|<[^>]+>|[\d.,])*ml\b", inner, re.I)
        return (f"<strong>{_num_html(v['volume'])} </strong>" if v["volume"] is not None else "") + "ml" + inner[m.end():]
    if cell.kind == "eq":
        left, right = _split_outside_tags(inner, "=")
        return f"{left}={_replace_value(right, _num_html(v['value']) if v['value'] is not None else '')}"
    if cell.kind == "kv":
        left, _right = _split_outside_tags(inner, ":")
        val = v["value"] if v["value"] is not None else ""
        val = _num_html(val) if isinstance(val, (int, float)) else html.escape(str(val))
        return f"{left}: {val}"
    raise ValueError(f"cell {cell.row + 1}/{cell.col + 1} cannot be edited")


def apply_edits(body: str, edits: list[Edit], overwrite: bool = False) -> tuple[str, list[str], list[int]]:
    """Write the edited values into the growth table. Filled values are only replaced with
    ``overwrite``, and only then removed (``Edit.clear``). Each changed cell is read back and checked. Returns (body, changes, chemical ids)."""
    rows = _growth_rows(body)
    at = {(c.row, c.col): (c, s, e, inner) for r in rows for c, s, e, inner in r}
    repl, changes, links, expect = [], [], [], []
    for ed in edits:
        if (ed.row, ed.col) not in at:
            raise RuntimeError("The table of the entry has changed in elabFTW; reload and try again.")
        cell, s, e, inner = at[(ed.row, ed.col)]
        if cell.text != ed.text:
            raise RuntimeError(f"Cell '{cell.text[:40]}' was changed in elabFTW meanwhile; reload and try again.")
        if not cell.editable:
            continue
        vals = {k: x for k, x in ed.values.items()
                if x not in (None, "") and (overwrite or (cell.values or {}).get(k) in (None, ""))}
        chem = ed.chem if ed.chem is not None and (overwrite or not (cell.values or {}).get("chem")) else None
        clear = tuple(k for k in ed.clear if overwrite and (cell.values or {}).get(k) not in (None, "")
                      and k not in vals and not (k == "chem" and chem is not None))
        if not vals and chem is None and not clear:
            continue
        new = _new_inner(cell, inner, Edit(ed.row, ed.col, ed.text, vals, chem, clear))
        repl.append((s, e, new))
        name = (cell.layer + cell.label).strip()
        what = []
        if chem is not None:
            links.append(chem.id)
            what.append(chem.title)
        for k, x in vals.items():
            old = (cell.values or {}).get(k)
            xs = _fmt_mass(x) if isinstance(x, (int, float)) else str(x)
            unit = {"mass": " mg", "volume": " " + (cell.unit or ""), "sps": " sps"}.get(k, " " + cell.unit)
            what.append(f"{k if k not in ('value',) else ''} {xs}{unit.rstrip()}".strip()
                        + (f" (was {_fmt_mass(old) if isinstance(old, (int, float)) else old})"
                           if old not in (None, "") else ""))
        for k in clear:
            old = cell.values[k]
            what.append(f"{k if k != 'value' else ''} removed".strip()
                        + f" (was {_fmt_mass(old) if isinstance(old, (int, float)) else old})")
        changes.append(f"{name}: " + ", ".join(what))
        expect.append((ed.row, ed.col, vals, chem, clear))
    for s, e, new in sorted(repl, reverse=True):
        body = body[:s] + new + body[e:]
    # read back: every value must parse as written
    back = {(c.row, c.col): c for r in growth_table(body) for c in r}
    for r, c, vals, chem, clear in expect:
        got = back.get((r, c))
        for k in clear:
            if got is None or (got.values or {}).get(k) not in (None, ""):
                raise RuntimeError(f"Could not remove {k} from cell {r + 1}/{c + 1}.")
        for k, x in vals.items():
            g = (got.values or {}).get(k) if got else None
            ok = (abs(float(g) - float(x)) < 1e-9) if isinstance(x, (int, float)) and isinstance(g, (int, float)) \
                else str(g) == str(x)
            if not ok:
                raise RuntimeError(f"Could not write {k} = {x} into cell {r + 1}/{c + 1} (reads back as {g!r}).")
        if chem is not None and (got is None or (got.values or {}).get("chem_id") != chem.id):
            raise RuntimeError(f"Could not write the chemical into cell {r + 1}/{c + 1}.")
    return body, changes, links


# ------------------------------------------------------------ substrate
def _substrate_cell(body: str):
    for rows in _cells(body):
        for cells in rows:
            for text, s, e, inner in cells:
                if re.match(r"^substrate\s*:", text, re.I):
                    return text, s, e, inner
    return None


def substrate_of(body: str) -> tuple[int | None, str]:
    """(resource id, title) in the 'Substrate:' cell of the growth table; (None, '') without one."""
    cell = _substrate_cell(body)
    if cell is None:
        return None, ""
    text, _s, _e, inner = cell
    ids = RE_HREF_ID.findall(inner)
    title = re.sub(r"^substrate\s*:\s*(substrate\s+-\s+)?", "", text, flags=re.I).strip()
    return (int(ids[0]) if ids else None), title


def set_substrate(body: str, res: Resource) -> str:
    """Body with ``res`` linked in the 'Substrate:' cell."""
    cell = _substrate_cell(body)
    if cell is None:
        raise RuntimeError("The entry has no 'Substrate:' cell; set the substrate in elabFTW.")
    _text, s, e, _inner = cell
    link = (f'<a href="database.php?mode=view&amp;id={int(res.id)}">'
            f'{html.escape(res.category or "Substrate")} - {html.escape(res.title)}</a>')
    return body[:s] + f"Substrate: {link}" + body[e:]


# ------------------------------------------------------- syringe, comment
# two paragraphs below the growth table (not part of it, so parse_body is not affected)
SYRINGE_LAYERS = {"": "Layer 1", "L2 ": "Layer 2", "L3 ": "Layer 3", "cap ": "Capping layer"}


def _note_re(name: str):
    return re.compile(rf"<p[^>]*>\s*<strong>\s*{name}\s*:?\s*</strong>\s*:?(.*?)</p>\n?", re.S | re.I)


def _plain(fragment: str) -> str:
    t = re.sub(r"<br\s*/?>\n?", "\n", fragment)
    return html.unescape(re.sub(r"<[^>]+>", "", t)).replace("\xa0", " ").strip()


def notes_of(body: str) -> tuple[dict, str]:
    """({layer prefix: syringe number}, comment) as written below the growth table."""
    syringes, comment = {}, ""
    if m := _note_re("Spritze").search(body or ""):
        text = _plain(m.group(1))
        if re.fullmatch(r"[1-4]", text):
            syringes[""] = int(text)
        for pre, name in SYRINGE_LAYERS.items():
            if found := re.search(rf"{name}\s*:\s*([1-4])", text):
                syringes[pre] = int(found.group(1))
    if m := _note_re("Kommentar").search(body or ""):
        comment = _plain(m.group(1))
    return syringes, comment


def _table_end(body: str) -> int:
    """End of the growth table (0 without one)."""
    for tm, rows in zip(RE_TABLE.finditer(body), _cells(body)):
        texts = [c[0] for r in rows for c in r]
        if any(RE_PREC_CELL.match(t) or t.lower().startswith("material") for t in texts):
            return tm.end()
    return 0


def set_notes(body: str, syringes: dict, comment: str) -> str:
    """Body with the syringe and comment paragraphs replaced (an empty one is removed)."""
    used = {k: v for k, v in syringes.items() if v}
    if list(used) == [""]:
        syr = str(used[""])
    else:
        syr = ", ".join(f"{name}: {used[pre]}" for pre, name in SYRINGE_LAYERS.items() if pre in used)
    block = f"<p><strong>Spritze:</strong> {syr}</p>\n" if syr else ""
    if comment.strip():
        block += "<p><strong>Kommentar:</strong> " + "<br />".join(
            html.escape(line) for line in comment.strip().split("\n")) + "</p>\n"
    old_syr, old_com = notes_of(body)
    # an unchanged paragraph keeps its formatting from elabFTW
    for name, unchanged in (("Spritze", old_syr == used), ("Kommentar", old_com == comment.strip())):
        found = _note_re(name).search(body)
        if unchanged and found:
            block = _note_re(name).sub(lambda _m: found.group(0).rstrip("\n") + "\n", block)
        body = _note_re(name).sub("", body)
    at = _table_end(body)
    return body[:at] + ("\n" if at and block else "") + block + body[at:].lstrip("\n") if block else body


# ------------------------------------------------------------ repetitions
# the stacking of a heterostructure, e.g. 'Layer 1 + (Layer 2 + Layer 3) x5', in the cell next to
# 'Repetitions:' of the growth table. Deposited volumes are per single deposition of a layer.
def _reps_cell(body: str):
    for rows in _cells(body):
        for cells in rows:
            if len(cells) > 1 and re.match(r"^repetitions\s*:", cells[0][0], re.I):
                return cells[1]
    return None


def reps_of(body: str) -> str:
    cell = _reps_cell(body)
    return cell[0].replace("\xa0", " ").strip() if cell else ""


def set_reps(body: str, text: str) -> str:
    cell = _reps_cell(body)
    if cell is None:
        raise RuntimeError("The entry has no 'Repetitions:' row; write the stacking in elabFTW.")
    _old, s, e, _inner = cell
    return body[:s] + (html.escape(text.strip()) or "&nbsp;") + body[e:]


def layer_counts(text: str) -> dict[str, int] | None:
    """How often each layer (prefix) is deposited according to ``text``; None if not understood."""
    tokens = re.findall(r"capping(?:\s*layer)?|cap\b|layer\s*\d|l\d|[x×*]\s*\d+|[()+]|\S", text, re.I)
    pos = 0

    def expr() -> dict:
        nonlocal pos
        total: dict = {}
        while True:
            tok = tokens[pos].lower()
            pos += 1
            if tok == "(":
                part = expr()
                if tokens[pos] != ")":
                    raise ValueError
                pos += 1
            elif tok.startswith("cap"):
                part = {"cap ": 1}
            elif (m := re.fullmatch(r"(?:layer\s*|l)([1-3])", tok)):
                part = {"" if m.group(1) == "1" else f"L{m.group(1)} ": 1}
            else:
                raise ValueError
            times = 1
            if pos < len(tokens) and (m := re.fullmatch(r"[x×*]\s*(\d+)", tokens[pos], re.I)):
                times, pos = int(m.group(1)), pos + 1
            for k, v in part.items():
                total[k] = total.get(k, 0) + v * times
            if pos < len(tokens) and tokens[pos] == "+":
                pos += 1
                continue
            return total

    try:
        out = expr()
    except (ValueError, IndexError):
        return None
    return out if pos == len(tokens) else None


# ------------------------------------------------------------ elabFTW
@dataclass
class WriteResult:
    changes: list
    entity: dict | None = None       # the entry after writing (None for a dry run)
    body: str = ""                   # new body (dry run: what would be written)
    link_errors: list = None


def write(client: elab.Client, kind: str, eid: int, fills: list[Fill] = (), dry_run: bool = False,
          overwrite: bool = False, expected_modified: str | None = None, edits: list[Edit] = (),
          substrate: Resource | None = None, notes: tuple[dict, str] | None = None,
          reps: str | None = None) -> WriteResult:
    """Read the entry, fill the precursor cells, PATCH the main text and link the chemicals.
    ``expected_modified``: refuse if the entry was changed in elabFTW since it was read."""
    ent = client._get(f"{kind}/{int(eid)}")
    if ent.get("locked"):
        raise PermissionError("The entry is locked in elabFTW.")
    if expected_modified and ent.get("modified_at") and ent["modified_at"] != expected_modified:
        raise RuntimeError("The entry was changed in elabFTW in the meantime; reload and try again.")
    body = ent.get("body") or ""
    new, changes, links = fill(body, list(fills), overwrite)
    if edits:
        new, ch2, l2 = apply_edits(new, list(edits), overwrite)
        changes, links = changes + ch2, links + l2
    if substrate is not None and substrate_of(new)[0] != substrate.id:
        old = substrate_of(new)[1]
        new = set_substrate(new, substrate)
        changes.append(f"Substrate: {substrate.title}" + (f" (was {old})" if old else ""))
        links.append(substrate.id)
    if notes is not None:
        syringes, comment = {k: v for k, v in notes[0].items() if v}, notes[1].strip()
        old_syr, old_com = notes_of(new)
        if syringes != old_syr:
            changes.append("Syringe: " + (", ".join(f"{SYRINGE_LAYERS[k]}: {v}" for k, v in syringes.items())
                                          or "removed"))
        if comment != old_com:
            changes.append(f"Comment: {comment or 'removed'}" + (f" (was: {old_com})" if old_com else ""))
        if syringes != old_syr or comment != old_com:
            new = set_notes(new, syringes, comment)
    if reps is not None and reps.strip() != reps_of(new):
        old = reps_of(new)
        new = set_reps(new, reps)
        changes.append(f"Repetitions: {reps.strip() or 'removed'}" + (f" (was {old})" if old else ""))
    if dry_run or new == body:
        return WriteResult(changes, None, new, [])
    client._request("PATCH", f"{kind}/{int(eid)}", json.dumps({"body": new}).encode("utf-8"), "application/json")
    have = {int(x.get("entityid")) for x in ent.get("items_links") or [] if x.get("entityid") is not None}
    errs = []
    for cid in dict.fromkeys(links):
        if cid in have:
            continue
        try:
            client._request("POST", f"{kind}/{int(eid)}/items_links/{int(cid)}", b"{}", "application/json")
        except Exception as exc:
            errs.append(f"#{cid}: {exc}")
    return WriteResult(changes, client._get(f"{kind}/{int(eid)}"), new, errs)


# ------------------------------------------------------------ database
def missing_from_params(params: dict) -> list[str]:
    """What is missing, from the synthesis parameters of a sample (keys as elab.parse_body
    writes them). Only layers with a material count; a layer without any precursor counts."""
    out = []
    layers = [p for p in [""] + [f"L{i} " for i in range(2, 10)] + ["cap "] if params.get(f"{p}Material")]
    for p in layers:
        ns = sorted({int(m.group(1)) for k in params
                     if (m := re.match(rf"^{re.escape(p)}Prec(\d+)(?: m)?$", k))})
        if not ns:
            out.append(f"{p}precursors")
        for n in ns:
            if not params.get(f"{p}Prec{n}"):
                out.append(f"{p}Prec{n}")
            if params.get(f"{p}Prec{n} m") in (None, ""):
                out.append(f"{p}Prec{n} m")
        if params.get(f"{p}Dep volume") in (None, ""):
            out.append(f"{p}Dep volume")
    return out


def status_by_sample(db) -> dict[str, str]:
    """Sample name -> '' (complete) or 'missing: ...', for samples from elabFTW."""
    rows = db.con.execute("SELECT s.name, p.key, COALESCE(p.num, p.value) FROM samples s "
                          "JOIN sample_params p ON p.sample_id = s.id WHERE s.elab_id IS NOT NULL").fetchall()
    per = {}
    for name, k, v in rows:
        per.setdefault(name, {})[k] = v
    return {n: ("missing: " + ", ".join(m) if (m := missing_from_params(p)) else "complete")
            for n, p in per.items()}
