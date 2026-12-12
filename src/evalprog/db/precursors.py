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

    @property
    def label(self) -> str:
        return f"{self.title}  (#{self.id})"


def fetch_resources(client: elab.Client) -> list[Resource]:
    """All resources (items) the key can read."""
    out = []
    for it in client.entities("items"):
        try:
            out.append(Resource(int(it["id"]), elab._clean(it.get("title") or ""), it.get("category_title") or ""))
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
        return [Resource(int(d["id"]), d["title"], d.get("category", "")) for d in data.get("items", [])], \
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


# ------------------------------------------------------------ elabFTW
@dataclass
class WriteResult:
    changes: list
    entity: dict | None = None       # the entry after writing (None for a dry run)
    body: str = ""                   # new body (dry run: what would be written)
    link_errors: list = None


def write(client: elab.Client, kind: str, eid: int, fills: list[Fill], dry_run: bool = False,
          overwrite: bool = False, expected_modified: str | None = None) -> WriteResult:
    """Read the entry, fill the precursor cells, PATCH the main text and link the chemicals.
    ``expected_modified``: refuse if the entry was changed in elabFTW since it was read."""
    ent = client._get(f"{kind}/{int(eid)}")
    if ent.get("locked"):
        raise PermissionError("The entry is locked in elabFTW.")
    if expected_modified and ent.get("modified_at") and ent["modified_at"] != expected_modified:
        raise RuntimeError("The entry was changed in elabFTW in the meantime; reload and try again.")
    body = ent.get("body") or ""
    new, changes, links = fill(body, fills, overwrite)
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
            continue
        for n in ns:
            if not params.get(f"{p}Prec{n}"):
                out.append(f"{p}Prec{n}")
            if params.get(f"{p}Prec{n} m") in (None, ""):
                out.append(f"{p}Prec{n} m")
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
