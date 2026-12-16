"""Crystal growth runs: sample database, lab book (elabFTW) and inventory bookings.

* :func:`save` / :func:`load` / :func:`saved_names`: the run is kept in the sample database (meta key
  ``crystal_growth/<sample>`` as JSON) and its main numbers are written as sample parameters
  (source ``crystal growth``), so it shows up in the Database tab.
* :func:`block_html` / :func:`put_block`: the block ``Synthese Kristallzucht`` of the lab book entry
  (LABBOOK_STYLE.md: German headings, table ``Größe | Wert | Einheit``, figures right of the text).
  Pushing again replaces this block (from its heading to the next ``<hr />``), nothing else in the entry.
* :func:`push`: entry (new or existing) + block + temperature plot + photos + resource links +
  inventory bookings. Needs no GUI, so it can run in a worker thread.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from evalprog.core import crystal_growth as cg

from . import bookings as B
from . import elab, labbook
from . import resources as R

SOURCE = "crystal growth"
META = "crystal_growth/"
HEADING = "Synthese Kristallzucht"
SAMPLE_TYPE = "crystal"
_BLOCK_RE = re.compile(r"<h2[^>]*>\s*(?:<[^>]+>\s*)*" + HEADING + r"\s*(?:<[^>]+>\s*)*</h2>.*?<hr\s*/?>",
                       re.S | re.I)
_esc = labbook._esc


# --------------------------------------------------------- sample database
def saved_names(db) -> list[str]:
    return [r[0][len(META):] for r in db.con.execute(
        "SELECT key FROM meta WHERE key LIKE ? ORDER BY key", (META + "%",))]


def load(db, sample: str) -> cg.Growth | None:
    txt = db.get_meta(META + sample)
    try:
        return cg.Growth.from_json(txt) if txt else None
    except (ValueError, TypeError):
        return None


def params_of(g: cg.Growth) -> dict:
    """Parameters shown in the sample table (key -> value); names start with 'Crystal:' so that they never
    collide with the 'Prec' keys of the thin-film growths."""
    p = {"Crystal: furnace": g.spec.label, "Crystal: date": g.date}
    if g.target:
        p["Crystal: target"] = g.target
    tm = cg.t_max(g.segments) if g.spec.program else None
    if tm is not None:
        p["Crystal: T_max"] = f"{tm:g}"
        p["Crystal: duration"] = f"{cg.total_hours(g.segments):.4g}"
    if g.gas and g.spec.atmosphere != "air":
        p["Crystal: atmosphere"] = g.gas
    if g.crucible_material and g.spec.crucible:
        p["Crystal: crucible"] = g.crucible_material
    fr = g.flux_ratio()
    if fr is not None:
        p["Crystal: flux ratio"] = f"{fr:.4g}"
    if g.outcome:
        p["Crystal: outcome"] = g.outcome
    return p


PARAM_UNITS = {"Crystal: T_max": "°C", "Crystal: duration": "h"}


def save(db, g: cg.Growth) -> None:
    """Growth into the sample database (sample created if needed)."""
    name = g.sample.strip()
    if not name:
        raise ValueError("Sample-ID is empty")
    db.ensure_sample(name, SAMPLE_TYPE)
    fields = {}
    s = db.get_sample(name) or {}
    if g.target and not s.get("material"):
        fields["material"] = g.target
    if g.elab.get("id") and not s.get("elab_id"):
        fields.update(elab_kind=g.elab.get("kind", "experiments"), elab_id=int(g.elab["id"]))
    if fields:
        db.update_sample(name, **fields)
    db.set_params(name, params_of(g), source=SOURCE, units=PARAM_UNITS, replace_source=True)
    db.set_meta(META + name, g.to_json())


# ----------------------------------------------------------------- lab book
def _num(v, sig=5) -> str:
    return labbook.num(v, sig)


def _rows(g: cg.Growth) -> list[tuple[str, str, str]]:
    """(Größe, Wert, Einheit) of the main numbers."""
    rows = [("Ofen", g.spec.label, "")]
    if g.target:
        rows.append(("Ziel", g.target, ""))
    if g.spec.crucible and (g.crucible_material or g.crucible_size):
        rows.append(("Tiegel", " ".join(x for x in (g.crucible_material, g.crucible_size) if x), ""))
        if g.crucible_note:
            rows.append(("Tiegel Hinweis", g.crucible_note, ""))
    if g.spec.atmosphere == "air":
        rows.append(("Atmosphäre", "Luft", ""))
    elif g.gas:
        rows.append(("Atmosphäre", g.gas, ""))
        if g.spec.atmosphere == "flow" and g.flow:
            rows.append(("Gasfluss", _num(g.flow), "sccm"))
        if g.pressure:
            rows.append(("Druck", _num(g.pressure), g.pressure_unit))
    fr = g.flux_ratio()
    if g.spec.flux and fr is not None:
        rows.append(("Flux : Edukt", f"{_num(fr, 3)} : 1", "Masse"))
    for f in g.spec.fields:
        v = g.extra.get(f.key, f.default)
        if f.kind == "bool":
            if v:
                rows.append((f.label, "ja", ""))
        elif v not in ("", None) and not (f.kind == "float" and not float(v or 0)):
            rows.append((f.label, _num(v) if f.kind == "float" else str(v), f.unit))
    if g.spec.program and g.segments:
        rows.append(("T_max", f"{_num(cg.t_max(g.segments))} °C ({_num(cg.t_max(g.segments) + 273.15)} K)", ""))
        rows.append(("Dauer Programm", _num(cg.total_hours(g.segments), 4), "h"))
    return rows


def _materials_html(g: cg.Growth) -> str:
    cfg_url = ""
    try:
        cfg_url = elab.load_config().get("url", "")
    except Exception:
        pass
    out = ['<table style="border-collapse: collapse;" border="1"><tbody>',
           "<tr><td><strong>Rolle</strong></td><td><strong>Stoff</strong></td><td><strong>Masse</strong></td>"
           "<td><strong>Einheit</strong></td></tr>"]
    for m in g.materials:
        if not m.name.strip():
            continue
        name = _esc(m.name)
        if m.item_id and cfg_url:
            name = f'<a href="{_esc(cfg_url)}/database.php?mode=view&amp;id={int(m.item_id)}">{name}</a>'
        val, unit = (m.mass_mg / 1000.0, "g") if m.mass_mg >= 1000 else (m.mass_mg, "mg")
        out.append(f"<tr><td>{_esc(m.role)}</td><td>{name}</td><td>{_num(val, 5) if m.mass_mg else ''}</td>"
                   f"<td>{unit if m.mass_mg else ''}</td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _program_html(g: cg.Growth) -> str:
    out = ['<table style="border-collapse: collapse;" border="1"><tbody>',
           "<tr><td><strong>Nr.</strong></td><td><strong>Typ</strong></td><td><strong>T_Start (°C)</strong></td>"
           "<td><strong>T_Ende (°C)</strong></td><td><strong>Rate (K/h)</strong></td>"
           "<td><strong>Dauer (h)</strong></td><td><strong>t_Start (h)</strong></td></tr>"]
    for r in cg.program_rows(g.segments):
        out.append(f"<tr><td>{r['n']}</td><td>{'Rampe' if r['kind'] == 'ramp' else 'Halten'}</td>"
                   f"<td>{_num(r['T0'])}</td><td>{_num(r['T1'])}</td>"
                   f"<td>{_num(r['rate']) if r['rate'] else ''}</td><td>{_num(r['hours'], 4)}</td>"
                   f"<td>{_num(r['t0'], 4)}</td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


def block_html(g: cg.Growth, user: str = "", figures=(), photos=(), now: datetime | None = None) -> str:
    """The block 'Synthese Kristallzucht' (from its heading up to and including ``<hr />``).
    ``figures`` / ``photos`` are download URLs of the uploaded images (photos: [(url, caption)])."""
    now = now or datetime.now()
    left = [f"<p><strong>{_esc(g.sample)} · Kristallzucht ({_esc(g.spec.label)})</strong><br />"
            f"<em>{_esc(g.date or now.strftime('%Y-%m-%d'))}" + (f", {_esc(g.grower)}" if g.grower else "")
            + "</em></p>"]
    if g.notes.strip():
        notes = "<br />".join(_esc(x) for x in g.notes.strip().splitlines())
        left.append(f"<p>{notes}</p>" if len(g.notes) < labbook.LONG_NOTE else labbook._accordion("Notiz", f"<p>{notes}</p>"))
    left.append("<p><strong>Ausgangsstoffe</strong></p>" + _materials_html(g))
    left.append("<p><strong>Parameter</strong></p>")
    left.append(_kv_table(_rows(g)))
    if g.spec.program and g.segments:
        left.append(labbook._accordion("Temperaturprogramm", _program_html(g)))
    if g.outcome or g.result:
        res = [("Ergebnis", g.outcome, "")] if g.outcome else []
        if g.result:
            res.append(("Größe / Ausbeute / Phase", g.result, ""))
        left.append("<p><strong>Ergebnis</strong></p>" + _kv_table(res))
    left.append(f"<p><em>{now:%Y-%m-%d %H:%M}, {_esc(user + ', ' if user else '')}{labbook.PROGRAM}</em></p>")
    right = "".join(f'<p><img src="{_esc(u)}" alt="{_esc(g.sample)} Temperaturprogramm" width="{labbook.IMG_WIDTH}" /></p>'
                    for u in figures)
    right += "".join(f'<p><img src="{_esc(u)}" alt="{_esc(c or g.sample)}" width="{labbook.IMG_WIDTH}" />'
                     + (f"<br /><em>{_esc(c)}</em>" if c else "") + "</p>" for u, c in photos)
    return (f"<h2>{HEADING}</h2>\n"
            f'<table style="width: 100%; border-collapse: collapse;" border="1"><tbody>\n'
            f'<tr><td style="width: {labbook.ROW_WIDTH};"><strong>Notizen, Parameter, Auswertung</strong></td>'
            "<td><strong>Abbildung</strong></td></tr>\n"
            f'<tr><td style="vertical-align: top; width: {labbook.ROW_WIDTH};">{"".join(left)}</td>'
            f'<td style="vertical-align: top;">{right}</td></tr>\n</tbody></table>\n<hr />')


def _kv_table(rows) -> str:
    return labbook._results_table(rows)


def put_block(body: str, block: str) -> str:
    """Body with the crystal growth block replaced, or inserted after the head block 'Übersicht'
    (else at the very top). Everything else stays byte for byte."""
    body = body or ""
    m = _BLOCK_RE.search(body)
    if m:
        return body[:m.start()] + block + body[m.end():]
    ov = labbook._OV_RE.search(body)
    at = ov.end() if ov else 0
    return body[:at] + ("\n" if at else "") + block + "\n" + body[at:]


def overview_lines(g: cg.Growth) -> dict:
    lines = {"Probe": _esc(g.sample), "Synthese": _esc(f"Kristallzucht, {g.spec.label}"
                                                      + (f", {g.date}" if g.date else ""))}
    if g.outcome and g.outcome != "nichts / Fehlschlag":
        lines["Status"] = "hergestellt"
    return lines


# ---------------------------------------------------------------------- plot
def plot_png(g: cg.Growth, path) -> Path | None:
    """Temperature program as PNG (8 × 6 in at 150 dpi / 600 px in the entry); None without a program."""
    if not (g.spec.program and g.segments):
        return None
    import matplotlib
    from matplotlib.figure import Figure
    t, T = cg.program_points(g.segments)
    fig = Figure(figsize=(8, 6), dpi=150)
    ax = fig.add_subplot(111)
    ax.plot(t, T, "-o", color="#c0392b", ms=4)
    ax.set_xlabel("t (h)")
    ax.set_ylabel("T (°C)")
    ax.set_title(f"{g.sample}: {g.spec.label}")
    ax.grid(alpha=.3)
    fig.savefig(str(path), format="png")
    return Path(path)


# ------------------------------------------------------------------- bookings
@dataclass
class Plan:
    """What a push would do (shown to the user before anything is written)."""
    new_entry: bool = True
    entry: dict = field(default_factory=dict)
    bookings: list = field(default_factory=list)      # (Material, StockItem)
    unmatched: list = field(default_factory=list)     # Material without inventory item
    figures: int = 0
    photos: int = 0


def match_stock(g: cg.Growth, stock) -> None:
    """Fill in ``item_id`` of materials that have none from the inventory (same rule as the precursors)."""
    for m in g.materials:
        if m.item_id is None and m.name.strip():
            it = R.match_chemical(m.name, stock)
            if it is not None:
                m.item_id = it.id


def plan(g: cg.Growth, stock) -> Plan:
    by_id = {s.id: s for s in stock}
    p = Plan(new_entry=not g.elab.get("id"), entry=dict(g.elab))
    for m in g.materials:
        if not m.name.strip() or m.mass_mg <= 0:
            continue
        it = by_id.get(m.item_id) if m.item_id else None
        if it is not None and m.book:
            p.bookings.append((m, it))
        elif m.book:
            p.unmatched.append(m)
    p.figures = 1 if g.spec.program and g.segments else 0
    p.photos = sum(1 for ph in g.photos if ph.get("path") and Path(ph["path"]).is_file())
    return p


def booking_slot(m: cg.Material) -> str:
    return f"crystal {m.role} {m.name}".strip()[:60]


# ----------------------------------------------------------------------- push
@dataclass
class PushResult:
    link: str = ""
    kind: str = "experiments"
    eid: int = 0
    booked: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _user_name(client) -> str:
    try:
        me = client.get_json("users/me") or {}
        return me.get("fullname") or f"{me.get('firstname', '')} {me.get('lastname', '')}".strip()
    except Exception:
        return ""


def _category_id(client, name="Sample Preparation"):
    for path in ("teams/current/experiments_categories", "experiments_categories"):
        try:
            for c in client.get_json(path) or []:
                if str(c.get("title") or "").strip().lower() == name.lower():
                    return int(c["id"])
        except Exception:
            continue
    return None


def _upload(client, kind, eid, path, comment, have: dict) -> str:
    """Upload once: an image with the same name already in the entry is used again."""
    name = Path(path).name
    if name in have:
        return elab.download_url(have[name])
    up = client.upload(kind, eid, path, comment=comment)
    have[name] = up
    return elab.download_url(up)


def push(client, g: cg.Growth, stock=(), book_client=None, do_book: bool = True, tmp_dir=None,
         log=None) -> PushResult:
    """Write the run into the lab book (entry created if the sample has none), upload plot and photos, link
    the resources and subtract the masses from the inventory. ``client`` writes the entry; ``book_client``
    (default: the same) changes the inventory. A booking error is reported in ``warnings`` and does not undo
    the entry."""
    import tempfile
    log = log or (lambda s: None)
    res = PushResult()
    tmp = Path(tmp_dir or tempfile.gettempdir())
    kind = g.elab.get("kind") or "experiments"
    eid = int(g.elab["id"]) if g.elab.get("id") else 0
    if not eid:
        tags = ["Kristallzucht", g.spec.label, g.sample]
        eid = int(client.create_experiment(g.sample, category=_category_id(client), tags=tags))
        kind = "experiments"
        log(f"new entry {eid}")
    else:
        client.add_tags(kind, eid, ["Kristallzucht", g.spec.label])
    res.kind, res.eid = kind, eid
    g.elab = {"kind": kind, "id": eid}
    have = {u.get("real_name"): u for u in (client.get_json(f"{kind}/{eid}/uploads") or [])
            if u.get("real_name")}
    now = datetime.now()
    figures = []
    png = tmp / f"{g.sample}_synthese_{now:%Y%m%d-%H%M}.png"
    try:
        if plot_png(g, png):
            figures.append(_upload(client, kind, eid, png, f"{g.sample} Temperaturprogramm", have))
    finally:
        try:
            png.unlink()
        except OSError:
            pass
    photos = []
    for ph in g.photos:
        p = Path(ph.get("path") or "")
        if not p.is_file():
            res.warnings.append(f"Foto nicht gefunden: {p}")
            continue
        try:
            photos.append((_upload(client, kind, eid, p, ph.get("caption") or g.sample, have), ph.get("caption", "")))
        except Exception as exc:
            res.warnings.append(f"Foto {p.name}: {exc}")
    user = _user_name(client)
    block = block_html(g, user, figures, photos, now)
    # read the entry just before writing, change only our block and the overview lines
    body = (client.get_json(f"{kind}/{eid}") or {}).get("body") or ""
    new = put_block(body, block)
    new = labbook.set_overview(new, overview_lines(g), f"Stand {now:%Y-%m-%d %H:%M}, {labbook.PROGRAM}")
    if new != body:
        client._request("PATCH", f"{kind}/{eid}", json.dumps({"body": new}).encode("utf-8"), "application/json")
    for m in g.materials:
        if m.item_id:
            try:
                client.link_entries(kind, eid, "items", int(m.item_id))
            except Exception as exc:
                res.warnings.append(f"Link zu {m.name}: {exc}")
    res.link = elab.entry_link(client.cfg, kind, eid)
    if do_book:
        bc = book_client or client
        for m, it in plan(g, stock).bookings:
            try:
                b = B.Booking(it.id, it.title, g.sample, booking_slot(m), float(m.mass_mg),
                              g.date or now.strftime("%Y-%m-%d"))
                txt = B.book(bc, b)
                res.booked.append(txt or f"{it.title}: schon gebucht")
            except Exception as exc:
                res.warnings.append(f"Abbuchung {m.name}: {exc}")
    return res
