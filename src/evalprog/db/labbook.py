"""Lab book entries (elabFTW) in one structure for all tabs, as in ``LABBOOK_STYLE.md``.

Every export becomes one table row inside the day block of the measurement::

    <details class="mce-accordion"><summary>Messtag 2026-12-03</summary>
      <h3>R(H) kontinuierlich</h3>
      <table> header row | row | row ... </table>
    </details>

A row always has the same parts, in this order (empty parts are left out):
title, stamp, note, ``Messparameter`` (short list), ``Ergebnisse`` (table), footer
(data paths and Ref); the figure on the right.

Which parameters and results a technique shows is set in :mod:`evalprog.db.labbook_config`.
This module has no Qt and no network code: :func:`insert_row` works on the HTML text.
"""

from __future__ import annotations

import html
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from . import labbook_config as cfg

PROGRAM = "Auswerteprogramm"
ROW_WIDTH = "40%"
IMG_WIDTH = 600
LONG_LIST = 8          # from this many lines on, a list/table goes into an accordion
LONG_NOTE = 400        # characters

TABLE_HEAD = ('<table style="width: 100%; border-collapse: collapse;" border="1"><tbody>\n'
              f'<tr><td style="width: {ROW_WIDTH};"><strong>Notizen, Parameter, Auswertung</strong></td>'
              '<td><strong>Abbildung</strong></td></tr>\n')
TABLE_TAIL = "</tbody></table>"

_UNITS = {"deg": "°", "degree": "°", "Ohm": "Ω", "ohm": "Ω", "um": "µm", "uA": "µA", "uV": "µV",
          "Ohm cm": "Ω cm", "Ohm m": "Ω m", "arcsec": "″", "1/A": "1/Å"}
_PREFIX = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "M": 1e6, "G": 1e9}
_SI_BASE = ("A", "V", "Hz", "Ω", "m", "s")
_SI_STEPS = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
MINUS = "−"


# ------------------------------------------------------------------ numbers
def unit_text(u) -> str:
    u = str(u or "").strip()
    return _UNITS.get(u, u)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _split_unit(u: str):
    """(factor to the base unit, base) for prefixable units, else (1, None): 'µA' -> (1e-6, 'A')."""
    for base in _SI_BASE:
        if u == base:
            return 1.0, base
        if u.endswith(base) and u[:-len(base)] in _PREFIX and len(u) == len(base) + 1:
            return _PREFIX[u[:-len(base)]], base
    return 1.0, None


def si(values, unit: str):
    """Scale numbers to a sensible SI prefix: ([1e-5], 'A') -> ([10.0], 'µA')."""
    unit = unit_text(unit)
    f, base = _split_unit(unit)
    nums = [v for v in values if _is_num(v)]
    if base is None or not nums:
        return list(values), unit
    ref = max(abs(v * f) for v in nums)
    if ref == 0:
        return list(values), unit
    for step, p in _SI_STEPS:
        if ref >= step * 0.9995:
            break
    if base == "m" and p in ("k", "M", "G"):
        step, p = 1.0, ""
    if base == "m" and p == "p":                     # film thickness / roughness: 0.4 nm, not 400 pm
        step, p = 1e-9, "n"
    return [v * f / step if _is_num(v) else v for v in values], p + base


def num(v, sig: int = 5) -> str:
    """Number with ``sig`` significant digits, minus sign U+2212."""
    if not _is_num(v):
        return str(v)
    s = f"{v:.{sig}g}"
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}·10^{int(e)}"
    return s.replace("-", MINUS)


def value_error(v, e=None) -> str:
    """``1.234 ± 0.012``: error 2 significant digits, value rounded to the same place."""
    if not _is_num(v):
        return str(v)
    if not _is_num(e) or e <= 0:
        return num(v)
    if v and e < 1e-9 * abs(v):          # error numerically zero (undetermined fit parameter)
        return num(v)
    exp = math.floor(math.log10(abs(e))) - 1
    big = max(abs(v), abs(e))
    if big >= 1e5 or big < 1e-3:                      # scientific: common power of ten
        p = math.floor(math.log10(big))
        return f"({value_error(v / 10 ** p, e / 10 ** p)})·10^{p}"
    dec = max(0, -exp)
    return (f"{round(v, -exp):.{dec}f} ± {round(e, -exp):.{dec}f}").replace("-", MINUS)


# ------------------------------------------------------------------ content
@dataclass
class Row:
    """One lab book row (= one export)."""

    title: str
    technique: str = ""
    params: list = field(default_factory=list)      # (name, value text, unit)
    results: list = field(default_factory=list)     # (name, value text, unit)
    note: str = ""
    user: str = ""
    data: list = field(default_factory=list)        # data paths (text)
    figures: list = field(default_factory=list)     # image URLs
    ref: str = ""
    when: datetime | None = None
    day: str = ""                                   # JJJJ-MM-TT of the measurement
    summary: dict = field(default_factory=dict)     # column of the thin-film summary table -> [(label, text)]
    placed: str = ""                                # where the row went (set when written)
    key: list = field(default_factory=list)         # main results 'name = value unit' (KEY_RESULTS)
    archive: list = field(default_factory=list)     # chair-drive archive folder(s) of the evaluation
    details: list = field(default_factory=list)     # (accordion title, text): evaluation settings
    mp: str = ""                                    # measurement-plan task of the raw file, e.g. 'MP-007'

    @property
    def section(self) -> str:
        return cfg.SECTIONS[cfg.technique(self.technique)["section"]]


def new_ref(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"ap/{now:%Y%m%d-%H%M}-{os.urandom(3).hex()}"


_DAY_RE = re.compile(r"(?<!\d)(20\d\d)[-_]?(\d\d)[-_]?(\d\d)(?!\d)")


def day_of(ms, today: date | None = None) -> str:
    """Day of the measurement: from the file name (JJJJMMTT_…), else ``measured_at``, else today."""
    for m in ms:
        for p in [m.raw_path] if getattr(m, "raw_path", None) else []:
            hit = _DAY_RE.search(Path(str(p)).name)
            if hit:
                try:
                    return date(*map(int, hit.groups())).isoformat()
                except ValueError:
                    pass
    for m in ms:
        if getattr(m, "measured_at", None):
            return str(m.measured_at)[:10]
    return (today or date.today()).isoformat()


def _match(key: str, pattern: str) -> bool:
    return key.startswith(pattern[:-1]) if pattern.endswith("*") else key == pattern


def _lookup(m, source: str):
    """Value and unit of a parameter: results first, then settings (several sources with '|')."""
    for s in source.split("|"):
        for r in m.results:
            if r.key == s and not r.label and r.value not in (None, ""):
                return r.value, r.unit
        st = m.settings or {}
        if s in st and st[s] not in (None, "", [], ()):
            return st[s], None
    return None, None


def _param_text(values, unit: str) -> tuple[str, str]:
    """Several measurements: one value, a list of up to 5, or the range."""
    flat, pairs = [], []
    for v in values:
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v):
            pairs.append(tuple(v))
        else:
            flat.append(v)
    if pairs and not flat:
        vals, u = si([x for p in pairs for x in p], unit)
        it = iter(vals)
        texts = list(dict.fromkeys(f"{num(a)} – {num(b)}" for a, b in zip(it, it)))
        return "; ".join(texts), u
    nums = [v for v in flat if _is_num(v)]
    if nums and len(nums) == len(flat):
        vals, u = si(nums, unit)
        uniq = sorted({float(f"{v:.4g}") for v in vals})
        if len(uniq) == 1:
            return num(uniq[0], 4), u
        if len(uniq) <= 5:
            return ", ".join(num(v, 4) for v in uniq), u
        return f"{num(uniq[0], 4)} … {num(uniq[-1], 4)} ({len(uniq)} Werte)", u
    texts = list(dict.fromkeys(str(v) for v in flat))
    return "; ".join(texts), unit_text(unit)


def params_of(technique: str, ms) -> list:
    """(name, value text, unit) of the configured parameters found in the measurements."""
    out = []
    for name, source, unit in cfg.technique(technique)["params"]:
        vals, units = [], []
        for m in ms:
            v, u = _lookup(m, source)
            if v is not None:
                vals.append(v)
                units.append(u)
        if not vals:
            continue
        u = next((x for x in units if x), None) or unit
        text, u = _param_text(vals, u)
        if text:
            out.append((name, text, u))
    return out


def _results_of_one(technique: str, m, prefix: str, pats=None) -> list:
    pats = cfg.technique(technique)["results"] if pats is None else pats
    hide = set(cfg.technique(technique).get("hide") or ())
    have = {(r.key, r.label) for r in m.results}

    def per_peak(r):   # single reflection while the mean over the reflections exists
        return bool(r.label) and " (" in r.label and (r.key, r.label.split(" (")[0]) in have

    picked = []
    for r in m.results:
        if r.value in (None, "") or per_peak(r) or r.key in hide:
            continue
        if not pats:
            if _is_num(r.value):
                picked.append((0, r))
            continue
        for i, p in enumerate(pats):
            if _match(r.key, p) and (_is_num(r.value) or not p.endswith("*")):
                picked.append((i, r))
                break
    picked.sort(key=lambda x: x[0])
    if not pats:
        picked = picked[:6]
    out = []
    for _, r in picked:
        name = r.key[4:] if r.key.startswith("fit:") else r.key
        if r.label:
            name += f" [{r.label}]"
        if _is_num(r.value):
            (v, e), u = si([r.value, r.error if _is_num(r.error) else None], r.unit or "")
            text = value_error(v, e)
        else:
            text, u = str(r.value), unit_text(r.unit)
        out.append((prefix + name, text, u))
    return out


def results_of(technique: str, ms) -> list:
    out = []
    for m in ms:
        tech = m.technique or technique
        prefix = ""
        if len(ms) > 1:
            lab = m.label or (Path(str(m.raw_path)).stem if m.raw_path else "")
            prefix = f"{lab}: " if lab else ""
        out += _results_of_one(tech, m, prefix)
    return out


def build_row(technique: str, ms, title: str, note: str = "", user: str = "", data=(), figures=(),
              ref: str = "", when: datetime | None = None, with_results: bool = True,
              archive=()) -> Row:
    """Row of the lab book for the measurements ``ms`` of one export."""
    when = when or datetime.now()
    tech_ms = [m for m in ms if (m.technique or technique) == technique] or list(ms)
    mp = mp_of(tech_ms)
    if mp and not title.strip().upper().startswith(mp):
        title = f"{mp} · Auswertung: {title}"       # LABBOOK_STYLE.md 2.4: evaluation of a plan task
    return Row(title=title, technique=technique, params=params_of(technique, tech_ms),
               results=results_of(technique, ms) if with_results else [], note=note, user=user,
               data=list(dict.fromkeys(str(d) for d in data if d)), figures=list(figures),
               ref=ref or new_ref(when), when=when, day=day_of(ms, when.date()),
               summary=summary_of(technique, tech_ms),
               key=key_lines(technique, tech_ms) if with_results else [],
               archive=list(dict.fromkeys(str(a) for a in archive if a)),
               details=details_of(technique, tech_ms), mp=mp)


_MP_RE = re.compile(r"(?<![A-Za-z0-9])MP[-_ ]?(\d{1,4})(?!\d)", re.I)


def mp_of(ms) -> str:
    """Measurement-plan task of the raw file(s) (file name ``MP7_…`` / ``…_MP007_…``) as 'MP-007'."""
    found = []
    for m in ms:
        if getattr(m, "raw_path", None):
            hit = _MP_RE.search(Path(str(m.raw_path)).name)
            if hit:
                found.append(f"MP-{int(hit.group(1)):03d}")
    return found[0] if found and len(set(found)) == 1 else ""


DETAIL_LINES = 60       # at most this many settings lines per accordion


def _short(v, n: int = 120) -> str:
    t = ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
    t = t.replace("\n", " ")
    return t if len(t) <= n else t[:n - 1] + "…"


def details_of(technique: str, ms) -> list:
    """[(accordion title, text)]: all evaluation settings that are not already shown as a parameter,
    so that an evaluation can be reproduced from the lab book (LABBOOK_STYLE.md 2.4, 'Details')."""
    shown = {s for _, source, _ in cfg.technique(technique)["params"] for s in source.split("|")}
    lines = []
    for m in ms:
        pre = ""
        if len(ms) > 1:
            lab = m.label or (Path(str(m.raw_path)).stem if m.raw_path else "")
            pre = f"[{lab}] " if lab else ""
        for k, v in (m.settings or {}).items():
            if k in shown or str(k).startswith("_") or v in (None, "", [], ()):
                continue
            lines.append(f"{pre}{k} = {_short(v)}")
    if not lines:
        return []
    if len(lines) > DETAIL_LINES:
        lines = lines[:DETAIL_LINES] + [f"… ({len(lines) - DETAIL_LINES} weitere)"]
    return [("Auswertungseinstellungen", "\n".join(lines))]


def summary_of(technique: str, ms) -> dict:
    """Values for the summary table of the thin-film template: column -> [(label, text)]."""
    out: dict = {}
    for rule in cfg.THIN_FILM["summary"].get(technique, []):
        pat, col, unit = (tuple(rule) + (None,))[:3]
        for m in ms:
            have = {(r.key, r.label) for r in m.results}
            for r in m.results:
                if not _match(r.key, pat) or not _is_num(r.value):
                    continue
                if unit is not None and (r.unit or "") != unit:
                    continue
                if r.label and "(" in r.label and (r.key, r.label.split(" (")[0]) in have:
                    continue                    # single reflection; the mean is used
                out.setdefault(col, []).append((r.label, value_error(r.value, r.error)))
    return out


def key_results(technique: str, ms) -> list:
    """(name, value text, unit) of the main results (``labbook_config.KEY_RESULTS``) of the
    measurements of ``technique``; [] for a technique without key results."""
    pats = cfg.KEY_RESULTS.get(technique)
    if not pats:
        return []
    ms = [m for m in ms if (m.technique or technique) == technique]
    out = []
    for m in ms:
        prefix = ""
        if len(ms) > 1:
            lab = m.label or (Path(str(m.raw_path)).stem if m.raw_path else "")
            prefix = f"{lab}: " if lab else ""
        out += [r for r in _results_of_one(technique, m, prefix, pats) if _is_num_text(r[1])]
    return out


def _is_num_text(text: str) -> bool:
    return bool(re.match(r"^\(?[-+−]?\d", str(text).strip()))


def key_lines(technique: str, ms) -> list:
    """Key results as short lines 'name = value unit' (plot label, left cell of a thin-film entry)."""
    return [f"{n} = {t}" + (f" {u}" if u else "") for n, t, u in key_results(technique, ms)]


# ------------------------------------------------------------------ HTML
def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _qty(name, text, unit) -> str:
    return f"{_esc(name)} = {_esc(text)}" + (f" {_esc(unit)}" if unit else "")


def _accordion(summary: str, inner: str) -> str:
    return f'<details class="mce-accordion"><summary>{_esc(summary)}</summary>{inner}</details>'


def _results_table(rows) -> str:
    out = ['<table style="border-collapse: collapse;" border="1"><tbody>',
           "<tr><td><strong>Größe</strong></td><td><strong>Wert</strong></td><td><strong>Einheit</strong></td></tr>"]
    out += [f"<tr><td>{_esc(n)}</td><td>{_esc(v)}</td><td>{_esc(u)}</td></tr>" for n, v, u in rows]
    out.append("</tbody></table>")
    return "".join(out)


def row_html(row: Row) -> str:
    """``<tr>`` for the section table (LABBOOK_STYLE.md 2.4)."""
    right = "".join(f'<p><img src="{_esc(u)}" alt="{_esc(row.title)}" width="{IMG_WIDTH}" /></p>'
                    for u in row.figures)
    return (f'<tr><td style="vertical-align: top; width: {ROW_WIDTH};">' + _left_html(row)
            + f'</td><td style="vertical-align: top;">{right}</td></tr>')


def _left_html(row: Row) -> str:
    """Title, stamp, note, Messparameter, Ergebnisse, footer: the text part of every export."""
    when = row.when or datetime.now()
    left = [f"<p><strong>{_esc(row.title)}</strong><br /><em>{when:%Y-%m-%d %H:%M}, "
            + (f"{_esc(row.user)}, " if row.user else "") + f"{PROGRAM}</em></p>"]
    if row.note:
        note = "<p>" + _esc(row.note).replace("\n", "<br />") + "</p>"
        left.append(_accordion("Notiz", note) if len(row.note) >= LONG_NOTE else note)
    if row.params:
        items = "<ul>" + "".join(f"<li>{_qty(*p)}</li>" for p in row.params) + "</ul>"
        left.append("<p><strong>Messparameter</strong></p>"
                    + (_accordion("Messparameter", items) if len(row.params) >= LONG_LIST else items))
    if row.results:
        left.append("<p><strong>Ergebnisse</strong></p>")
        if len(row.results) >= LONG_LIST:
            left.append("<ul>" + "".join(f"<li>{_qty(*r)}</li>" for r in row.results[:3]) + "</ul>")
            left.append(_accordion(f"Ergebnisse ({len(row.results)} Zeilen)", _results_table(row.results)))
        else:
            left.append(_results_table(row.results))
    for title, text in row.details:
        left.append(_accordion(title, f"<pre>{_esc(text)}</pre>"))
    foot = []
    if row.data:
        foot.append("Daten: " + ", ".join(_esc(d) for d in row.data))
    if row.archive:
        foot.append("Archiv: " + ", ".join(_esc(d) for d in row.archive))
    if row.ref:
        foot.append(f"Ref: {_esc(row.ref)}")
    if foot:
        left.append("<p><em>" + " · ".join(foot) + "</em></p>")
    return "".join(left)


# ------------------------------------------------------------------ placing a row in the body
_GAP = r"(?:\s|&nbsp;|<[^>]+>)*"           # whitespace and inline tags (TinyMCE reformats)


def _pairs(text: str, tag: str, start: int = 0, end: int | None = None) -> list:
    """(open start, close end, depth) of every ``<tag>…</tag>`` in text[start:end]."""
    end = len(text) if end is None else end
    stack, out = [], []
    for m in re.finditer(rf"<(/?){tag}\b[^>]*>", text[start:end], re.I):
        if m.group(1):
            if stack:
                s = stack.pop()
                out.append((s, start + m.end(), len(stack)))
        else:
            stack.append(start + m.start())
    return out


def _day_re(day: str):
    return re.compile(rf"<summary[^>]*>{_GAP}(?:Messprogramm:\s*)?Messtag\s*{re.escape(day)}{_GAP}</summary>",
                      re.I)


def _find_day(body: str, day: str):
    """(start, end) of the day accordion, ``end`` = position of its closing ``</details>``."""
    m = _day_re(day).search(body)
    if not m:
        return None
    best = None
    for s, e, _ in _pairs(body, "details"):
        if s < m.start() and e > m.end() and (best is None or s > best[0]):
            best = (s, e)
    if best is None:
        return None
    return best[0], best[1] - len("</details>")


def _find_ref_row(body: str, ref: str):
    i = body.find(f"Ref: {ref}")
    if i < 0:
        return None
    rows = [(s, e, d) for s, e, d in _pairs(body, "tr") if s < i < e]
    return min(rows, key=lambda x: x[2])[:2] if rows else None


PREV_TITLE = "Previous evaluations"


def _inner(frag: str, tag: str) -> str:
    """Content of ``<tag …>…</tag>`` (a ``<details>`` without its ``<summary>``)."""
    m = re.match(rf"\s*<{tag}\b[^>]*>", frag, re.I)
    inner = frag[m.end():] if m else frag
    inner = re.sub(rf"</{tag}>\s*$", "", inner, flags=re.I)
    if tag == "details":
        inner = re.sub(r"^\s*<summary[^>]*>.*?</summary>", "", inner, count=1, flags=re.S | re.I)
    return inner


def _hoist_previous(frag: str):
    """(fragment without its 'Previous evaluations' accordion, the items inside that accordion)."""
    for s, e, _ in sorted(_pairs(frag, "details"), key=lambda x: x[0]):
        sm = re.match(r"<details[^>]*>\s*<summary[^>]*>(.*?)</summary>", frag[s:e], re.S | re.I)
        if sm and _text(sm.group(1)).startswith(PREV_TITLE):
            return frag[:s] + frag[e:], _inner(frag[s:e], "details")
    return frag, ""


def _previous_item(inner: str, ref: str, figs: str = "") -> str:
    """The superseded evaluation ``inner`` as a collapsed item. Its Ref is renamed so that the
    live row stays the only one that carries the Ref; items of earlier rounds are flattened."""
    inner = inner.replace(f"Ref: {ref}", f"Ref (earlier): {ref}")
    figs = figs.replace(f"Ref: {ref}", f"Ref (earlier): {ref}")
    clean, older = _hoist_previous(inner)
    txt = _text(clean)
    day = re.search(r"\d{4}-\d\d-\d\d(?: \d\d:\d\d)?", txt)
    strong = re.search(r"<strong>(.*?)</strong>", clean, re.S | re.I)
    label = " · ".join(x for x in (day.group(0) if day else "", _text(strong.group(1)) if strong else "") if x)
    return (f'<details class="mce-accordion"><summary>{_esc(label or "earlier evaluation")}</summary>'
            f"{clean}{figs}</details>{older}")


def _previous_html(items) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    return f'<details class="mce-accordion"><summary>{PREV_TITLE}</summary>{"".join(items)}</details>'


def _with_previous(tr: str, old: str, ref: str) -> str:
    """New row ``tr`` with the superseded row ``old`` (same Ref) kept in a collapsed
    'Previous evaluations' block at the bottom of its left cell."""
    oc, nc = _top_cells(old, 0, len(old)), _top_cells(tr, 0, len(tr))
    if not oc or not nc:
        return tr
    figs = _inner(old[oc[1][0]:oc[1][1]], "td") if len(oc) > 1 else ""
    item = _previous_item(_inner(old[oc[0][0]:oc[0][1]], "td"), ref, figs)
    pos = nc[0][1] - len("</td>")
    return tr[:pos] + _previous_html([item]) + tr[pos:]


def _section_pos(body: str, b0: int, b1: int, section: str) -> int:
    """Where a new section heading goes in a day block: before the first existing section that
    comes later in ``cfg.SECTIONS`` (thematic order), else at the end."""
    order = list(cfg.SECTIONS.values())
    if section not in order:
        return b1
    mine = order.index(section)
    for m in re.finditer(r"<h3[^>]*>(.*?)</h3>", body[b0:b1], re.S | re.I):
        name = _text(m.group(1))
        if name in order and order.index(name) > mine:
            return b0 + m.start()
    return b1


def new_day_block(day: str, section: str, tr: str) -> str:
    return (f'<details class="mce-accordion"><summary>Messtag {day}</summary>\n'
            f"<h3>{_esc(section)}</h3>\n{TABLE_HEAD}{tr}\n{TABLE_TAIL}\n</details>")


def insert_row(body: str, day: str, section: str, tr: str, ref: str = "") -> str:
    """Body with the row ``tr`` placed in the table of ``section`` in the block of ``day``.

    A row with the same Ref (the same evaluation sent again) is replaced; the old row stays
    in a collapsed 'Previous evaluations' block at the bottom of the new one. Missing day
    blocks (at the end), sections (in thematic order within the day) and tables are
    created; nothing else is changed.
    """
    body = body or ""
    if ref:
        hit = _find_ref_row(body, ref)
        if hit:
            tr = _with_previous(tr, body[hit[0]:hit[1]], ref)
            return body[:hit[0]] + tr + body[hit[1]:]
    blk = _find_day(body, day)
    if blk is None:
        sep = "\n" if body and not body.endswith("\n") else ""
        return body + sep + new_day_block(day, section, tr)
    b0, b1 = blk
    h3 = re.compile(rf"<h3[^>]*>{_GAP}{re.escape(_esc(section))}{_GAP}</h3>|"
                    rf"<h3[^>]*>{_GAP}{re.escape(section)}{_GAP}</h3>", re.I)
    m = h3.search(body, b0, b1)
    if m is None:
        add = f"<h3>{_esc(section)}</h3>\n{TABLE_HEAD}{tr}\n{TABLE_TAIL}\n"
        pos = _section_pos(body, b0, b1, section)
        return body[:pos] + add + body[pos:]
    nxt = re.compile(r"<h[1-3]\b", re.I).search(body, m.end(), b1)
    stop = nxt.start() if nxt else b1
    tables = [(s, e) for s, e, d in _pairs(body, "table", m.end(), stop) if d == 0]
    if not tables:
        add = f"\n{TABLE_HEAD}{tr}\n{TABLE_TAIL}"
        return body[:m.end()] + add + body[m.end():]
    s, e = tables[0]
    close = body.rfind("</tbody>", s, e)
    pos = close if close >= 0 else e - len("</table>")
    return body[:pos] + tr + "\n" + body[pos:]


# ------------------------------------------------------------------ thin films: fixed places
def _text(fragment: str) -> str:
    t = re.sub(r"<[^>]+>", " ", fragment or "")
    return re.sub(r"\s+", " ", html.unescape(t).replace("\xa0", " ")).strip()


def _top_cells(body: str, s: int, e: int) -> list:
    """(start, end) of the cells of the row body[s:e] (not those of nested tables)."""
    return [(cs, ce) for cs, ce, d in _pairs(body, "td", s, e) if d == 0]


def _top_rows(body: str, s: int, e: int) -> list:
    return [(rs, re_) for rs, re_, d in _pairs(body, "tr", s, e) if d == 0]


def find_char_table(body: str):
    """(start, end) of the characterisation table of a thin-film entry: the table whose rows
    have 'Overview:' / 'Detailed Information' in their right cell."""
    tables = sorted(_pairs(body, "table"), key=lambda x: x[0])
    for s, e, d in tables:
        for rs, re_ in _top_rows(body, s, e):
            cells = _top_cells(body, rs, re_)
            if len(cells) >= 2:
                t = _text(body[cells[1][0]:cells[1][1]])
                if t.startswith("Overview") or "Detailed Information" in t:
                    return s, e
    # older entries with empty right cells: the table whose rows name at least two methods
    labels = [_slot_re(x) for x in set(cfg.THIN_FILM["slots"].values())]
    for s, e, d in tables:
        n = 0
        for rs, re_ in _top_rows(body, s, e):
            cells = _top_cells(body, rs, re_)
            if len(cells) >= 2:
                left = _text(body[cells[0][0]:cells[0][1]])
                n += (len(left) < 200 and "programm" not in left.lower()     # not a lab book row
                      and any(p.search(left) for p in labels))
        if n >= 2:
            return s, e
    return None


def characterisation_table(template_body: str) -> str | None:
    """HTML of the characterisation table of a template (to add it to an entry that lacks it)."""
    t = find_char_table(template_body or "")
    return template_body[t[0]:t[1]] if t else None


def _slot_re(label: str):
    return re.compile(rf"(?<![\w(]){re.escape(label)}(?![\w)])", re.I)


def find_slot(body: str, label: str, left: bool = False):
    """(start, end) of the right cell (``left``: the left cell) of the row of method ``label``
    in the characterisation table."""
    t = find_char_table(body)
    if t is None:
        return None
    pat = _slot_re(label)
    for rs, re_ in _top_rows(body, *t):
        cells = _top_cells(body, rs, re_)
        if len(cells) >= 2 and pat.search(_text(body[cells[0][0]:cells[0][1]])):
            return cells[0] if left else cells[1]
    return None


def key_html(row: Row) -> str:
    """Main results of an export for the left cell of its method row (thin-film entry)."""
    if not row.key:
        return ""
    when = row.when or datetime.now()
    lines = "<br />".join(_esc(x) for x in row.key)
    return (f"<p><strong>{when:%Y-%m-%d}</strong><br />{lines}<br />"
            f"<span style=\"font-size: 70%; color: #888888;\">Ref: {_esc(row.ref)}</span></p>")


def _empty_slot_row(label: str) -> str:
    return (f"<tr><td>{_esc(label)}</td><td><p>Overview:</p>"
            '<details class="mce-accordion"><summary>Detailed Information</summary></details></td></tr>')


def ensure_slot(body: str, label: str, template_table: str | None = None) -> str:
    """Body in which the characterisation table (from the template) and the row of ``label`` exist."""
    if find_slot(body, label):
        return body
    t = find_char_table(body)
    if t is None:
        table = template_table or f'<table border="1"><tbody>{_empty_slot_row(label)}</tbody></table>'
        sep = "\n" if body and not body.endswith("\n") else ""
        body = body + sep + table
        if find_slot(body, label):
            return body
        t = find_char_table(body)
    s, e = t
    # end of the table's own rows (a nested results table has its own </tbody>)
    tb = [x for x in _pairs(body, "tbody", s, e) if x[2] == 0 and not any(
        a < x[0] < b for a, b, d in _pairs(body, "table", s + 1, e) if d == 0)]
    pos = tb[-1][1] - len("</tbody>") if tb else e - len("</table>")
    return body[:pos] + _empty_slot_row(label) + "\n" + body[pos:]


def _innermost(body: str, tag: str, i: int):
    hits = [(s, e) for s, e, _ in _pairs(body, tag) if s < i < e]
    return max(hits, key=lambda x: x[0]) if hits else None


def remove_ref(body: str, ref: str, keep: dict | None = None) -> str:
    """Remove an earlier thin-film export with this Ref (overview paragraph and detail accordion).
    ``keep``, if given, receives the removed figure paragraph (``figs``) and detail accordion
    (``detail``) so that the caller can keep them as a previous evaluation."""
    for _ in range(10):
        i = body.find(f"Ref: {ref}")
        if i < 0:
            break
        p = _innermost(body, "p", i)
        d = _innermost(body, "details", i)
        if p and "<img" in body[p[0]:p[1]]:
            hit = p
            if keep is not None:
                keep["figs"] = keep.get("figs", "") + body[p[0]:p[1]]
        elif d and not ("Detailed Information" in _text(body[d[0]:body.find("</summary>", d[0]) + 10])):
            hit = d
            if keep is not None:
                keep["detail"] = body[d[0]:d[1]]
        elif p:
            hit = p
        else:
            break
        body = body[:hit[0]] + body[hit[1]:]
    return body


def thin_film_html(row: Row, previous: str = "") -> tuple[str, str]:
    """(overview, detail) of an export into a thin-film entry: figure + caption under 'Overview:',
    parameters and results as an accordion inside 'Detailed Information'. ``previous`` is the
    collapsed block of superseded evaluations of the same Ref."""
    when = row.when or datetime.now()
    imgs = "<br />".join(f'<img src="{_esc(u)}" alt="{_esc(row.title)}" width="{IMG_WIDTH}" />'
                         for u in row.figures)
    cap = f"<em>{_esc(row.title)}, {when:%Y-%m-%d} · Ref: {_esc(row.ref)}</em>"
    overview = f"<p>{imgs}<br />{cap}</p>" if imgs else f"<p>{cap}</p>"
    detail = _accordion(f"{row.title} ({when:%Y-%m-%d})", _left_html(row) + previous)
    return overview, detail


def insert_thin_film(body: str, label: str, row: Row, template_table: str | None = None) -> str:
    """Body with the export ``row`` in the fixed place of method ``label`` (thin-film entry).
    An export with the same Ref is replaced and kept in the collapsed 'Previous evaluations'
    block of the new one; text written by hand stays as it is."""
    keep: dict = {}
    body = remove_ref(body or "", row.ref, keep) if row.ref else (body or "")
    previous = ""
    if keep.get("detail"):
        old = _inner(keep["detail"], "details")
        previous = _previous_html([_previous_item(old, row.ref, keep.get("figs", ""))])
    body = ensure_slot(body, label, template_table)
    key = key_html(row)
    if key:                                          # main results under the method name (left cell)
        ls, le = find_slot(body, label, left=True)
        body = body[:le - len("</td>")] + key + body[le - len("</td>"):]
    cs, ce = find_slot(body, label)
    overview, detail = thin_film_html(row, previous)
    det = None
    for s, e, d in _pairs(body, "details", cs, ce):
        if d == 0 and "Detailed Information" in _text(body[s:body.find("</summary>", s) + 10]):
            det = (s, e)
            break
    if det is None:
        end = ce - len("</td>")
        add = overview + '<details class="mce-accordion"><summary>Detailed Information</summary>' + detail + "</details>"
        return body[:end] + add + body[end:]
    ds, de = det
    inner_end = de - len("</details>")
    body = body[:inner_end] + detail + body[inner_end:]
    return body[:ds] + overview + body[ds:]


def summary_table(body: str):
    """(start, end) of the template's results bar ('Parameter | $d$ in nm | … | $RRR$')."""
    for s, e, d in sorted(_pairs(body, "table"), key=lambda x: x[0]):
        rows = _top_rows(body, s, e)
        if rows:
            cells = _top_cells(body, *rows[0])
            if cells and _text(body[cells[0][0]:cells[0][1]]).lower() == "parameter":
                return s, e
    return None


def ensure_summary_table(body: str, template_body: str | None) -> str:
    """Older thin-film entries without the results bar under the growth parameters: add the one
    of the template, right before the characterisation table (where the template has it)."""
    if summary_table(body) or not template_body:
        return body
    t = summary_table(template_body)
    if t is None:
        return body
    table = template_body[t[0]:t[1]]
    c = find_char_table(body)
    pos = c[0] if c else len(body)
    return body[:pos] + table + "\n<p> </p>\n" + body[pos:]


def fill_summary(body: str, summary: dict) -> tuple[str, list, list]:
    """Write results into the empty cells of the template's summary table
    ('Parameter | $d$ in nm | … | $RRR$'). Returns (body, filled, skipped) with column names."""
    filled, skipped = [], []
    if not summary:
        return body, filled, skipped
    t = summary_table(body)
    if t is None:
        return body, filled, list(summary)
    table = _top_rows(body, *t)

    def colname(t):
        return t.replace("$", "").split(" in ")[0].strip()

    head = [colname(_text(body[a:b])) for a, b in _top_cells(body, *table[0])]
    edits = []                                       # (cell start, cell end, text)
    for col, entries in summary.items():
        if col not in head:
            skipped.append(col)
            continue
        j = head.index(col)
        data = table[1:]
        for label, text in entries:
            if len(data) == 1:
                rows = data
            else:
                rows = [r for r in data if label and label.lower() in
                        _text(body[_top_cells(body, *r)[0][0]:_top_cells(body, *r)[0][1]]).lower()]
            if len(rows) != 1:
                skipped.append(f"{col} [{label}]" if label else col)
                continue
            cells = _top_cells(body, *rows[0])
            if j >= len(cells) or _text(body[cells[j][0]:cells[j][1]]):
                skipped.append(f"{col} [{label}]" if label else col)   # not empty: written by hand
                continue
            if any(c[0] == cells[j][0] for c in edits):
                continue
            edits.append((cells[j][0], cells[j][1], text))
            filled.append(col)
    for a, b, text in sorted(edits, reverse=True):
        open_end = body.find(">", a) + 1
        body = body[:open_end] + _esc(text) + body[b - len("</td>"):]
    return body, filled, skipped


def figure_name(sample: str, technique: str, when: datetime | None = None, mp: str = "") -> str:
    """``<Probe>_<Schlüssel>_<JJJJMMTT-HHMM>[_MP007].png`` (LABBOOK_STYLE.md 4)."""
    when = when or datetime.now()
    key = cfg.technique(technique)["section"]
    safe = re.sub(r"[^\w\-]+", "_", sample or "Probe").strip("_") or "Probe"
    suffix = "_" + mp.replace("-", "") if mp else ""
    return f"{safe}_{key}_{when:%Y%m%d-%H%M}{suffix}.png"


# ------------------------------------------------------------------ Refs that survive a restart
_REF_RE = re.compile(r"Ref:\s*((?:ap|mp)/\d{8}-\d{4}-[0-9a-f]{6})", re.I)


def refs_in(body: str) -> list:
    """Every live Ref of the entry (not the 'Ref (earlier)' of superseded evaluations), in order."""
    return list(dict.fromkeys(m.group(1) for m in _REF_RE.finditer(body or "")))


def find_ref(body: str, title: str, data=()) -> str:
    """Ref of an earlier export with this title (and these data files) in the entry, '' if none.

    The Ref is read from the entry itself, so sending the same evaluation again replaces its row,
    also after a restart of the program, on another computer or from another tab. The title is
    compared as shown (LABBOOK_STYLE.md 5.3: the same evaluation has the same Ref)."""
    want = _text(_esc(title)) if title else ""
    data = [str(d) for d in data if d]
    found = ""
    for ref in refs_in(body):
        texts = []
        for m in re.finditer(re.escape(f"Ref: {ref}"), body):
            ctx = _innermost(body, "tr", m.start()) or _innermost(body, "p", m.start())
            texts.append(_text(body[ctx[0]:ctx[1]]) if ctx else "")
            d = _innermost(body, "details", m.start())          # thin-film detail accordion
            if d:
                texts.append(_text(body[d[0]:d[1]]))
        if any(want and want in t for t in texts) and (not data or any(all(x in t for x in data) for t in texts)):
            found = ref
    return found


# ------------------------------------------------------------------ head block 'Übersicht'
OVERVIEW = "Übersicht"
_OV_RE = re.compile(rf"<h2[^>]*>{_GAP}{OVERVIEW}{_GAP}</h2>.*?<hr\s*/?>", re.S | re.I)
_OLD_LOC_RE = re.compile(r"<p[^>]*>\s*<strong>\s*Data location \(Evaluation Program\):\s*</strong>.*?</p>\s*",
                         re.S | re.I)


def _ov_lines(block: str) -> list:
    """[(key, paragraph html)] of the lines of an Übersicht block (key = the bold text, no colon)."""
    out = []
    for m in re.finditer(r"<p[^>]*>.*?</p>", block, re.S | re.I):
        st = re.search(r"<strong[^>]*>(.*?)</strong>", m.group(0), re.S | re.I)
        key = _text(st.group(1)).rstrip(":").strip() if st else ""
        out.append((key, m.group(0)))
    return out


def set_overview(body: str, lines: dict, stand: str = "") -> str:
    """Body with the lines ``lines`` (key -> inner html after the bold key) in the head block
    'Übersicht' (LABBOOK_STYLE.md 2.1). Lines of other programs stay as they are, the old
    'Data location (Evaluation Program)' paragraph is taken over and removed."""
    body = body or ""
    m = _OV_RE.search(body)
    old = _ov_lines(m.group(0)) if m else []
    if m is None:
        loc = _OLD_LOC_RE.search(body)
        if loc:                                           # old format: drop it, its content is rewritten
            body = body[:loc.start()] + body[loc.end():]
    def is_stand(p):
        return _text(p).startswith("Stand ")
    keep = [(k, p) for k, p in old if not is_stand(p) and k not in lines]
    mine = [(k, f"<p><strong>{_esc(k)}:</strong> {v}</p>") for k, v in lines.items()]
    order = {k: i for i, (k, _) in enumerate(old)}
    allp = sorted(keep + mine, key=lambda kp: order.get(kp[0], 999))
    foot = f"<p><em>{_esc(stand)}</em></p>" if stand else next((p for _, p in old if is_stand(p)), "")
    block = f"<h2>{OVERVIEW}</h2>\n" + "\n".join(p for _, p in allp) + ("\n" + foot if foot else "") + "\n<hr />"
    if m:
        return body[:m.start()] + block + body[m.end():]
    return block + "\n" + body


def ref_info(body: str) -> dict:
    """{Ref: {'title': first bold text or caption, 'figure': True if a figure belongs to it}} of every
    live Ref in the entry (used by the consistency check)."""
    out = {}
    for ref in refs_in(body):
        title, fig = "", False
        for m in re.finditer(re.escape(f"Ref: {ref}"), body):
            ctx = _innermost(body, "tr", m.start()) or _innermost(body, "p", m.start())
            if not ctx:
                continue
            frag = body[ctx[0]:ctx[1]]
            fig = fig or "<img" in frag
            st = re.search(r"<strong[^>]*>(.*?)</strong>", frag, re.S | re.I)
            if st and not title:
                title = _text(st.group(1))
            elif not title:
                title = _text(frag).split(" · Ref:")[0]
        out[ref] = {"title": title, "figure": fig}
    return out


def summary_gaps(body: str) -> list:
    """Column names of the empty cells in the summary table of a thin-film entry ([] without one)."""
    t = summary_table(body)
    if t is None:
        return []
    rows = _top_rows(body, *t)
    if len(rows) < 2:
        return []
    head = [c for c in (x.replace("$", "").split(" in ")[0].strip()
                        for x in (_text(body[a:b]) for a, b in _top_cells(body, *rows[0])))]
    gaps = []
    for r in rows[1:]:
        cells = _top_cells(body, *r)
        for j, (a, b) in enumerate(cells):
            if j and j < len(head) and head[j] and not _text(body[a:b]):
                gaps.append(head[j])
    return list(dict.fromkeys(gaps))
