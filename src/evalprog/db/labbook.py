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


def _results_of_one(technique: str, m, prefix: str) -> list:
    pats = cfg.technique(technique)["results"]
    hide = set(cfg.technique(technique).get("hide") or ())
    have = {(r.key, r.label) for r in m.results}

    def per_peak(r):   # single reflection while the mean over the reflections exists
        return bool(r.label) and "(" in r.label and (r.key, r.label.split(" (")[0]) in have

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
              ref: str = "", when: datetime | None = None, with_results: bool = True) -> Row:
    """Row of the lab book for the measurements ``ms`` of one export."""
    when = when or datetime.now()
    tech_ms = [m for m in ms if (m.technique or technique) == technique] or list(ms)
    return Row(title=title, technique=technique, params=params_of(technique, tech_ms),
               results=results_of(technique, ms) if with_results else [], note=note, user=user,
               data=list(dict.fromkeys(str(d) for d in data if d)), figures=list(figures),
               ref=ref or new_ref(when), when=when, day=day_of(ms, when.date()))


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
    foot = []
    if row.data:
        foot.append("Daten: " + ", ".join(_esc(d) for d in row.data))
    if row.ref:
        foot.append(f"Ref: {_esc(row.ref)}")
    if foot:
        left.append("<p><em>" + " · ".join(foot) + "</em></p>")
    right = "".join(f'<p><img src="{_esc(u)}" alt="{_esc(row.title)}" width="{IMG_WIDTH}" /></p>'
                    for u in row.figures)
    return (f'<tr><td style="vertical-align: top; width: {ROW_WIDTH};">' + "".join(left)
            + f'</td><td style="vertical-align: top;">{right}</td></tr>')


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


def new_day_block(day: str, section: str, tr: str) -> str:
    return (f'<details class="mce-accordion"><summary>Messtag {day}</summary>\n'
            f"<h3>{_esc(section)}</h3>\n{TABLE_HEAD}{tr}\n{TABLE_TAIL}\n</details>")


def insert_row(body: str, day: str, section: str, tr: str, ref: str = "") -> str:
    """Body with the row ``tr`` placed in the table of ``section`` in the block of ``day``.

    A row with the same Ref is replaced. Missing day blocks (at the end), sections
    (at the end of the day) and tables are created; nothing else is changed.
    """
    body = body or ""
    if ref:
        hit = _find_ref_row(body, ref)
        if hit:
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
        return body[:b1] + add + body[b1:]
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


def figure_name(sample: str, technique: str, when: datetime | None = None) -> str:
    """``<Probe>_<Schlüssel>_<JJJJMMTT-HHMM>.png`` (LABBOOK_STYLE.md 4)."""
    when = when or datetime.now()
    key = cfg.technique(technique)["section"]
    safe = re.sub(r"[^\w\-]+", "_", sample or "Probe").strip("_") or "Probe"
    return f"{safe}_{key}_{when:%Y%m%d-%H%M}.png"
