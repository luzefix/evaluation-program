"""Measurement plan as elabFTW extra fields, schema version 1 (MESSPLAN_SCHEMA.md).

The format is binding and shared with the lock-in measurement program, which reads and writes the
same extra fields. This module follows the reference implementation ``lockin/messplan.py`` of the
measurement program (parsing, writing, numbering, parameter syntax, rule-based suggestions); field
names, option spellings and positions must stay identical. Do not change them here alone.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field as dc_field

SCHEMA = 1
PREFIX = "MP-"
SEP = " · "
_FIELD_RX = re.compile(r"^MP-(\d+)\s*[·:|-]\s*(.+)$")
_GROUP_RX = re.compile(r"^MP-(\d+)\b\s*(.*)$")

KINDS = ["R(H)", "Step R(H)", "R(T)", "Step R(T)", "R(φ)", "Relaxation", "Rauschen", "f-Scan", "Sonstiges"]
PRIOS = ["1 hoch", "2 normal", "3 niedrig"]
STATES = ["offen", "läuft", "erledigt", "verworfen"]
SOURCES = ["manuell", "Vorschlag", "Auswerteprogramm", "Messprogramm"]
CURRENT_UNITS = ["nA", "µA", "mA"]

# (field name, attribute, elab type, extra keys)  – index = position in this list + 1
FIELDS = [
    ("Titel", "title", "text", {}),
    ("Probe", "sample", "text", {}),
    ("Messart", "kind", "select", {"options": KINDS}),
    ("Temperatur", "temperature", "text", {"description": "K"}),
    ("Feld", "field", "text", {"description": "T"}),
    ("Winkel", "angle", "text", {"description": "°"}),
    ("Frequenz", "frequency", "text", {"description": "Hz"}),
    ("Strom", "current", "number", {"units": CURRENT_UNITS}),
    ("Rate T", "rate_T", "number", {"units": ["K/min"], "unit": "K/min"}),
    ("Rate H", "rate_H", "number", {"units": ["T/min"], "unit": "T/min"}),
    ("Optionen", "options", "text", {"description": "YAML, z. B. {settle_s: 300}"}),
    ("Sequenz", "sequence", "text", {"description": "vollständige YAML-Sequenz (überschreibt alles)"}),
    ("Priorität", "priority", "select", {"options": PRIOS}),
    ("Zuständig", "assignee", "users", {}),
    ("Status", "status", "select", {"options": STATES}),
    ("Messeintrag", "entry", "experiments", {}),
    ("Erledigt am", "done_at", "datetime-local", {}),
    ("Quelle", "source", "select", {"options": SOURCES}),
    ("Datei", "files", "text", {}),
    ("Notiz", "note", "text", {}),
]
_BY_NAME = {f[0]: f for f in FIELDS}
ATTRS = [f[1] for f in FIELDS] + ["extra"]

# Optional extension fields of the evalprog Planer (any method, projects, orders for colleagues). They are
# MP-NNN fields the schema does not know: the measurement program keeps unknown fields (see Task.extra),
# so they are only added, never changed in the binding part. name -> default position offset.
EXT_FIELDS = ["Methode", "Projekt", "Details", "Hinweise", "Frist", "Auftragseintrag", "Von", "Privat", "Ressourcen", "Material", "Vorläufer"]

_ALIASES = {
    "priority": {"1": "1 hoch", "hoch": "1 hoch", "high": "1 hoch", "2": "2 normal", "normal": "2 normal",
                 "3": "3 niedrig", "niedrig": "3 niedrig", "low": "3 niedrig"},
    "status": {"open": "offen", "running": "läuft", "laeuft": "läuft", "done": "erledigt", "fertig": "erledigt",
               "dropped": "verworfen"},
}


@dataclass
class Task:
    n: int
    title: str = ""
    sample: str = ""
    kind: str = "R(H)"
    temperature: str = ""
    field: str = ""
    angle: str = ""
    frequency: str = ""
    current: str = ""
    current_unit: str = "µA"
    rate_T: str = ""
    rate_H: str = ""
    options: str = ""
    sequence: str = ""
    priority: str = "2 normal"
    assignee: str = ""
    status: str = "offen"
    entry: str = ""
    done_at: str = ""
    source: str = "manuell"
    files: str = ""
    note: str = ""
    extra: dict = dc_field(default_factory=dict)      # unknown MP fields: kept on writing

    def x(self, name: str) -> str:
        """Value of an extension field (EXT_FIELDS), '' if not set."""
        f = self.extra.get(name)
        return str(f.get("value") or "") if isinstance(f, dict) else ""

    def set_x(self, name: str, value: str):
        f = self.extra.get(name)
        if isinstance(f, dict):
            f["value"] = str(value or "")
        else:
            self.extra[name] = {"type": "text", "value": str(value or "")}

    @property
    def method(self) -> str:
        return self.x("Methode")

    @property
    def project(self) -> str:
        return self.x("Projekt")

    @property
    def tid(self) -> str:
        return f"{PREFIX}{self.n:03d}"

    @property
    def prio(self) -> int:
        try:
            return int(str(self.priority)[:1])
        except ValueError:
            return 2

    @property
    def is_open(self) -> bool:
        return self.status in ("offen", "läuft")

    def sample_name(self) -> str:
        return self.sample.split("|")[0].strip()

    def mine(self, userid) -> bool:
        return not str(self.assignee).strip() or str(self.assignee).strip() == str(userid)

    def label(self) -> str:
        return self.title or default_title(self)


def default_title(t: Task) -> str:
    parts = [t.kind]
    if t.temperature:
        parts.append(f"{t.temperature} K")
    if t.field and t.kind not in ("R(H)", "Step R(H)"):
        parts.append(f"{t.field} T")
    return " ".join(parts)


def norm(attr: str, v) -> str:
    v = "" if v is None else str(v).strip()
    a = _ALIASES.get(attr)
    if a and v.lower() in a:
        return a[v.lower()]
    return v


# ------------------------------------------------------------ metadata
def get_meta(entity: dict) -> dict:
    m = entity.get("metadata")
    if isinstance(m, str):
        try:
            m = json.loads(m) if m.strip() else {}
        except json.JSONDecodeError:
            m = {}
    return m if isinstance(m, dict) else {}


def has_plan(meta: dict) -> bool:
    return bool(meta.get("lockin_messplan")) or any(_FIELD_RX.match(str(k)) for k in meta.get("extra_fields") or {})


def parse(meta: dict) -> list[Task]:
    ef = meta.get("extra_fields") or {}
    groups = {g.get("id"): g.get("name", "") for g in (meta.get("elabftw") or {}).get("extra_fields_groups") or []}
    tasks: dict[int, Task] = {}
    for name, f in ef.items():
        m = _FIELD_RX.match(str(name))
        if not m or not isinstance(f, dict):
            continue
        n, fname = int(m.group(1)), m.group(2).strip()
        t = tasks.setdefault(n, Task(n))
        spec = _BY_NAME.get(fname)
        if spec is None:
            t.extra[fname] = copy.deepcopy(f)
            continue
        attr = spec[1]
        val = f.get("value")
        if attr in ("assignee", "entry") and isinstance(val, (int, float)):
            val = str(int(val))                    # link fields: number or string
        setattr(t, attr, norm(attr, val))
        if attr == "current" and f.get("unit"):
            t.current_unit = f["unit"]
    for t in tasks.values():                       # title from the group name if missing
        if not t.title:
            for gname in groups.values():
                gm = _GROUP_RX.match(str(gname))
                if gm and int(gm.group(1)) == t.n:
                    t.title = gm.group(2).strip()
    return sorted(tasks.values(), key=lambda t: t.n)


def next_number(meta: dict) -> int:
    ns = [int(m.group(1)) for k in (meta.get("extra_fields") or {}) if (m := _FIELD_RX.match(str(k)))]
    ns += [int(m.group(1)) for g in (meta.get("elabftw") or {}).get("extra_fields_groups") or []
           if (m := _GROUP_RX.match(str(g.get("name", ""))))]
    return max(ns, default=0) + 1


def _group_id(meta: dict, n: int) -> int:
    el = meta.setdefault("elabftw", {})
    groups = el.setdefault("extra_fields_groups", [])
    for g in groups:
        gm = _GROUP_RX.match(str(g.get("name", "")))
        if gm and int(gm.group(1)) == n:
            return g["id"]
    gid = max((int(g.get("id", 0)) for g in groups), default=0) + 1
    groups.append({"id": gid, "name": f"{PREFIX}{n:03d}"})
    return gid


def _field_dict(t: Task, idx: int, attr: str, typ: str, extra: dict, gid: int) -> dict:
    d = {"type": typ, "value": str(getattr(t, attr) or ""), "group_id": gid, "position": t.n * 100 + idx}
    d.update(copy.deepcopy(extra))
    if attr == "current":
        d["unit"] = t.current_unit or "µA"
    return d


def write(meta: dict, tasks, only: dict | None = None) -> dict:
    """Tasks into metadata (returns a copy). ``only`` = {n: {attr, ...}}: write only these fields;
    None = all fields of the tasks. Fields and groups without the MP- prefix are never touched."""
    meta = copy.deepcopy(meta or {})
    meta["lockin_messplan"] = {"schema": SCHEMA}
    ef = meta.setdefault("extra_fields", {})
    for t in tasks:
        gid = _group_id(meta, t.n)
        for g in meta["elabftw"]["extra_fields_groups"]:
            if g["id"] == gid:
                g["name"] = f"{t.tid} {t.label()}"[:120]
        attrs = None if only is None else only.get(t.n, set())
        for idx, (name, attr, typ, extra) in enumerate(FIELDS, 1):
            if attrs is not None and attr not in attrs:
                continue
            ef[f"{t.tid}{SEP}{name}"] = _field_dict(t, idx, attr, typ, extra, gid)
        for fname, f in t.extra.items():
            key = f"{t.tid}{SEP}{fname}"
            if fname in EXT_FIELDS:
                if attrs is not None and "extra" not in attrs:
                    continue
                if not str(f.get("value") or "").strip() and key not in ef:
                    continue                       # empty and not there yet: no clutter in elabFTW
                d = copy.deepcopy(f)
                d.setdefault("type", "text")
                d["group_id"] = gid
                d.setdefault("position", t.n * 100 + 50 + EXT_FIELDS.index(fname))
                ef[key] = d
            else:
                ef.setdefault(key, f)
    return meta


def new_task(meta: dict, **kw) -> Task:
    t = Task(next_number(meta), **kw)
    for a in ("priority", "status"):
        setattr(t, a, norm(a, getattr(t, a)))
    return t


def merge(remote: dict, local: dict, base: dict, dirty: dict) -> tuple[dict, list[str]]:
    """Per-field merge (schema section 4): the locally changed fields ``dirty`` = {n: {attr}} are
    written into the freshly read ``remote`` metadata, unless the other side changed the same field
    since ``base`` was read (then the other side wins), except a local change of the status to
    'erledigt' (always wins). Returns (metadata to write, ['MP-007 Status', ...] overruled)."""
    loc = {t.n: t for t in parse(local)}
    bas = {t.n: t for t in parse(base)}
    rem = {t.n: t for t in parse(remote)}
    push, only, lost = [], {}, []
    for n, attrs in dirty.items():
        lt = loc.get(n)
        if lt is None:
            continue
        rt, bt = rem.get(n), bas.get(n)
        keep = set()
        for a in attrs:
            if rt is not None and bt is not None and getattr(rt, a) != getattr(bt, a) \
                    and not (a == "status" and lt.status == "erledigt"):
                lost.append(f"{lt.tid} {_attr_name(a)}")
                continue
            keep.add(a)
        if keep:
            push.append(lt)
            only[n] = keep
    return (write(remote, push, only) if push else copy.deepcopy(remote)), lost


def _attr_name(a: str) -> str:
    return next((f[0] for f in FIELDS if f[1] == a), a)


# ------------------------------------------------------ parameter syntax
def _num(s: str) -> float:
    return float(s.strip().replace(",", "."))


def parse_param(txt: str) -> dict:
    """-> {"type": "none"|"value"|"list"|"sweep"|"range"|"log", "values": [...]}"""
    s = (txt or "").strip()
    if not s:
        return {"type": "none", "values": []}
    if s.lower().startswith("log"):
        a, b, k = s[3:].split(":")
        return {"type": "log", "values": [_num(a), _num(b), int(_num(k))]}
    if "->" in s or "→" in s:
        return {"type": "sweep", "values": [_num(x) for x in re.split(r"->|→", s)]}
    if ":" in s:
        a, b, st = s.split(":")
        return {"type": "range", "values": [_num(a), _num(b), _num(st)]}
    sep = ";" if ";" in s else ("," if re.search(r",\s", s) or s.count(",") > 1 else None)
    if sep:
        return {"type": "list", "values": [_num(x) for x in s.split(sep) if x.strip()]}
    return {"type": "value", "values": [_num(s)]}


def expand(p: dict) -> list[float]:
    v = p["values"]
    if p["type"] == "range":
        a, b, st = v
        st = abs(st) * (1 if b >= a else -1)
        k = int(round((b - a) / st)) if st else 0
        return [round(a + i * st, 10) for i in range(k + 1)]
    if p["type"] == "log":
        a, b, k = v
        return [a * (b / a) ** (i / (k - 1)) for i in range(k)] if k > 1 else [a]
    return list(v)


def check_param(txt: str) -> str:
    """'' if ``txt`` follows the parameter syntax, else an error message."""
    try:
        parse_param(txt)
        return ""
    except (ValueError, TypeError):
        return f"'{txt}' does not follow the parameter syntax (2, 2, 5, 10, 9 -> -9 -> 9, 0:9:0.25, log 10:10000:31)"


def _g(x: float):
    return int(x) if float(x).is_integer() else float(f"{x:.6g}")


# ------------------------------------------------ rule-based suggestions
def _temps(t: Task) -> list[float]:
    try:
        p = parse_param(t.temperature)
    except ValueError:
        return []
    return expand(p) if p["type"] != "sweep" else p["values"]


def suggest(tasks, sample: str = "") -> list[Task]:
    """Suggestions (n = 0, not created yet) from the finished tasks of the sample (schema section 5).
    Same rules as the measurement program."""
    s = sample.split("|")[0].strip().lower()
    mine = [t for t in tasks if not s or not t.sample or t.sample_name().lower() == s]
    done = [t for t in mine if t.status == "erledigt"]
    busy = [t for t in mine if t.status in ("offen", "läuft", "verworfen")]

    def have(kind, T=None, lst=None):
        for t in (lst if lst is not None else done + busy):
            if t.kind != kind:
                continue
            if T is None or any(abs(x - T) < 0.05 for x in _temps(t)):
                return True
        return False

    out: list[Task] = []

    def add(kind, why, **kw):
        T = kw.get("temperature", "")
        Tv = float(T) if T and re.fullmatch(r"[\d.]+", T) else None
        if have(kind, Tv) or any(o.kind == kind and o.temperature == T for o in out):
            return
        out.append(Task(0, kind=kind, sample=sample, source="Vorschlag", note=why, **kw))

    def done_kind(kind):
        return [t for t in done if t.kind == kind]

    rt, rh = done_kind("R(T)"), done_kind("R(H)")
    low_rh = [t for t in rh if any(x <= 10 for x in _temps(t))]
    if not done_kind("f-Scan") and not have("f-Scan"):
        add("f-Scan", "Noch kein Frequenzscan: Messfrequenz prüfen", frequency="log 10:10000:31", priority="1 hoch")
    if rt and not low_rh:
        tmin = min((min(_temps(t)) for t in rt if _temps(t)), default=2)
        add("R(H)", "R(T) vorhanden, R(H) bei tiefer Temperatur fehlt", temperature=f"{_g(tmin)}",
            field="9 -> -9 -> 9")
    if low_rh and not done_kind("Step R(H)"):
        T0 = f"{_g(min(min(_temps(t)) for t in low_rh))}"
        add("Step R(H)", "Fein um 0 T für Domänen / 2ω", temperature=T0, field="9 -> -9 -> 9",
            options="{step_T: [{up_to: 0.3, step: 0.005}, {up_to: 1.0, step: 0.05}, {up_to: 9, step: null}], "
                    "hold_s: 60, average_s: 5}")
    rh_T = sorted({round(x, 2) for t in rh for x in _temps(t)})
    if len(rh_T) == 1:
        for T in (5, 10, 20):
            if all(abs(T - x) > 0.05 for x in rh_T):
                add("R(H)", "R(H) bisher nur bei einer Temperatur", temperature=str(T), field="9 -> -9 -> 9")
    if rh and not done_kind("Relaxation"):
        T0 = f"{_g(min(rh_T))}" if rh_T else "2"
        add("Relaxation", "Metamagnetische Relaxation noch nicht gemessen", temperature=T0, field="0.5, 1, 1.5",
            priority="3 niedrig")
    for T in sorted({round(x, 2) for t in done if t.kind != "Rauschen" for x in _temps(t) if x <= 20})[:1]:
        add("Rauschen", "Rauschspektrum bei dieser Temperatur fehlt", temperature=f"{_g(T)}", field="0",
            priority="3 niedrig")
    return out
