"""Measurement planning (tab "Planer"): to-do list of measurements per sample, kept in elabFTW as
extra fields. Storage format and rules: :mod:`messplan_schema` (MESSPLAN_SCHEMA.md, shared with the
lock-in measurement program).

Where the plan of a sample lives (schema section 1):

* samples of the user's sample library (lock-in program): the entry referenced by
  ``metadata.lockin_samples["<Probe>|<kontaktiert>"].plan`` of the library entry, else the library
  entry itself (several samples, told apart by the field ``Probe``);
* thin-film samples of the database sync (category "Thin Film Growth"): the sample entry itself.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from html.parser import HTMLParser

from . import elab, messplan_schema as schema, todos
from .messplan_schema import Task
from .naming import guess_sample

LIB_META_KEY = "lockin_samples"

# standard checklist of a new thin film (setting "messplan_standard" in elabftw.json). Entries that are
# a Messart of the schema become that Messart, all others Messart "Sonstiges" with the entry as title
# (the schema has no Messart for XRD, AFM, ...; it is not extended here).
STANDARD = ["XRD 2θ-ω", "Rocking curve", "RSM", "AFM", "R(T)"]

# recognising the kind of a linked entry from its title / category
TYPE_PATTERNS = [
    ("Rauschen", re.compile(r"noise|rausch|psd", re.I)),
    ("Relaxation", re.compile(r"relax", re.I)),
    ("f-Scan", re.compile(r"f-?scan|frequen", re.I)),
    ("R(φ)", re.compile(r"R\s*\(\s*(φ|phi)\s*\)|rotat|winkel|angle", re.I)),
    ("Step R(H)", re.compile(r"step\s*R\s*\(\s*[HB]", re.I)),
    ("Step R(T)", re.compile(r"step\s*R\s*\(\s*T", re.I)),
    ("R(H)", re.compile(r"R\s*\(\s*[HB]\s*\)|hall|magnetores|\bMR\b|harmon", re.I)),
    ("R(T)", re.compile(r"R\s*\(\s*T\s*\)|\bRT\b|resistivity", re.I)),
    ("XRD 2θ-ω", re.compile(r"2\s*(θ|theta)|xrd|diffrakt|diffract", re.I)),
    ("Rocking curve", re.compile(r"rocking|\bXRC\b", re.I)),
    ("RSM", re.compile(r"\bRSM\b|reciprocal", re.I)),
    ("AFM", re.compile(r"\bAFM\b|topograph", re.I)),
]


# Methods of the Planer (extension field "Methode"). Resistance measurements keep their schema Messart;
# everything else is Messart "Sonstiges" with the method as default title.
METHODS = ["Widerstand", "XRD", "XRR", "RSM", "Rocking curve", "AFM", "MPMS", "TEM", "Ellipsometry", "FIB",
           "Growth", "Preparation", "Contacting", "Other"]
GROWTH_METHODS = ("growth", "wachstum")
GROUP_PLAN_TITLE = "Measurement plan and orders"    # shared plan entry for orders without a sample
OLD_GROUP_PLAN_TITLE = "Messplan und Aufträge"
ORDER_TAG = "Order"


def parse_resources(v: str) -> list[tuple[int, str]]:
    """'12:PPMS; 15:MPMS-3' -> [(12, 'PPMS'), (15, 'MPMS-3')] (field 'Ressourcen')."""
    out = []
    for part in (v or "").split(";"):
        i, _, n = part.strip().partition(":")
        if i.strip().isdigit():
            out.append((int(i), n.strip() or f"#{i.strip()}"))
    return out


def parse_precursors(v: str) -> list[tuple[int, str, str]]:
    """'12|Copper acac|15.7; 14|Nickel acac|' -> [(12, 'Copper acac', '15.7'), ...] (field 'Vorläufer', Prec1..)."""
    out = []
    for part in (v or "").split(";"):
        i, n, m = (part.split("|") + ["", "", ""])[:3]
        out.append((int(i), n.strip(), m.strip()) if i.strip().isdigit() else (0, "", ""))
    while out and not out[-1][0]:
        out.pop()
    return out


def classify(text: str) -> str | None:
    for t, rx in TYPE_PATTERNS:
        if rx.search(text or ""):
            return t
    return None


def task_label(t: Task) -> str:
    """What a task measures: the Messart, for 'Sonstiges' its title."""
    if t.kind == "Sonstiges":
        return t.title or t.method or t.kind
    return t.kind


def standard_task(meta: dict, name: str, sample: str, assignee: str, source: str) -> Task:
    if name in schema.KINDS and name != "Sonstiges":
        return schema.new_task(meta, kind=name, sample=sample, assignee=assignee, source=source)
    return schema.new_task(meta, kind="Sonstiges", title=name, sample=sample, assignee=assignee, source=source)


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M")


# --------------------------------------------- sample library (lock-in)
class _Tables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in ("br", "p") and self._cell:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell).replace("\xa0", " ")).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _lib_col(head: str):
    """Column of the library table (same matching as the lock-in program)."""
    h = head.lower()
    for key, pats in (("contacted", ("kontaktiert", "contacted")), ("wiring_txt", ("kontaktierung", "wiring")),
                      ("crystal_txt", ("orientierung", "orientation")), ("name", ("probe", "sample", "name")),
                      ("width_um", ("breite", "width")),
                      ("length_um", ("länge", "laenge", "length", "abstand", "kontaktabstand")),
                      ("thickness_nm", ("dicke", "thickness")), ("substrate", ("substrat", "substrate")),
                      ("note", ("notiz", "note", "bemerkung", "kommentar"))):
        if any(h.startswith(p) or p == h for p in pats):
            return key
    return None


def parse_library(body: str) -> list[dict]:
    """First table with a column 'Probe'/'Sample' of the library entry -> rows."""
    p = _Tables()
    p.feed(body or "")
    for t in p.tables:
        if not t:
            continue
        cols = [_lib_col(c) for c in t[0]]
        if "name" not in cols:
            continue
        return [d for d in ({k: v for k, v in zip(cols, row) if k} for row in t[1:]) if d.get("name")]
    return []


def row_key(r: dict) -> str:
    return f"{str(r.get('name', '')).strip()}|{str(r.get('contacted', '')).strip()}"


# ----------------------------------------------------------------- model
@dataclass
class Target:
    """An elabFTW entry that holds a plan: last read metadata, local copy and changed fields."""
    kind: str
    id: int
    title: str = ""
    entity: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)       # metadata as last read from elabFTW
    local: dict = field(default_factory=dict)      # with unsaved changes
    dirty: dict = field(default_factory=dict)      # {n: {attr}}
    error: str = ""

    @property
    def key(self) -> tuple:
        return (self.kind, self.id)

    @property
    def tasks(self) -> list[Task]:
        return schema.parse(self.local)

    def set_read(self, entity: dict):
        self.entity = entity
        self.title = elab._clean(entity.get("title") or self.title)
        self.base = schema.get_meta(entity)
        self.local = copy.deepcopy(self.base)
        self.dirty = {}

    def change(self, t: Task, attrs):
        """Write ``attrs`` of task ``t`` into the local copy and remember them for saving."""
        attrs = set(attrs)
        self.local = schema.write(self.local, [t], {t.n: attrs})
        self.dirty.setdefault(t.n, set()).update(attrs)


@dataclass
class PlanSample:
    name: str
    probe: str                                    # value of the field 'Probe' ('Name' or 'Name|kontaktiert')
    source: str                                   # "library" or "film"
    target: tuple                                 # (kind, id) of the plan entry
    owner_id: str = ""
    lib: tuple | None = None                      # library entry (kind, id) for library samples
    shared: bool = False                          # plan entry holds several samples (library entry)
    title: str = ""
    entity: dict = field(default_factory=dict)

    def tasks(self, tgt: Target) -> list[Task]:
        if not self.shared:
            return tgt.tasks
        n = self.name.lower()
        return [t for t in tgt.tasks if not t.sample or t.sample_name().lower() == n]


class Planner:
    def __init__(self, client: elab.Client, cfg: dict | None = None):
        self.client = client
        self.cfg = cfg or elab.load_config()
        self._me = None
        self._users = None
        self.targets: dict[tuple, Target] = {}

    # ------------------------------------------------------------- users
    def me(self) -> dict:
        if self._me is None:
            self._me = self.client.get_json("users/me")
        return self._me

    def userid(self) -> str:
        return str(self.me().get("userid", ""))

    def users(self) -> list[tuple[str, str]]:
        """(userid, full name) of the team; only the own user if the list is not readable."""
        if self._users is None:
            try:
                us = todos.team_users(self.client)
                self._users = sorted({(str(u["userid"]), u.get("fullname") or f"{u.get('firstname', '')} "
                                       f"{u.get('lastname', '')}".strip()) for u in us if u.get("userid")},
                                     key=lambda x: x[1].lower())
            except Exception:
                me = self.me()
                self._users = [(str(me.get("userid", "")), me.get("fullname", ""))]
        return self._users

    def user_name(self, uid: str) -> str:
        if not str(uid).strip():
            return "(all)"
        return dict(self.users()).get(str(uid), f"user {uid}")

    def group_ids(self) -> set[str]:
        """Own user id plus the users of setting "messplan_group" (e.g. students)."""
        return {self.userid()} | {str(u) for u in self.cfg.get("messplan_group") or []}

    # ---------------------------------------------------------- library
    def find_libraries(self) -> list[dict]:
        """Own entries that look like a sample library of the lock-in program."""
        uid, out = self.userid(), []
        for kind in ("items", "experiments"):
            try:
                ents = self.client.entities(kind)
            except Exception:
                continue
            for e in ents:
                if str(e.get("userid", "")) != uid:
                    continue
                m = schema.get_meta(e)
                title = elab._clean(e.get("title") or "")
                if LIB_META_KEY in m or re.search(r"probenbibliothek|sample library", title, re.I):
                    out.append({"kind": kind, "id": int(e["id"]), "title": title})
        return out

    def library_samples(self, lib: dict) -> list[PlanSample]:
        kind, lid = lib["kind"], int(lib["id"])
        e = self.client.entity(kind, lid)
        meta = schema.get_meta(e)
        refs = meta.get(LIB_META_KEY) or {}
        out = []
        for r in parse_library(e.get("body") or ""):
            key = row_key(r)
            p = (refs.get(key) or {}).get("plan") or {}
            if p.get("kind") and p.get("id"):
                tgt, shared = (p["kind"], int(p["id"])), False
            else:
                tgt, shared = (kind, lid), True
            out.append(PlanSample(r["name"].strip(), key, "library", tgt, str(e.get("userid", "")), (kind, lid),
                                  shared, f"{r['name']} (contacted {r.get('contacted', '') or '–'})"))
        if (kind, lid) not in self.targets:
            t = Target(kind, lid)
            t.set_read(e)
            self.targets[t.key] = t
        return out

    def set_plan_entry(self, s: PlanSample, ref: dict):
        """Set ``lockin_samples["<Probe>|<kontaktiert>"].plan`` in the library entry (read fresh, only this
        key is changed)."""
        kind, lid = s.lib
        e = self.client.entity(kind, lid)
        meta = schema.get_meta(e)
        meta.setdefault(LIB_META_KEY, {}).setdefault(s.probe, {})["plan"] = {"kind": ref["kind"],
                                                                              "id": int(ref["id"])}
        self.client.patch(kind, lid, {"metadata": json.dumps(meta, ensure_ascii=False)})
        s.target, s.shared = (ref["kind"], int(ref["id"])), False

    # ------------------------------------------------------ thin films
    def film_samples(self, scope: str = "mine") -> list[PlanSample]:
        """Sample entries of the database sync (entity kinds and categories of elabftw.json).
        scope: "mine", "group" (own + messplan_group) or "all"."""
        cats = [c.lower() for c in self.cfg.get("categories") or []]
        ids = {self.userid()} if scope == "mine" else self.group_ids()
        out = []
        for kind in self.cfg.get("entities") or ["experiments"]:
            for e in self.client.entities(kind):
                if cats and (e.get("category_title") or "").lower() not in cats:
                    continue
                if scope != "all" and str(e.get("userid", "")) not in ids:
                    continue
                title = elab._clean(e.get("title") or "")
                name = guess_sample(title.replace("(", " (")) or title
                key = (kind, int(e["id"]))
                if key not in self.targets:
                    t = Target(*key)
                    t.set_read(e)                  # list entries carry the metadata
                    self.targets[key] = t
                out.append(PlanSample(name, name, "film", key, str(e.get("userid", "")), title=title, entity=e))
        return out

    # ------------------------------------------------------ group plan
    def group_sample(self, create: bool = False) -> PlanSample | None:
        """Shared plan entry for orders without a sample (e.g. "grow this sample next") and for projects.
        Found by its title (cached in elabftw.json as "messplan_group_entry"); created on demand."""
        ref = self.cfg.get("messplan_group_entry")
        if not ref:
            for q in (GROUP_PLAN_TITLE, OLD_GROUP_PLAN_TITLE):
                for e in self.client.get_json("experiments", q=q, limit=50) or []:
                    if (e.get("title") or "").lower().startswith(q.lower()):
                        ref = {"kind": "experiments", "id": int(e["id"])}
                        break
                if ref:
                    break
        if not ref and create:
            title = f"{GROUP_PLAN_TITLE} – group"
            ref = {"kind": "experiments", "id": int(self.client.create_experiment(title, tags=["Messplan"]))}
        if not ref:
            return None
        if self.cfg.get("messplan_group_entry") != ref:
            self.cfg["messplan_group_entry"] = ref
            cfg = elab.load_config()
            cfg["messplan_group_entry"] = ref
            elab.save_config(cfg)
        key = (ref["kind"], int(ref["id"]))
        t = self.target(key, fetch=key not in self.targets)
        return PlanSample("(Group: orders & projects)", "", "group", key, t.entity.get("userid", ""),
                          title=t.title or GROUP_PLAN_TITLE)

    # ------------------------------------------------- labbook order
    def order_html(self, t: Task, plan_url: str) -> str:
        """English labbook text of an order (what to do, what to watch out for)."""
        rows = [("Task", task_label(t)), ("Method", t.method), ("Sample", t.sample.split("|")[0]),
                ("Project", t.project), ("Details / configuration", t.x("Details")),
                ("Priority", t.priority.split(" ", 1)[-1]),
                ("Resources", ", ".join(f"<a href='{escape(self.client.cfg['url'])}/database.php?mode=view&id={i}'>"
                                        f"{escape(n)}</a>" for i, n in parse_resources(t.x("Ressourcen")))),
                ("Due", t.x("Frist")), ("Temperature (K)", t.temperature), ("Field (T)", t.field),
                ("Angle (°)", t.angle), ("Frequency (Hz)", t.frequency), ("Note", t.note)]
        body = "".join(f"<tr><th style='text-align:left'>{escape(k)}</th><td>{escape(v).replace(chr(10), '<br>')}"
                       f"</td></tr>" for k, v in rows if str(v or "").strip())
        return (f"<h2>Order: {escape(task_label(t))}</h2>"
                f"<p>From {escape(self.me().get('fullname', ''))} to {escape(self.user_name(t.assignee))}, "
                f"{datetime.now():%Y-%m-%d}.</p><table border='1' cellpadding='4'>{body}</table>"
                f"<p>Please write results, observations and problems into this entry (or as a comment) and "
                f"set the status in the measurement plan to 'erledigt' when done: "
                f"<a href='{escape(plan_url)}'>measurement plan</a>.</p>")

    def resources(self) -> list[dict]:
        """Resources (eLab database items: devices, chemicals, ...) to link, cached: [{id, title, cat}]."""
        if getattr(self, "_res", None) is None:
            self._res = sorted(({"id": int(e["id"]), "title": elab._clean(e.get("title") or ""),
                                 "cat": e.get("category_title") or ""} for e in self.client.entities("items")),
                               key=lambda r: (r["cat"].lower(), r["title"].lower()))
        return self._res

    def template_id(self, title: str):
        for tp in self.client.get_json("experiments_templates") or []:
            if (tp.get("title") or "").strip().lower() == title.strip().lower():
                return int(tp["id"])
        return None

    def restrict(self, eid: int, userids):
        """Only the owner and ``userids`` may read and write the experiment."""
        perm = json.dumps({"base": 10, "teams": [], "users": [int(u) for u in userids if str(u).isdigit()],
                           "teamgroups": []})
        self.client.patch("experiments", eid, {"canread": perm, "canwrite": perm})

    def _hint_field(self, eid: int, t: Task, instructions: bool = False):
        """Extra fields of the entry: what to pay attention to (and, for a sample entry, the instructions
        and the due date) - one field each, no MP fields."""
        ef = {}
        if t.x("Hinweise"):
            ef["Please pay attention to"] = {"type": "text", "value": t.x("Hinweise"), "position": 1}
        if instructions and t.x("Details"):
            ef["Instructions"] = {"type": "text", "value": t.x("Details"), "position": 2}
        if instructions and t.x("Frist"):
            ef["Due"] = {"type": "date", "value": t.x("Frist"), "position": 3}
        if not ef:
            return
        meta = schema.get_meta(self.client.entity("experiments", eid))
        meta.setdefault("extra_fields", {}).update(ef)
        self.client.patch("experiments", eid, {"metadata": json.dumps(meta, ensure_ascii=False)})

    def _finish_entry(self, eid: int, t: Task, instructions: bool = False) -> str:
        """Hint field, resource links, privacy; returns warnings."""
        warn = ""
        try:
            self._hint_field(eid, t, instructions)
        except Exception as exc:
            warn += f"Extra field not written ({exc}). "
        if t.x("Privat"):
            try:
                self.restrict(eid, [self.userid(), t.assignee])
            except Exception as exc:
                warn += f"Entry is still visible to the team (restricting failed: {exc}). "
        return warn

    def create_sample_entry(self, t: Task, follow: list[str], plan_url=None) -> tuple[int, str]:
        """New growth: an entry named like the sample, from the thin-film template (category of the
        template), precursors and material in the template's growth table, the hint in ONE extra field,
        to-dos (steps) for the growth and the planned measurements; no MP plan fields."""
        from . import labbook_config as lcfg, precursors
        warn = ""
        tname = lcfg.THIN_FILM["template"]
        tpl = self.template_id(tname)
        cat = None
        if tpl is None:
            warn += f"Template '{tname}' not found: plain entry created. "
        else:
            cat = (self.client.get_json(f"experiments_templates/{tpl}") or {}).get("category")
        eid = int(self.client.create_experiment(t.sample_name(), template=tpl, category=cat))
        # material + precursors into the growth table
        try:
            body = self.client.entity("experiments", eid).get("body") or ""
            cells = {(c.layer, c.label): c for r in precursors.growth_table(body) for c in r}
            edits = []
            mat = cells.get(("", "Material"))
            if mat is not None and t.x("Material"):
                edits.append(precursors.Edit(mat.row, mat.col, mat.text, {"value": t.x("Material")}))
            for n, (cid, title, mass) in enumerate(parse_precursors(t.x("Vorläufer")), 1):
                c = cells.get(("", f"Prec{n}"))
                if c is None or not cid:
                    continue
                vals = {"mass": float(mass.replace(",", "."))} if mass else {}
                edits.append(precursors.Edit(c.row, c.col, c.text, vals,
                                             precursors.Resource(cid, title, precursors.CHEM_CATEGORY)))
            if edits:
                precursors.write(self.client, "experiments", eid, edits=edits)
        except Exception as exc:
            warn += f"Material/precursors not written into the table ({exc}). "
        done = {cid for cid, _, _ in parse_precursors(t.x("Vorläufer"))}
        for rid, _ in parse_resources(t.x("Ressourcen")):
            if rid not in done:
                try:
                    self.client._request("POST", f"experiments/{eid}/items_links/{rid}", b"{}", "application/json")
                except Exception as exc:
                    warn += f"Link to resource {rid} failed ({exc}). "
        warn += self._finish_entry(eid, t, instructions=True)
        ent = {"kind": "experiments", "id": eid, "title": t.sample_name()}
        who, me = self.user_name(t.assignee), self.me().get("fullname", "")
        for text, due in [(f"Grow {t.sample_name()}", t.x("Frist"))] + [(f, "") for f in follow]:
            try:
                todos.add(self.client, "experiments", text, ent, deadline=due, author=me, to=who)
            except Exception as exc:
                warn += f"To-do '{text}' not created ({exc}). "
        return eid, warn.strip()

    def create_order(self, t: Task, plan_url: str | None, sample_ref: tuple | None = None) -> tuple[int, str]:
        """Labbook entry for an order to a colleague plus a to-do step addressed to the person. Growth
        orders start from the thin-film template. Returns (id of the new experiment, warning or '')."""
        from . import labbook_config as lcfg
        warn = ""
        title = f"Order: {task_label(t)}" + (f" – {t.sample_name()}" if t.sample_name() else "")
        tpl = None
        if t.method.lower() in GROWTH_METHODS:
            tpl = self.template_id(lcfg.THIN_FILM["template"])
            if tpl is None:
                warn = f"Template '{lcfg.THIN_FILM['template']}' not found: plain entry created. "
        eid = int(self.client.create_experiment(title, template=tpl, tags=[ORDER_TAG]))
        old = (self.client.entity("experiments", eid).get("body") or "") if tpl else ""
        plan_url = plan_url or f"{self.client.cfg['url']}/experiments.php?mode=view&id={eid}"
        self.client.patch("experiments", eid, {"body": self.order_html(t, plan_url) + ("<hr>" + old if old else "")})
        for rid, _ in parse_resources(t.x("Ressourcen")):
            try:
                self.client._request("POST", f"experiments/{eid}/items_links/{rid}", b"{}", "application/json")
            except Exception as exc:
                warn += f"Link to resource {rid} failed ({exc}). "
        if sample_ref:
            try:
                path = "experiments_links" if sample_ref[0] == "experiments" else "items_links"
                self.client._request("POST", f"experiments/{eid}/{path}/{int(sample_ref[1])}", b"{}",
                                     "application/json")
            except Exception as exc:
                warn += f"Link to the sample entry failed ({exc}). "
        warn += self._finish_entry(eid, t)
        try:
            todos.add(self.client, "experiments", task_label(t) + (f" – {t.sample_name()}" if t.sample_name() else ""),
                      {"kind": "experiments", "id": eid, "title": title}, deadline=t.x("Frist"),
                      author=self.me().get("fullname", ""), to=self.user_name(t.assignee))
        except Exception as exc:
            warn += f"To-do step not created ({exc}). "
        return eid, warn.strip()

    # ---------------------------------------------------------- targets
    def target(self, key: tuple, fetch: bool = False) -> Target:
        t = self.targets.get(key)
        if t is None or fetch:
            t = t or Target(*key)
            try:
                t.set_read(self.client.entity(*key))
                t.error = ""
            except Exception as exc:
                t.error = str(exc)
            self.targets[key] = t
        return t

    def save(self, t: Target) -> list[str]:
        """Schema section 4: read fresh, put in only the changed MP fields, write the whole metadata.
        Returns the fields where the other side won."""
        e = self.client.entity(t.kind, t.id)
        remote = schema.get_meta(e)
        self._renumber_new(t, remote)
        new, lost = schema.merge(remote, t.local, t.base, t.dirty)
        if new != remote:
            self.client.patch(t.kind, t.id, {"metadata": json.dumps(new, ensure_ascii=False)})
        e = dict(e, metadata=new)
        t.set_read(e)
        return lost

    @staticmethod
    def _renumber_new(t: Target, remote: dict):
        """Tasks created here whose number was taken in elabFTW in the meantime (e.g. by the measurement
        program) get the next free number, so no foreign task is overwritten."""
        base_n = {x.n for x in schema.parse(t.base)}
        remote_n = {x.n for x in schema.parse(remote)}
        clash = [n for n in t.dirty if n not in base_n and n in remote_n]
        if not clash:
            return
        tasks = {x.n: x for x in schema.parse(t.local)}
        nxt = max(schema.next_number(remote), schema.next_number(t.local))
        local = copy.deepcopy(t.base)
        for n, x in tasks.items():
            if n in base_n:
                local = schema.write(local, [x], {n: t.dirty.get(n, set())})
        dirty = {n: a for n, a in t.dirty.items() if n in base_n}
        for n in sorted(x for x in t.dirty if x not in base_n):
            x = tasks[n]
            if n in clash:
                x.n, nxt = nxt, nxt + 1
            local = schema.write(local, [x])
            dirty[x.n] = set(schema.ATTRS)
        t.local, t.dirty = local, dirty

    # ------------------------------------------------- measured / missing
    def linked_entries(self, s: PlanSample, tasks: list[Task]) -> list[dict]:
        """Entries linked to the sample's entry plus the 'Messeintrag' of its tasks."""
        seen, out = set(), []
        if not s.shared:
            t = self.targets.get(s.target)
            e = t.entity if t else {}
            if "experiments_links" not in e and "items_links" not in e:
                e = self.target(s.target, fetch=True).entity
            for kind, key in (("experiments", "experiments_links"), ("items", "items_links")):
                for l in e.get(key) or []:
                    eid = l.get("entityid") or l.get("itemid") or l.get("id")
                    if eid is None or (kind, int(eid)) in seen:
                        continue
                    seen.add((kind, int(eid)))
                    text = " ".join(str(l.get(k) or "") for k in ("title", "category_title", "category"))
                    out.append({"kind": kind, "id": int(eid), "title": l.get("title") or "",
                                "type": classify(text)})
        for t in tasks:
            if t.entry.strip().isdigit() and ("experiments", int(t.entry)) not in seen:
                seen.add(("experiments", int(t.entry)))
                out.append({"kind": "experiments", "id": int(t.entry), "title": f"{t.tid} {t.label()}",
                            "type": task_label(t)})
        return out

    def measured(self, s: PlanSample, tasks: list[Task]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for l in self.linked_entries(s, tasks):
            out.setdefault(l["type"] or "other", []).append(l["title"] or f"#{l['id']}")
        for t in tasks:
            if t.status == "erledigt" and not t.entry.strip():
                out.setdefault(task_label(t), []).append(f"{t.tid} {t.label()}")
        return out

    def missing_standard(self, tasks: list[Task], measured: dict) -> list[str]:
        """Standard measurements neither measured nor planned (open, running or discarded)."""
        low = {h.lower() for h in set(measured) | {task_label(t) for t in tasks}}
        return [m for m in (self.cfg.get("messplan_standard") or STANDARD) if m.lower() not in low]


def auto_checklists(planner: Planner, samples: list[PlanSample], log=None) -> list[str]:
    """New thin-film samples of the group without a plan get the standard checklist (Quelle =
    'Auswerteprogramm', assigned to the person who made the sample). Only entries created on/after
    setting "messplan_auto_since" are touched, so old samples are not filled up."""
    since = str(planner.cfg.get("messplan_auto_since") or "")
    if not since or not planner.cfg.get("messplan_auto", True):
        return []
    group = planner.group_ids()
    std = planner.cfg.get("messplan_standard") or STANDARD
    done = []
    for s in samples:
        if s.source != "film":
            continue
        created = str(s.entity.get("created_at") or s.entity.get("date") or "")[:10]
        if created < since[:10] or s.owner_id not in group:
            continue
        tgt = planner.targets.get(s.target)
        if tgt is None or tgt.dirty or schema.has_plan(tgt.base):
            continue
        tgt = planner.target(s.target, fetch=True)      # the list may lack metadata: decide on a fresh read
        if tgt.error or schema.has_plan(tgt.base):
            continue
        for name in std:
            t = standard_task(tgt.local, name, s.probe, s.owner_id, "Auswerteprogramm")
            tgt.change(t, schema.ATTRS)
        try:
            planner.save(tgt)
            done.append(s.name)
        except Exception as exc:        # e.g. no write access to the student's entry
            tgt.local, tgt.dirty = copy.deepcopy(tgt.base), {}
            if log:
                log(f"{s.name}: checklist not written ({exc})")
    return done


def sort_tasks(tasks):
    """Schema section 3: running first, then priority, then number."""
    return sorted(tasks, key=lambda t: (t.status != "läuft", t.prio, t.n))
