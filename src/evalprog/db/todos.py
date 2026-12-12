"""To-dos and problems kept in elabFTW itself (no data of our own), meant for the exchange with
colleagues and students.

Native places of elabFTW that are used:

* **Steps** of an entry (sample entry, measurement entry or a device in the resources). A step has
  text, deadline and a finished time, and it shows up on elabFTW's own to-do page. The entry the step
  belongs to *is* the link to the sample or measurement.
* A shared **group entry** (experiment titled ``To-dos und Probleme …``) for steps that belong to no
  sample or device; everybody in the team can read it.
* The user's **personal to-do list** of elabFTW, for private notes. It has no 'finished' state: done
  means removed (that is what elabFTW does when it is ticked there).
* **Comments** of the entry for the discussion of a problem.

Text of a step / to-do (plain, German like the rest of the lab book, readable in eLab)::

    Problem: He-Leck an der Probenkammer (2026-12-12, Ludwig Scheuchenpflug → Anna Muster)
    Problem: He-Leck an der Probenkammer (2026-12-12, Ludwig Scheuchenpflug) — Lösung: neuer O-Ring

The bracket says when and by whom it was written (steps have neither in elabFTW) and, after ``→``,
for whom. The solution is appended when a problem is closed. Everything after the text is optional
when reading, so steps written by hand in elabFTW are shown as well. A comment about an item starts
with ``Zu „<text>“:``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

PROBLEM = "problem"
TODO = "todo"
PERSONAL = "personal"            # source: personal to-do list
STEP = "step"                    # source: step of an entry

GROUP_TITLE = "To-dos und Probleme"
PROBLEM_RE = re.compile(r"^\s*(?:problem|issue)\s*:\s*", re.I)
SOLUTION_RE = re.compile(r"\s*(?:—|--)\s*(?:solution|lösung)\s*:\s*(.*)$", re.I | re.S)
STAMP_RE = re.compile(r"\s*\((\d{4}-\d{2}-\d{2})(?:\s*,\s*([^()→]*?))?(?:\s*→\s*([^()]*?))?\s*\)\s*$")
COMMENT_RE = re.compile(r"^\s*(?:<p>)?\s*zu\s*[„\"“](.+?)[“\"”]\s*:\s*", re.I | re.S)
CACHE = Path.home() / ".evaluation_program" / "elab_todos.json"


@dataclass
class Todo:
    kind: str                       # TODO or PROBLEM
    text: str                       # without prefix, stamp and solution
    source: str                     # STEP or PERSONAL
    id: int                         # step id or to-do id
    created: str = ""               # YYYY-MM-DD (from the text, or the to-do's creation time)
    solution: str = ""
    done: bool = False
    done_time: str = ""
    deadline: str = ""
    entity_kind: str = ""           # 'experiments' / 'items' for steps
    entity_id: int | None = None
    entity_title: str = ""
    author: str = ""
    to: str = ""                    # addressee (full name), '' = everybody
    raw: str = field(default="", repr=False)

    @property
    def key(self) -> tuple:
        return (self.source, self.entity_kind, self.entity_id, self.id)

    @property
    def where(self) -> str:
        if self.source == PERSONAL:
            return "personal list (private)"
        return self.entity_title or f"{self.entity_kind[:-1]} {self.entity_id}"

    @property
    def entity(self) -> dict | None:
        if self.source != STEP:
            return None
        return {"kind": self.entity_kind, "id": self.entity_id, "title": self.entity_title}

    @property
    def status(self) -> str:
        if self.done:
            return "solved" if self.kind == PROBLEM else "done"
        if self.deadline and self.deadline[:10] < date.today().isoformat():
            return "overdue"
        return "open"

    def for_user(self, fullname: str) -> bool:
        """Addressed to ``fullname`` (or to nobody in particular, or written by nobody known)."""
        return bool(fullname) and _same(self.to, fullname)


def _same(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split()) and bool(a.strip())


# ------------------------------------------------------------------ text format
@dataclass
class Parsed:
    kind: str
    text: str
    created: str = ""
    solution: str = ""
    author: str = ""
    to: str = ""


def parse(body: str) -> Parsed:
    s = (body or "").strip()
    kind = TODO
    m = PROBLEM_RE.match(s)
    if m:
        kind, s = PROBLEM, s[m.end():]
    solution = ""
    m = SOLUTION_RE.search(s)
    if m:
        solution, s = m.group(1).strip(), s[:m.start()]
    created = author = to = ""
    m = STAMP_RE.search(s)
    if m:
        created, author, to = m.group(1), (m.group(2) or "").strip(), (m.group(3) or "").strip()
        s = s[:m.start()]
    return Parsed(kind, s.strip(), created, solution, author, to)


def compose(kind: str, text: str, created: str = "", solution: str = "", author: str = "", to: str = "") -> str:
    text = " ".join((text or "").split())
    if not text:
        raise ValueError("The text is empty.")
    out = ("Problem: " if kind == PROBLEM else "") + text
    if created:
        out += f" ({created}" + (f", {author.strip()}" if author.strip() else "") + \
               (f" → {to.strip()}" if to.strip() else "") + ")"
    if solution and solution.strip():
        out += " — Solution: " + " ".join(solution.split())
    return out


def today() -> str:
    return date.today().isoformat()


def _body(t: Todo, **change) -> str:
    v = {"kind": t.kind, "text": t.text, "created": t.created, "solution": t.solution, "author": t.author,
         "to": t.to}
    v.update(change)
    return compose(**v)


# ------------------------------------------------------------------ reading
def _clean_time(v) -> str:
    return str(v or "")[:16]


def from_step(st: dict, kind: str, eid: int, title: str) -> Todo:
    p = parse(st.get("body") or "")
    return Todo(p.kind, p.text, STEP, int(st["id"]), p.created, p.solution, bool(int(st.get("finished") or 0)),
                _clean_time(st.get("finished_time")), _clean_time(st.get("deadline")), kind, int(eid), title,
                p.author, p.to, st.get("body") or "")


def from_personal(t: dict) -> Todo:
    p = parse(t.get("body") or "")
    return Todo(p.kind, p.text, PERSONAL, int(t["id"]), p.created or str(t.get("creation_time") or "")[:10],
                p.solution, author=p.author, to=p.to, raw=t.get("body") or "")


def _load() -> dict:
    try:
        return json.loads(CACHE.read_text("utf-8"))
    except Exception:
        return {}


def _save(d: dict):
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(d, indent=1), "utf-8")
    except OSError:
        pass


def load_known() -> list[dict]:
    """Entries the program wrote steps to (so their finished steps stay visible), group entry first."""
    d = _load()
    known = list(d.get("entries", []))
    g = d.get("group")
    if g and not any(e.get("kind") == g["kind"] and int(e.get("id", 0)) == int(g["id"]) for e in known):
        known.insert(0, g)
    return known


def remember(kind: str, eid: int, title: str = ""):
    d = _load()
    known = [e for e in d.get("entries", []) if not (e.get("kind") == kind and int(e.get("id", 0)) == int(eid))]
    known.insert(0, {"kind": kind, "id": int(eid), "title": title})
    d["entries"] = known[:200]
    _save(d)


def fetch(client, scope: str = "user", extra_entries=(), personal: bool = True) -> list[Todo]:
    """All to-dos: personal list + steps of every entry with open steps (``scope`` 'user' or 'team')
    and of ``extra_entries`` ({kind, id, title}; finished steps are only seen there)."""
    out: list[Todo] = []
    if personal:
        out += [from_personal(t) for t in client.get_json("todolist") or []]
    entries: dict[tuple, str] = {}
    open_steps = client.get_json("unfinished_steps", scope=scope) or {}
    for kind in ("experiments", "items"):
        for e in open_steps.get(kind) or []:
            entries[(kind, int(e["id"]))] = e.get("title") or ""
    for e in extra_entries:
        entries.setdefault((e["kind"], int(e["id"])), e.get("title") or "")
    for (kind, eid), title in entries.items():
        try:
            steps = client.get_json(f"{kind}/{eid}/steps") or []
        except Exception:
            continue                       # deleted or no read access any more
        if not title:
            try:
                title = client.get_json(f"{kind}/{eid}").get("title") or ""
            except Exception:
                pass
        out += [from_step(s, kind, eid, title) for s in steps]
    return out


def search_entries(client, text: str, limit: int = 30) -> list[dict]:
    """Experiments and resources whose title/body match ``text`` ({kind, id, title, category})."""
    out = []
    for kind in ("experiments", "items"):
        for e in client.get_json(kind, q=text, limit=limit) or []:
            out.append({"kind": kind, "id": int(e["id"]), "title": e.get("title") or "",
                        "category": e.get("category_title") or ""})
    return out


def me(client) -> dict:
    """{'userid', 'fullname'} of the key's owner."""
    u = client.get_json("users/me") or {}
    name = u.get("fullname") or f"{u.get('firstname', '')} {u.get('lastname', '')}".strip()
    return {"userid": int(u.get("userid") or 0), "fullname": name}


def team_users(client) -> list[dict]:
    """Users of the own team only (GET users lists the whole institute)."""
    us = client.get_json("users") or []
    m = client.get_json("users/me") or {}
    tid = m.get("team")
    if tid is None:
        return us
    mine = [u for u in us if any(t.get("id") == tid and not t.get("is_archived") for t in u.get("teams") or [])]
    return mine or us


def team_names(client) -> list[str]:
    try:
        us = team_users(client)
    except Exception:
        return []
    names = {u.get("fullname") or f"{u.get('firstname', '')} {u.get('lastname', '')}".strip() for u in us}
    return sorted((n for n in names if n), key=str.lower)


# ------------------------------------------------------------------ writing
def _json(d: dict) -> bytes:
    return json.dumps(d).encode("utf-8")


def _new_id(headers: dict) -> int | None:
    loc = headers.get("Location") or headers.get("location") or ""
    tail = loc.rstrip("/").rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else None


def group_entry(client, create: bool = False, owner: str = "") -> dict | None:
    """The shared entry for to-dos without sample/device: remembered one, else an experiment whose title
    starts with ``GROUP_TITLE``, else (``create``) a new one."""
    d = _load()
    g = d.get("group")
    if g:
        return g
    for e in client.get_json("experiments", q=GROUP_TITLE, limit=50) or []:
        if (e.get("title") or "").lower().startswith(GROUP_TITLE.lower()):
            g = {"kind": "experiments", "id": int(e["id"]), "title": e.get("title") or GROUP_TITLE}
            break
    if g is None and create:
        title = GROUP_TITLE + (f" – Gruppe {owner}" if owner else "")
        eid = client.create_experiment(title, tags=["To-do"])
        g = {"kind": "experiments", "id": int(eid), "title": title}
    if g is not None:
        d["group"] = g
        _save(d)
    return g


def add(client, kind: str, text: str, entity: dict | None = None, deadline: str = "", author: str = "",
        to: str = "") -> int | None:
    """New to-do / problem: a step of ``entity`` ({kind, id, title}) or, without entity, an item of the
    personal list. Returns the new id (None if elabFTW did not say)."""
    body = compose(kind, text, today(), author=author, to=to)
    if entity is None:
        _, h, _ = client._request("POST", "todolist", _json({"content": body}), "application/json")
        return _new_id(h)
    ek, eid = entity["kind"], int(entity["id"])
    _, h, _ = client._request("POST", f"{ek}/{eid}/steps", _json({"body": body}), "application/json")
    sid = _new_id(h)
    if sid is None:                        # older instances: newest step with this text
        steps = [s for s in client.get_json(f"{ek}/{eid}/steps") or [] if s.get("body") == body]
        sid = max((int(s["id"]) for s in steps), default=None)
    if sid is not None and deadline:
        set_deadline(client, ek, eid, sid, deadline)
    remember(ek, eid, entity.get("title") or "")
    return sid


def set_deadline(client, kind: str, eid: int, sid: int, deadline: str):
    """``deadline`` 'YYYY-MM-DD' (or '' to clear)."""
    value = f"{deadline[:10]} 18:00:00" if deadline else None
    client._request("PATCH", f"{kind}/{int(eid)}/steps/{int(sid)}",
                    _json({"action": "update", "deadline": value}), "application/json")


def edit(client, t: Todo, text: str, kind: str | None = None, to: str | None = None):
    body = _body(t, text=text, kind=kind or t.kind, to=t.to if to is None else to)
    if t.source == PERSONAL:
        client._request("PATCH", f"todolist/{t.id}", _json({"body": body}), "application/json")
    else:
        client._request("PATCH", f"{t.entity_kind}/{t.entity_id}/steps/{t.id}",
                        _json({"action": "update", "body": body}), "application/json")


def finish(client, t: Todo, solution: str = ""):
    """Close a step (with the solution of a problem appended to its text). A personal to-do is removed:
    elabFTW keeps no finished state for those."""
    if t.source == PERSONAL:
        client._request("DELETE", f"todolist/{t.id}")
        return
    path = f"{t.entity_kind}/{t.entity_id}/steps/{t.id}"
    if solution.strip():
        client._request("PATCH", path, _json({"action": "update", "body": _body(t, solution=solution)}),
                        "application/json")
    # 'finish' toggles: read the current state first so a step is never re-opened by accident
    cur = [s for s in client.get_json(f"{t.entity_kind}/{t.entity_id}/steps") or [] if int(s["id"]) == t.id]
    if cur and not int(cur[0].get("finished") or 0):
        client._request("PATCH", path, _json({"action": "finish"}), "application/json")


def reopen(client, t: Todo):
    if t.source == PERSONAL or not t.done:
        return
    path = f"{t.entity_kind}/{t.entity_id}/steps/{t.id}"
    cur = [s for s in client.get_json(f"{t.entity_kind}/{t.entity_id}/steps") or [] if int(s["id"]) == t.id]
    if cur and int(cur[0].get("finished") or 0):
        client._request("PATCH", path, _json({"action": "finish"}), "application/json")


# ------------------------------------------------------------------ discussion (entry comments)
@dataclass
class Comment:
    text: str
    author: str
    time: str
    about: str = ""                 # item text the comment refers to ('' = whole entry)


def _plain(html: str) -> str:
    s = re.sub(r"<br\s*/?>|</p>\s*<p>", "\n", html or "", flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    for a, b in (("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&amp;", "&")):
        s = s.replace(a, b)
    return s.strip()


def comments(client, kind: str, eid: int) -> list[Comment]:
    out = []
    for c in client.get_json(f"{kind}/{int(eid)}/comments") or []:
        txt = _plain(c.get("comment") or "")
        m = COMMENT_RE.match(txt)
        about = ""
        if m:
            about, txt = m.group(1).strip(), txt[m.end():].strip()
        out.append(Comment(txt, c.get("fullname") or "", _clean_time(c.get("created_at")), about))
    out.sort(key=lambda c: c.time)
    return out


def about_key(text: str) -> str:
    """Short form of an item's text used in comments (first 60 characters)."""
    t = " ".join(text.split())
    return t if len(t) <= 60 else t[:57].rstrip() + "…"


def for_item(cs: list[Comment], t: Todo) -> list[Comment]:
    k = about_key(t.text).rstrip("…").lower()
    return [c for c in cs if c.about and c.about.rstrip("…").lower().startswith(k[:40])]


def add_comment(client, t: Todo, text: str):
    if t.source != STEP:
        raise ValueError("Personal to-dos have no entry to comment on.")
    text = (text or "").strip()
    if not text:
        raise ValueError("The comment is empty.")
    body = f"Zu „{about_key(t.text)}“: {text}"
    client._request("POST", f"{t.entity_kind}/{t.entity_id}/comments", _json({"comment": body}),
                    "application/json")


def counts(todos: list[Todo]) -> dict[str, int]:
    return {"open": sum(not t.done and t.kind == TODO for t in todos),
            "problems": sum(not t.done and t.kind == PROBLEM for t in todos),
            "overdue": sum(t.status == "overdue" for t in todos)}


# ------------------------------------------------------------------ bookings (elabFTW scheduler)
@dataclass
class Booking:
    id: int
    device: str
    start: datetime
    end: datetime
    user: str = ""
    userid: int = 0
    experiment: str = ""
    item_id: int | None = None


def _dt(v) -> datetime | None:
    try:
        return datetime.fromisoformat(str(v).replace("T", " ")[:19])
    except ValueError:
        return None


def bookings(client, userid: int | None = None, days: int = 14, now: datetime | None = None) -> list[Booking]:
    """Bookings of the scheduler from today on (of ``userid``, or of the whole team)."""
    now = now or datetime.now()
    kw = {"start": now.date().isoformat(), "end": (now + timedelta(days=days)).date().isoformat()}
    if userid:
        kw["userid"] = int(userid)
    out = []
    for e in client.get_json("events", **kw) or []:
        s, en = _dt(e.get("start")), _dt(e.get("end"))
        if s is None or en is None or en < now or (userid and int(e.get("userid") or 0) != int(userid)):
            continue
        out.append(Booking(int(e["id"]), e.get("item_title") or e.get("title") or "?", s, en,
                           e.get("fullname") or "", int(e.get("userid") or 0), e.get("experiment_title") or "",
                           e.get("items_id")))
    out.sort(key=lambda b: (b.start, b.device))
    return out


def merge_bookings(bs: list[Booking]) -> list[tuple[datetime, datetime, list[str], list[int]]]:
    """Bookings with the same time (PPMS + lock-ins + options) as one measurement time."""
    out: dict[tuple, tuple] = {}
    for b in bs:
        k = (b.start, b.end)
        devs, ids = out.get(k, ([], []))
        out[k] = (devs + [b.device], ids + [b.id])
    return [(s, e, d, i) for (s, e), (d, i) in sorted(out.items())]


REMIND_BEFORE = (timedelta(hours=24), timedelta(hours=1))


def due_reminders(bs: list[Booking], reminded: set[str], now: datetime | None = None,
                  before=REMIND_BEFORE) -> list[tuple[str, datetime, datetime, list[str], str]]:
    """Measurement times to remind of now: (key, start, end, devices, 'in 24 h' / 'in 1 h' / 'now').
    ``reminded`` holds the keys already shown; each time is reminded once per lead time."""
    now = now or datetime.now()
    out = []
    for s, e, devs, ids in merge_bookings(bs):
        if e <= now:
            continue
        for lead in sorted(before):                 # the shortest lead that applies wins
            if s - lead <= now:
                key = f"{min(ids)}@{int(lead.total_seconds() // 60)}"
                if key not in reminded:
                    label = "now" if s <= now else _lead(s - now)
                    out.append((key, s, e, devs, label))
                break
    return out


def _lead(d: timedelta) -> str:
    m = int(d.total_seconds() // 60)
    if m < 60:
        return f"in {m} min"
    if m < 48 * 60:
        return f"in {m / 60:.0f} h"
    return f"in {m // 1440} days"
