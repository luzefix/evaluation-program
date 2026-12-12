"""To-dos and problems kept in elabFTW itself (no data of our own).

Two native places of elabFTW are used:

* **Steps** of an entry (sample entry, measurement entry or a device in the resources). A step has
  text, deadline and a finished time, and it shows up on elabFTW's own to-do page. The entry the step
  belongs to *is* the link to the sample or measurement.
* The user's **personal to-do list** of elabFTW, for things that belong to no entry. It has no
  'finished' state: done means removed (that is what elabFTW does when it is ticked there).

A problem is a step / to-do whose text starts with ``Problem:``. Text format (plain, readable in eLab)::

    Problem: He leak at the PPMS sample chamber (2026-12-12)
    Problem: He leak at the PPMS sample chamber (2026-12-12) — Solution: new O-ring

The date in brackets is when the item was written (steps have no creation time in elabFTW); the
solution is appended when a problem is closed. Both are optional when reading, so steps written by
hand in elabFTW are shown as well.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

PROBLEM = "problem"
TODO = "todo"
PERSONAL = "personal"            # source: personal to-do list
STEP = "step"                    # source: step of an entry

PROBLEM_RE = re.compile(r"^\s*(?:problem|issue)\s*:\s*", re.I)
SOLUTION_RE = re.compile(r"\s*(?:—|--)\s*(?:solution|lösung)\s*:\s*(.*)$", re.I | re.S)
DATE_RE = re.compile(r"\s*\((\d{4}-\d{2}-\d{2})\)\s*$")
CACHE = Path.home() / ".evaluation_program" / "elab_todos.json"


@dataclass
class Todo:
    kind: str                       # TODO or PROBLEM
    text: str                       # without prefix, date and solution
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
    raw: str = field(default="", repr=False)

    @property
    def key(self) -> tuple:
        return (self.source, self.entity_kind, self.entity_id, self.id)

    @property
    def where(self) -> str:
        if self.source == PERSONAL:
            return "personal list"
        return self.entity_title or f"{self.entity_kind[:-1]} {self.entity_id}"

    @property
    def status(self) -> str:
        if self.done:
            return "solved" if self.kind == PROBLEM else "done"
        if self.deadline and self.deadline[:10] < date.today().isoformat():
            return "overdue"
        return "open"


# ------------------------------------------------------------------ text format
def parse(body: str) -> tuple[str, str, str, str]:
    """``body`` -> (kind, text, created, solution)."""
    s = (body or "").strip()
    kind = TODO
    m = PROBLEM_RE.match(s)
    if m:
        kind, s = PROBLEM, s[m.end():]
    solution = ""
    m = SOLUTION_RE.search(s)
    if m:
        solution, s = m.group(1).strip(), s[:m.start()]
    created = ""
    m = DATE_RE.search(s)
    if m:
        created, s = m.group(1), s[:m.start()]
    return kind, s.strip(), created, solution


def compose(kind: str, text: str, created: str = "", solution: str = "") -> str:
    text = " ".join((text or "").split())
    if not text:
        raise ValueError("The text is empty.")
    out = ("Problem: " if kind == PROBLEM else "") + text
    if created:
        out += f" ({created})"
    if solution and solution.strip():
        out += " — Solution: " + " ".join(solution.split())
    return out


def today() -> str:
    return date.today().isoformat()


# ------------------------------------------------------------------ reading
def _clean_time(v) -> str:
    return str(v or "")[:16]


def from_step(st: dict, kind: str, eid: int, title: str) -> Todo:
    k, text, created, sol = parse(st.get("body") or "")
    return Todo(k, text, STEP, int(st["id"]), created, sol, bool(int(st.get("finished") or 0)),
                _clean_time(st.get("finished_time")), _clean_time(st.get("deadline")), kind, int(eid), title,
                st.get("body") or "")


def from_personal(t: dict) -> Todo:
    k, text, created, sol = parse(t.get("body") or "")
    return Todo(k, text, PERSONAL, int(t["id"]), created or str(t.get("creation_time") or "")[:10], sol,
                raw=t.get("body") or "")


def load_known() -> list[dict]:
    """Entries the program wrote steps to (so their finished steps stay visible)."""
    try:
        return json.loads(CACHE.read_text("utf-8")).get("entries", [])
    except Exception:
        return []


def remember(kind: str, eid: int, title: str = ""):
    known = [e for e in load_known() if not (e.get("kind") == kind and int(e.get("id", 0)) == int(eid))]
    known.insert(0, {"kind": kind, "id": int(eid), "title": title})
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"entries": known[:200]}, indent=1), "utf-8")
    except OSError:
        pass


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


# ------------------------------------------------------------------ writing
def _json(d: dict) -> bytes:
    return json.dumps(d).encode("utf-8")


def _new_id(headers: dict) -> int | None:
    loc = headers.get("Location") or headers.get("location") or ""
    tail = loc.rstrip("/").rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else None


def add(client, kind: str, text: str, entity: dict | None = None, deadline: str = "") -> int | None:
    """New to-do / problem: a step of ``entity`` ({kind, id, title}) or, without entity, an item of the
    personal list. Returns the new id (None if elabFTW did not say)."""
    body = compose(kind, text, today())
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


def edit(client, t: Todo, text: str, kind: str | None = None):
    body = compose(kind or t.kind, text, t.created, t.solution)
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
        body = compose(t.kind, t.text, t.created, solution)
        client._request("PATCH", path, _json({"action": "update", "body": body}), "application/json")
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


def counts(todos: list[Todo]) -> dict[str, int]:
    return {"open": sum(not t.done and t.kind == TODO for t in todos),
            "problems": sum(not t.done and t.kind == PROBLEM for t in todos),
            "overdue": sum(t.status == "overdue" for t in todos)}


def stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
