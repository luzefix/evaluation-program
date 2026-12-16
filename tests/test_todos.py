import json

import pytest

from evalprog.db import todos as T


class FakeElab:
    """In-memory stand-in for the parts of the elabFTW API v2 used by db/todos.py."""

    def __init__(self):
        self.entities = {("experiments", 872): "LSCO55_LSAO(001)", ("items", 9): "PPMS",
                         ("experiments", 1205): "Mn(ta)2, cell 4"}
        self.steps = {("experiments", 1205): [
            {"id": 3309, "body": "Pump T-piece", "finished": 0, "finished_time": None, "deadline": None},
            {"id": 3304, "body": "Check for cross connections", "finished": 1,
             "finished_time": "2026-12-03 10:58:44", "deadline": None}]}
        self.todolist = [{"id": 6, "body": "Treat bad STO substrates", "creation_time": "2026-07-03 14:46:26"}]
        self.owner = {("experiments", 1205): "other"}
        self.next = 5000
        self.calls = []
        self.comments = {}
        self.events = [
            {"id": 233, "item_title": "PPMS Dynacool 9T", "start": "2026-12-14 07:30:00", "end": "2026-12-16 07:00:00",
             "userid": 8, "fullname": "Ludwig Scheuchenpflug", "items_id": 9},
            {"id": 234, "item_title": "MLFI 7669 - 4 Demods", "start": "2026-12-14 07:30:00",
             "end": "2026-12-16 07:00:00", "userid": 8, "fullname": "Ludwig Scheuchenpflug"},
            {"id": 240, "item_title": "Empyrean", "start": "2026-12-15 08:30:00", "end": "2026-12-15 13:30:00",
             "userid": 60, "fullname": "Anna Muster"},
            {"id": 200, "item_title": "Empyrean", "start": "2026-12-01 08:30:00", "end": "2026-12-01 13:30:00",
             "userid": 8, "fullname": "Ludwig Scheuchenpflug"}]

    def create_experiment(self, title, tags=(), **kw):
        eid = self._new()
        self.entities[("experiments", eid)] = title
        self.calls.append(("CREATE", title, list(tags)))
        return eid

    def _new(self):
        self.next += 1
        return self.next

    def get_json(self, path, **params):
        parts = path.split("/")
        if path == "todolist":
            return [dict(t) for t in self.todolist]
        if path == "users/me":
            return {"userid": 8, "fullname": "Ludwig Scheuchenpflug"}
        if path == "users":
            return [{"userid": 8, "fullname": "Ludwig Scheuchenpflug"}, {"userid": 60, "fullname": "Anna Muster"}]
        if path == "events":
            return [e for e in self.events if not params.get("userid") or e["userid"] == params["userid"]]
        if len(parts) == 3 and parts[2] == "comments":
            return list(self.comments.get((parts[0], int(parts[1])), []))
        if path == "unfinished_steps":
            out = {"experiments": [], "items": []}
            for (k, eid), steps in self.steps.items():
                if params.get("scope") != "team" and self.owner.get((k, eid)) == "other":
                    continue
                op = [[str(s["id"]), s["body"]] for s in steps if not s["finished"]]
                if op:
                    out[k].append({"id": eid, "title": self.entities[(k, eid)], "steps": op})
            return out
        if len(parts) == 3 and parts[2] == "steps":
            return [dict(s) for s in self.steps.get((parts[0], int(parts[1])), [])]
        if len(parts) == 2 and parts[0] in ("experiments", "items"):
            return {"id": int(parts[1]), "title": self.entities[(parts[0], int(parts[1]))]}
        if path in ("experiments", "items"):
            q = params.get("q", "").lower()
            return [{"id": eid, "title": t, "category_title": "Thin Film Growth" if k == "experiments" else "PPMS"}
                    for (k, eid), t in self.entities.items() if k == path and q in t.lower()]
        raise AssertionError(path)

    def _request(self, method, path, data=None, content_type=None):
        body = json.loads(data) if data else {}
        self.calls.append((method, path, body))
        parts = path.split("/")
        if method == "POST" and path == "todolist":
            i = self._new()
            self.todolist.append({"id": i, "body": body["content"], "creation_time": "2026-12-12 15:00:00"})
            return 201, {"Location": f"/api/v2/todolist/{i}"}, ""
        if method == "POST" and parts[-1] == "steps":
            i = self._new()
            self.steps.setdefault((parts[0], int(parts[1])), []).append(
                {"id": i, "body": body["body"], "finished": 0, "finished_time": None, "deadline": None})
            return 201, {"Location": f"/api/v2/{path}/{i}"}, ""
        if method == "POST" and parts[-1] == "comments":
            self.comments.setdefault((parts[0], int(parts[1])), []).append(
                {"comment": body["comment"], "fullname": "Ludwig Scheuchenpflug", "created_at": "2026-12-12 16:00:00"})
            return 201, {}, ""
        if method == "PATCH" and parts[0] == "todolist":
            next(t for t in self.todolist if t["id"] == int(parts[1]))["body"] = body["body"]
            return 200, {}, ""
        if method == "DELETE" and parts[0] == "todolist":
            self.todolist = [t for t in self.todolist if t["id"] != int(parts[1])]
            return 204, {}, ""
        if method == "PATCH" and parts[2] == "steps":
            st = next(s for s in self.steps[(parts[0], int(parts[1]))] if s["id"] == int(parts[3]))
            if body.get("action") == "finish":
                st["finished"] = 0 if st["finished"] else 1
                st["finished_time"] = "2026-12-12 15:30:00" if st["finished"] else None
            if "body" in body:
                st["body"] = body["body"]
            if "deadline" in body:
                st["deadline"] = body["deadline"]
            return 200, {}, ""
        raise AssertionError((method, path))


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE", tmp_path / "todos.json")


def test_text_round_trip():
    body = T.compose(T.PROBLEM, "He leak  at the\nsample chamber", "2026-12-12", "new O-ring",
                     "Ludwig Scheuchenpflug", "Anna Muster")
    assert body == ("Problem: He leak at the sample chamber (2026-12-12, Ludwig Scheuchenpflug → Anna Muster)"
                    " — Solution: new O-ring")
    p = T.parse(body)
    assert (p.kind, p.text, p.created, p.solution, p.author, p.to) == (
        T.PROBLEM, "He leak at the sample chamber", "2026-12-12", "new O-ring", "Ludwig Scheuchenpflug",
        "Anna Muster")
    assert T.parse("Pump T-piece") == T.Parsed(T.TODO, "Pump T-piece")
    assert T.parse("problem:check wiring - twice") == T.Parsed(T.PROBLEM, "check wiring - twice")
    p = T.parse("Issue: x (2026-01-02) -- Solution: y")
    assert (p.kind, p.created, p.solution, p.author) == (T.PROBLEM, "2026-01-02", "y", "")
    p = T.parse("Messen (CIO38) (2026-01-02 → Anna Muster)")
    assert (p.text, p.to, p.author) == ("Messen (CIO38)", "Anna Muster", "")
    with pytest.raises(ValueError):
        T.compose(T.TODO, "  ")


def test_fetch_scopes():
    el = FakeElab()
    mine = T.fetch(el, "user")
    assert [t.source for t in mine] == [T.PERSONAL]
    team = T.fetch(el, "team")
    steps = [t for t in team if t.source == T.STEP]
    assert {t.text for t in steps} == {"Pump T-piece", "Check for cross connections"}   # done ones too
    done = next(t for t in steps if t.done)
    assert done.status == "done" and done.done_time == "2026-12-03 10:58"
    assert done.where == "Mn(ta)2, cell 4"


def test_add_finish_edit_reopen():
    el = FakeElab()
    sample = {"kind": "experiments", "id": 872, "title": "LSCO55_LSAO(001)"}
    sid = T.add(el, T.PROBLEM, "Contacts 3/4 open", sample, deadline="2026-12-20", author="Ludwig Scheuchenpflug",
                to="Anna Muster")
    assert T.load_known()[0] == {"kind": "experiments", "id": 872, "title": "LSCO55_LSAO(001)"}
    t = next(t for t in T.fetch(el, "user") if t.id == sid)
    assert t.kind == T.PROBLEM and t.created == T.today() and t.deadline == "2026-12-20 18:00"
    assert t.where == "LSCO55_LSAO(001)" and not t.done

    T.finish(el, t, "rebonded")
    t = next(x for x in T.fetch(el, "user", T.load_known()) if x.id == sid)   # finished: only via known
    assert t.done and t.solution == "rebonded" and t.status == "solved"
    n = len(el.calls)
    T.finish(el, t)                        # already finished: must not toggle back
    assert not any(c[2].get("action") == "finish" for c in el.calls[n:])

    T.reopen(el, t)
    t = next(x for x in T.fetch(el, "user") if x.id == sid)
    assert not t.done and t.solution == "rebonded"
    T.edit(el, t, "Contacts 3 and 4 open")
    t = next(x for x in T.fetch(el, "user") if x.id == sid)
    assert t.text == "Contacts 3 and 4 open" and t.solution == "rebonded" and t.kind == T.PROBLEM
    assert t.author == "Ludwig Scheuchenpflug" and t.to == "Anna Muster" and t.for_user("anna  muster")
    T.edit(el, t, t.text, to="")
    t = next(x for x in T.fetch(el, "user") if x.id == sid)
    assert t.to == "" and t.author == "Ludwig Scheuchenpflug" and not t.for_user("Anna Muster")


def test_personal_list_and_counts():
    el = FakeElab()
    i = T.add(el, T.TODO, "Order STO substrates")
    t = next(x for x in T.fetch(el, "user") if x.id == i)
    assert t.source == T.PERSONAL and t.where == "personal list (private)"
    T.edit(el, t, "Order 20 STO substrates")
    assert any(x["body"].startswith("Order 20 STO substrates") for x in el.todolist)
    T.finish(el, t)
    assert all(x["id"] != i for x in el.todolist)
    T.add(el, T.PROBLEM, "Cryostat leaks", {"kind": "items", "id": 9, "title": "PPMS"})
    c = T.counts(T.fetch(el, "team"))
    assert c == {"open": 2, "problems": 1, "overdue": 0}


def test_search_entries():
    el = FakeElab()
    found = T.search_entries(el, "ppms")
    assert found == [{"kind": "items", "id": 9, "title": "PPMS", "category": "PPMS"}]


def test_group_entry_and_comments():
    el = FakeElab()
    assert T.group_entry(el) is None                     # nothing created without asking
    g = T.group_entry(el, create=True, owner="Ludwig Scheuchenpflug")
    assert g["title"] == "To-dos und Probleme – Gruppe Ludwig Scheuchenpflug"
    assert el.calls[-1] == ("CREATE", g["title"], ["To-do"])
    assert T.group_entry(el, create=True) == g           # remembered, not created twice
    assert T.load_known()[0] == g
    sid = T.add(el, T.TODO, "Order liquid helium", g, author="Ludwig Scheuchenpflug")
    t = next(x for x in T.fetch(el, "user", T.load_known()) if x.id == sid)
    T.add_comment(el, t, "Bestellt für Montag")
    el.comments[(g["kind"], g["id"])].append({"comment": "<p>general remark</p>", "fullname": "Anna Muster",
                                              "created_at": "2026-12-12 15:00:00"})
    cs = T.comments(el, g["kind"], g["id"])
    assert [c.author for c in cs] == ["Anna Muster", "Ludwig Scheuchenpflug"]     # by time
    mine = T.for_item(cs, t)
    assert len(mine) == 1 and mine[0].text == "Bestellt für Montag" and mine[0].about == "Order liquid helium"
    long = T.Todo(T.TODO, "x" * 100, T.STEP, 1, entity_kind="experiments", entity_id=g["id"])
    T.add_comment(el, long, "ok")
    assert T.for_item(T.comments(el, g["kind"], g["id"]), long)[0].text == "ok"
    with pytest.raises(ValueError):
        T.add_comment(el, T.Todo(T.TODO, "p", T.PERSONAL, 1), "x")


def test_bookings_and_reminders():
    from datetime import datetime
    el = FakeElab()
    now = datetime(2026, 12, 12, 9, 0)
    bs = T.bookings(el, 8, now=now)
    assert [b.device for b in bs] == ["MLFI 7669 - 4 Demods", "PPMS Dynacool 9T"]   # past one and Anna's dropped
    merged = T.merge_bookings(bs)
    assert len(merged) == 1 and len(merged[0][2]) == 2                  # same time = one measurement time
    assert len(T.bookings(el, None, now=now)) == 3                       # whole team
    assert T.due_reminders(bs, set(), now) == []                         # 46.5 h ahead
    seen = set()
    due = T.due_reminders(bs, seen, datetime(2026, 12, 13, 9, 0))        # 22.5 h ahead
    assert [(d[0], d[4]) for d in due] == [("233@1440", "in 22 h")]
    seen.add(due[0][0])
    assert T.due_reminders(bs, seen, datetime(2026, 12, 13, 12, 0)) == []        # shown once
    due = T.due_reminders(bs, seen, datetime(2026, 12, 14, 7, 0))        # 30 min ahead
    assert [(d[0], d[4]) for d in due] == [("233@60", "in 30 min")]
    seen.add(due[0][0])
    assert T.due_reminders(bs, seen, datetime(2026, 12, 14, 8, 0)) == []         # running, already reminded
    assert T.due_reminders(bs, set(), datetime(2026, 12, 16, 8, 0)) == []        # over
