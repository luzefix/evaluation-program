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

    def _new(self):
        self.next += 1
        return self.next

    def get_json(self, path, **params):
        parts = path.split("/")
        if path == "todolist":
            return [dict(t) for t in self.todolist]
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
    body = T.compose(T.PROBLEM, "He leak  at the\nsample chamber", "2026-12-12", "new O-ring")
    assert body == "Problem: He leak at the sample chamber (2026-12-12) — Solution: new O-ring"
    assert T.parse(body) == (T.PROBLEM, "He leak at the sample chamber", "2026-12-12", "new O-ring")
    assert T.parse("Pump T-piece") == (T.TODO, "Pump T-piece", "", "")
    assert T.parse("problem:check wiring - twice") == (T.PROBLEM, "check wiring - twice", "", "")
    assert T.parse("Issue: x (2026-01-02) -- Lösung: y")[0::3] == (T.PROBLEM, "y")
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
    sid = T.add(el, T.PROBLEM, "Contacts 3/4 open", sample, deadline="2026-12-20")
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


def test_personal_list_and_counts():
    el = FakeElab()
    i = T.add(el, T.TODO, "Order STO substrates")
    t = next(x for x in T.fetch(el, "user") if x.id == i)
    assert t.source == T.PERSONAL and t.where == "personal list"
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
