import json

from evalprog.core import crystal_growth as cg
from evalprog.db import crystal_growth as dbg
from evalprog.db.store import Database


def growth():
    return cg.Growth(sample="MC_1", furnace="flux", date="2026-12-16", gas="Ar", pressure=1000, flow=0,
                     crucible_material="Pt", crucible_size="30 mL",
                     materials=[cg.Material("Edukt", "Fe2O3", 5, 2000), cg.Material("Flux", "PbF2", None, 8000)],
                     segments=[cg.Segment("ramp", 1225, 200), cg.Segment("dwell", hours=10),
                               cg.Segment("ramp", 25, 2.5)])


def test_program():
    t, T = cg.program_points(growth().segments)
    assert T == [25, 1225, 1225, 25]
    assert t == [0, 6, 16, 16 + 1200 / 2.5]
    assert cg.t_max(growth().segments) == 1225
    assert cg.program_problems([cg.Segment("ramp", 100, 0)])


def test_growth_json_and_flux():
    g = growth()
    assert cg.Growth.from_json(g.to_json()) == g
    assert g.flux_ratio() == 4
    assert not g.problems()
    assert cg.Growth(sample="x").problems()


def test_furnaces_registry():
    assert {"muffle", "mirror", "tube", "flux"} <= set(cg.FURNACES)
    assert not cg.FURNACES["mirror"].program and not cg.FURNACES["mirror"].crucible


def test_block_replaced_not_doubled():
    g = growth()
    body = "<h2>Übersicht</h2>\n<p><strong>Probe:</strong> MC_1</p>\n<hr />\n<p>Handtext</p>"
    b1 = dbg.put_block(body, dbg.block_html(g, "L", ["app/a"]))
    g.notes = "neu"
    b2 = dbg.put_block(b1, dbg.block_html(g, "L", ["app/a"]))
    assert b2.count(dbg.HEADING) == 1 and "neu" in b2 and "Handtext" in b2
    assert b2.index("Übersicht") < b2.index(dbg.HEADING) < b2.index("Handtext")
    assert "Flux : Edukt" in b2 and "1225" in b2


def test_save_load(tmp_path):
    db = Database(tmp_path / "t.db")
    g = growth()
    dbg.save(db, g)
    assert dbg.saved_names(db) == ["MC_1"]
    assert dbg.load(db, "MC_1") == g
    p = db.get_params("MC_1")
    assert "Crystal: T_max" in set(p["key"])


class FakeClient:
    cfg = {"url": "https://elab.test"}

    def __init__(self):
        self.body = ""
        self.calls = []

    def create_experiment(self, title, **kw):
        self.calls.append(("create", title))
        return 77

    def add_tags(self, *a):
        return []

    def get_json(self, path, **kw):
        if path.endswith("uploads"):
            return []
        if path.startswith("users"):
            return {"fullname": "Test User"}
        if "categories" in path:
            return []
        if path.endswith("comments"):
            return []
        if path.startswith("experiments/77"):
            return {"body": self.body}
        return []

    def upload(self, kind, eid, path, comment=""):
        self.calls.append(("upload", path.name))
        return {"real_name": path.name, "long_name": "x", "storage": 1}

    def link_entries(self, *a):
        self.calls.append(("link", a[-1]))
        return True

    def _request(self, method, path, data=None, ct=None):
        if method == "PATCH":
            self.body = json.loads(data)["body"]
        return 200, {}, ""


def test_push_with_fake_client(tmp_path):
    c = FakeClient()
    g = growth()
    res = dbg.push(c, g, stock=[], tmp_dir=tmp_path)
    assert res.eid == 77 and g.elab["id"] == 77
    assert dbg.HEADING in c.body and "Übersicht" in c.body
    assert ("link", 5) in c.calls and any(x[0] == "upload" for x in c.calls)
    dbg.push(c, g, stock=[], tmp_dir=tmp_path)           # again: same entry, block replaced
    assert c.body.count(dbg.HEADING) == 1
    assert [x for x in c.calls if x[0] == "create"] == [("create", "MC_1")]
