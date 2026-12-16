import pytest

from evalprog.db import resources as R
from evalprog.db.store import Database

ITEMS = [
    {"id": 230, "title": "STO (001)", "category_title": "Substrate", "status_title": "In Stock"},
    {"id": 231, "title": "STO (001) BOE terminated", "category_title": "Substrate"},
    {"id": 224, "title": "Strontium (II) acetylacetonate", "category_title": "Chemicals"},
    {"id": 241, "title": "Kupfer(II)-acetylacetonat", "category_title": "Chemicals"},
    {"id": 404, "title": "Lead oxide", "category_title": "Chemicals"},
    {"id": 262, "title": "Loctite Stycast", "category_title": "Chemicals"},
    {"id": 9, "title": "PPMS", "category_title": "PPMS"},
]


def unit(iid, title, cid, qty, u, path, modified="2026-07-01 10:00:00", cas=None):
    return {"entity_id": iid, "entity_title": title, "page": "database", "container2item_id": cid,
            "qty_stored": qty, "qty_unit": u, "full_path": path, "created_at": "2026-05-28 13:00:00",
            "modified_at": modified, "cas_number": cas}


UNITS = [
    unit(230, "STO (001)", 1, "40.00", "\u2022", "S236 > Substrate drawer"),
    unit(230, "STO (001)", 2, "10.00", "\u2022", "S236 > Substrate drawer"),
    unit(231, "STO (001) BOE terminated", 3, "2.00", "\u2022", "S236 > Substrate drawer"),
    unit(224, "Strontium (II) acetylacetonate", 4, "10.00", "g", "S236 > chemical airlock", cas="12193-47-4"),
    unit(241, "Kupfer(II)-acetylacetonat", 5, "0.10", "g", "S236 > chemical airlock"),
    unit(262, "Loctite Stycast", 6, "1.00", "\u2022", "S280 > locker", cas="1675-54-3"),
    unit(262, "Loctite Stycast", 6, "1.00", "\u2022", "S280 > locker", cas="1333-86-4"),   # 2nd compound
]


@pytest.fixture
def stock():
    return R.build(ITEMS, UNITS)


def test_build(stock):
    s = {x.id: x for x in stock}
    assert s[230].kind == "substrate" and s[230].quantity == 50 and s[230].unit == R.PIECES
    assert s[230].locations == ["S236 > Substrate drawer"] and s[230].since == "2026-07-01"
    assert s[224].kind == "chemical" and s[224].quantity == 10 and s[224].cas == "12193-47-4"
    assert s[262].quantity == 1 and s[262].cas == "1675-54-3, 1333-86-4"       # one container, two CAS
    assert s[404].containers == [] and s[404].quantity is None
    assert s[9].kind == "other"


def test_matching(stock):
    assert R.match_chemical("Strontium acetylacetonate", stock).id == 224        # oxidation state ignored
    assert R.match_chemical("Kupfer(II)-acetylacetonat", stock).id == 241
    assert R.match_chemical("Cu", stock) is None and R.match_chemical("", stock) is None
    assert R.match_substrate(["STO (001) BOE terminated"], stock).id == 231
    assert R.match_substrate(["STO - BOE - Termination", "(001)"], stock).id == 231
    assert R.match_substrate(["STO", "(001)"], stock).id == 230
    assert R.match_substrate(["LSAO"], stock) is None


def test_cache_roundtrip(stock, tmp_path):
    R.save_cache(stock, tmp_path / "inv.json")
    back, fetched = R.load_cache(tmp_path / "inv.json")
    assert fetched and [(x.id, x.quantity, x.locations) for x in back] == \
        [(x.id, x.quantity, x.locations) for x in stock]
    assert R.load_cache(tmp_path / "missing.json") == ([], "")


def _db(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    db.ensure_sample("CIO1", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO1", {"Prec1": "Strontium acetylacetonate", "Prec1 m": 5.0,
                           "L2 Prec1": "Kupfer(II)-acetylacetonat", "L2 Prec1 m": 15.7,
                           "Substrate": "STO (001) BOE terminated", "elab: date": "2026-12-15"}, source="elabFTW")
    db.ensure_sample("CIO2", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO2", {"Prec1": "Strontium (II) acetylacetonate", "Prec1 m": 4.0,
                           "elab: date": "2026-12-01"}, source="elabFTW")            # before the start
    db.ensure_sample("CIO3", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO3", {"Prec1": "Kupfer(II)-acetylacetonat", "Prec1 m": 90.0,
                           "Prec2": "Strontium (II) acetylacetonate",                     # not weighed yet
                           "elab: date": "2026-12-16"}, source="elabFTW")
    return db


def test_usage_and_estimate(stock, tmp_path):
    db = _db(tmp_path)
    uses = R.usage(db, stock)
    assert {u.sample for u in uses[224]} == {"CIO1", "CIO2", "CIO3"}
    assert [u.what for u in uses[231]] == ["substrate"] and [u.sample for u in uses[230]] == ["CIO3", "CIO2"]
    rows = {r.item.id: r for r in R.rows(stock, uses)}
    assert rows[224].used == pytest.approx(0.005) and rows[224].level == "ok"     # CIO2 ignored, CIO3 no mass
    assert rows[241].remaining == pytest.approx(0.1 - 0.1057) and rows[241].level == "empty"
    assert rows[231].remaining == 1 and rows[231].level == "low"
    assert rows[230].remaining == 49 and rows[230].level == "ok"
    assert rows[262].level == "ok"                 # a single untracked tube is not 'low'
    assert rows[404].level == "unknown"
    # booked in eLab: not pending any more
    next(s for s in stock if s.id == 231).booked.append("CIO1/substrate")
    rows = {r.item.id: r for r in R.rows(stock, R.usage(db, stock))}
    assert rows[231].remaining == 2 and rows[231].n_used == 0
    db.close()


class FakeClient:
    """Containers and comments in memory, the way elabFTW answers."""

    def __init__(self, units):
        self.cont = {}
        for u in units:
            self.cont.setdefault(u["entity_id"], {})[u["container2item_id"]] = {
                "id": u["container2item_id"], "qty_stored": u["qty_stored"], "qty_unit": u["qty_unit"],
                "storage_id": 11, "full_path": u["full_path"]}
        self.comments = {}
        self.calls = []
        self.next_id = 100

    def get_json(self, path, **_):
        parts = path.split("/")
        iid = int(parts[1])
        if parts[2] == "containers":
            return [dict(c) for c in self.cont.get(iid, {}).values()]
        return [{"comment": c} for c in self.comments.get(iid, [])]

    def _request(self, method, path, data=None, content_type=None):
        import json
        d = json.loads(data)
        parts = path.split("/")
        iid = int(parts[1])
        self.calls.append((method, path, d))
        if parts[2] == "comments":
            self.comments.setdefault(iid, []).append(d["comment"])
        elif method == "PATCH":
            self.cont[iid][int(parts[3])]["qty_stored"] = str(d["qty_stored"])
        else:
            self.next_id += 1
            self.cont.setdefault(iid, {})[self.next_id] = {"id": self.next_id, "qty_stored": str(d["qty_stored"]),
                                                           "qty_unit": d["qty_unit"], "storage_id": int(parts[3]),
                                                           "full_path": "new"}
        return 200, {}, ""


def test_booking(stock, tmp_path):
    from evalprog.db import bookings as B
    db = _db(tmp_path)
    todo = B.pending(db, stock)
    assert [(b.sample, b.slot, b.item_id) for b in todo] == [
        ("CIO1", "L2 Prec1", 241), ("CIO1", "Prec1", 224), ("CIO1", "substrate", 231),
        ("CIO3", "Prec1", 241), ("CIO3", "substrate", 230)]
    fc = FakeClient(UNITS)
    done, errors = B.book_pending(db, stock, fc)
    assert len(done) == 5 and not errors
    q = lambda i, c: float(fc.cont[i][c]["qty_stored"])
    assert q(231, 3) == 1 and q(224, 4) == pytest.approx(9.995)        # 10 g - 5 mg
    assert q(230, 2) == 9 and q(230, 1) == 40                          # the smaller (opened) box first
    assert q(241, 5) == 0                                               # 105.7 mg from 100 mg: short
    assert "short by 5.7 mg" in fc.comments[241][-1]
    assert R.booked_keys([{"comment": c} for c in fc.comments[231]]) == ["CIO1/substrate"]
    assert B.pending(db, stock) == []                                   # marked as booked
    # booked from another PC meanwhile: the comment is found, nothing subtracted twice
    stock2 = R.build(ITEMS, UNITS)
    n = len(fc.calls)
    done, _ = B.book_pending(db, stock2, fc)
    assert done == [] and len(fc.calls) == n
    db.close()


def test_transfer_use_delivery(stock):
    from evalprog.db import bookings as B
    fc = FakeClient(UNITS)
    s = {x.id: x for x in stock}
    B.transfer(fc, s[230], s[231], 5, "batch OD071")
    assert sum(float(c["qty_stored"]) for c in fc.cont[230].values()) == 45
    assert float(fc.cont[231][3]["qty_stored"]) == 7
    assert "batch OD071" in fc.comments[230][0] and "+5 pieces" in fc.comments[231][0]
    with pytest.raises(ValueError):
        B.transfer(fc, s[231], s[230], 50)
    B.use(fc, s[224], 1.5, "g")
    assert float(fc.cont[224][4]["qty_stored"]) == 8.5
    B.deliver(fc, s[224], 10, "g", 9, "new bottle")
    assert any(c["qty_unit"] == "g" and c["storage_id"] == 9 for c in fc.cont[224].values())


def test_inventory_in_database(stock, tmp_path):
    db = Database(tmp_path / "t.sqlite")
    assert R.load_from_db(db) == ([], "")
    assert R.save_to_db(db, stock) is True
    back, fetched = R.load_from_db(db)
    assert fetched and [(x.id, x.quantity, x.cas) for x in back] == [(x.id, x.quantity, x.cas) for x in stock]
    v = db.get_meta(R.DB_META_KEY)
    assert R.save_to_db(db, R.build(ITEMS, UNITS)) is False and db.get_meta(R.DB_META_KEY) == v   # unchanged
    db.close()


def test_stock_log_and_series(stock, tmp_path):
    db = Database(tmp_path / "log.sqlite")
    assert R.log_snapshot(db, stock, now="2026-12-15T10:00:00")
    assert not R.log_snapshot(db, stock, now="2026-12-15T11:00:00")        # unchanged: nothing appended
    sto = next(s for s in stock if s.id == 230)
    sto.containers[0].qty -= 1
    assert R.log_snapshot(db, stock, now="2026-12-16T09:00:00")
    names, log = R.load_log(db)
    assert names[230]["title"] == "STO (001)" and len(log) == 2
    t, q = R.stock_series(log, 230)
    assert t == ["2026-12-15T10:00:00", "2026-12-16T09:00:00"] and q[0] - q[1] == 1
    uses = [R.Use("A", "2026-12-16", 1.0, "substrate"), R.Use("B", "2026-12-15", 1.0, "substrate")]
    assert R.consumption_series(sto, uses) == (["2026-12-15", "2026-12-16"], [1.0, 2.0])
