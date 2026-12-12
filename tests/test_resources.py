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


def test_usage_and_estimate(stock, tmp_path):
    db = Database(tmp_path / "t.sqlite")
    db.ensure_sample("CIO1", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO1", {"Prec1": "Strontium acetylacetonate", "Prec1 m": 5.0,
                           "L2 Prec1": "Kupfer(II)-acetylacetonat", "L2 Prec1 m": 15.7,
                           "Substrate": "STO (001) BOE terminated", "elab: date": "2026-08-01"}, source="elabFTW")
    db.ensure_sample("CIO2", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO2", {"Prec1": "Strontium (II) acetylacetonate", "Prec1 m": 4.0,
                           "elab: date": "2026-06-01"}, source="elabFTW")           # before the eLab change
    db.ensure_sample("CIO3", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("CIO3", {"Prec1": "Kupfer(II)-acetylacetonat", "Prec1 m": 90.0,
                           "elab: date": "2026-09-01"}, source="elabFTW")
    uses = R.usage(db, stock)
    assert {u.sample for u in uses[224]} == {"CIO1", "CIO2"}
    assert [u.what for u in uses[231]] == ["substrate"] and [u.sample for u in uses[230]] == ["CIO3", "CIO2"]
    rows = {r.item.id: r for r in R.rows(stock, uses)}
    assert rows[224].used == pytest.approx(0.005) and rows[224].n_used == 1 and rows[224].level == "ok"
    assert rows[241].remaining == pytest.approx(0.1 - 0.1057) and rows[241].level == "empty"
    assert rows[231].remaining == 1 and rows[231].level == "low"
    assert rows[230].remaining == 49 and rows[230].level == "ok"
    assert rows[262].level == "ok"                 # a single untracked tube is not 'low'
    assert rows[404].level == "unknown"
    db.close()
