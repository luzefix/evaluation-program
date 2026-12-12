import json

import pytest

from evalprog.db import elab
from evalprog.db import precursors as P
from evalprog.db.store import Database

# cells as the 'Thin Film Growth' template writes them (one layer partly filled, capping layer empty)
BODY = """<p>Sample series:</p>
<table border="1">
<tr><td>Stack</td><td>Substrate: <a href="database.php?mode=view&amp;id=266">Substrate - LSAO (001)</a></td>
<td>Solution:</td></tr>
<tr><td>&nbsp;</td><td><strong>Material</strong>: LSCO superconducting</td>
<td style="w"><strong>Prec1</strong>: <a href="database.php?mode=view&amp;id=241">Chemicals - Kupfer(II)-acetylacetonat</a> &nbsp;<br><strong>m</strong>:&nbsp; 15,7&nbsp; mg</td>
<td><strong>Prec2</strong>: &nbsp; <a href="database.php?mode=view&amp;id=222">Chemicals - Lanthanum(III) acetylacetonate hydrate</a><br><strong>m</strong>:&nbsp; &nbsp; mg</td>
<td><strong>Prec3</strong>:&nbsp;&nbsp; <strong>m</strong>:&nbsp; mg</td>
<td><strong>Dep</strong>: 550&nbsp;µl in 1000 sps</td></tr>
<tr><td>Capping layer?:</td><td><strong>Material</strong>:</td>
<td><strong>Prec1</strong>:&nbsp;&nbsp; <strong>m</strong>:&nbsp; mg</td>
<td><strong>Prec2</strong>:&nbsp; <strong>m</strong>:&nbsp; mg</td></tr>
<tr><td>LSCO</td><td>T<sub>Dep</sub>= 900 °C</td></tr>
</table>
<table><tr><td>Parameter</td><td>$d$ in nm</td></tr><tr><td>Results</td><td>21,5</td></tr></table>
"""

SR = P.Resource(224, "Strontium (II) acetylacetonate", "Chemicals")


def test_slots():
    s = {x.key: x for x in P.slots(BODY)}
    assert list(s) == ["Prec1", "Prec2", "Prec3", "cap Prec1", "cap Prec2"]
    assert s["Prec1"].chem_id == 241 and s["Prec1"].mass == pytest.approx(15.7) and not s["Prec1"].missing
    assert s["Prec2"].chem.startswith("Lanthanum") and s["Prec2"].missing == ["mass"]
    assert s["Prec3"].missing == ["chemical", "mass"]
    assert s["cap Prec1"].material == "" and s["Prec1"].material == "LSCO superconducting"


def test_fill_only_touches_precursor_cells():
    new, changes, links = P.fill(BODY, [P.Fill("Prec2", None, 74.6), P.Fill("Prec3", SR, 5.2),
                                        P.Fill("Prec1", SR, 99.0)])      # Prec1 filled: kept
    assert links == [224]
    assert len(changes) == 2 and changes[0].startswith("Prec2") and "74,6" in changes[0]
    p, _ = elab.parse_body(new)
    assert p["Prec1"] == "Kupfer(II)-acetylacetonat" and p["Prec1 m"] == pytest.approx(15.7)
    assert p["Prec2"].startswith("Lanthanum") and p["Prec2 m"] == pytest.approx(74.6)
    assert p["Prec3"] == SR.title and p["Prec3 m"] == pytest.approx(5.2)
    assert p["T_Dep"] == 900 and p["result: d"] == pytest.approx(21.5)
    assert 'id=222">Chemicals - Lanthanum' in new                       # link of Prec2 kept
    assert new.count("<td") == BODY.count("<td")
    # nothing outside the changed cells differs
    assert new.split("Prec2")[0] == BODY.split("Prec2")[0]
    assert new.split("Capping layer")[1] == BODY.split("Capping layer")[1]


def test_fill_overwrite_and_capping_layer():
    new, changes, _ = P.fill(BODY, [P.Fill("Prec1", None, 16.0), P.Fill("cap Prec1", SR, 3.0)], overwrite=True)
    p, _ = elab.parse_body(new)
    assert p["Prec1 m"] == 16.0 and p["cap Prec1"] == SR.title and p["cap Prec1 m"] == 3.0
    assert "was 15,7" in changes[0]


def test_missing_from_params():
    p, _ = elab.parse_body(BODY)
    assert P.missing_from_params(p) == ["Prec2 m"]
    assert P.missing_from_params({"Material": "CaIrO3"}) == ["precursors", "Dep volume"]
    assert P.missing_from_params({"Material": "X", "Prec1": "A", "Prec1 m": 1.0, "Dep volume": 5,
                                  "L2 Material": "Y", "L2 Prec1 m": 2.0, "L2 Dep volume": 5}) == ["L2 Prec1"]
    assert P.missing_from_params({}) == []


def test_status_by_sample(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    e = {"id": 872, "title": "LSCO55_LSAO", "body": BODY, "category_title": "Thin Film Growth", "modified_at": "a"}
    elab.apply_entry(db, elab.entry_from_entity(e))
    db.ensure_sample("MANUAL1")
    assert P.status_by_sample(db) == {"LSCO55": "missing: Prec2 m"}


def test_cache_roundtrip(tmp_path):
    p = tmp_path / "res.json"
    P.save_cache([SR, P.Resource(1, "Ethanol", "Chemicals"), P.Resource(5, "PPMS", "PPMS")], p)
    res, when = P.load_cache(p)
    assert when and [r.title for r in P.chemicals(res)] == ["Ethanol", SR.title]
    assert P.load_cache(tmp_path / "none.json") == ([], "")


class FakeClient:
    def __init__(self, body, locked=0):
        self.ent = {"id": 872, "title": "LSCO55_LSAO", "body": body, "locked": locked, "modified_at": "t0",
                    "category_title": "Thin Film Growth", "items_links": [{"entityid": 222}]}
        self.calls = []

    def _get(self, path, **_):
        return dict(self.ent)

    def _request(self, method, path, data=None, ctype=None):
        self.calls.append((method, path, data))
        if method == "PATCH":
            self.ent["body"] = json.loads(data)["body"]
            self.ent["modified_at"] = "t1"
        return 200, {}, ""


def test_write_dry_run_and_real():
    c = FakeClient(BODY)
    r = P.write(c, "experiments", 872, [P.Fill("Prec3", SR, 5.2)], dry_run=True)
    assert r.changes and not c.calls and r.entity is None
    r = P.write(c, "experiments", 872, [P.Fill("Prec3", SR, 5.2), P.Fill("Prec2", None, 74.6)],
                expected_modified="t0")
    assert [m for m, *_ in c.calls] == ["PATCH", "POST"]
    assert c.calls[1][1] == "experiments/872/items_links/224"
    entry = elab.entry_from_entity(r.entity)
    assert entry.params["Prec3 m"] == pytest.approx(5.2) and entry.params["Prec2 m"] == pytest.approx(74.6)
    with pytest.raises(RuntimeError):            # changed meanwhile
        P.write(c, "experiments", 872, [P.Fill("cap Prec1", SR, 1.0)], expected_modified="t0")
    with pytest.raises(PermissionError):
        P.write(FakeClient(BODY, locked=1), "experiments", 872, [P.Fill("Prec3", SR, 5.2)])


def test_growth_table_grid():
    g = P.growth_table(BODY)
    assert len(g) == 4 and [c.kind for c in g[1]] == ["text", "kv", "prec", "prec", "prec", "dep"]
    assert g[1][5].values == {"volume": 550.0, "sps": 1000.0}
    assert g[2][0].layer == "cap " and not g[2][1].used and g[1][1].used
    assert g[3][1].kind == "eq" and g[3][1].label == "T_Dep" and g[3][1].unit == "°C"
    assert g[0][1].kind == "text"                     # substrate link: read-only


def test_apply_edits_dep_eq_kv_and_readback():
    g = P.growth_table(BODY)
    eds = [P.Edit(2, 1, g[2][1].text, {"value": "SrRuO3"}),
           P.Edit(2, 2, g[2][2].text, {"mass": 3.5}, SR),
           P.Edit(1, 3, g[1][3].text, {"mass": 74.6}),
           P.Edit(1, 5, g[1][5].text, {"volume": 600.0, "sps": 900.0}),     # filled: kept
           P.Edit(3, 1, g[3][1].text, {"value": 880.0})]                    # filled: kept
    new, changes, links = P.apply_edits(BODY, eds)
    p, _ = elab.parse_body(new)
    assert p["cap Material"] == "SrRuO3" and p["cap Prec1"] == SR.title and p["cap Prec1 m"] == 3.5
    assert p["Prec2 m"] == pytest.approx(74.6) and p["Dep volume"] == 550 and p["T_Dep"] == 900
    assert links == [224] and len(changes) == 3
    new, changes, _ = P.apply_edits(BODY, eds[3:], overwrite=True)
    p, _ = elab.parse_body(new)
    assert p["Dep volume"] == 600 and p["Dep sps"] == 900 and p["T_Dep"] == 880
    assert "<sub>Dep</sub>= 880 °C" in new
    with pytest.raises(RuntimeError):                       # cell changed meanwhile
        P.apply_edits(BODY, [P.Edit(1, 5, "Dep: 1 µl in 2 sps", {"volume": 5.0})])


def test_apply_edits_empty_dep_and_solvent():
    body = BODY.replace("<td><strong>Dep</strong>: 550&nbsp;µl in 1000 sps</td></tr>",
                        "<td><strong>Dep</strong>: &nbsp;µl in sps</td><td>ml <a href=\"database.php?mode=view&amp;"
                        "id=235\">Chemicals - Dimethylformamide</a></td></tr>")
    g = P.growth_table(body)
    assert [c.kind for c in g[1]][-2:] == ["dep", "solvent"] and g[1][6].values["volume"] is None
    new, _, _ = P.apply_edits(body, [P.Edit(1, 5, g[1][5].text, {"volume": 550.0, "sps": 1000.0}),
                                     P.Edit(1, 6, g[1][6].text, {"volume": 6.0})])
    p, _ = elab.parse_body(new)
    assert p["Dep volume"] == 550 and p["Dep sps"] == 1000
    assert p["Solvent"] == "Dimethylformamide" and p["Solvent volume"] == 6
    assert 'id=235">Chemicals - Dimethylformamide' in new
