"""MAD growth tab: unticked layers, copying older entries, removing values (fake elabFTW)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from evalprog.db import elab  # noqa: E402
from evalprog.db import precursors as P  # noqa: E402

SR = P.Resource(224, "Strontium (II) acetylacetonate", "Chemicals")
CU = P.Resource(241, "Kupfer(II)-acetylacetonat", "Chemicals")


def _layer(first, mat="", chem="", mass="", vol=""):
    return (f"<tr><td>{first}</td><td><strong>Material</strong>: {mat}</td>"
            f"<td><strong>Prec1</strong>: {chem} <strong>m</strong>: {mass} mg</td>"
            f"<td><strong>Prec2</strong>: <strong>m</strong>: mg</td>"
            f"<td><strong>Dep</strong>: {vol} µl in sps</td>"
            '<td>ml <a href="database.php?mode=view&amp;id=235">Chemicals - Dimethylformamide</a></td></tr>')


def _body(rows, temps, batch=""):
    return ('<table><tr><td>Stack</td><td>Substrate: <a href="database.php?mode=view&amp;id=231">Substrate - STO</a>'
            f"</td><td>Batch: {batch}</td></tr>" + "".join(rows) + temps + "</table>")


TEMPLATE = _body([_layer(""), _layer(""), _layer("Capping layer?:")],
                 "<tr><td></td><td>T<sub>Dep</sub>= °C</td><td>Air-Flow = 1,55 l</td></tr>")
OLD = _body([_layer("", "LSCO", "Strontium acetylacetonate", "5,2", "350"), _layer("", "CIO", "#Copper", "3", "170"),
             _layer("Capping layer?:")],
            "<tr><td>LSCO</td><td>T<sub>Dep</sub>= 899 °C</td></tr><tr><td>CIO</td><td>T<sub>Dep</sub>= 724 °C</td></tr>",
            '<a href="database.php?mode=view&amp;id=9">Samples - STO - 7/26</a>')


class Fake:
    def _get(self, path, **_):
        return {"body": OLD}


@pytest.fixture
def tab(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from evalprog.gui import mad_growth_tab as M
    app = QApplication.instance() or QApplication([])
    w = M.MADGrowthTab()
    w.app = app
    w.resources = [SR, CU]
    w._show(TEMPLATE)
    return w


def _ed(w, layer, label):
    return next((f, cb) for c, f, cb in w._editors if (c.layer, c.label) == (layer, label))


def _written(w):
    return elab.parse_body(P.apply_edits(w.body, w.edits(), overwrite=True)[0])[0]


def test_unticked_layer_is_not_written(tab):
    _ed(tab, "", "Material")[0]["value"].setText("AO3")
    tab.layer_boxes["L2 "].setChecked(True)
    _ed(tab, "L2 ", "Material")[0]["value"].setText("BO3")
    _ed(tab, "L2 ", "Prec1")[0]["mass"].setText("5")
    tab.syringes["L2 "].setCurrentText("4")
    assert _written(tab)["L2 Material"] == "BO3" and tab._new_notes()[0] == {"L2 ": 4}
    tab.layer_boxes["L2 "].setChecked(False)
    p = _written(tab)
    assert p["Material"] == "AO3" and not [k for k in p if k.startswith("L2") and "Solvent" not in k]
    assert tab._new_notes() is None
    tab.layer_boxes["L2 "].setChecked(True)                     # nothing typed is lost
    assert _written(tab)["L2 Material"] == "BO3"


def test_copy_from_older_entry(tab):
    tab._copy_from(Fake(), 1, "OLD1")
    p = _written(tab)
    assert p["Prec1"] == SR.title and p["Batch"] == "STO - 7/26" and p["T_Dep"] == 899 and p["L2 Dep volume"] == 170
    assert "L2 Prec1" not in p and "#Copper" in tab.lbl.text()       # said, and saving is still possible
    assert tab.ed_comment.toPlainText() == "Layer 2: T_Dep = 724 °C"


def test_remove_values(tab):
    tab.eid = 7                                                  # an existing entry
    tab._show(P.apply_edits(OLD, [], True)[0])
    tab.chk_over.setChecked(True)
    assert tab.edits() == []
    for lay, label, key in (("", "Prec1", "mass"), ("", "Dep", "volume"), ("", "T_Dep", "value"), ("L2 ", "Material", "value")):
        _ed(tab, lay, label)[0][key].clear()
    _ed(tab, "L2 ", "Prec1")[1].setEditText("")
    tab._rebuild()                                               # e.g. 'all resources' ticked: stays empty
    new, changes, _ = P.apply_edits(tab.body, tab.edits(), overwrite=True)
    assert len(changes) == 5 and "mass removed (was 5,2)" in changes[0]
    g = P.growth_table(new)
    assert g[1][2].values["mass"] is None and g[1][2].values["chem"] and g[1][4].values["volume"] is None
    assert g[2][1].values["value"] is None and g[2][2].values["chem"] == "" and g[2][2].values["mass"] == 3
    assert P.apply_edits(tab.body, tab.edits(), overwrite=False)[1] == []     # filled values stay without the tick


def test_film_list_reads_only_new_entries(tab, tmp_path, monkeypatch):
    """Films of the sample database are shown without the lab book; only new / changed entries are read."""
    from evalprog.db.store import Database
    from evalprog.gui import mad_growth_tab as M
    monkeypatch.setattr(M, "FILM_CACHE", tmp_path / "films.json")

    class Lab:
        cfg = {"url": "https://x"}
        read = []

        def entities(self, kind):
            return [{"id": i, "title": f"CIO{i}_STO", "date": "2026-12-01", "modified_at": m,
                     "category_title": "Thin Film Growth"} for i, m in self.list.items()]

        def _get(self, path, **_):
            self.read.append(int(path.split("/")[1]))
            return {"body": OLD}

    lab = Lab()
    lab.list = {1: "2026-12-01 10:00:00", 2: "2026-12-01 10:00:00"}
    db = Database(tmp_path / "t.sqlite")
    for e in lab.entities("experiments"):
        elab.apply_entry(db, elab.entry_from_entity({**e, "body": OLD}))
    tab._db = lambda: db
    known = tab.known_films("https://x")
    assert tab.read_films(lab, known) == M._sorted_films(known) and lab.read == []
    lab.list.update({2: "2026-12-02 10:00:00", 3: "2026-12-02 10:00:00"})       # one changed, one new
    films = tab.read_films(lab, tab.known_films("https://x"))
    assert sorted(lab.read) == [2, 3] and [f["id"] for f in films] == [3, 2, 1]
    lab.read.clear()
    assert tab.read_films(lab, full=True) == films and sorted(lab.read) == [1, 2, 3]
    assert M._read_film_cache("https://x")[1] > 0
    tab._set_films(films)
    tab.tbl_films.setCurrentCell(0, 0)
    tab._set_films([{**films[0], "id": 4}] + films)
    assert tab._marked_film()[0] == 3
