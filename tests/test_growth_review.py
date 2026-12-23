"""New growths: what is listed, and that only confirmed rows are booked."""
import pytest

from evalprog.db import growth_review as G
from evalprog.db import resources as R
from evalprog.db.store import Database
from test_resources import ITEMS, UNITS

BODY = ('<table><tr><td>Stack</td><td>Substrate: <a href="database.php?mode=view&amp;id=231">Substrate - STO (001) BOE '
        'terminated</a></td></tr><tr><td></td><td><strong>Material</strong>: CaIrO3</td>'
        '<td><strong>Prec1</strong>: Kupfer(II)-acetylacetonat <strong>m</strong>: 15,7 mg</td>'
        '<td><strong>Prec2</strong>: Unobtainium <strong>m</strong>: 3 g</td>'
        '<td><strong>Prec3</strong>: <strong>m</strong>: mg</td></tr></table>')


def test_review_and_apply(tmp_path):
    db = Database(tmp_path / "d.sqlite")
    sid = db.ensure_sample("RES1")
    db.con.execute("UPDATE samples SET elab_id=7 WHERE name='RES1'")
    db.set_params("RES1", {"Prec1": "Kupfer(II)-acetylacetonat", "Prec1 m": 15.7, "elab: date": "2026-12-15"},
                  source="elabFTW")
    stock = R.build(ITEMS, UNITS)
    cands = G.candidates(db, stock)
    assert [c.sample for c in cands] == ["RES1"]
    rv = G.review(cands[0], BODY, stock, R.load_settings(db))
    lines = {x.slot: x for x in rv.lines}
    assert sorted(lines) == ["Prec1", "Prec2", "substrate"]
    assert lines["Prec1"].amount == 15.7 and lines["Prec1"].item_id and not lines["Prec1"].problems
    assert lines["Prec2"].item_id is None and lines["Prec2"].amount is None      # '3 g' is not taken as 3 mg
    assert len(lines["Prec2"].problems) == 2 and lines["Prec2"].name == "Unobtainium"
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from evalprog.gui import growth_booking as W
    QApplication.instance() or QApplication([])
    dlg = W.GrowthDialog([rv], stock)
    booked = W.apply(db, dlg.answers())
    assert sorted(b.slot for b in booked) == ["Prec1", "substrate"]
    dlg.rows[0][1].setChecked(False)
    assert W.apply(db, dlg.answers()) == [] and G.candidates(db, stock) == []


def test_check_flow(tmp_path, monkeypatch):
    """Lab book read in the background, question, booking with a fake elabFTW."""
    import time
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
    from evalprog.db import growth_review as G
    from evalprog.gui import growth_booking as W
    from test_resources import FakeClient
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "d.sqlite"
    db = Database(path)
    db.ensure_sample("RES1")
    db.con.execute("UPDATE samples SET elab_id=7 WHERE name='RES1'")
    db.set_params("RES1", {"Prec1": "Kupfer(II)-acetylacetonat", "elab: date": "2026-12-15"}, source="elabFTW")
    db.con.commit()

    class Lab:
        def __init__(self, cfg):
            pass

        notes = []

        def entity(self, kind, eid):
            return {"body": BODY}

        def get_json(self, path, **_):
            return [{"id": i, "comment": c} for i, c in enumerate(self.notes)]

    class Writer(FakeClient):                     # also takes the comment at the lab book entry
        def get_json(self, path, **kw):
            return Lab.get_json(Lab, path) if path.startswith("experiments/") else super().get_json(path, **kw)

        def _request(self, method, path, data=None, content_type=None):
            if path.startswith("experiments/"):
                import json
                Lab.notes.append(json.loads(data)["comment"])
                return 200, {}, ""
            return super()._request(method, path, data, content_type)

    fc = Writer(UNITS)
    stock = R.build(ITEMS, UNITS)
    monkeypatch.setattr(W.elab, "load_config", lambda: {})
    monkeypatch.setattr(W.elab, "is_configured", lambda cfg=None: True)
    monkeypatch.setattr(W.elab, "Client", Lab)
    monkeypatch.setattr(W.elab, "sync", lambda db, log=None: None)
    monkeypatch.setattr(W.R, "refresh", lambda cfg=None: stock)
    monkeypatch.setattr(W, "current_db", lambda: db)
    monkeypatch.setattr(W.GrowthDialog, "exec", lambda self: QDialog.Accepted)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda p, t, m: shown.append(m))
    W.check(None, force=True, client_factory=lambda: fc)
    t0 = time.time()
    while W._job is not None and time.time() - t0 < 10:
        app.processEvents()
        time.sleep(0.02)
    assert shown and shown[-1].startswith("Subtracted"), shown
    assert any("RES1/Prec1" in c for c in fc.comments.get(241, []))
    assert any("RES1/substrate" in c for c in fc.comments.get(231, []))
    assert Lab.notes == [G.MARK_YES]
    # an entry marked 'do not subtract' is not listed, whatever the database of this PC says
    Lab.notes = [G.MARK_NO]
    stock = R.build(ITEMS, UNITS)
    monkeypatch.setattr(W.R, "refresh", lambda cfg=None: stock)
    assert W.read(lambda: Database(path))[1] == []
    assert R.load_settings(Database(path))["no_booking"] == ["RES1"]


def test_syringe_and_comment():
    """Written below the growth table, read back, and without effect on the growth parameters."""
    from evalprog.db import elab
    from evalprog.db import precursors as P
    body = BODY + "\n<p>rest</p>"
    new = P.set_notes(body, {"": 2}, "first <line>\nsecond")
    assert P.notes_of(new) == ({"": 2}, "first <line>\nsecond")
    assert new.index("Spritze") > new.index("</table>") and new.index("Kommentar") < new.index("<p>rest</p>")
    assert elab.parse_body(new) == elab.parse_body(body)
    again = P.set_notes(new, {"": 2, "cap ": 4}, "first <line>\nsecond")
    assert P.notes_of(again)[0] == {"": 2, "cap ": 4} and again.count("Spritze") == 1
    assert P.set_notes(again, {}, "").replace("\n", "") == body.replace("\n", "")


def test_repetitions():
    from evalprog.db import precursors as P
    assert P.layer_counts("Layer 1 + (Layer 2 + Layer 3) x5 + Capping layer") == {"": 1, "L2 ": 5, "L3 ": 5, "cap ": 1}
    assert P.layer_counts("(L1 + L2 x2) ×3") == {"": 3, "L2 ": 6}
    assert P.layer_counts("LSCO then STO") is None and P.layer_counts("(Layer 1") is None
    body = "<table><tr><td>Repetitions:</td><td>&nbsp;</td></tr></table>"
    new = P.set_reps(body, "Layer 1 x3")
    assert P.reps_of(body) == "" and P.reps_of(new) == "Layer 1 x3"
