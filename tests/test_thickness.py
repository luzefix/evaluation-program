import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from evalprog.db import thickness as th  # noqa: E402
from evalprog.db.store import Curve, Database, Measurement, Result  # noqa: E402


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.sqlite")
    d.save_measurement(Measurement(sample="SROSIO39", technique="XRR", results=[
        Result("thickness", 3.45, 0.05, "nm", "film"), Result("thickness", 6.0, 0.05, "nm", "film2"),
        Result("total thickness", 9.45, 0.07, "nm")]))
    return d


def rh(t_um, **st):
    x = np.linspace(-5, 5, 11)
    return Measurement(sample="SROSIO39", technique="R(H)", raw_path=r"H:\a_RH.h5", label=f"t{t_um}{len(st)}", settings={
        "Sample L / w / t [um]": f"500 / 100 / {t_um:g}", "Current density j [A/m^2]": "8.0e+06 (I / (w·t))",
        "_controls": {"sp_t": t_um}, **st}, results=[
        Result("R0", 0.1, 0.01, "µΩ cm/T"), Result("R_H", 2e-4, None, "cm^3/C"), Result("n", 1e22, None, "cm^-3"),
        Result("dRxy/dB", 0.12, None, "Ohm/T"), Result("MR", 1.0, None, "%"), Result("Hc1", 2.0, None, "T")],
        curves=[Curve("ReZ antisym", x, x, "B (T)", "ReZ antisym (µΩ cm)", single=True),
                Curve("Phi 1st Harm sym", x, x, "B (T)", "Phi 1st Harm sym (µΩ cm)")])


def test_order_and_layers(db):
    t = th.of_sample(db, "SROSIO39")
    assert t.nm == 9.45 and t.layers == 2                      # total thickness by default
    db.set_params("SROSIO39", {"result: d": "9.453 ± 0.073"}, units={"result: d": "nm"}, source="elabFTW")
    t = th.of_sample(db, "SROSIO39")
    assert (t.nm, t.error, t.source) == (9.453, 0.073, "lab book")
    layer = [c for c in th.choices(db, "SROSIO39") if c.source.startswith("layer film,")][0]
    th.set_for_sample(db, "SROSIO39", layer.nm, layer.source)
    assert th.of_sample(db, "SROSIO39").nm == 3.45
    th.set_for_sample(db, "SROSIO39", None)
    assert th.of_sample(db, "SROSIO39").source == "lab book"
    assert th.of_sample(db, "unknown") is None and th.length_text(3000) == "3 µm"


def test_rescale(db):
    a = db.save_measurement(rh(0.0035))
    own = db.save_measurement(rh(0.0035, thickness_source="other, typed for this evaluation"))
    mr = db.save_measurement(rh(0.0035, _mr_fit=[{"kind": "hln"}]))
    ok = db.save_measurement(rh(0.00945))
    m = {x.id: x for x in th.mismatches(db)}
    assert set(m) == {a, mr} and m[mr].problem and m[a].affected
    assert th.rescale(db, [a, own, mr, ok]) == 1
    f, d = 9.45 / 3.5, db.measurement(a)
    v = d["results"].set_index("key")
    assert v.value["R0"] == pytest.approx(0.1 * f) and v.error["R0"] == pytest.approx(0.01 * f)
    assert v.value["R_H"] == pytest.approx(2e-4 * f) and v.value["n"] == pytest.approx(1e22 / f)
    assert (v.value["dRxy/dB"], v.value["MR"], v.value["Hc1"]) == (0.12, 1.0, 2.0)
    c = {c.name: c.y[-1] for c in db.curves(a)}
    assert c["ReZ antisym"] == pytest.approx(5 * f, rel=1e-6) and c["Phi 1st Harm sym"] == 5
    s = d["settings"]
    assert th.used_nm(s) == pytest.approx(9.45) and s["_controls"]["sp_t"] == pytest.approx(0.00945)
    assert s["Current density j [A/m^2]"].startswith("2.9630e+06") and "converted" in d["notes"]
    assert [x.id for x in th.mismatches(db)] == [mr] and th.rescale(db, [a]) == 0


def test_fields(db, monkeypatch):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])          # noqa: F841
    from evalprog.gui import db_widgets
    monkeypatch.setattr(db_widgets, "current_db", lambda: db)
    from evalprog.gui.harmonics_tab import HarmonicsTab
    from evalprog.gui.mpms_tab import MPMSTab
    from evalprog.gui.rt_tab import RTTab
    from evalprog.gui.thickness import MismatchDialog
    for cls, unit in ((HarmonicsTab, 1000.0), (RTTab, 1.0), (MPMSTab, 1.0)):
        tab = cls()
        f = tab.thick
        assert tab.sp_t.value() == 0
        f.set_sample("SROSIO39")
        assert tab.sp_t.value() * unit == pytest.approx(9.45, abs=0.06) and tab.sp_t.isReadOnly()
        tab.sp_t.setValue(10 / unit)                          # e.g. restored from an old entry
        assert f.source_for("").startswith(th.OWN) and f.chk.isChecked()
        f.set_sample("NEW1")
        assert tab.sp_t.value() == 0 and not tab.sp_t.isReadOnly()      # nothing left of the last sample
        assert f.value_for("SROSIO39") == pytest.approx(10)
        f.set_sample("SROSIO39")
        f.chk.setChecked(False)
        assert tab.sp_t.value() * unit == pytest.approx(9.45, abs=0.06) and f.source_for("").startswith("XRR")
    db.save_measurement(rh(0.0035))
    assert MismatchDialog(db).tab.rowCount() == 1
