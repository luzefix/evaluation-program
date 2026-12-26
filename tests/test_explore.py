"""Sample explorer: combined quantities per sample, filters over several measurements."""
import numpy as np
import pytest

from evalprog.db import explore
from evalprog.db.store import Database, Measurement, Result


def test_explorer(tmp_path, monkeypatch):
    db = Database(tmp_path / "t.sqlite")
    for i, (tc, d) in enumerate([(30.0, 15.0), (25.0, 40.0), (3.0, 10.0), (28.0, 18.0), (20.0, 12.0)], 1):
        db.ensure_sample(f"AB{i}", material="LSCO")
        db.save_measurement(Measurement(f"AB{i}", "R(T)", raw_path="rt", results=[Result("Tc_mid", tc, 0.2, "K")]))
        db.save_measurement(Measurement(f"AB{i}", "XRR", raw_path="xrr",
                                        results=[Result("total thickness", d, 0.5, "nm")]))
    # later measurement in a field, a bilayer, a wrongly assigned peak, lab-book values
    db.save_measurement(Measurement("AB1", "R(T)", raw_path="9T", results=[Result("Tc_mid", 11.0, None, "K"),
                                                                            Result("B", -9.0, None, "T")]))
    db.save_measurement(Measurement("AB1", "XRD", results=[Result("c", 3.8, None, "Å", "A"),
                                                           Result("c", 13.2, None, "Å", "B")]))
    db.save_measurement(Measurement("AB2", "XRD", results=[Result("eps_zz", -71.0, None, "%", "A")]))
    db.ensure_sample("AB9", material="LSCO")
    db.set_params("AB9", {"result: d": "39.878 ± 0.038", "T_Dep": 720}, units={"result: d": "nm", "T_Dep": "°C"})
    s = explore.build(db)
    v = s.values.set_index("sample")
    assert v.loc["AB1", "Tc mid (K)"] == 30.0                                  # not the one at 9 T
    assert np.isnan(v.loc["AB1", "Lattice parameter c (Å)"])
    assert np.isnan(v.loc["AB2", "Strain out-of-plane ε_zz (%)"]) and len(s.ignored) == 1
    i = list(s.values["sample"]).index("AB9")
    assert v.loc["AB9", "Thickness (nm)"] == 39.878 and s.errors["Thickness (nm)"][i] == 0.038
    assert s.sources["Thickness (nm)"][i] == "lab book"
    assert explore.parse_value("unknown", "nm")[0] != explore.parse_value("unknown", "nm")[0]
    assert explore.parse_value("T_c = 21\\,K", "K")[0] == 21 and explore.parse_value("1,94 nm", "nm")[0] == 1.94
    o = explore.parameter_overview(s, "Tc mid (K)").set_index("parameter")
    assert (o.loc["Thickness (nm)", "both"], o.loc["Thickness (nm)", "only"]) == (5, 1)
    assert o.loc["Thickness (nm)", "rho"] == pytest.approx(0.6)

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from evalprog.gui import db_tab, explore_tab
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(explore_tab, "current_db", lambda: db)
    monkeypatch.setattr(db_tab, "current_db", lambda: db)
    tab = explore_tab.SampleExplorerTab()
    tab.reload()
    tab.add_filter("Tc mid (K)", ">", "5")
    tab.add_filter("Thickness (nm)", "<", "20")
    tab.refresh()
    assert sorted(tab.filtered()[0]["sample"]) == ["AB1", "AB4", "AB5"]
    # the same search in the Database tab, one row per sample
    t = db_tab.DatabaseTab()
    for col, op, val in (("R(T) Tc_mid (K)", ">", "5"), ("XRR total thickness (nm)", "<", "20")):
        t.add_filter()
        f = t.filters[-1]
        f.cb_col.setCurrentText(col), f.cb_op.setCurrentText(op), f.ed_val.setText(val)
    t.refilter()
    assert sorted(t.model.df["sample"]) == ["AB1", "AB4", "AB5"]
