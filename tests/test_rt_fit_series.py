import numpy as np
import pytest

from evalprog.core.rt import fits as rf


@pytest.fixture(autouse=True)
def _no_database(monkeypatch, tmp_path):
    """Own empty database; the question 'Which sample?' (modal) is answered with Cancel."""
    monkeypatch.setenv("EVALPROG_DB", str(tmp_path / "test.sqlite"))
    from evalprog.gui import db_widgets
    monkeypatch.setattr(db_widgets, "ask_sample", lambda *a, **k: None)


def test_series_recovers_exponent():
    T = np.linspace(2, 100, 800)
    y = 5 + 0.01 * T ** 2.5
    wins = rf.series_windows(2, 100, 20, 10)
    res, bad = rf.fit_series(T, y, "power_free", wins)
    assert len(res) == len(wins) and not bad
    assert all(r.param("n") == pytest.approx(2.5, abs=0.05) for r in res)


def test_growing_windows_and_interpolation():
    w = rf.series_windows(2, 30, 6, 4, "growing")
    assert w[0] == (2, 8) and all(a == 2 for a, _ in w) and w[-1][1] <= 30
    T = np.sort(np.random.default_rng(1).uniform(2, 50, 200))
    Tg, yg = rf.interpolate(T, T ** 2, 0.5, "pchip")
    assert np.allclose(yg, Tg ** 2, rtol=2e-2)
    for m in rf.INTERP_METHODS:
        rf.interpolate(T, T ** 2, 1.0, m)


def test_studio_gui(qtbot=None):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from evalprog.gui.rt_tab import RTTab
    from evalprog.gui.rt_fit_studio import RTFitStudio
    from evalprog.gui.workflow import wait_idle
    tab = RTTab()
    st = RTFitStudio(tab)
    T = np.linspace(2, 80, 500)
    st.T, st.y, st.unit, st.label = T, 3 + 0.02 * T ** 2, "Ω", "x"
    st.chk_interp.setChecked(True)
    st.sp_width.setValue(15)
    st.sp_step.setValue(10)
    st.on_series()
    wait_idle(st)
    assert len(st.series) >= 5
    assert st.series[0].param("n") == pytest.approx(2.0, abs=0.05)
    st.on_single()
    st.table.selectRow(1)
    st.cb_raw.setCurrentText("line")


def test_studio_db_and_right_axis():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from evalprog.gui.rt_tab import RTTab
    from evalprog.gui.rt_fit_studio import RTFitStudio
    from evalprog.gui.workflow import wait_idle
    tab = RTTab()
    st = RTFitStudio(tab)
    tab.fit_panel.studio = st
    T = np.linspace(2, 80, 500)
    st.T, st.y, st.unit, st.label, st.key = T, 3 + 0.02 * T ** 2, "Ω", "x", (0, 0)
    st.sp_width.setValue(15)
    st.sp_step.setValue(10)
    st.on_series()
    wait_idle(st)
    assert st.cb_param2.currentText() == "A"
    st.redraw()
    assert len(st.plot.figure.axes) == 3          # preview, parameter, right axis
    assert any(r.key.startswith("fitseries:") for r in tab.fit_panel.db_results((0, 0)))
    names = [c.name for c in tab.fit_panel.db_curves((0, 0))]
    assert "fit series n" in names and "fit series A" in names
    assert tab._db_figure() is st.plot.figure
