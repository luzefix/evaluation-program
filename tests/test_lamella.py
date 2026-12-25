"""Lamella 3D tab: registered, opens, and calculates width and distance from the current flow."""
import numpy as np
import pytest

from evalprog import registry
from evalprog.lamella3d import core as C


def test_geometry_with_side_arms():
    lab = np.zeros((300, 700), np.uint8)
    lab[129:172, 100:600] = C.LAMELLA                   # channel 43 px wide
    for x in (200, 332):                                # narrow arms, 132 px apart
        lab[60:129, x - 4:x + 4] = C.LAMELLA
    lab[40:60, 190:210], lab[40:60, 322:342] = 4, 5
    lab[129:172, 80:100], lab[129:172, 600:620] = 2, 3
    g = C.analyse(lab, [C.Contact(2, "I1"), C.Contact(3, "I2"), C.Contact(4), C.Contact(5)], 100.0)
    assert g.width_um == pytest.approx(4.3, abs=0.1)
    assert g.spacings_um[0] == pytest.approx(13.2, abs=0.2)
    assert [g.names[i] for i in (2, 3, 4, 5)] == ["I1", "I2", "A1", "A2"]


def test_tab_opens(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    m = registry.BY_KEY["lamella"]
    from importlib import import_module
    w = getattr(import_module(f"evalprog.gui.{m.module}"), m.cls)()
    assert w.holders and w.img is None
    w.deleteLater()
    app.processEvents()
