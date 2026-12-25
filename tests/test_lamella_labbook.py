"""Lamella model -> lab book entry -> back, with a fake client (no network)."""
import numpy as np
import pytest


class FakeClient:
    def __init__(self):
        self.files = []

    def _get(self, path, **_):
        if path == "experiments/7/uploads":
            return [{"id": i, "real_name": n} for i, (n, _) in enumerate(self.files, 1)]
        assert path == "experiments/7"
        return {"title": "HoAgGe13"}

    def upload(self, kind, eid, path, comment=""):
        assert (kind, eid) == ("experiments", 7)
        with open(path, "rb") as fh:
            self.files.append((path.replace("\\", "/").rsplit("/", 1)[-1], fh.read()))

    def download(self, kind, eid, uid):
        return self.files[uid - 1][1]


def test_round_trip(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from evalprog.lamella3d import core as C, labbook as LB
    from evalprog.lamella3d.gui import LamellaWidget
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Save)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(str(a[-1])))
    client = FakeClient()
    book = LB.LabBook(lambda: client, lambda name: ("experiments", 7))
    lab = np.zeros((120, 200), np.uint8)
    lab[40:80, 20:180], lab[40:80, 5:20], lab[40:80, 180:195] = C.LAMELLA, 2, 3
    a, b = LamellaWidget(labbook=book), LamellaWidget(labbook=book)
    a._set(C.SemImage(np.full(lab.shape, 0.5, np.float32), 50.0, 0.0, True, "x.tif"), lab, np.zeros(lab.shape, bool),
           [C.Contact(2, "I1", 3), C.Contact(3, "I2", 4)], {"thickness_nm": 2000, "name": "HoAgGe13"})
    LB.save_model(a, book)
    assert [n.rsplit(".", 1)[-1] for n, _ in client.files] == ["lam3d", "png"]
    b.start("HoAgGe13")
    LB.load_model(b, book)
    assert (b.labels == lab).all() and b.thick.value() == 2000
    assert [(c.kind, c.pad) for c in b.contacts] == [("I1", 3), ("I2", 4)]
    a.deleteLater(), b.deleteLater()
    app.processEvents()
