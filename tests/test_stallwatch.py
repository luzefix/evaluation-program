import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QTabWidget, QWidget  # noqa: E402


def busy_function(seconds):
    t0 = time.perf_counter()
    x = 0
    while time.perf_counter() - t0 < seconds:   # pure Python: the watcher can sample it
        x += 1
    return x


def test_freeze_is_logged_with_its_code_line(tmp_path, monkeypatch):
    from evalprog.gui import stallwatch
    monkeypatch.delenv("EVALPROG_NO_PERFLOG", raising=False)
    monkeypatch.setattr(stallwatch, "PERF_LOG", tmp_path / "perf.log")
    monkeypatch.setattr(stallwatch, "_fh", None)
    app = QApplication.instance() or QApplication([])
    win = QWidget()
    win.tabs = QTabWidget(win)
    win.tabs.addTab(QWidget(), "AFM")
    watch = stallwatch.install(win)
    try:
        t0 = time.time()
        while time.time() - t0 < 0.2:
            app.processEvents()
        busy_function(0.6)                       # freeze of the GUI thread
        t0 = time.time()
        while time.time() - t0 < 0.3:
            app.processEvents()
            time.sleep(0.01)
    finally:
        watch.stop()
        stallwatch._fh.close()
        monkeypatch.setattr(stallwatch, "_fh", None)
    text = (tmp_path / "perf.log").read_text(encoding="utf-8")
    assert "FREEZE" in text and "tab: AFM" in text
    assert "busy_function" in text
