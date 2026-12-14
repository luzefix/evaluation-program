"""Session save / load and drag & drop of data files onto the main window.

``install(window)`` adds 'Save session …' / 'Open session …' to the File menu and accepts
dropped files: they go into the analysis tab that is currently visible. A session stores the
file lists of all analysis tabs (settings of the controls are remembered separately)."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .widgets import settings


def _tabs(w):
    """name -> (tab, function giving its file paths, function loading one file)."""
    def uniq(it):
        return list(dict.fromkeys(str(p) for p in it if p))

    return {
        "xrd": (w.xrd, lambda: uniq(e["scan"].path for e in w.xrd.entries), w.xrd.load),
        "rocking": (w.rocking, lambda: uniq(e["scan"].path for e in w.rocking.entries),
                    lambda p: w.rocking.add_files([p])),
        "rsm": (w.rsm, lambda: uniq(e["path"] for e in w.rsm.entries), w.rsm.load),
        "rt": (w.rt, lambda: uniq(d.path for d in w.rt.datasets), w.rt.add_file),
        "harmonics": (w.harmonics, lambda: uniq(w.harmonics.files), lambda p: w.harmonics.add_files([p])),
        "mpms": (w.mpms, lambda: uniq(d.path for d, _ in w.mpms.datasets), w.mpms.add_file),
        "afm": (w.afm, lambda: uniq(f.path for f in w.afm.images), w.afm.load),
        "tem": (w.tem, lambda: uniq(f.path for f in w.tem.files), w.tem.load),
        "ebsd": (w.ebsd, lambda: uniq(m.path for m in w.ebsd.maps), w.ebsd.load),
        "noise": (w.noise, lambda: uniq(nf.path for nf in w.noise.files), w.noise.add_file),
        "relaxation": (w.relaxation, lambda: uniq(w.relaxation.files), w.relaxation.add_file),
        "fsweep": (w.fsweep, lambda: uniq(w.fsweep.files), w.fsweep.add_file),
    }


def collect(w) -> dict:
    data = {"version": 1, "tab": w.tabs.currentIndex(), "files": {}}
    for name, (_t, paths, _l) in _tabs(w).items():
        p = paths()
        if p:
            data["files"][name] = p
    return data


def restore(w, data: dict) -> list:
    """Load the files of a session; returns messages for files that failed."""
    problems = []
    for name, (_t, _p, load) in _tabs(w).items():
        for p in data.get("files", {}).get(name, []):
            if not Path(p).exists():
                problems.append(f"{name}: {p} not found")
                continue
            try:
                load(p)
            except Exception as exc:       # keep loading the rest
                problems.append(f"{name}: {Path(p).name}: {exc}")
    if isinstance(data.get("tab"), int) and 0 <= data["tab"] < w.tabs.count():
        w.tabs.setCurrentIndex(data["tab"])
    return problems


def save_session(w):
    start = str(settings().value("session_dir", str(Path.home())))
    p, _ = QFileDialog.getSaveFileName(w, "Save session", str(Path(start) / "session.evalprog.json"),
                                       "Session (*.json)")
    if not p:
        return
    Path(p).write_text(json.dumps(collect(w), indent=1, ensure_ascii=False), encoding="utf-8")
    settings().setValue("session_dir", str(Path(p).parent))
    w.statusBar().showMessage(f"Session saved: {p}", 10000)


def open_session(w):
    start = str(settings().value("session_dir", str(Path.home())))
    p, _ = QFileDialog.getOpenFileName(w, "Open session", start, "Session (*.json)")
    if not p:
        return
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        QMessageBox.warning(w, "Session", f"Could not read the session: {exc}")
        return
    settings().setValue("session_dir", str(Path(p).parent))
    problems = restore(w, data)
    w.statusBar().showMessage(f"Session loaded: {p}", 10000)
    if problems:
        QMessageBox.warning(w, "Session", "Some files could not be loaded:\n" + "\n".join(problems))


class _DropFilter(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.DragEnter, QEvent.DragMove) and ev.mimeData().hasUrls():
            ev.acceptProposedAction()
            return True
        if t == QEvent.Drop and ev.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
            tab = self.w.current_tab()
            load = next((l for _n, (tb, _p, l) in _tabs(self.w).items() if tb is tab), None)
            if load is None:
                self.w.statusBar().showMessage("This tab does not take data files.", 5000)
            else:
                for p in paths:
                    if Path(p).is_file():
                        load(p)
            ev.acceptProposedAction()
            return True
        return False


def install(window):
    window.setAcceptDrops(True)
    window._drop_filter = _DropFilter(window)
    window.installEventFilter(window._drop_filter)
    file_menu = window.menuBar().actions()[0].menu()
    first = file_menu.actions()[0] if file_menu.actions() else None
    a_open, a_save = QAction("Open session …", window), QAction("Save session …", window)
    a_open.triggered.connect(lambda: open_session(window))
    a_save.triggered.connect(lambda: save_session(window))
    for a in (a_open, a_save):
        file_menu.insertAction(first, a)
    file_menu.insertSeparator(first)
