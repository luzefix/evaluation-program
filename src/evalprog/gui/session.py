"""Session save / load and (via dropload) drag & drop of data files.

``install(window)`` adds 'Save session …' / 'Open session …' to the File menu and accepts
dropped files (see dropload.py). A session stores the
file lists of all analysis tabs (settings of the controls are remembered separately)."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .widgets import settings


def _uniq(it):
    return list(dict.fromkeys(str(p) for p in it if p))


# name -> (window attribute, function giving the file paths of the tab, function loading one file into it)
_SPEC = {
    "xrd": ("xrd", lambda t: _uniq(e["scan"].path for e in t.entries), lambda t: t.load),
    "rocking": ("rocking", lambda t: _uniq(e["scan"].path for e in t.entries), lambda t: (lambda p: t.add_files([p]))),
    "rsm": ("rsm", lambda t: _uniq(e["path"] for e in t.entries), lambda t: t.load),
    "rt": ("rt", lambda t: _uniq(d.path for d in t.datasets), lambda t: t.add_file),
    "harmonics": ("harmonics", lambda t: _uniq(t.files), lambda t: (lambda p: t.add_files([p]))),
    "mpms": ("mpms", lambda t: _uniq(d.path for d, _ in t.datasets), lambda t: t.add_file),
    "afm": ("afm", lambda t: _uniq(f.path for f in t.images), lambda t: t.load),
    "tem": ("tem", lambda t: _uniq(f.path for f in t.files), lambda t: t.load),
    "ebsd": ("ebsd", lambda t: _uniq(m.path for m in t.maps), lambda t: t.load),
    "noise": ("noise", lambda t: _uniq(nf.path for nf in t.files), lambda t: t.add_file),
    "relaxation": ("relaxation", lambda t: _uniq(t.files), lambda t: t.add_file),
    "fsweep": ("fsweep", lambda t: _uniq(t.files), lambda t: t.add_file),
}


def _tabs(w, build=()):
    """name -> (tab, function giving its file paths, function loading one file). Only tabs that
    exist already (tabs are created when first shown) plus those named in ``build``."""
    out = {}
    for name, (attr, paths, load) in _SPEC.items():
        tab = w.__dict__.get(attr)
        if tab is None and name in build:
            tab = getattr(w, attr)
        if tab is not None:
            out[name] = (tab, (lambda t=tab, f=paths: f(t)), load(tab))
    return out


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
    files = data.get("files", {})
    for name, (_t, _p, load) in _tabs(w, build=tuple(n for n in files if files[n])).items():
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


def install(window):
    from . import dropload
    dropload.install(window)             # drag & drop of files / folders (window and tab headers)
    file_menu = window.menuBar().actions()[0].menu()
    first = file_menu.actions()[0] if file_menu.actions() else None
    a_open, a_save = QAction("Open session …", window), QAction("Save session …", window)
    a_open.triggered.connect(lambda: open_session(window))
    a_save.triggered.connect(lambda: save_session(window))
    for a in (a_open, a_save):
        file_menu.insertAction(first, a)
    file_menu.insertSeparator(first)
