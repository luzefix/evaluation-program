"""Everyday workflow helpers for all analysis tabs (menu 'Evaluation').

* **Presets**: the settings of a tab (the widgets it remembers with ``common.remember``)
  saved under a name, e.g. "STO (001) Empyrean" or "Hall 2 K", and applied again later.
  Stored as JSON in ~/.evaluation_program/presets/<tab>.json, so they can be copied to
  colleagues.
* **Batch**: evaluate many files of one tab with one preset; the results of every file
  go into one table (CSV export) and optionally into the database.
* **Watch folder**: new files that the measurement program writes into a folder are
  loaded into the tab automatically once they stop growing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QRadioButton, QSpinBox,
                               QHBoxLayout, QInputDialog, QLabel, QListWidget, QMessageBox, QProgressBar,
                               QMenu, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from evalprog import errlog

from .common import REMEMBERED, set_widget_value, widget_value
from .widgets import settings

PRESET_DIR = Path.home() / ".evaluation_program" / "presets"


# ------------------------------------------------------------------ presets
_KINDS = (QCheckBox, QRadioButton, QSpinBox, QDoubleSpinBox, QComboBox)
_SKIP = ("cb_channel", "cb_file", "cb_entry", "cb_sample", "cb_run")    # depend on the loaded data


def preset_group(tab) -> str:
    """File name of the presets of ``tab``: its remembered settings group or its class name."""
    for name, widgets in REMEMBERED.items():
        ws = [w for w in widgets.values() if w is not None]
        if ws and all(tab is w or tab.isAncestorOf(w) for w in ws[:3]):
            return name
    return type(tab).__name__.lower()



def preset_widgets(tab) -> dict:
    """All controls of a tab (attributes sp_*, cb_*, chk_*, rb_*) keyed by attribute name."""
    return {k: w for k, w in vars(tab).items()
            if isinstance(w, _KINDS) and k.startswith(("sp_", "cb_", "chk_", "rb_")) and k not in _SKIP}


def _preset_file(group: str) -> Path:
    return PRESET_DIR / f"{group}.json"


def load_presets(group: str) -> dict:
    f = _preset_file(group)
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        errlog.log.warning("could not read presets %s", f, exc_info=True)
        return {}


def current_values(tab) -> dict:
    return {k: widget_value(w) for k, w in preset_widgets(tab).items()}


def save_preset(tab, name: str) -> Path:
    group = preset_group(tab)
    data = load_presets(group)
    data[name] = current_values(tab)
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    f = _preset_file(group)
    f.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return f


def delete_preset(tab, name: str):
    group = preset_group(tab)
    data = load_presets(group)
    if data.pop(name, None) is not None:
        _preset_file(group).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def apply_preset(tab, name: str) -> list[str]:
    """Apply a preset; returns the controls that could not be set (e.g. an option that no longer exists).
    Combo boxes go first: they can switch other controls on or off."""
    values = load_presets(preset_group(tab)).get(name)
    if values is None:
        raise KeyError(name)
    widgets = preset_widgets(tab)
    if hasattr(tab, "thick"):              # the thickness belongs to the sample, not to a preset
        values = {k: v for k, v in values.items() if widgets.get(k) is not tab.thick.sp}
    bad = []
    for k in sorted(values, key=lambda k: not k.startswith("cb_")):
        w = widgets.get(k)
        if w is None or not set_widget_value(w, values[k]):
            bad.append(k)
    return bad


# ------------------------------------------------------------------ loading helpers
def tab_loaders(window) -> dict:
    """tab widget -> function loading one file into it (same list as sessions / drag & drop)."""
    from .session import _tabs
    return {tab: load for _n, (tab, _p, load) in _tabs(window).items()}


def wait_idle(tab, timeout=120.0):
    """Wait until background jobs of ``tab`` (run_async, LatestRunner) are finished."""
    from .common import flush_debounced
    t0 = time.time()
    flush_debounced(tab)
    while time.time() - t0 < timeout:
        QApplication.processEvents()
        busy = bool(tab.__dict__.get("_async_jobs"))
        if not busy and hasattr(tab, "wait"):
            busy = not tab.wait(timeout=0.05)
        if not busy:
            return True
        time.sleep(0.02)
    return False


# ------------------------------------------------------------------ batch
def evaluate_file(tab, load, path, preset=None):
    """Load one file into ``tab``, evaluate it and return its database record (or raise)."""
    if preset:
        apply_preset(tab, preset)
    load(str(path))
    wait_idle(tab)
    if hasattr(tab, "batch_evaluate"):          # tabs that need a button press after loading
        tab.batch_evaluate()
        wait_idle(tab)
    ms = tab.db.build()
    ms = ms if isinstance(ms, list) else [ms]
    from evalprog.core.harmonics import real_path
    own = [m for m in ms if m.raw_path and real_path(m.raw_path) == Path(path)]     # tabs that keep all files
    return own or ms


def results_rows(path, ms_list) -> dict:
    row = {"file": Path(path).name}
    for ms in ms_list:
        for r in ms.results:
            col = " ".join(x for x in (r.label, r.key) if x) + (f" ({r.unit})" if r.unit else "")
            row[col] = r.value
            if r.error is not None:
                row[col + " ±"] = r.error
    return row


class BatchDialog(QDialog):
    def __init__(self, window, tab, load, title):
        super().__init__(window)
        self.setWindowTitle(f"Batch evaluation – {title}")
        self.resize(900, 600)
        self.tab, self.load, self.rows = tab, load, []
        self.group = preset_group(tab)
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Files are loaded one after the other into the tab, evaluated with the chosen "
                           "preset and their results collected in the table."))
        self.files = QListWidget()
        v.addWidget(self.files, 1)
        h = QHBoxLayout()
        b_files, b_dir, b_clear = QPushButton("Add files …"), QPushButton("Add folder …"), QPushButton("Clear")
        b_files.clicked.connect(self.add_files)
        b_dir.clicked.connect(self.add_folder)
        b_clear.clicked.connect(self.files.clear)
        for b in (b_files, b_dir, b_clear):
            h.addWidget(b)
        h.addStretch(1)
        h.addWidget(QLabel("Preset:"))
        self.cb_preset = QComboBox()
        self.cb_preset.addItem("(current settings)")
        self.cb_preset.addItems(sorted(load_presets(self.group)))
        h.addWidget(self.cb_preset)
        self.chk_db = QCheckBox("save each to the database")
        self.chk_db.setChecked(True)
        h.addWidget(self.chk_db)
        v.addLayout(h)
        self.progress = QProgressBar()
        v.addWidget(self.progress)
        self.table = QTableWidget()
        v.addWidget(self.table, 2)
        bb = QDialogButtonBox()
        self.b_run = bb.addButton("Run", QDialogButtonBox.AcceptRole)
        self.b_csv = bb.addButton("Export table …", QDialogButtonBox.ActionRole)
        bb.addButton(QDialogButtonBox.Close)
        self.b_run.clicked.connect(self.run)
        self.b_csv.clicked.connect(self.export)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def add_files(self):
        start = str(settings().value("batch_dir", str(Path.home())))
        ps, _ = QFileDialog.getOpenFileNames(self, "Files", start)
        if ps:
            settings().setValue("batch_dir", str(Path(ps[0]).parent))
            self.files.addItems(ps)

    def add_folder(self):
        start = str(settings().value("batch_dir", str(Path.home())))
        d = QFileDialog.getExistingDirectory(self, "Folder", start)
        if not d:
            return
        settings().setValue("batch_dir", d)
        ext, ok = QInputDialog.getText(self, "Folder", "File extensions (comma separated, empty = all):",
                                       text=str(settings().value("batch_ext", "")))
        if not ok:
            return
        settings().setValue("batch_ext", ext)
        exts = {e.strip().lower().lstrip("*").lstrip(".") for e in ext.split(",") if e.strip()}
        for f in sorted(Path(d).iterdir()):
            if f.is_file() and (not exts or f.suffix.lower().lstrip(".") in exts):
                self.files.addItem(str(f))

    def run(self):
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        if not paths:
            return
        preset = self.cb_preset.currentText() if self.cb_preset.currentIndex() > 0 else None
        self.rows, failed = [], []
        self.progress.setRange(0, len(paths))
        self.b_run.setEnabled(False)
        try:
            for i, p in enumerate(paths):
                self.progress.setValue(i)
                self.progress.setFormat(f"{i + 1}/{len(paths)}  {Path(p).name}")
                QApplication.processEvents()
                try:
                    ms = evaluate_file(self.tab, self.load, p, preset)
                    self.rows.append(results_rows(p, ms))
                    if self.chk_db.isChecked():
                        why = self.tab.db._save(silent=True)
                        self.rows[-1]["database"] = f"not saved: {why}" if why else "saved"
                        if why:
                            failed.append(f"{Path(p).name}: not saved to the database: {why}")
                except Exception as exc:   # keep going with the other files
                    errlog.log.warning("batch: %s failed", p, exc_info=True)
                    failed.append(f"{Path(p).name}: {exc}")
                    self.rows.append({"file": Path(p).name, "error": str(exc)})
                self._fill()
        finally:
            self.progress.setValue(len(paths))
            self.progress.setFormat("done")
            self.b_run.setEnabled(True)
        if failed:
            QMessageBox.warning(self, "Batch", f"{len(failed)} of {len(paths)} file(s) not evaluated or not saved:\n" + "\n".join(failed))

    def _columns(self):
        cols = []
        for r in self.rows:
            cols += [c for c in r if c not in cols]
        return cols

    def _fill(self):
        cols = self._columns()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            for j, c in enumerate(cols):
                v = r.get(c, "")
                self.table.setItem(i, j, QTableWidgetItem(f"{v:.6g}" if isinstance(v, float) else str(v)))

    def frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows, columns=self._columns())

    def export(self):
        if not self.rows:
            return
        start = str(settings().value("batch_dir", str(Path.home())))
        p, _ = QFileDialog.getSaveFileName(self, "Export table", str(Path(start) / "batch.csv"), "CSV (*.csv)")
        if p:
            self.frame().to_csv(p, index=False)


# ------------------------------------------------------------------ watch folder
class FolderWatcher(QObject):
    """Loads new files from a folder into a tab once their size has not changed for ``settle_s``."""

    def __init__(self, window, tab, load, folder, exts=(), settle_s=3.0):
        super().__init__(window)
        self.window, self.tab, self.load = window, tab, load
        self.folder, self.exts, self.settle_s = Path(folder), {e.lower() for e in exts}, settle_s
        self.known = {f for f in self._files()}
        self.pending: dict[Path, tuple[int, float]] = {}
        self.fsw = QFileSystemWatcher([str(self.folder)], self)
        self.fsw.directoryChanged.connect(self.scan)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.check)
        self.timer.start()

    def _files(self):
        try:
            return [f for f in self.folder.iterdir()
                    if f.is_file() and (not self.exts or f.suffix.lower().lstrip(".") in self.exts)]
        except OSError:
            return []

    def scan(self, *_):
        now = time.time()
        for f in self._files():
            if f not in self.known and f not in self.pending:
                self.pending[f] = (-1, now)

    def check(self):
        self.scan()      # network drives do not always send change notifications
        now = time.time()
        for f, (size, since) in list(self.pending.items()):
            try:
                s = f.stat().st_size
            except OSError:
                continue
            if s != size:
                self.pending[f] = (s, now)
            elif now - since >= self.settle_s:
                del self.pending[f]
                self.known.add(f)
                try:
                    self.load(str(f))
                    self.window.statusBar().showMessage(f"New file loaded: {f.name}", 10000)
                except Exception:
                    errlog.log.warning("watch: could not load %s", f, exc_info=True)
                    self.window.statusBar().showMessage(f"New file could not be loaded: {f.name}", 10000)

    def stop(self):
        self.timer.stop()
        self.fsw.removePaths(self.fsw.directories())
        self.deleteLater()


# ------------------------------------------------------------------ menu
def install(window):
    """Menu 'Evaluation' acting on the visible tab."""
    m = QMenu("&Evaluation", window)
    acts = window.menuBar().actions()
    window.menuBar().insertMenu(acts[-1], m) if acts else window.menuBar().addMenu(m)   # before Help
    window._watchers = {}

    def ctx():
        tab = window.current_tab()
        load = tab_loaders(window).get(tab)
        idx = window.tabs.currentIndex()
        title = window.tabs.tabText(idx)
        if tab is not window.tabs.currentWidget():
            title += " – " + window.tabs.currentWidget().tabText(window.tabs.currentWidget().currentIndex())
        return tab, load, title

    def rebuild():
        m.clear()
        tab, load, title = ctx()
        group = preset_group(tab) if tab is not None else None
        head = QAction(f"Tab: {title}", m)
        head.setEnabled(False)
        m.addAction(head)
        a = m.addAction("Save settings as preset …")
        a.setEnabled(tab is not None and bool(preset_widgets(tab)))
        a.triggered.connect(lambda: _ask_save(window, tab))
        names = sorted(load_presets(group)) if group else []
        sub = m.addMenu("Apply preset")
        sub.setEnabled(bool(names))
        for n in names:
            sub.addAction(n).triggered.connect(lambda _=False, n=n: _apply(window, tab, n))
        sub = m.addMenu("Delete preset")
        sub.setEnabled(bool(names))
        for n in names:
            sub.addAction(n).triggered.connect(lambda _=False, n=n: delete_preset(tab, n))
        a = m.addAction("Open preset folder")
        a.triggered.connect(_open_preset_dir)
        m.addSeparator()
        a = m.addAction("Batch evaluation …")
        a.setEnabled(load is not None and hasattr(tab, "db"))
        a.triggered.connect(lambda: BatchDialog(window, tab, load, title).exec())
        w = window._watchers.get(tab)
        if w is None:
            a = m.addAction("Watch folder for new files …")
            a.setEnabled(load is not None)
            a.triggered.connect(lambda: _start_watch(window, tab, load))
        else:
            a = m.addAction(f"Stop watching {w.folder}")
            a.triggered.connect(lambda: window._watchers.pop(tab).stop())

    m.aboutToShow.connect(rebuild)
    rebuild()
    _install_provenance(window)
    return m


def _install_provenance(window):
    """Exports carry the settings of the visible tab (evalprog.provenance). Widgets are read
    only in the GUI thread; exports from background threads get the last values read."""
    from PySide6.QtCore import QThread

    from evalprog import provenance
    last = {}

    def provider():
        app = QApplication.instance()
        if app is not None and QThread.currentThread() is app.thread():
            tab = window.current_tab()
            last.clear()
            if tab is not None:
                last.update(current_values(tab))
        return dict(last)

    provenance.SETTINGS_PROVIDER = provider


def _ask_save(window, tab):
    name, ok = QInputDialog.getText(window, "Save preset", "Name of the preset (e.g. STO (001) Empyrean):")
    if ok and name.strip():
        f = save_preset(tab, name.strip())
        window.statusBar().showMessage(f"Preset '{name.strip()}' saved in {f}", 10000)


def _apply(window, tab, name):
    bad = apply_preset(tab, name)
    msg = f"Preset '{name}' applied."
    if bad:
        msg += f" Not applicable: {', '.join(bad)}"
    window.statusBar().showMessage(msg, 10000)


def _open_preset_dir():
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(PRESET_DIR)))


def _start_watch(window, tab, load):
    start = str(settings().value("watch_dir", str(Path.home())))
    d = QFileDialog.getExistingDirectory(window, "Folder the measurement program writes to", start)
    if not d:
        return
    settings().setValue("watch_dir", d)
    ext, ok = QInputDialog.getText(window, "Watch folder", "Only these file extensions (comma separated, "
                                   "empty = all):", text=str(settings().value("watch_ext", "")))
    if not ok:
        return
    settings().setValue("watch_ext", ext)
    exts = [e.strip().lstrip("*").lstrip(".") for e in ext.split(",") if e.strip()]
    window._watchers[tab] = FolderWatcher(window, tab, load, d, exts)
    window.statusBar().showMessage(f"Watching {d}: new files are loaded automatically.", 10000)
