"""Shared Qt widgets."""

from __future__ import annotations

import os
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from evalprog.core.plotstyle import FontFigure  # noqa: E402
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog,  # noqa: E402
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QScrollArea, QSizePolicy, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

SETTINGS = ("EvaluationProgram", "EvaluationProgram")


def settings() -> QSettings:
    """The user's settings; with EVALPROG_SETTINGS_DIR set (tests) an ini file in that folder."""
    folder = os.environ.get("EVALPROG_SETTINGS_DIR")
    if folder:
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, folder)
        return QSettings(QSettings.IniFormat, QSettings.UserScope, *SETTINGS)
    return QSettings(*SETTINGS)


class PlotCanvas(FigureCanvasQTAgg):
    """Canvas that is only drawn while it can be seen: a change of a plot on another tab is drawn
    when that tab is opened."""
    _waiting = False

    def draw_idle(self):
        if self.isVisible():
            super().draw_idle()
        else:
            self._waiting = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._waiting:
            self._waiting = False
            super().draw_idle()


class PlotWidget(QWidget):
    """Matplotlib figure with the standard navigation toolbar (zoom, pan, save)."""

    def __init__(self, parent=None, figsize=(8, 6)):
        super().__init__(parent)
        self.figure = FontFigure(figsize=figsize, layout="constrained")
        self.canvas = PlotCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        from .plotnav import HINT, PlotNavigator
        self.nav = PlotNavigator(self.canvas, self.toolbar)    # wheel zoom, drag to move
        self.toolbar.setToolTip(HINT)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)                   # toolbar and plot form one sheet
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)

    def draw(self):
        self.canvas.draw_idle()

    def hint(self, text: str):
        """Empty plot with a short note what to do (e.g. 'press ▶ Compute spectra')."""
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color="0.45", wrap=True)
        self.draw()


class ResultsTable(QTableWidget):
    """Read-only table. ``formats``: optional list of format specs per column
    (e.g. '.4f'); None means automatic."""

    def __init__(self, columns, parent=None, formats=None):
        super().__init__(0, len(columns), parent)
        self.columns = list(columns)
        self.formats = formats or [None] * len(self.columns)
        self.setHorizontalHeaderLabels(self.columns)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setAlternatingRowColors(True)

    def set_rows(self, rows):
        self.setRowCount(0)
        for r in rows:
            i = self.rowCount()
            self.insertRow(i)
            for j, v in enumerate(r):
                f = self.formats[j] if j < len(self.formats) else None
                txt = format(v, f) if (f and isinstance(v, (float, int)) and v == v) else fmt(v)
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignCenter)
                self.setItem(i, j, it)

    def selected_row(self):
        rows = self.selectionModel().selectedRows()
        return rows[0].row() if rows else None


def fmt(v, digits=5):
    if isinstance(v, float):
        if v != v:  # nan
            return "–"
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.4g}"
        return f"{v:.{digits}g}"
    return str(v)


def spin(value=0.0, lo=-1e9, hi=1e9, decimals=3, step=None, suffix=""):
    s = QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setValue(value)
    if step:
        s.setSingleStep(step)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


def ispin(value=0, lo=-1000, hi=1000):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setKeyboardTracking(False)    # recalculate on Enter / focus-out, not on every typed digit
    return s


def combo(items, current=None, editable=False):
    c = QComboBox()
    c.addItems(list(items))
    c.setEditable(editable)
    if current is not None:
        i = c.findText(current)
        if i >= 0:
            c.setCurrentIndex(i)
        elif editable:
            c.setEditText(current)
    return c


def group(title, rows=None):
    """QGroupBox with a form layout; ``rows`` = list of (label, widget) or widget."""
    g = QGroupBox(title)
    form = QFormLayout(g)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    for r in rows or []:
        if isinstance(r, tuple):
            form.addRow(r[0], r[1])
        else:
            form.addRow(r)
    return g


def fold_group(title, rows=None, open_=True):
    """Like :func:`group`, but the title is a check box that folds the content away."""
    g = QGroupBox(title)
    g.setCheckable(True)
    outer = QVBoxLayout(g)
    outer.setContentsMargins(6, 4, 6, 6)
    inner = QWidget()
    form = QFormLayout(inner)
    form.setContentsMargins(0, 0, 0, 0)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    for r in rows or []:
        if isinstance(r, tuple):
            form.addRow(r[0], r[1])
        else:
            form.addRow(r)
    outer.addWidget(inner)
    g.toggled.connect(inner.setVisible)
    g.toggled.connect(lambda on: g.setMaximumHeight(16777215 if on else g.fontMetrics().height() + 18))
    g.setChecked(open_)
    inner.setVisible(open_)
    if not open_:
        g.setMaximumHeight(g.fontMetrics().height() + 18)
    return g


def hbox(*widgets):
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        if isinstance(x, str):
            lay.addWidget(QLabel(x))
        else:
            lay.addWidget(x)
    return w


def scroll_panel(width=380):
    """Left control panel inside a scroll area. Returns (scroll_area, vbox_layout)."""
    inner = QWidget()
    lay = QVBoxLayout(inner)
    lay.setAlignment(Qt.AlignTop)
    lay.setContentsMargins(4, 2, 4, 6)
    lay.setSpacing(6)
    area = QScrollArea()
    area.setObjectName("controlPanel")      # styled by gui/theme.py
    area.setWidget(inner)
    area.setWidgetResizable(True)
    area.setMinimumWidth(width + 32)      # room for the theme's group padding
    area.setMaximumWidth(width + 400)
    return area, lay


def info_label(text=""):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


OPENED_HOOKS = []     # f(parent, paths, title) after a file dialog; the start page remembers files


def open_files(parent, title, filters, multi=False, key="last_dir"):
    s = settings()
    start = s.value(key, str(Path.home()))
    if multi:
        paths, _ = QFileDialog.getOpenFileNames(parent, title, start, filters)
    else:
        p, _ = QFileDialog.getOpenFileName(parent, title, start, filters)
        paths = [p] if p else []
    if paths:
        s.setValue(key, str(Path(paths[0]).parent))
        for fn in OPENED_HOOKS:
            try:
                fn(parent, paths, title)
            except Exception:
                from evalprog import errlog
                errlog.log.warning("file-opened hook %r failed", fn, exc_info=True)
    return paths


def save_file(parent, title, default_path, filters):
    p, _ = QFileDialog.getSaveFileName(parent, title, str(default_path), filters)
    return p


def explain_error(exc) -> str:
    """Error text for the user: the message plus a hint for the usual causes with real files."""
    msg = str(exc) or type(exc).__name__
    hint = ""
    if isinstance(exc, FileNotFoundError):
        hint = "The file does not exist (moved, renamed or a network drive not connected?)."
    elif isinstance(exc, PermissionError):
        hint = "No permission to read the file: is it still open in another program?"
    elif isinstance(exc, UnicodeDecodeError):
        hint = "The text file has an unexpected encoding or is not a text file."
    elif isinstance(exc, KeyError):
        msg = f"missing entry {exc}"
        hint = "An expected column / channel / header entry is missing: is this the right file type for this tab?"
    elif isinstance(exc, OSError) and "lock" in msg.lower():
        hint = "The file is locked: is the measurement program still writing it?"
    elif isinstance(exc, (IndexError, ValueError)) and ("convert" in msg or "could not" in msg):
        hint = "A line could not be read as numbers: header line, decimal comma or a truncated file?"
    return f"{msg}\n\n{hint}" if hint else msg


def nothing_left(text: str, skipped=(), n: int = 5) -> ValueError:
    """Error for 'nothing to show' that names the reasons (texts 'file: reason'), not only the log."""
    why = list(dict.fromkeys(str(s) for s in skipped))
    if not why:
        return ValueError(text + ".")
    more = f"\n… and {len(why) - n} more (see log)" if len(why) > n else ""
    return ValueError(text + ":\n\n• " + "\n• ".join(why[:n]) + more)


def show_error(parent, title, exc, path=None):
    """Warning box; the full traceback is under 'Show details' and in the error log.
    With ``path`` the file name and folder are named in the box."""
    from evalprog import errlog
    msg = explain_error(exc)
    if path is not None:
        msg = f"{Path(path).name}\n({Path(path).parent})\n\n{msg}"
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    errlog.log.warning("%s%s: %s\n%s", title, f" [{path}]" if path else "", exc, tb.rstrip())
    box = QMessageBox(QMessageBox.Warning, title, msg, QMessageBox.Ok, parent)
    box.setDetailedText(tb)
    box.exec()
