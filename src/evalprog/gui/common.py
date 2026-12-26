"""Building blocks shared by all analysis tabs (scheme of the R(H) / Harmonics tab).

Layout of a tab::

    left  (scroll panel)                     right
    1  Measurement files  (FileListGroup)    sub-tabs: Preview | ... | Comparison
    2  Sample ...                            ------------------------------------
    3  Evaluation ...                        log (LogPanel)
    Export  (output folder, DPI)
    Database (SaveToDB)

The Comparison sub-tab (ComparisonPanel) works like the R(H) comparison: list of curves,
settings tabs (Data | Lines & colours | Legend | Right y-axis), Plot / Save; saving writes
the curves as Origin CSV to <data folder>/output and the figure to
output/figures/comparison (like R(H)).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem,
                               QLabel, QPlainTextEdit, QPushButton, QRadioButton, QSpinBox, QSplitter, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from evalprog.core import plotstyle as ps

from .widgets import PlotWidget, combo, group, hbox, info_label, ispin, settings, show_error, spin


# ------------------------------------------------------------------ small layout helpers
def form(*rows):
    """Page of a settings tab: rows of (label, widget, widget, ...)."""
    w = QWidget()
    f = QFormLayout(w)
    f.setContentsMargins(6, 4, 6, 4)
    f.setVerticalSpacing(3)
    for label, *ws in rows:
        f.addRow(label, ws[0] if len(ws) == 1 else hbox(*ws))
    return w


def pair(*cols):
    """Form columns side by side (keeps the settings tabs low)."""
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for r in cols:
        h.addWidget(form(*r))
    h.addStretch(1)
    return w


def legend_menu(button, on_change, fields: dict, checked=("param",)):
    """Checkable menu 'Legend text' on a QToolButton. Returns (actions per field, action 'common')."""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QMenu
    button.setText("Legend text")
    button.setPopupMode(QToolButton.InstantPopup)
    button.setToolTip("What the legend entries contain")
    menu = QMenu(button)
    acts = {}
    for k, name in fields.items():
        a = QAction(name, menu)
        a.setCheckable(True)
        a.setChecked(k in checked)
        a.toggled.connect(on_change)
        menu.addAction(a)
        acts[k] = a
    menu.addSeparator()
    common = QAction("values common to all curves once at the top", menu)
    common.setCheckable(True)
    common.setChecked(True)
    common.toggled.connect(on_change)
    menu.addAction(common)
    button.setMenu(menu)
    return acts, common


def tab_page(controls, plot):
    """Sub-tab: rows of controls above a plot."""
    w = QWidget()
    v = QVBoxLayout(w)
    for c in controls:
        v.addWidget(c)
    v.addWidget(plot, 1)
    return w


_ACTION_BUTTONS = ("btn_run", "btn_fit", "btn_fit_all")      # evaluation starters mirrored in the top bar


def _group_kind(title: str) -> str:
    """Role of a control-panel group from its title (the theme draws a coloured edge per role)."""
    t = title.replace("&&", "&").strip().lower()
    if "file" in t or t.startswith("1"):
        return "files"
    if t.startswith("export"):
        return "export"
    if t.startswith(("database", "datenbank")):
        return "db"
    if "sample" in t or "geometry" in t or t.startswith("2"):
        return "sample"
    if "fit" in t:
        return "fit"
    return "eval"


def mark_groups(panel: QWidget):
    """Gives every group box of a control panel its role (see theme.py: coloured left edge)."""
    from PySide6.QtWidgets import QGroupBox
    for g in panel.findChildren(QGroupBox):
        if g.property("kind") is None:
            g.setProperty("kind", _group_kind(g.title()))
        make_foldable(g)


def make_foldable(g):
    """Title of a plain group box becomes a check box that folds its content away (every analysis
    tab gets it through :func:`mark_groups`). Check-able and nested groups are left alone."""
    from PySide6.QtWidgets import QGroupBox
    if g.isCheckable() or g.property("foldable") is not None or g.layout() is None:
        return
    if isinstance(g.parentWidget(), QGroupBox) or isinstance(g.parentWidget().parentWidget(), QGroupBox):
        return
    g.setProperty("foldable", True)
    hidden = []

    def fold(on):
        g.setMaximumHeight(16777215 if on else g.fontMetrics().height() + 18)
        if on:
            for w in hidden:
                w.setVisible(True)
            hidden.clear()
        else:
            for w in g.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
                if w.isVisibleTo(g):
                    hidden.append(w)
                    w.setVisible(False)
    g.setCheckable(True)
    g.setChecked(True)
    g.setToolTip(g.toolTip() or "Click the check box to fold this block away")
    g.toggled.connect(fold)


class _Mirror(QObject):
    """Top-bar copy of a button elsewhere in the tab: a click presses the original; text and
    enabled state follow it."""

    def __init__(self, src: QPushButton, parent):
        super().__init__(parent)
        self.src = src
        self.btn = QPushButton(src.text())
        self.btn.clicked.connect(lambda: src.click())
        self.sync()

    def sync(self):
        try:
            self.btn.setText(self.src.text())
            self.btn.setToolTip(self.src.toolTip())
            self.btn.setEnabled(self.src.isEnabled())
        except RuntimeError:        # original deleted
            self.btn.setEnabled(False)


def analysis_layout(owner: QWidget, panel, tabs: QTabWidget, log: "LogPanel", sizes=(900, 45)):
    """The frame of every analysis tab::

        top bar        evaluation buttons (copies of the ▶ / fit buttons of the panel)
        files | panel  |  sub-tabs over the log          (all dividers can be dragged)
        bottom bar     Database & lab book in one row

    The file list sits above the panel in its own splitter cell, so it can be pulled larger
    when many files are loaded."""
    from PySide6.QtWidgets import QSizePolicy
    right = QSplitter(Qt.Vertical)
    right.addWidget(tabs)
    right.addWidget(log)
    right.setSizes(list(sizes))
    right.setStretchFactor(0, 1)
    right.setStretchFactor(1, 0)       # the log keeps its small height; the plots get the rest

    mark_groups(panel)
    if panel.widget() is not None:           # wide enough for the controls: no clipped boxes, no side scroll bar
        panel.setMinimumWidth(max(panel.minimumWidth(), panel.widget().minimumSizeHint().width() + 24))
    left = panel
    grp = None
    for name in ("files", "files_grp", "filegrp"):
        g = getattr(getattr(owner, name, None), "group", None)
        if g is not None:
            grp = g
            break
    if grp is not None:
        grp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        lst = getattr(getattr(owner, name), "list", None)
        if lst is not None:
            lst.setMinimumHeight(110)
            lst.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left = QSplitter(Qt.Vertical)
        left.setChildrenCollapsible(False)
        left.addWidget(grp)
        left.addWidget(panel)
        left.setStretchFactor(0, 1)
        left.setStretchFactor(1, 2)
        left.setSizes([320, 520])
        left.setMinimumWidth(panel.minimumWidth())
        mark_groups(grp)
    hs = QSplitter(Qt.Horizontal)
    hs.setChildrenCollapsible(False)
    hs.addWidget(left)
    hs.addWidget(right)
    hs.setStretchFactor(0, 0)
    hs.setStretchFactor(1, 1)
    hs.setSizes([panel.minimumWidth() + 20, 1200])

    main = QVBoxLayout(owner)
    main.setContentsMargins(8, 6, 8, 6)
    main.setSpacing(6)
    mirrors = []
    for n in _ACTION_BUTTONS:
        b = getattr(owner, n, None)
        if isinstance(b, QPushButton):
            mirrors.append(_Mirror(b, owner))
    if mirrors:
        bar = QWidget()
        bar.setObjectName("actionBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 3, 8, 3)
        lab = QLabel("Evaluate:")
        lab.setObjectName("actionBarLabel")
        h.addWidget(lab)
        for m in mirrors:
            h.addWidget(m.btn)
        h.addStretch(1)
        main.addWidget(bar)
        timer = QTimer(owner)
        timer.setInterval(400)
        timer.timeout.connect(lambda: [m.sync() for m in mirrors])
        timer.start()
    main.addWidget(hs, 1)
    db = getattr(owner, "db", None)
    if db is not None and hasattr(db, "to_bar"):
        main.addWidget(db.to_bar())
        cmp = getattr(owner, "cmp", None)
        if isinstance(cmp, ComparisonPanel) and hasattr(db, "marks") and cmp.evaluated is None:
            cmp.connect_db(db, getattr(owner, "_cmp_file", None))
    return right


def open_folder(folder):
    folder = Path(folder)
    if not folder.exists():
        raise ValueError("There is no output folder yet.")
    if sys.platform.startswith("win"):
        os.startfile(folder)  # noqa
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


def output_dir(data_path) -> Path:
    """<data folder>/output (created) – where every tab writes its results, as R(H) does."""
    from evalprog.core.export import out_dir
    return out_dir(Path(data_path))


# ------------------------------------------------------------------ log
class LogPanel(QPlainTextEdit):
    """Read-only log below the plots (messages, warnings, results, saved files)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setObjectName("logPanel")      # styled by gui/theme.py
        self.setPlaceholderText("Messages, results and saved files appear here.")

    def log(self, text: str):
        self.appendPlainText(str(text))
        QApplication.processEvents()


# ------------------------------------------------------------------ files
class FileListGroup:
    """Group '1  Measurement files': list with Add / Remove / Clear.

    ``checkable``: items get a tick box (ticked = plotted together, highlighted = analysed).
    The tab keeps its own data; ``on_remove`` gets the selected rows (descending)."""

    def __init__(self, on_add: Callable, on_remove: Callable, on_clear: Callable, hint: str = "",
                 title: str = "1  Measurement files", checkable: bool = False, min_height: int = 130):
        self.checkable = checkable
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setMinimumHeight(min_height)
        self.b_add, self.b_rem, self.b_clr = QPushButton("Add …"), QPushButton("Remove"), QPushButton("Clear")
        self.b_add.clicked.connect(lambda: on_add())
        self.b_rem.clicked.connect(lambda: on_remove(self.selected_rows()))
        self.b_clr.clicked.connect(lambda: on_clear())
        rows = [self.list, hbox(self.b_add, self.b_rem, self.b_clr)]
        if hint:
            rows.append(info_label(hint))
        self.group = group(title, rows)

    def selected_rows(self) -> list:
        rows = {self.list.row(it) for it in self.list.selectedItems()}
        if not rows and self.list.currentRow() >= 0:
            rows = {self.list.currentRow()}
        return sorted(rows, reverse=True)

    def add_item(self, text: str, data=None, checked: bool = True, tip: str = "") -> QListWidgetItem:
        it = QListWidgetItem(text)
        if data is not None:
            it.setData(Qt.UserRole, data)
        if self.checkable:
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        if tip:
            it.setToolTip(tip)
        self.list.blockSignals(True)
        self.list.addItem(it)
        self.list.blockSignals(False)
        return it

    def take(self, row: int):
        self.list.blockSignals(True)
        self.list.takeItem(row)
        self.list.blockSignals(False)

    def clear(self):
        self.list.blockSignals(True)
        self.list.clear()
        self.list.blockSignals(False)


# ------------------------------------------------------------------ export group
class ExportGroup:
    """Group 'Export': output folder <data>/output, DPI of saved figures, extra buttons."""

    def __init__(self, folder: Callable[[], Path | None], buttons=(), title: str = "Export"):
        self.folder = folder
        self.sp_dpi = ispin(200, 50, 1200)
        self.cb_preset = combo(list(ps.PRESETS), str(settings().value("plot_preset", "screen")))
        self.cb_preset.setToolTip("Font and line sizes of all plots (screen / paper / talk); "
                                  "applies to the next plot you draw")
        self.cb_preset.currentIndexChanged.connect(self._on_preset)
        ps.apply_preset(self.cb_preset.currentText())
        self.btn_fonts = QPushButton("Font sizes …")
        self.btn_fonts.setToolTip("Font sizes of axis labels, tick labels, legends and titles in all plots "
                                  "(also in saved figures)")
        self.btn_fonts.clicked.connect(lambda: PlotFontsDialog.open_dialog(self.btn_fonts.window()))
        self.btn_open = QPushButton("Open output folder")
        self.btn_open.clicked.connect(self.on_open)
        self.group = group(title, list(buttons) + [("Figure DPI", self.sp_dpi),
                                                   ("Plot style", hbox(self.cb_preset, self.btn_fonts)),
                                                   self.btn_open])

    def _on_preset(self, *_):
        name = self.cb_preset.currentText()
        settings().setValue("plot_preset", name)
        ps.apply_preset(name)

    def dpi(self) -> int:
        return self.sp_dpi.value()

    def on_open(self):
        try:
            f = self.folder()
            if f is None:
                raise ValueError("Load a measurement first.")
            open_folder(f)
        except Exception as exc:
            show_error(None, "Output folder", exc)


# ------------------------------------------------------------------ global font sizes
FONT_MAX = 48.0


def load_plot_fonts():
    """Global plot font sizes from the user settings (call once at start-up)."""
    s = settings()
    vals = {}
    for k in ps.FONT_KEYS:
        try:
            vals[k] = float(s.value(f"plot_font/{k}", 0) or 0)
        except (TypeError, ValueError):
            vals[k] = 0
    ps.set_fonts(**vals)


def redraw_all_plots():
    for w in QApplication.allWidgets():
        if isinstance(w, PlotWidget):
            w.canvas.draw_idle()


class PlotFontsDialog(QDialog):
    """Font sizes (pt) of axis labels, tick labels, legends and titles in every plot of the program,
    on screen and in saved figures. 'auto' keeps the size of the plot style / the plot itself.
    Changes apply immediately and are remembered."""

    _instance = None

    @classmethod
    def open_dialog(cls, parent=None):
        if cls._instance is None:
            cls._instance = cls(parent)
        cls._instance.show()
        cls._instance.raise_()
        cls._instance.activateWindow()
        return cls._instance

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plot font sizes")
        lay = QVBoxLayout(self)
        lay.addWidget(info_label("Font sizes in pt for all plots, on screen and in saved figures. "
                                 "'auto' keeps the size of the plot style."))
        fl = QFormLayout()
        self.spins = {}
        for k, label in ps.FONT_KEYS.items():
            sp = self._spin(ps.FONTS.get(k) or 0)
            sp.valueChanged.connect(self._changed)
            self.spins[k] = sp
            fl.addRow(label, sp)
        self.sp_all = self._spin(0)
        self.sp_all.setSpecialValueText("–")
        self.sp_all.setToolTip("Set all four sizes at once")
        self.sp_all.valueChanged.connect(self._set_all)
        fl.addRow("All", self.sp_all)
        lay.addLayout(fl)
        bb = QDialogButtonBox(QDialogButtonBox.Reset | QDialogButtonBox.Close)
        bb.button(QDialogButtonBox.Reset).setText("All auto")
        bb.button(QDialogButtonBox.Reset).clicked.connect(self.reset)
        bb.rejected.connect(self.close)
        lay.addWidget(bb)

    @staticmethod
    def _spin(value):
        sp = QDoubleSpinBox()
        sp.setRange(0, FONT_MAX)
        sp.setDecimals(1)
        sp.setSingleStep(1)
        sp.setSuffix(" pt")
        sp.setSpecialValueText("auto")
        sp.setValue(value)
        return sp

    def values(self) -> dict:
        return {k: sp.value() for k, sp in self.spins.items()}

    def _set_all(self, v):
        if v <= 0:
            return
        for sp in self.spins.values():
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self._changed()

    def reset(self):
        for sp in list(self.spins.values()) + [self.sp_all]:
            sp.blockSignals(True)
            sp.setValue(0)
            sp.blockSignals(False)
        self._changed()

    def _changed(self, *_):
        vals = self.values()
        s = settings()
        for k, v in vals.items():
            s.setValue(f"plot_font/{k}", v)
        ps.set_fonts(**vals)
        redraw_all_plots()


# ------------------------------------------------------------------ style controls
class StyleControls:
    """Controls of the plot style as in the R(H) comparison: colour by a parameter, colour map,
    line, markers, legend (position, size, entries, note), offset and a right y-axis signal.
    ``params``: key -> label for 'Colour by' ('idx' = curve index is always added)."""

    def __init__(self, on_change: Callable, params: dict | None = None, legend_fields: dict | None = None,
                 right_signals: list | None = None, offset: bool = True, markers: bool = True,
                 default_param: str | None = None, legend_checked=("param",)):
        self.on_change = on_change
        self.params = {**(params or {}), "idx": "curve index"}
        self.cb_param = combo(self.params.values(), self.params.get(default_param or next(iter(self.params))))
        self.cb_cmap = combo(ps.COLORMAPS, "viridis")
        self.chk_rev = QCheckBox("reversed")
        self.cb_ls = combo(ps.LINESTYLES, "solid")
        self.sp_lw = spin(1.3, 0.2, 10, 1, 0.1)
        self.cb_marker = combo(ps.MARKERS, "none") if markers else None
        self.sp_ms = spin(3.0, 0.5, 20, 1, 0.5) if markers else None
        self.sp_off = spin(0, -1e12, 1e12, 6, 0) if offset else None
        if self.sp_off is not None:
            self.sp_off.setToolTip("Shift per curve (log y axis: decades per curve)")
        self.cb_legend = combo(ps.LEGEND_POSITIONS, "auto")
        self.sp_leg = spin(7, 3, 30, 1, 1)
        self.ed_note = QLineEdit()
        self.ed_note.setPlaceholderText("note, shown as title of the legend")
        self.ed_note.setToolTip("Free text for the legend (e.g. sample). Use \\n for a line break.")
        self.btn_legtxt = QToolButton()
        fields = {"param": "colour parameter", **(legend_fields or {"file": "file name"})}
        self.act_leg, self.act_common = legend_menu(self.btn_legtxt, self._changed, fields, legend_checked)
        self.right_signals = right_signals
        if right_signals is not None:
            self.cb_sig2 = combo(["off"] + list(right_signals))
            self.cb_col2 = combo(ps.RIGHT_COLORS, "as left")
            self.chk_col2_rev = QCheckBox("reversed")
        for w in self._widgets():
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._changed)
            elif isinstance(w, QCheckBox):
                w.toggled.connect(self._changed)
            elif isinstance(w, (QDoubleSpinBox, QSpinBox, QLineEdit)):
                w.editingFinished.connect(self._changed)

    def _widgets(self):
        ws = [self.cb_param, self.cb_cmap, self.chk_rev, self.cb_ls, self.sp_lw, self.cb_marker, self.sp_ms,
              self.sp_off, self.cb_legend, self.sp_leg, self.ed_note]
        if self.right_signals is not None:
            ws += [self.cb_sig2, self.cb_col2, self.chk_col2_rev]
        return [w for w in ws if w is not None]

    def _changed(self, *_):
        self.on_change()

    def set_right_signals(self, signals: list):
        cur = self.cb_sig2.currentText()
        self.cb_sig2.blockSignals(True)
        self.cb_sig2.clear()
        self.cb_sig2.addItems(["off"] + list(signals))
        self.cb_sig2.setCurrentText(cur if cur in signals else "off")
        self.cb_sig2.blockSignals(False)

    def pages(self) -> list:
        """(widget, title) for the settings tab widget."""
        line = [("Line", self.cb_ls, "width", self.sp_lw)]
        if self.cb_marker is not None:
            line.append(("Markers", self.cb_marker, "size", self.sp_ms))
        if self.sp_off is not None:
            line.append(("Offset per curve", self.sp_off))
        out = [(pair([("Colour by", self.cb_param), ("Colour map", self.cb_cmap, self.chk_rev)], line),
                "Lines && colours"),
               (pair([("Position", self.cb_legend, "size", self.sp_leg), ("Entries", self.btn_legtxt)],
                     [("Note", self.ed_note)]), "Legend")]
        if self.right_signals is not None:
            out.append((pair([("Signal", self.cb_sig2)], [("Colour", self.cb_col2, self.chk_col2_rev)]),
                        "Right y-axis"))
        return out

    def param(self) -> str:
        return next((k for k, v in self.params.items() if v == self.cb_param.currentText()), "idx")

    def param_label(self, units: dict | None = None) -> str:
        k = self.param()
        u = (units or {}).get(k, "")
        return f"{self.params[k]} [{u}]" if u else self.params[k]

    def offset(self) -> float:
        return self.sp_off.value() if self.sp_off is not None else 0.0

    def right_signal(self) -> str | None:
        if self.right_signals is None or self.cb_sig2.currentText() == "off":
            return None
        return self.cb_sig2.currentText()

    def style(self) -> dict:
        return {"cmap": self.cb_cmap.currentText(), "reverse": self.chk_rev.isChecked(),
                "lw": self.sp_lw.value(), "ls": self.cb_ls.currentText(),
                "marker": self.cb_marker.currentText() if self.cb_marker is not None else "none",
                "ms": self.sp_ms.value() if self.sp_ms is not None else 3.0,
                "legend": self.cb_legend.currentText(), "legend_size": self.sp_leg.value(),
                "legend_fields": [k for k, a in self.act_leg.items() if a.isChecked()],
                "legend_note": self.ed_note.text().replace("\\n", "\n").strip(),
                "legend_common": self.act_common.isChecked(),
                "right_color": self.cb_col2.currentText() if self.right_signals is not None else "as left",
                "right_reverse": self.chk_col2_rev.isChecked() if self.right_signals is not None else False}


# ------------------------------------------------------------------ comparison sub-tab
class ComparisonPanel(QWidget):
    """'Comparison' sub-tab in the layout of the R(H) comparison.

    ``build(keys, param, right_signal)`` returns a dict with
    curves (see core.plotstyle), xlabel, ylabel, and optionally right (curves, ylabel),
    title, xlog, ylog, deriv_label, marks, errorbars, zero_lines, param_units (key -> unit),
    columns (xname, xunit, yname, yunit) and path (a data file: output goes next to it)
    or raises ValueError. Curves may carry 'steps' (analysis steps, see evalprog.db.evaluated):
    a warning is shown if they differ. ``data_page``: optional first settings page ('Data').

    After :meth:`connect_db` the tick box *Use evaluated data* shows the evaluations saved in the
    database instead (gui/evaluated_cmp.py); ``evaluated_only``: the panel has only these."""

    def __init__(self, build: Callable, log: Callable = print, dpi: Callable[[], int] = lambda: 200,
                 params: dict | None = None, legend_fields: dict | None = None, right_signals: list | None = None,
                 data_page: QWidget | None = None, default_param: str | None = None, name: str = "comparison",
                 offset: bool = True, legend_checked=("param",), extra_buttons=(), evaluated_only: bool = False):
        super().__init__()
        self.build = build
        self.evaluated_only = evaluated_only
        self.evaluated = None           # EvaluatedSource after connect_db
        self._live: list = []           # items of the loaded data
        self._sel: dict = {}            # evaluated data on / off -> (keys listed, keys marked)
        self._shown = False             # what the list shows now
        self._warned = ""
        self.chk_eval = QCheckBox("Use evaluated data (saved in the database)")
        self.chk_eval.setToolTip("Shows every curve exactly as it was evaluated when 'Save to database' was "
                                 "pressed: with its subtractions, corrections and geometry. Nothing is "
                                 "evaluated again.\nOff: the loaded data with the settings of this tab.")
        self.chk_eval.setVisible(False)
        self.chk_eval.toggled.connect(self._mode_changed)
        self.lbl_warn = info_label("")
        self.lbl_warn.setVisible(False)
        legend_fields = {**(legend_fields or {"file": "file name"})}
        for k, v in (("sample", "sample"), ("part", "curve / section"), ("steps", "analysis steps")):
            legend_fields.setdefault(k, v)
        self.log = log
        self.dpi = dpi
        self.name = name
        self.last = None
        self._dirty = False
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setMinimumHeight(140)
        # shift-click / dragging over the list fires many selection changes: plot once at the end
        self.list.itemSelectionChanged.connect(debounced(self, self.replot, 120))
        b_all, b_none = QPushButton("All"), QPushButton("None")
        b_all.clicked.connect(self.list.selectAll)
        b_none.clicked.connect(self.list.clearSelection)
        self.controls = StyleControls(self.replot, params, legend_fields, right_signals, offset=offset,
                                   default_param=default_param, legend_checked=legend_checked)
        self.tabs = QTabWidget()
        self._data_page = data_page
        if data_page is not None:
            self.tabs.addTab(data_page, "Data")
        for w, title in self.controls.pages():
            self.tabs.addTab(w, title)
        self.chk_dep = QCheckBox("Show values vs. parameter (right plot)")
        self.cb_dep_mode = combo(ps.DEP_MODES)
        self.sp_dep_x0 = spin(0.0, -1e12, 1e12, 4, 1)
        self.sp_dep_x0.setToolTip("x position for 'value at x0' (units of the x axis of the left plot)")
        self.cb_dep_fit = combo(["none", "linear", "quadratic", "cubic", "power law (log-log)"])
        self.chk_dep_log = QCheckBox("log-log")
        self.dep_page = pair([("", self.chk_dep), ("Value", self.cb_dep_mode, "x0 =", self.sp_dep_x0)],
                             [("Fit", self.cb_dep_fit), ("", self.chk_dep_log)])
        self.tabs.addTab(self.dep_page, "Values vs. parameter")
        for w in (self.chk_dep, self.chk_dep_log):
            w.toggled.connect(self.replot)
        self.cb_dep_mode.currentIndexChanged.connect(self.replot)
        self.cb_dep_fit.currentIndexChanged.connect(self.replot)
        self.sp_dep_x0.editingFinished.connect(self.replot)
        self.tabs.setMaximumHeight(150)
        b_plot, b_save = QPushButton("Plot"), QPushButton("Save")
        b_plot.clicked.connect(self.plot)
        b_save.clicked.connect(self.save)
        self.plotw = PlotWidget()

        top = QWidget()
        h = QHBoxLayout(top)
        h.setContentsMargins(0, 0, 0, 0)
        lv = QVBoxLayout()
        lv.setSpacing(3)
        lv.addWidget(self.chk_eval)
        lv.addWidget(self.list, 1)
        lv.addWidget(self.lbl_warn)
        h.addLayout(lv, 3)
        v = QVBoxLayout()
        for b in (b_all, b_none, *extra_buttons):
            v.addWidget(b)
        v.addStretch(1)
        h.addLayout(v)
        h.addWidget(self.tabs, 2, Qt.AlignTop)
        bv = QVBoxLayout()
        for b in (b_plot, b_save):
            b.setMinimumHeight(32)
            bv.addWidget(b)
        bv.addStretch(1)
        h.addLayout(bv)
        split = QSplitter(Qt.Vertical)     # drag the handle to make the list larger
        split.addWidget(top)
        split.addWidget(self.plotw)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 600])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    @property
    def figure(self):
        return self.plotw.figure

    # ------------------------------------------------------------ evaluated data
    def connect_db(self, db, key: Callable | None = None):
        """``db``: SaveToDB of the tab. ``key(data) -> (raw file, label)`` of a list item: marks the
        measurements that are saved."""
        from .evaluated_cmp import EvaluatedSource
        self.evaluated = EvaluatedSource(self, db)
        self.tabs.insertTab(0, self.evaluated.page, "Evaluated data")
        db.marks.hooks.append(self._saved_changed)
        if key is not None:
            db.marks.add(self.list, lambda _row, data, _text: None if self.use_saved() or data is None
                         else key(data))
        self.chk_eval.setVisible(True)
        if self.evaluated_only:
            self.chk_eval.setChecked(True)
            self.chk_eval.setEnabled(False)
        else:
            self._mode_changed()

    def use_saved(self) -> bool:
        return self.evaluated is not None and self.chk_eval.isChecked()

    def _mode_changed(self, *_):
        if self.evaluated is None:
            return
        on = self.use_saved()
        self.tabs.setTabVisible(self.tabs.indexOf(self.evaluated.page), on)
        if self._data_page is not None:
            self.tabs.setTabVisible(self.tabs.indexOf(self._data_page), not on)
        page = self.evaluated.page if on else self._data_page
        self.tabs.setCurrentIndex(self.tabs.indexOf(page) if page is not None else 1)
        if on:                      # files of several samples are compared: name them
            a = self.controls.act_leg["sample"]
            a.blockSignals(True)
            a.setChecked(True)
            a.blockSignals(False)
        self.last = None
        self._warn([])
        if not on:
            self._fill([dict(key=k, text=t) for k, t in self._live])
        elif self.isVisible():
            self._list_saved()
        else:                       # listed when the tab is shown (hook of the marks)
            self._fill([])
        self.replot()

    def _saved_changed(self):
        if self.use_saved():
            self.refresh_saved()

    def refresh_saved(self):
        """Lists the saved evaluations again (saved, loaded or removed files, other choice)."""
        old = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())], self.selected()
        self._list_saved()
        if old != ([self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())], self.selected()):
            self.replot()

    def _list_saved(self):
        try:
            items = self.evaluated.items()
        except Exception as exc:
            self.log(f"  Comparison: the saved evaluations cannot be read ({exc})")
            return
        self._fill(items)

    def _warn(self, notes: list):
        text = "\n".join(notes)
        self.lbl_warn.setVisible(bool(text))
        self.lbl_warn.setStyleSheet("color: #b35c00;")
        self.lbl_warn.setText("⚠ " + (text if len(text) < 260 else text[:257] + "…") if text else "")
        self.lbl_warn.setToolTip(text)
        if text and text != self._warned:
            for n in notes:
                self.log(f"  WARNING: {n}")
        self._warned = text

    # ------------------------------------------------------------ list
    def set_items(self, items):
        """items: (key, text); keeps the selection; new items are selected."""
        self._live = [(k, t) for k, t in items]
        if self.use_saved():
            self.refresh_saved()
        else:
            self._fill([dict(key=k, text=t) for k, t in self._live])

    def _fill(self, items):
        mode = self.use_saved()
        self._sel[self._shown] = ({self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())},
                                  set(self.selected()))
        self._shown = mode
        old, keep = self._sel.get(mode, (set(), set()))
        self.list.blockSignals(True)
        self.list.clear()
        for d in items:
            it = QListWidgetItem(d["text"])
            it.setData(Qt.UserRole, d["key"])
            if d.get("tip"):
                it.setToolTip(d["tip"])
            self.list.addItem(it)
            if not d.get("enabled", True):
                it.setFlags(Qt.NoItemFlags)
                continue
            it.setSelected(d["key"] in keep or (d["key"] not in old and d.get("select", True)))
        self.list.blockSignals(False)

    def selected(self) -> list:
        return [it.data(Qt.UserRole) for it in self.list.selectedItems()]

    def replot(self, *_):
        if not self.selected():
            return
        if not self.isVisible():          # hidden sub-tab: redraw when it is shown again
            self._dirty = True
            return
        self.plot(quiet=True)

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._dirty or (self.last is None and self.selected()):   # first visit: draw without 'Plot'
            self._dirty = False
            QTimer.singleShot(0, self.replot)

    def plot(self, quiet=False):
        keys = self.selected()
        if not keys:
            if not quiet:
                show_error(self, "Comparison", ValueError("Mark curves in the list."))
            return
        try:
            build = self.evaluated.build if self.use_saved() else self.build
            spec = build(keys, self.controls.param(), self.controls.right_signal())
        except ValueError as exc:
            if not quiet:
                show_error(self, "Comparison", exc)
            else:
                self.log(f"  Comparison: {exc}")
            return
        for sk in spec.get("skipped", []):
            self.log(f"  WARNING: skipped – {sk}")
        notes = list(spec.get("notes", []))
        if not self.use_saved():
            from evalprog.db.evaluated import Processing
            proc = Processing()
            for c in spec["curves"]:
                if c.get("steps") is not None:
                    proc.add(c.get("name", ""), c["steps"])
            notes += [w for w in (proc.warning(),) if w]
        self._warn(notes)
        dep = self._dep(spec)
        kw = dict(dep=dep, param_label=self.controls.param_label(spec.get("param_units")), style=self.controls.style(),
                  offset=self.controls.offset(), right=spec.get("right"), title=spec.get("title", ""),
                  xlog=spec.get("xlog", False), ylog=spec.get("ylog", False),
                  deriv_label=spec.get("deriv_label"), marks=spec.get("marks"),
                  errorbars=spec.get("errorbars", False), zero_lines=spec.get("zero_lines", False))
        from evalprog.core.export import MPL_LOCK
        with MPL_LOCK:
            ps.plot_curves(self.figure, spec["curves"], spec["xlabel"], spec["ylabel"], **kw)
        self.plotw.draw()
        self.last = {"spec": spec, "kw": kw}
        if not quiet:
            self.log(f"Comparison: {len(spec['curves'])} curve(s), {spec['ylabel']}, "
                     f"colour = {self.controls.param_label(spec.get('param_units'))}")

    def _dep(self, spec) -> dict | None:
        """Right plot: value of every curve (at x0 / max / min) against its colour parameter."""
        if not self.chk_dep.isChecked() or self.controls.param() == "idx":
            return None
        mode = ps.DEP_MODES[self.cb_dep_mode.currentText()]
        x, y = ps.dep_values(spec["curves"], mode, self.sp_dep_x0.value())
        if x.size == 0:
            self.log("  Values vs. parameter: no curve has a parameter value / covers x0.")
            return None
        pl = self.controls.param_label(spec.get("param_units"))
        what = {"at": f"value at x0 = {self.sp_dep_x0.value():g}", "max": "maximum", "min": "minimum",
                "xmax": "x of maximum", "xmin": "x of minimum"}[mode]
        dep = {"x": x, "y": y, "xlabel": pl, "ylabel": spec["ylabel"] if mode in ("at", "max", "min")
               else spec["xlabel"], "title": what, "xlog": self.chk_dep_log.isChecked(),
               "ylog": self.chk_dep_log.isChecked() and bool((y > 0).all())}
        kind = self.cb_dep_fit.currentText()
        if kind != "none" and x.size >= 2:
            try:
                if kind.startswith("power"):
                    ok = (x > 0) & (y > 0)
                    n, ln_a = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
                    xx = np.geomspace(x[ok].min(), x[ok].max(), 100)
                    dep["fit"] = {"x": xx, "y": np.exp(ln_a) * xx ** n, "label": f"y ∝ x^{n:.3g}"}
                    self.log(f"  power law: exponent {n:.4g}")
                else:
                    deg = {"linear": 1, "quadratic": 2, "cubic": 3}[kind]
                    if x.size > deg:
                        co = np.polyfit(x, y, deg)
                        xx = np.linspace(x.min(), x.max(), 200)
                        dep["fit"] = {"x": xx, "y": np.polyval(co, xx), "label": f"{kind}: " + ", ".join(
                            f"{c:.4g}" for c in co)}
                        self.log(f"  {kind} fit (highest power first): " + ", ".join(f"{c:.5g}" for c in co))
            except (ValueError, np.linalg.LinAlgError) as exc:
                self.log(f"  fit failed: {exc}")
        return dep

    def save(self):
        """Curves as Origin CSV to <data>/output, figure to output/figures/comparison (as R(H))."""
        if self.last is None:
            show_error(self, "Comparison", ValueError("Plot first."))
            return
        from evalprog.core import harmonics as hh
        spec, kw = self.last["spec"], self.last["kw"]
        path = spec.get("path")
        if path is None:
            show_error(self, "Comparison", ValueError("No data file known for the output folder."))
            return
        xname, xunit, yname, yunit = spec.get("columns", (spec["xlabel"], "", spec["ylabel"], ""))
        base = f"{hh.safe_name(self.name)}_{hh.stamp()}"
        meta = {"Content": f"{self.name}: {spec['ylabel']}", "Evaluated": hh.now(),
                "Colour by": self.controls.param_label(spec.get("param_units")),
                "Curves": "; ".join(c.get("name", "") for c in spec["curves"])}
        if any(c.get("steps") for c in spec["curves"]):
            from evalprog.db.evaluated import steps_text
            meta["Data"] = "evaluated data saved in the database" if self.use_saved() else "current settings"
            meta["Analysis steps"] = "; ".join(f"{c.get('name', '')}: "
                                               f"{steps_text((c.get('steps') or []) + (c.get('analysis') or [])) or 'none'}"
                                               for c in spec["curves"])
        try:
            csv = hh.out_dir(Path(path)) / f"{base}_curves.csv"
            hh.write_origin(csv, meta, ps.curves_table(spec["curves"], xname, xunit, yname, yunit))
            png = hh.img_dir(Path(path), "comparison") / f"{base}.png"
            hh.save_figure(png, self.dpi(), ps.plot_curves, spec["curves"], spec["xlabel"], spec["ylabel"], **kw)
        except Exception as exc:
            show_error(self, "Comparison", exc)
            return
        self.log(f"Comparison saved: output/{csv.name}, figure output/figures/comparison/{png.name}")


def evaluated_comparison(log, dpi, name: str, params: dict | None = None) -> ComparisonPanel:
    """'Comparison' sub-tab of a tab that compares only saved evaluations (connected to its
    database bar by :func:`analysis_layout`)."""
    def build(*_):
        raise ValueError("Only saved evaluations can be compared here.")
    return ComparisonPanel(build, log, dpi, params=params or {}, default_param="idx", name=name,
                           legend_checked=("file", "sample"), evaluated_only=True)


# ------------------------------------------------------------------ settings memory
REMEMBERED: dict[str, dict] = {}     # settings group -> widgets (used by gui/workflow.py presets)


def widget_value(w):
    if isinstance(w, (QCheckBox, QRadioButton)):
        return w.isChecked()
    if isinstance(w, (QDoubleSpinBox, QSpinBox)):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QLineEdit):
        return w.text()
    return None


def set_widget_value(w, v) -> bool:
    """Set a remembered widget from a stored value; False if the value does not fit."""
    try:
        if isinstance(w, QCheckBox):
            w.setChecked(v is True or str(v).lower() == "true")
        elif isinstance(w, QRadioButton):
            if v is True or str(v).lower() == "true":     # False: the other button of the group is set
                w.setChecked(True)
        elif isinstance(w, QDoubleSpinBox):
            w.setValue(float(v))
        elif isinstance(w, QSpinBox):
            w.setValue(int(float(v)))
        elif isinstance(w, QComboBox):
            i = w.findText(str(v))
            if i < 0:
                return False
            w.setCurrentIndex(i)
        elif isinstance(w, QLineEdit):
            w.setText(str(v))
        else:
            return False
    except (TypeError, ValueError):
        return False
    return True


def remember(name: str, widgets: dict):
    """Restore the values of ``widgets`` (key -> widget) from the settings group ``name`` and
    store them again whenever one changes (as R(H) remembers L, w, t, ...)."""
    REMEMBERED[name] = widgets
    s = settings()
    s.beginGroup(name)
    try:
        for k, w in widgets.items():
            v = s.value(k)
            if v is None:
                continue
            if isinstance(w, QCheckBox):
                w.setChecked(str(v).lower() == "true")
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(v))
            elif isinstance(w, QSpinBox):
                w.setValue(int(float(v)))
            elif isinstance(w, QComboBox):
                i = w.findText(str(v))
                if i >= 0:
                    w.setCurrentIndex(i)
            elif isinstance(w, QLineEdit):
                w.setText(str(v))
    except (TypeError, ValueError):
        pass
    s.endGroup()

    def store(*_, k=None, w=None):
        st = settings()
        st.beginGroup(name)
        if isinstance(w, QCheckBox):
            st.setValue(k, "true" if w.isChecked() else "false")
        elif isinstance(w, (QDoubleSpinBox, QSpinBox)):
            st.setValue(k, w.value())
        elif isinstance(w, QComboBox):
            st.setValue(k, w.currentText())
        elif isinstance(w, QLineEdit):
            st.setValue(k, w.text())
        st.endGroup()

    for k, w in widgets.items():
        cb = (lambda *_a, k=k, w=w: store(k=k, w=w))
        if isinstance(w, QCheckBox):
            w.toggled.connect(cb)
        elif isinstance(w, (QDoubleSpinBox, QSpinBox)):
            w.valueChanged.connect(cb)
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(cb)
        elif isinstance(w, QLineEdit):
            w.editingFinished.connect(cb)


# ------------------------------------------------------------------ debouncing
def debounced(owner, slot, ms=250):
    """Callable for ``signal.connect``: ``slot()`` runs once, ``ms`` after the *last* call.

    Scrolling a spin box or typing "125" otherwise recomputes and redraws for every
    intermediate value and the window lags behind. ``flush_debounced(owner)`` runs a
    pending call at once (before exports, in tests)."""
    timer = QTimer(owner)
    timer.setSingleShot(True)
    timer.setInterval(ms)
    timer.timeout.connect(lambda: slot())

    def trigger(*_):
        timer.start()

    owner.__dict__.setdefault("_debounce_timers", []).append((timer, slot))
    return trigger


def flush_debounced(owner):
    """Run every pending debounced call of ``owner`` now."""
    for timer, slot in owner.__dict__.get("_debounce_timers", []):
        if timer.isActive():
            timer.stop()
            slot()


# ------------------------------------------------------------------ background jobs
class _Job(QObject):
    done = Signal(object, object)           # result, exception

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        import time
        from .stallwatch import perf_log
        t0 = time.perf_counter()
        name = getattr(self.fn, "__qualname__", "job")
        try:
            result = self.fn()
        except Exception as exc:            # reported in the GUI thread
            perf_log(f"background {name}: {time.perf_counter() - t0:.2f} s (error: {exc})")
            self.done.emit(None, exc)
            return
        perf_log(f"background {name}: {time.perf_counter() - t0:.2f} s")
        self.done.emit(result, None)


class _Receiver(QObject):
    """Lives in the GUI thread: the queued signal of the job runs its slot there (a plain
    function connected to the signal would run in the worker thread and crash matplotlib / Qt)."""

    def __init__(self, owner, finish):
        super().__init__(owner)
        self._finish = finish

    @Slot(object, object)
    def receive(self, result, exc):
        self._finish(result, exc)


_THREADS: set = set()                # running threads of run_async / LatestRunner


def finish_jobs(timeout_s: float = 10.0) -> bool:
    """Program end: wait for the running background jobs; False if one takes longer
    (a QThread that is destroyed while it runs ends the program with a crash message)."""
    import time
    end = time.monotonic() + timeout_s
    ok = True
    for th in list(_THREADS):
        th.quit()
        ok = th.wait(max(1, int(1000 * (end - time.monotonic())))) and ok
    return ok


def run_async(owner, fn, on_done, buttons=(), busy_cursor=True):
    """Run ``fn()`` in a background thread so that the window stays responsive.

    ``fn`` must only touch plain data (read all widgets *before* the call); ``on_done(result)``
    runs in the GUI thread; errors are shown with show_error.
    ``buttons`` are disabled while the job runs, a second job of the same ``fn.__name__`` is refused.
    ``busy_cursor=False``: for jobs that the user did not start."""
    from .widgets import show_error
    jobs = owner.__dict__.setdefault("_async_jobs", {})
    key = getattr(fn, "__name__", "job")
    if key in jobs:
        return False
    thread, job = QThread(owner), _Job(fn)
    job.moveToThread(thread)
    for b in buttons:
        b.setEnabled(False)

    def finish(result, exc):
        thread.quit()
        thread.wait()
        _THREADS.discard(thread)
        jobs.pop(key, None)
        for b in buttons:
            b.setEnabled(True)
        if busy_cursor:
            QApplication.restoreOverrideCursor()
        if exc is not None:
            show_error(owner, "Calculation", exc)
        else:
            on_done(result)

    recv = _Receiver(owner, finish)
    jobs[key] = (thread, job, recv)
    job.done.connect(recv.receive, Qt.QueuedConnection)
    thread.started.connect(job.run)
    if busy_cursor:
        QApplication.setOverrideCursor(Qt.BusyCursor)
    _THREADS.add(thread)
    thread.start()
    return True


def run_waiting(owner, fn):
    """``fn()`` in a background thread, its result (or exception) here: for a step that the code after
    it needs, such as reading an entry from elabFTW. The window is drawn and the other tabs work
    meanwhile; ``owner`` is locked. ``fn`` must not touch widgets or the database of the window."""
    from concurrent.futures import ThreadPoolExecutor
    if QApplication.instance() is None:
        return fn()
    loop, was = QEventLoop(), owner.isEnabled()
    timer = QTimer()
    timer.setInterval(20)
    QApplication.setOverrideCursor(Qt.BusyCursor)
    owner.setEnabled(False)
    pool = ThreadPoolExecutor(1, thread_name_prefix="waiting")
    try:
        job = pool.submit(fn)
        timer.timeout.connect(lambda: job.done() and loop.quit())
        timer.start()
        if not job.done():
            loop.exec()
        return job.result()
    finally:
        timer.stop()
        pool.shutdown(wait=False)
        owner.setEnabled(was)
        QApplication.restoreOverrideCursor()


class LatestRunner(QObject):
    """Debounced background evaluation that always ends with the *newest* settings.

    ``request(delay_ms)`` (re)starts a single-shot timer; when it fires, ``make_job()`` runs
    in the GUI thread, reads the widgets and returns ``(fn, on_done)`` (or None to skip).
    ``fn()`` runs in a background thread (plain data only), ``on_done(result)`` in the GUI
    thread. While a job is running, new requests are queued (only the newest is kept);
    the result of a job that has been superseded meanwhile is discarded, so slider
    changes never pile up and never freeze the window. ``busy(bool)`` signals start / end."""

    busy = Signal(bool)

    def __init__(self, owner, make_job, delay_ms=300, title="Calculation"):
        super().__init__(owner)
        self.owner, self.make_job, self.delay_ms, self.title = owner, make_job, delay_ms, title
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)
        self._running = None            # (thread, job, receiver)
        self._pending = False
        self._gen = 0

    def request(self, delay_ms=None):
        """Evaluate soon (debounced); a running job is superseded."""
        self._gen += 1
        self._timer.start(self.delay_ms if delay_ms is None else max(0, int(delay_ms)))

    def is_idle(self) -> bool:
        return self._running is None and not self._timer.isActive() and not self._pending

    def wait(self, timeout=60.0) -> bool:
        """Process events until idle (tests, export of up-to-date figures)."""
        import time
        t0 = time.time()
        while not self.is_idle() and time.time() - t0 < timeout:
            if self._timer.isActive() and self._running is None:
                self._timer.stop()
                self._start()
            QApplication.processEvents()
            time.sleep(0.005)
        return self.is_idle()

    def _start(self):
        if self._running is not None:
            self._pending = True
            return
        self._pending = False
        try:
            spec = self.make_job()
        except Exception as exc:
            show_error(self.owner, self.title, exc)
            return
        if spec is None:
            return
        fn, on_done = spec
        gen = self._gen
        thread, job = QThread(self), _Job(fn)
        job.moveToThread(thread)

        def finish(result, exc):
            thread.quit()
            thread.wait()
            _THREADS.discard(thread)
            self._running = None
            stale = self._pending or gen != self._gen
            if not stale:
                if exc is not None:
                    show_error(self.owner, self.title, exc)
                else:
                    try:
                        on_done(result)
                    except Exception as e:
                        show_error(self.owner, self.title, e)
            if self._pending or (gen != self._gen and not self._timer.isActive()):
                self._start()
            else:
                self.busy.emit(False)

        recv = _Receiver(self, finish)
        self._running = (thread, job, recv)
        job.done.connect(recv.receive, Qt.QueuedConnection)
        thread.started.connect(job.run)
        _THREADS.add(thread)
        self.busy.emit(True)
        thread.start()
