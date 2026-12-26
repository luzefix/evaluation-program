"""R(H) / higher-harmonics tab (Hall, MR, 1f/2f/3f lock-in data)."""

from __future__ import annotations

import os
from dataclasses import replace
import subprocess
import sys
import traceback
import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QStackedWidget,
                               QLineEdit, QPushButton, QRadioButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from evalprog.core import harmonics as hh

from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import PlotFontsDialog, evaluated_comparison, form, legend_menu, pair
from .db_widgets import SaveToDB, _fkey, file_date
from . import analyzed as an
from .hall_fit_panel import the_tuple
from .induction_page import InductionPage
from .rh_page import RHPage
from .widgets import (PlotWidget, nothing_left, combo, fold_group, hbox, info_label, ispin, open_files, scroll_panel,
                      settings, show_error, spin)


def _pick(mapping: dict, label: str, default: str) -> str:
    return next((k for k, v in mapping.items() if v == label), default)


# layout helpers shared with the other tabs (gui/common.py)
_form, _pair = form, pair


def _err(e) -> float | None:
    return float(e) if np.isfinite(e) and e > 0 else None


def _standard_numbers(r, up, B, have: set) -> list:
    """Key numbers of a field sweep without any fit: MR = (R(B_max) − R(0)) / R(0) and R(0) of the
    first harmonic (longitudinal sweeps); Hall sweeps: slope of the antisymmetric part at
    |B| >= B_max/2 next to a constant anomalous part, R0·B + A·sgn(B), like the Hall fit
    (dRxy/dB for a resistance, drhoxy/dB for a resistivity)."""
    cols = [c for c in r.value_cols if hh.harmonic_of(c) == 1] or list(r.value_cols)
    if not cols or B.size < 5:
        return []
    pref = [c for c in cols if hh.short_name(c).lower().startswith(("rez", "re ", "re_", "x", "r "))]
    col = (pref or cols)[0]
    name = hh.short_name(col)
    out = []
    try:
        absb = np.abs(B)
        if str(r.geometry).lower() == "xy":
            if "dRxy/dB" not in have:
                y = up[f"{col}_antisym"].to_numpy(float)
                ok = np.isfinite(B) & np.isfinite(y)
                ok &= absb >= 0.5 * np.nanmax(absb)
                if ok.sum() >= 5 and (B[ok] > 0).any() and (B[ok] < 0).any():
                    X = np.column_stack([B[ok], np.sign(B[ok])])
                    slope, e = (float(x[0]) for x in hh.lstsq_errors(X, y[ok]))
                    out.append(Result("drhoxy/dB" if "cm" in str(r.unit) else "dRxy/dB", slope, _err(e),
                                      f"{r.unit}/T", name))
        else:
            y = up[f"{col}_sym"].to_numpy(float)
            ok = np.isfinite(B) & np.isfinite(y)
            B_, y_ = absb[ok], y[ok]
            if B_.size >= 5:
                m0, m1 = B_ <= B_.min() + 1e-3 * max(B_.max(), 1e-9), B_ >= 0.98 * B_.max()
                r0, rmax = float(np.mean(y_[m0])), float(np.mean(y_[m1]))
                # scatter of the points around their neighbours (a smooth curve drops out)
                half = y[ok][B[ok] >= 0]
                noise = float(np.std(np.diff(half, 2)) / np.sqrt(6)) if half.size >= 8 else np.nan
                e0, e1 = noise / np.sqrt(m0.sum()), noise / np.sqrt(m1.sum())
                out.append(Result("R(0)", r0, _err(e0), r.unit, name))
                if r0:
                    out.append(Result("MR", (rmax - r0) / abs(r0) * 100.0,
                                      _err(100.0 * np.hypot(e1, e0 * rmax / r0) / abs(r0)), "%",
                                      f"{name}, {B_.max():.3g} T"))
    except Exception:
        return []
    return out


def _legend_menu(button, on_change, fields=None):
    """Checkable menu 'Legend text' on a QToolButton. Returns (actions per field, action 'common')."""
    return legend_menu(button, on_change, fields or hh.LEGEND_FIELDS)


class HarmonicsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.files: list[Path] = []
        self.sweeps: dict[str, hh.FileResult] = {}
        self.rts: dict[str, hh.RTCurve] = {}
        self.rphis: dict[str, hh.RPhiCurve] = {}
        self._last_phi = None
        self.settings_used: hh.Settings | None = None
        self._last_cmp = None
        self.ask_zi_scan = True     # lock-in program files: quick scan dialog on adding (False: tests)
        self.zi_geo: dict[Path, dict] = {}              # lock-in program files: {serial: xx|xy|skip}
        self.file_t: dict[str, float] = {}              # file -> thickness (nm) written in it
        self.orient: dict[Path, hh.Orientation] = {}    # crystal orientation per measurement file
        self._orient_dirty: set[str] = set()             # evaluated sweeps whose CSV needs the new orientation
        self._orient_timer = QTimer(self)
        self._orient_timer.setSingleShot(True)
        self._orient_timer.setInterval(800)              # write once typing has stopped
        self._orient_timer.timeout.connect(self._write_orient_files)
        self._build()

    # ================================================================ UI
    def _build(self):
        panel, lay = scroll_panel(360)

        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMinimumHeight(130)
        b_add, b_rem, b_clr = QPushButton("Add …"), QPushButton("Remove"), QPushButton("Clear")
        b_add.clicked.connect(self.on_add)
        b_rem.clicked.connect(self.on_remove)
        b_clr.clicked.connect(self.on_clear)
        g = fold_group("1  Measurement files", [self.file_list, hbox(b_add, b_rem, b_clr),
                                           info_label("Field sweeps and R(T) curves are detected automatically.")])
        lay.addWidget(g)
        self.ana_list = QListWidget()
        self.ana_list.setMinimumHeight(90)
        self.ana_list.setToolTip("Measurements whose phase was applied (Induction / MR & Phase page). The analysed "
                                 "file is in the folder 'analyzed' next to the raw data. ⚠ = a later step was made "
                                 "with an older phase.")
        self._ana_timer = QTimer(self)               # a click gives up to two signals: handled once
        self._ana_timer.setSingleShot(True)
        self._ana_timer.setInterval(0)
        self._ana_timer.timeout.connect(self._on_ana_selected)
        self.ana_list.currentItemChanged.connect(lambda *_: self._ana_timer.start())
        self.ana_list.itemClicked.connect(lambda *_: self._ana_timer.start())     # also the item that is current already
        self.ana_list.itemDoubleClicked.connect(self._on_ana_open)
        lay.addWidget(fold_group("1b  Analyzed files", [self.ana_list, info_label(
            "Only measurements with an applied phase. Click: show it with its φ and fits. Double-click: go to its "
            "next step.")]))
        self.file_list.itemSelectionChanged.connect(self._on_files_selected)

        self.rb_xx = QRadioButton("longitudinal   ρxx = R·w·t / L")
        self.rb_xy = QRadioButton("Hall   ρxy = R·t")
        self.rb_xx.setChecked(True)
        self.sp_L = spin(0, 0, 1e6, 2, 10, " µm")
        self.sp_w = spin(0, 0, 1e6, 2, 10, " µm")
        self.sp_t = spin(0, 0, 1e6, 6, 0.001, " µm")
        for s_ in (self.sp_L, self.sp_w, self.sp_t):
            s_.setSpecialValueText("–")
        from .thickness import ThicknessField
        self.thick = ThicknessField(self, self.sp_t, nm_per_unit=1000.0)
        self.rb_hdr = QRadioButton("from header (I=)")
        self.rb_meas = QRadioButton("measured |Re I + i·Im I|")
        self.rb_hdr.setChecked(True)
        geo, cur = QButtonGroup(self), QButtonGroup(self)
        geo.addButton(self.rb_xx), geo.addButton(self.rb_xy)
        cur.addButton(self.rb_hdr), cur.addButton(self.rb_meas)
        self.cb_values = combo(["automatic (old LabVIEW files: Ω)", "voltage [V]",
                                "resistance [Ω] – do not divide by I"])
        self.cb_values.setToolTip("What the harmonic columns of the file contain. Old LabVIEW files already hold "
                                  "the resistance R = V / I: choose 'resistance' so that nothing is divided by "
                                  "the current again (the current of the header is still used where needed).")
        lay.addWidget(fold_group("2  Sample && contacts", [
            self.rb_xx, self.rb_xy, ("L (V contacts)", self.sp_L), ("w", self.sp_w), ("t", self.thick.row),
            self.thick.lbl, info_label("optional – for ρ, j, R_H and n"), QLabel("Current:"), self.rb_hdr, self.rb_meas,
            ("Values in file", self.cb_values)]))

        self.cb_out = combo(["V", "ρ [µΩ cm]"])
        self.sp_step = spin(50, 0.001, 1e5, 3, 10, " Oe")
        self.cb_method = combo(hh.METHODS.values())
        self.sp_minpts = ispin(20, 3, 100000)
        self.cb_restart = combo(hh.RESTART_MODES.values())
        self.chk_delay = QCheckBox("Correct filter delay")
        self.chk_delay.setChecked(True)
        self.chk_delay.setToolTip("Lock-in program files, continuous ramps: H and T are shifted by the "
                                  "filter delay n·τ of each demodulator, H_corr(t) = H(t − n·τ). "
                                  "Averaged steps (/steps) are never shifted. Check: down and up sweep "
                                  "should coincide outside hysteresis.")
        self.chk_plots = QCheckBox("save plots as PNG")
        self.chk_plots.setChecked(True)
        self.sp_dpi = ispin(200, 50, 1200)
        self.btn_run = QPushButton("▶  Run evaluation")
        self.btn_run.clicked.connect(self.on_run)
        self.progress = QProgressBar()
        b_out = QPushButton("Open output folder")
        b_out.clicked.connect(self.on_open_output)
        b_fonts = QPushButton("Font sizes …")
        b_fonts.setToolTip("Font sizes of axis labels, tick labels, legends and titles in all plots "
                           "(also in saved figures)")
        b_fonts.clicked.connect(lambda: PlotFontsDialog.open_dialog(self.window()))
        lay.addWidget(fold_group("3  Evaluation", [
            ("Output", self.cb_out), ("Field step", self.sp_step), ("Method", self.cb_method)]))
        lay.addWidget(fold_group("Advanced", [
            ("Min. points / sweep", self.sp_minpts), ("Restart in same file", self.cb_restart),
            self.chk_delay, hbox(self.chk_plots, "DPI", self.sp_dpi, b_fonts)], open_=False))
        left = QWidget()                      # run button stays visible below the scrolling controls
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(panel, 1)
        lv.addWidget(self.btn_run)
        lv.addWidget(self.progress)
        lv.addWidget(b_out)
        self.db = SaveToDB("R(H)", self.db_record, self, figure=self._current_figure, title=self.series_title,
                           kind=self._export_kind, extra_techniques=("R(T)", "R(φ)"))
        self.db.sample_hooks.append(self.thick.set_sample)
        self.db.sample_hooks.append(self._file_thickness)
        self.db.btn.setText("Save all evaluated curves to database")

        right = QSplitter(Qt.Vertical)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_preview(), "Preview")
        self.tabs.addTab(self._build_rt(), "R(T)")
        self.tabs.addTab(self._build_rphi(), "R(φ)")
        self.tabs.addTab(self._build_heating(), "Heating (3f)")
        self.tabs.addTab(self._build_hall(), "Hall")
        self.records = an.Records()                 # applied steps (analysed files of the Induction workflow)
        self.rh_page = RHPage(self)
        self.ind_page = InductionPage(self)
        self.mr_fit = self.rh_page.mr_fit
        self.hall_fit, self.induction = self.ind_page.hall_fit, self.ind_page.induction
        for title, w in self.rh_page.wrappers + self.ind_page.wrappers:      # one tab bar: no second row of sub-tabs
            self.tabs.addTab(w, title)
        # R(H) view: the optional phase comes right after Preview, before Hall and MR
        self.tabs.tabBar().moveTab(self.tabs.indexOf(self.rh_page.wrappers[1][1]), 1)
        self.tabs.currentChanged.connect(lambda *_: (self.ind_page.on_tab_changed(), self.rh_page.on_tab_changed()))
        self.tabs.addTab(self._compare_page(), "Comparison")
        self.tabs.addTab(self._build_orientation(), "Orientation")
        self._build_continue_menu()
        right.addWidget(self.tabs)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        right.addWidget(self.log_box)
        right.setSizes([800, 60])

        main = QVBoxLayout(self)
        main.setContentsMargins(8, 6, 8, 6)
        body = QHBoxLayout()
        body.addWidget(left)
        body.addWidget(right, 1)
        main.addLayout(body, 1)
        main.addWidget(self.db.to_bar())        # same 'Database & lab book' bar as the other tabs
        self._load_config()
        self._register_marks()

    def _register_marks(self):
        """Marks of saved evaluations in all lists of measurements."""
        add = self.db.marks.add

        def sweep(r):
            return (str(r.path), r.tag) if r is not None else None

        def curve(d):
            return lambda _r, k, _t: (str(d[k].path), d[k].label) if k in d else None
        add(self.file_list, lambda r, _k, _t: (self.files[r], None) if r < len(self.files) else None)
        for lw in (self.list_hall, self.list_cmp):
            add(lw, lambda _r, k, _t: sweep(self.sweeps.get(k)))
        add(self.list_rt, curve(self.rts))
        add(self.list_phi, curve(self.rphis))
        for cb in (self.cb_prev_file, self.cb_heat_file, self.rh_page.cb_sweep, self.ind_page.cb_sweep,
                   self.mr_fit.cb_xx, self.mr_fit.cb_xy, self.mr_fit.cb_hln):
            add(cb, lambda _r, _k, t: sweep(self._sweep_by_label(t)))

    # ---------------------------------------------------------- continue with the next method
    def _build_continue_menu(self):
        """Corner button 'Continue with …': carries the sweep of the current sub-tab to the next
        method (Hall → Hall fit, MR, Inductance, …). The evaluated sweeps are shared by all
        sub-tabs, so nothing is re-read from the raw file."""
        from PySide6.QtWidgets import QMenu, QToolButton
        self.btn_next = QToolButton()
        self.btn_next.setText("Continue with ▾")
        self.btn_next.setToolTip("Open the sweep of this page in the next evaluation method")
        self.btn_next.setPopupMode(QToolButton.InstantPopup)
        self._next_menu = QMenu(self.btn_next)
        self.btn_next.setMenu(self._next_menu)
        self._next_menu.aboutToShow.connect(self._fill_next_menu)
        self.tabs.setCornerWidget(self.btn_next, Qt.TopRightCorner)

    def _fill_next_menu(self):
        m = self._next_menu
        m.clear()
        cur = self.tabs.currentWidget()
        names = [t for t, w in self.rh_page.wrappers + self.ind_page.wrappers if w is not cur] + ["Comparison"]
        for t in names:
            w = next((self.tabs.widget(i) for i in range(self.tabs.count()) if self.tabs.tabText(i) == t), None)
            if w is not None and w is not cur:
                m.addAction(t, lambda w=w: self.continue_with(w))

    def current_sweep_label(self) -> str | None:
        """Sweep the current sub-tab works on (None if it has no single one)."""
        cur = self.tabs.currentWidget()
        if cur in self.rh_page.widgets():
            return self.rh_page.current_sweep_label()
        if cur in self.ind_page.widgets():
            return self.ind_page.current_sweep_label()
        if cur is self.tabs.widget(0) and self.cb_prev_file.currentText():
            return self.cb_prev_file.currentText()
        sel = self._selected_left()
        return sel[0].label if sel else None

    def continue_with(self, target):
        """Show ``target`` with the current sweep preselected."""
        label = self.current_sweep_label()
        res = self._sweep_by_label(label) if label else None
        if res is not None:
            self.select_sweeps([res])
        self.tabs.setCurrentWidget(target)
        self.log(f"→ {self.tabs.tabText(self.tabs.indexOf(target))}" + (f": sweep {label}" if label else ""))

    def _tab(self, controls, plot):
        w = QWidget()
        v = QVBoxLayout(w)
        for c in controls:
            v.addWidget(c)
        v.addWidget(plot, 1)
        return w

    def _build_preview(self):
        self.cb_prev_file = combo([])
        self.cb_prev_col = combo([])
        self.rb_sym = QRadioButton("Sym / antisym")
        self.rb_raw = QRadioButton("Raw data")
        self.rb_rh = QRadioButton("R(H) up/down")
        self.cb_quant = combo(["X", "Y", "R", "theta"])
        self.cb_harm = combo(["1st", "2nd", "3rd", "all"])
        self.cb_data = combo(["continuous", "steps", "steps over continuous"])
        self.cb_data.currentIndexChanged.connect(self._update_preview)
        self.chk_err = QCheckBox("Error bars (steps)")
        self.chk_err.toggled.connect(self._update_preview)
        self.cb_quant.currentIndexChanged.connect(self._update_preview)
        self.cb_harm.currentIndexChanged.connect(self._update_preview)
        self.rb_rh.toggled.connect(self._update_preview)
        self.cb_prev_file.currentIndexChanged.connect(self._on_prev_file)
        self.cb_prev_col.currentIndexChanged.connect(self._update_preview)
        self.rb_sym.toggled.connect(self._update_preview)
        self.plot_prev = PlotWidget()
        self.rb_rh.setChecked(True)      # after plot_prev exists (the toggle redraws the preview)
        return self._tab([hbox("Signal", self.cb_prev_col, self.rb_sym, self.rb_raw, self.rb_rh),     # the measurement
                          hbox("Quantity", self.cb_quant, "Harmonic", self.cb_harm, "Data", self.cb_data,   # is chosen
                               self.chk_err)], self.plot_prev)                                              # in the left column

    def _build_rt(self):
        """R(T) curves compared like the R(H) comparison: any harmonic, colour by a parameter,
        right y-axis, legend options, smoothed derivative below."""
        from PySide6.QtWidgets import QToolButton
        self.list_rt = QListWidget()
        self.list_rt.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_rt.setMinimumHeight(140)
        b_all, b_none = QPushButton("All"), QPushButton("None")
        b_rem, b_imp = QPushButton("Remove"), QPushButton("Import table …")
        b_all.clicked.connect(self.list_rt.selectAll)
        b_none.clicked.connect(self.list_rt.clearSelection)
        b_rem.clicked.connect(self.on_rt_remove)
        b_imp.clicked.connect(self.on_rt_import)
        b_imp.setToolTip("Two-column table T, R (only the 1st harmonic); columns below")
        self.sp_colT, self.sp_colR = ispin(1, 1, 100), ispin(2, 1, 100)

        rt_sig = [hh.RE1] + [c for c in hh.VOLTAGE_COLS if c != hh.RE1]
        self.cb_rt_sig = combo(rt_sig, hh.RE1)
        self.cb_rt_q = combo(hh.QUANTITIES_RT.values(), hh.QUANTITIES_RT["R"])
        self.cb_rt_norm = combo(hh.RT_NORMS.values())
        self.sp_rt_n = spin(1, -10, 10, 2, 1)
        self.sp_rt_tref = spin(300, 0, 2000, 2, 1, " K")
        self.sp_rt_off = spin(0, -1e12, 1e12, 6, 0)
        self.cb_rt_sig2 = combo(["off"] + rt_sig)
        self.cb_rt_col2 = combo(hh.RIGHT_COLORS, "as left")
        self.chk_rt_col2_rev = QCheckBox("reversed")
        self.cb_rt_param = combo(hh.RT_PARAM_LABELS.values(), hh.RT_PARAM_LABELS["B"])
        self.cb_rt_cmap = combo(hh.COLORMAPS, "viridis")
        self.chk_rt_cmap_rev = QCheckBox("reversed")
        self.cb_rt_ls = combo(hh.LINESTYLES, "solid")
        self.sp_rt_lw = spin(1.3, 0.2, 10, 1, 0.1)
        self.chk_rt_raw = QCheckBox("measured points behind the smoothed curve")
        self.chk_rt_raw.setChecked(True)
        self.chk_rt_der = QCheckBox("derivative d/dT below")
        self.chk_rt_der.setChecked(True)
        self.sp_rt_win = spin(0.5, 0.001, 100, 3, 0.1, " K")
        self.sp_rt_win.setToolTip("Local polynomial fit ±window for the smoothed curve and d/dT")
        self.chk_rt_marks = QCheckBox("mark temperatures of the field sweeps")
        self.chk_rt_marks.setChecked(True)
        self.cb_rt_legend = combo(hh.LEGEND_POSITIONS, "auto")
        self.sp_rt_leg = spin(7, 3, 30, 1, 1)
        self.ed_rt_legnote = QLineEdit()
        self.ed_rt_legnote.setPlaceholderText("note, shown as title of the legend")
        self.btn_rt_legtxt = QToolButton()
        rt_fields = {k: ("field B" if k == "param" else v) for k, v in hh.LEGEND_FIELDS.items() if k not in ("T", "phi")}
        rt_fields["param"] = "colour parameter"
        self.act_rt_leg, self.act_rt_leg_common = _legend_menu(self.btn_rt_legtxt, self._replot_rt, rt_fields)
        self.cb_rt_norm.currentIndexChanged.connect(self._sync_rt_norm)
        self._sync_rt_norm()

        for w in (self.cb_rt_sig, self.cb_rt_q, self.cb_rt_norm, self.cb_rt_sig2, self.cb_rt_col2, self.cb_rt_param,
                  self.cb_rt_cmap, self.cb_rt_ls, self.cb_rt_legend):
            w.currentIndexChanged.connect(self._replot_rt)
        for w in (self.chk_rt_col2_rev, self.chk_rt_cmap_rev, self.chk_rt_raw, self.chk_rt_der, self.chk_rt_marks):
            w.toggled.connect(self._replot_rt)
        for w in (self.sp_rt_n, self.sp_rt_tref, self.sp_rt_off, self.sp_rt_lw, self.sp_rt_win, self.sp_rt_leg):
            w.editingFinished.connect(self._replot_rt)
        self.ed_rt_legnote.editingFinished.connect(self._replot_rt)

        b_plot, b_save = QPushButton("Plot"), QPushButton("Save")
        b_plot.clicked.connect(lambda: self.on_rt_plot(False))
        b_save.clicked.connect(lambda: self.on_rt_plot(True))
        self.plot_rt = PlotWidget()

        tabs = QTabWidget()
        tabs.addTab(_pair([("Signal", self.cb_rt_sig), ("Quantity", self.cb_rt_q)],
                          [("Normalisation", self.cb_rt_norm, "n =", self.sp_rt_n), ("T_ref", self.sp_rt_tref),
                           ("Offset per curve", self.sp_rt_off)]), "Data")
        tabs.addTab(_pair([("Signal", self.cb_rt_sig2)], [("Colour", self.cb_rt_col2, self.chk_rt_col2_rev)]),
                    "Right y-axis")
        tabs.addTab(_pair([("Colour by", self.cb_rt_param), ("Colour map", self.cb_rt_cmap, self.chk_rt_cmap_rev)],
                          [("Line", self.cb_rt_ls, "width", self.sp_rt_lw), ("", self.chk_rt_raw)]),
                    "Lines && colours")
        tabs.addTab(_pair([("Position", self.cb_rt_legend, "size", self.sp_rt_leg), ("Entries", self.btn_rt_legtxt)],
                          [("Note", self.ed_rt_legnote)]), "Legend")
        tabs.addTab(_pair([("", self.chk_rt_der), ("Smoothing ±", self.sp_rt_win)], [("", self.chk_rt_marks)]),
                    "Derivative && marks")
        tabs.setMaximumHeight(150)

        top = QWidget()
        h = QHBoxLayout(top)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.list_rt, 3)
        v = QVBoxLayout()
        for b in (b_all, b_none, b_rem, b_imp):
            v.addWidget(b)
        v.addWidget(hbox("col. T", self.sp_colT, "R [Ω]", self.sp_colR))
        v.addStretch(1)
        h.addLayout(v)
        h.addWidget(tabs, 2, Qt.AlignTop)
        bv = QVBoxLayout()
        for b in (b_plot, b_save):
            b.setMinimumHeight(32)
            bv.addWidget(b)
        bv.addStretch(1)
        h.addLayout(bv)
        split = QSplitter(Qt.Vertical)     # drag the handle to make the list larger
        split.addWidget(top)
        split.addWidget(self.plot_rt)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 600])
        self._last_rt = None
        return split

    def _sync_rt_norm(self, *_):
        norm = _pick(hh.RT_NORMS, self.cb_rt_norm.currentText(), "none")
        self.sp_rt_n.setEnabled(norm == "In")
        self.sp_rt_tref.setEnabled(norm in ("ref", "dref"))

    def _replot_rt(self, *_):
        if getattr(self, "_last_rt", None) and self.rts:
            self.on_rt_plot(False)

    def _build_rphi(self):
        """Angle scans R(φ): AMR / planar Hall effect from a Fourier fit."""
        self.list_phi = QListWidget()
        self.list_phi.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_phi.setMaximumHeight(110)
        self.cb_phi_sig = combo([hh.RE1] + [c for c in hh.VOLTAGE_COLS if c != hh.RE1], hh.RE1)
        self.cb_phi_q = combo(hh.QUANTITIES_RT.values(), hh.QUANTITIES_RT["R"])
        self.cb_phi_kind = combo(hh.RPHI_KINDS.values(), hh.RPHI_KINDS["AMR"])
        self.cb_phi_orders = combo(hh.RPHI_ORDERS.keys(), "2")
        self.cb_phi_orders.setToolTip("Harmonics of the angle in the fit: 2 = AMR/PHE, 1 = misalignment, 4 = higher order")
        self.sp_phi_bin = spin(2.0, 0, 90, 1, 0.5, " °")
        self.sp_phi_bin.setToolTip("Bin width for averaging and error bars (0 = no binning)")
        self.chk_phi_polar = QCheckBox("polar plot")
        self.txt_phi = QPlainTextEdit()
        self.txt_phi.setReadOnly(True)
        self.txt_phi.setMaximumHeight(120)
        b1, b2 = QPushButton("Fit && plot"), QPushButton("Fit && save")
        b1.clicked.connect(lambda: self.on_rphi(False))
        b2.clicked.connect(lambda: self.on_rphi(True))
        for w in (self.cb_phi_sig, self.cb_phi_q, self.cb_phi_kind, self.cb_phi_orders):
            w.currentIndexChanged.connect(lambda *_: self.on_rphi(False, quiet=True))
        self.chk_phi_polar.toggled.connect(lambda *_: self.on_rphi(False, quiet=True))
        self.sp_phi_bin.editingFinished.connect(lambda: self.on_rphi(False, quiet=True))
        self.plot_phi = PlotWidget()
        return self._tab([self.list_phi,
                          hbox("Signal", self.cb_phi_sig, "Quantity", self.cb_phi_q, "Channel", self.cb_phi_kind),
                          hbox("Fit orders", self.cb_phi_orders, "Bins", self.sp_phi_bin, self.chk_phi_polar, b1, b2),
                          self.txt_phi,
                          info_label("Angle scans (field and temperature constant, angle varies) are detected "
                                     "automatically. y(φ) = c₀ + Σ Aₙ cos(n(φ − φₙ)); AMR = 2·A₂ / c₀ "
                                     "(longitudinal channel), PHE amplitude = A₂ (transverse channel).")],
                         self.plot_phi)

    def _export_kind(self):
        """Lab book section of the export: only angle scans -> R(φ), only R(T) curves -> R(T),
        otherwise R(H) (stepwise if the bin-average method is chosen)."""
        if self.rphis and not self.sweeps and not self.rts:
            return "R(φ)"
        if self.rts and not self.sweeps and not self.rphis:
            return "R(T)"
        return "R(H) stepwise" if _pick(hh.METHODS, self.cb_method.currentText(), "interp") == "bin" else None

    def _rphi_selected(self) -> list:
        keys = [it.data(Qt.UserRole) for it in self.list_phi.selectedItems()] or list(self.rphis)
        return [self.rphis[k] for k in keys if k in self.rphis]

    def _rphi_fit(self, rp):
        col = self.cb_phi_sig.currentText()
        q = _pick(hh.QUANTITIES_RT, self.cb_phi_q.currentText(), "R")
        kind = _pick(hh.RPHI_KINDS, self.cb_phi_kind.currentText(), "AMR")
        orders = hh.RPHI_ORDERS[self.cb_phi_orders.currentText()]
        y, unit = hh.rphi_signal(rp, col, q)
        fit = hh.fit_rphi(rp.phi, y, orders)
        return col, q, kind, unit, fit

    def on_rphi(self, save=False, quiet=False):
        rps = self._rphi_selected()
        if not rps:
            if not quiet:
                show_error(self, "R(φ)", ValueError("No angle scans loaded yet."))
            return
        rp = rps[0]
        try:
            col, q, kind, unit, fit = self._rphi_fit(rp)
        except ValueError as e:
            if not quiet:
                show_error(self, "R(φ)", e)
            return
        bin_deg, polar = self.sp_phi_bin.value(), self.chk_phi_polar.isChecked()
        with hh.MPL_LOCK:
            hh.plot_rphi(self.plot_phi.figure, rp, col, q, fit, bin_deg, polar, rp.path.stem)
        self.plot_phi.draw()
        lines = [f"{k} = {hh.fmt(v, '.5g')} {u}".strip() for k, v, u in hh.rphi_results(fit, unit, kind)]
        self.txt_phi.setPlainText(f"{rp.label}   (R² = {fit['R2']:.4f}, {fit['n']} points)\n" + "\n".join(lines))
        self._last_phi = (rp, col, q, kind, fit)
        if save:
            try:
                path = hh.export_rphi(rp, col, q, fit, kind, bin_deg, polar, self.sp_dpi.value())
                self.log(f"R(φ) saved: {path.name} and CSV in output/")
            except Exception as e:
                show_error(self, "R(φ)", e)

    def _build_heating(self):
        self.cb_heat_file = combo([])
        self.cb_heat_rt = combo(["automatic"])
        self.sp_heat_win = spin(2.0, 0.01, 100, 2, 0.5, " K")
        b1, b2 = QPushButton("Calculate && save"), QPushButton("For all field sweeps")
        b1.clicked.connect(lambda: self.on_heating(False))
        b2.clicked.connect(lambda: self.on_heating(True))
        self.plot_heat = PlotWidget()
        return self._tab([hbox("Sweep", self.cb_heat_file, "R(T) curve", self.cb_heat_rt, "Fit window ±",
                               self.sp_heat_win, b1, b2),
                          info_label("ΔT₂ω = 2·|V₃f| / (I·|dR/dT|). 'automatic' picks an R(T) curve that covers T "
                                     "and has the same resistance (= same contacts), the same angle and the "
                                     "smallest field.")], self.plot_heat)

    def _build_hall(self):
        self.list_hall = QListWidget()      # not shown: the measurements are chosen in the left column
        self.cb_hall_sig = combo([c for c in hh.VOLTAGE_COLS if c not in hh.MAG_COLS], hh.ROT_R)
        self.cb_hall_model = combo(hh.HALL_MODELS.values())
        self.sp_hall_bmin = spin(5.0, 0, 100, 2, 0.5, " T")
        self.cb_hall_q = combo(hh.HALL_QUANT.values(), hh.HALL_QUANT["rho"])
        b1, b2 = QPushButton("Fit && subtract"), QPushButton("Remove fit")
        b1.clicked.connect(self.on_hall)
        b2.clicked.connect(self.on_hall_clear)
        self.plot_hall = PlotWidget()
        return self._tab([
                          hbox("Signal", self.cb_hall_sig, "Model", self.cb_hall_model, "Fit for |B| ≥",
                               self.sp_hall_bmin, "Quantity", self.cb_hall_q, b1, b2),
                          info_label("Fit to the antisymmetric part at high field; only R₀·B is subtracted "
                                     "(the anomalous saturation A stays in the signal).")], self.plot_hall)

    def _compare_page(self):
        """Comparison of the evaluated sweeps, or of the evaluations saved in the database."""
        self.cmp_saved = evaluated_comparison(self.log, self.sp_dpi.value, "rh_comparison",
                                              {k: v for k, v in hh.PARAM_LABELS.items() if k != "idx"})
        self.cmp_saved.connect_db(self.db)
        self.cmp_saved.chk_eval.setVisible(False)       # the tick box above switches
        self.chk_cmp_saved = QCheckBox("Use evaluated data (saved in the database)")
        self.chk_cmp_saved.setToolTip(self.cmp_saved.chk_eval.toolTip())
        self.cmp_stack = QStackedWidget()
        self.cmp_stack.addWidget(self._build_compare())
        self.cmp_stack.addWidget(self.cmp_saved)
        self.chk_cmp_saved.toggled.connect(lambda on: self.cmp_stack.setCurrentIndex(int(on)))
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.chk_cmp_saved)
        v.addWidget(self.cmp_stack, 1)
        return page

    def _build_compare(self):
        self.list_cmp = QListWidget()
        self.list_cmp.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_cmp.setMinimumHeight(140)
        b_all, b_none = QPushButton("All"), QPushButton("None")
        b_all.clicked.connect(self.list_cmp.selectAll)
        b_none.clicked.connect(self.list_cmp.clearSelection)
        self.cb_vary = combo(hh.SERIES_LABELS.values())
        b_series = QPushButton("Select series")
        b_series.clicked.connect(self.on_select_series)
        top = QWidget()
        h = QHBoxLayout(top)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.list_cmp, 3)
        v = QVBoxLayout()
        for w in (b_all, b_none, QLabel("Series of the marked\nmeasurement, varied:"), self.cb_vary, b_series):
            v.addWidget(w)
        h.addLayout(v)

        self.cb_cmp_sig = combo([*hh.VOLTAGE_COLS, *hh.PHI_COLS, *hh.IND_COLS, hh.THE_COL], "ImZ 2nd Harm [V]")
        self.cb_cmp_sig.currentIndexChanged.connect(self._on_cmp_signal)
        self.cb_cmp_comp = combo(hh.COMPONENTS.values(), hh.COMPONENTS["antisym"])
        self.cb_cmp_q = combo(hh.QUANTITIES.values())
        self.cb_cmp_norm = combo(hh.NORMS.values())
        self.sp_cmp_n = spin(2, -10, 10, 2, 1)
        self.cb_cmp_param = combo(hh.PARAM_LABELS.values())
        self.cb_cmp_branch = combo(hh.BRANCHES)
        self.cb_cmp_branch.currentIndexChanged.connect(self._replot_compare)
        self.sp_cmp_off = spin(0, -1e12, 1e12, 6, 0)
        self.rb_b0 = QRadioButton("value at B₀ =")
        self.rb_max = QRadioButton("maximum |S|")
        self.rb_b0.setChecked(True)
        grp_val = QButtonGroup(self)     # the two buttons sit in different columns
        grp_val.addButton(self.rb_b0)
        grp_val.addButton(self.rb_max)
        self.sp_cmp_b0 = spin(1.0, -100, 100, 3, 0.5, " T")
        self.chk_loglog = QCheckBox("log-log + power-law fit")
        self.cb_dep_fit = combo(hh.DEP_FITS, "none")
        self.cb_dep_fit.setToolTip("Fit of the values vs. parameter in the right plot (result in the log)")
        self.cb_dep_fit.currentIndexChanged.connect(self._replot_compare)
        self.chk_xlim2 = QCheckBox("set")
        self.chk_xlim2.setToolTip("x-axis range of the right plot; the fit curve is drawn over the whole "
                                  "range (outside the fit range dotted = extrapolation)")
        self.sp_xlim2_lo = spin(0, -1e9, 1e9, 4, 1)
        self.sp_xlim2_hi = spin(300, -1e9, 1e9, 4, 1)
        self.chk_xlim2.toggled.connect(self._replot_compare)
        for w in (self.sp_xlim2_lo, self.sp_xlim2_hi):
            w.editingFinished.connect(self._replot_compare)
        self.chk_fit_lim = QCheckBox("only")
        self.chk_fit_lim.setToolTip("Fit only the values with from <= parameter <= to "
                                    "(units of the colour/x parameter, e.g. K or µA)")
        self.sp_fit_lo = spin(0, -1e9, 1e9, 4, 1)
        self.sp_fit_hi = spin(300, -1e9, 1e9, 4, 1)
        self.chk_fit_lim.toggled.connect(self._replot_compare)
        for w in (self.sp_fit_lo, self.sp_fit_hi):
            w.editingFinished.connect(self._replot_compare)
        self.chk_right_plot = QCheckBox("Show right plot (values vs. parameter)")
        self.chk_right_plot.setChecked(True)
        self.chk_right_plot.setToolTip("Values vs. parameter (right plot); off: the left plot uses the whole width")
        self.cb_cmp_sig2 = combo(["off", *hh.VOLTAGE_COLS, *hh.PHI_COLS, *hh.IND_COLS, hh.THE_COL])
        self.cb_cmp_sig2.setToolTip("Second signal on a right y-axis of the left plot "
                                    "(same quantity and normalisation; component see next box)")
        self.cb_cmp_comp2 = combo(["as left"] + list(hh.COMPONENTS.values()), "as left")
        self.cb_cmp_comp2.setToolTip("Component of the right-axis signal: symmetrised, antisymmetrised, ... "
                                     "(\"as left\": same as the left axis)")
        self.cb_cmp_col2 = combo(hh.RIGHT_COLORS, "as left")
        self.cb_cmp_col2.setToolTip("Colour of the right-axis curves: as the left curves, one fixed colour "
                                    "(axis label and ticks too) or another colour map")
        self.chk_col2_rev = QCheckBox("reversed")
        self.chk_col2_rev.setToolTip("Reverse the colour map of the right-axis curves")
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QMenu, QToolButton
        self.cb_legend = combo(hh.LEGEND_POSITIONS, "auto")
        self.sp_leg = spin(7, 3, 30, 1, 1)
        self.ed_legnote = QLineEdit()
        self.ed_legnote.setPlaceholderText("note, shown as title of the legend")
        self.ed_legnote.setToolTip("Free text for the legend (e.g. sample, field direction). "
                                   "Use \\n for a line break.")
        self.ed_legnote.editingFinished.connect(self._replot_compare)
        self.btn_legtxt = QToolButton()
        self.btn_legtxt.setText("Legend text")
        self.btn_legtxt.setPopupMode(QToolButton.InstantPopup)
        self.btn_legtxt.setToolTip("What the legend entries contain")
        menu = QMenu(self.btn_legtxt)
        self.act_leg = {}
        for k, name in hh.LEGEND_FIELDS.items():
            a = QAction(name, menu)
            a.setCheckable(True)
            a.setChecked(k == "param")
            a.toggled.connect(self._replot_compare)
            menu.addAction(a)
            self.act_leg[k] = a
        menu.addSeparator()
        self.act_leg_common = QAction("values common to all curves once at the top", menu)
        self.act_leg_common.setCheckable(True)
        self.act_leg_common.setChecked(True)
        self.act_leg_common.setToolTip("e.g. one orientation for all: shown once as legend title, "
                                       "not in every entry")
        self.act_leg_common.toggled.connect(self._replot_compare)
        menu.addAction(self.act_leg_common)
        self.btn_legtxt.setMenu(menu)
        self.cb_legend.currentIndexChanged.connect(self._replot_compare)
        self.sp_leg.valueChanged.connect(self._replot_compare)
        self.cb_cmap = combo(hh.COLORMAPS, "viridis")
        self.chk_cmap_rev = QCheckBox("reversed")
        self.sp_lw = spin(1.3, 0.2, 10, 1, 0.1)
        self.cb_ls = combo(hh.LINESTYLES, "solid")
        self.chk_same_ud = QCheckBox("up like down")
        self.chk_same_ud.setToolTip("Same line style and width for up and down sweep "
                                    "(off: separate settings for up, drawn in the same colour)")
        self.sp_lw_up = spin(1.3, 0.2, 10, 1, 0.1)
        self.cb_ls_up = combo(hh.LINESTYLES, "dashed")
        self.chk_same_ud.toggled.connect(self._sync_cmp_style)
        self._sync_cmp_style()
        for w in (self.cb_cmap, self.cb_ls, self.cb_ls_up):
            w.currentIndexChanged.connect(self._replot_compare)
        for w in (self.sp_lw, self.sp_lw_up):
            w.valueChanged.connect(self._replot_compare)
        for w in (self.chk_cmap_rev, self.chk_same_ud):
            w.toggled.connect(self._replot_compare)
        for w in (self.chk_right_plot, self.cb_cmp_sig2, self.cb_cmp_comp2, self.cb_cmp_col2, self.chk_col2_rev):
            (w.toggled if isinstance(w, QCheckBox) else w.currentIndexChanged).connect(self._replot_compare)
        b_plot, b_save = QPushButton("Plot"), QPushButton("Save")
        b_plot.clicked.connect(self.on_compare)
        b_save.clicked.connect(self.on_compare_save)
        self.plot_cmp = PlotWidget()
        self.cb_cmp_norm.currentIndexChanged.connect(self._sync_cmp_norm)
        self._sync_cmp_norm()

        self.tabs_cmp = QTabWidget()
        self.tabs_cmp.addTab(_pair([("Signal", self.cb_cmp_sig), ("Component", self.cb_cmp_comp),
                                   ("Quantity", self.cb_cmp_q)],
                                  [("Normalisation", self.cb_cmp_norm, "n =", self.sp_cmp_n),
                                   ("Branches", self.cb_cmp_branch), ("Offset per curve", self.sp_cmp_off)]),
                             "Data")
        self.tabs_cmp.addTab(_pair([("Signal", self.cb_cmp_sig2), ("Component", self.cb_cmp_comp2)],
                                  [("Colour", self.cb_cmp_col2, self.chk_col2_rev)]),
                             "Right y-axis")
        self.tabs_cmp.addTab(_pair([("Colour by", self.cb_cmp_param), ("Colour map", self.cb_cmap, self.chk_cmap_rev)],
                                  [("Down sweep", self.cb_ls, "width", self.sp_lw),
                                   ("Up sweep", self.cb_ls_up, "width", self.sp_lw_up), ("", self.chk_same_ud)]),
                             "Lines && colours")
        self.tabs_cmp.addTab(_pair([("Position", self.cb_legend, "size", self.sp_leg), ("Entries", self.btn_legtxt)],
                                  [("Note", self.ed_legnote)]),
                             "Legend")
        self.tabs_cmp.addTab(_pair([("", self.chk_right_plot), ("Value", self.rb_b0, self.sp_cmp_b0), ("", self.rb_max)],
                                  [("Fit", self.cb_dep_fit),
                                   ("Fit range", self.chk_fit_lim, "from", self.sp_fit_lo, "to", self.sp_fit_hi),
                                   ("x axis", self.chk_xlim2, "from", self.sp_xlim2_lo, "to", self.sp_xlim2_hi),
                                   ("", self.chk_loglog)]),
                             "Values vs. parameter")
        self.tabs_cmp.setMaximumHeight(150)
        bv = QVBoxLayout()
        for b in (b_plot, b_save):
            b.setMinimumHeight(32)
            bv.addWidget(b)
        bv.addStretch(1)
        h.addWidget(self.tabs_cmp, 2, Qt.AlignTop)
        h.addLayout(bv)
        split = QSplitter(Qt.Vertical)     # drag the handle to make the measurement list larger
        split.addWidget(top)
        split.addWidget(self.plot_cmp)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 600])
        return split

    def _sync_cmp_norm(self, *_):
        self.sp_cmp_n.setEnabled(_pick(hh.NORMS, self.cb_cmp_norm.currentText(), "none") == "In")

    # ================================================================ orientation
    ORIENT_COLS = ["File", "Current j ∥", "Field H ∥", "Surface normal", "Contacts", "H vs j"]

    def _build_orientation(self):
        self.tbl_orient = QTableWidget(0, len(self.ORIENT_COLS))
        self.tbl_orient.setHorizontalHeaderLabels(self.ORIENT_COLS)
        self.tbl_orient.horizontalHeader().setStretchLastSection(True)
        self.tbl_orient.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_orient.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl_orient.setMaximumHeight(220)
        self.tbl_orient.itemSelectionChanged.connect(self._draw_orientation)
        self.tbl_orient.itemChanged.connect(self._on_orient_item)
        self.cb_o_j = combo(hh.AXES, "", editable=True)
        self.cb_o_H = combo(hh.AXES, "", editable=True)
        self.cb_o_n = combo(hh.AXES, "", editable=True)
        b_apply = QPushButton("Apply to selected")
        b_apply.setToolTip("Individual measurements: mark the rows first")
        b_apply.clicked.connect(lambda: self._apply_orient_selected(only_selected=True))
        b_all = QPushButton("Apply to all (batch)")
        b_all.setToolTip("Same orientation for the whole batch of measurements")
        b_all.clicked.connect(lambda: self._apply_orient_selected(only_selected=False))
        b_lib = QPushButton("From lab book library …")
        b_lib.setToolTip("Take j, H, surface normal and contacts from the sample library in the lab book "
                         "(read only). Applies to the marked rows, or to all if none is marked.")
        b_lib.clicked.connect(self._from_library)
        b_guess = QPushButton("Guess from file names")
        b_guess.clicked.connect(lambda: self._guess_orientation(force=True))
        self.plot_orient = PlotWidget()
        return self._tab([
            info_label("Crystal axes along the current j and the field H (and the sample surface normal). "
                       "Can also be entered after Run evaluation: the evaluated sweeps, their CSV files, "
                       "headings and the database entry are updated. Names like ..._Hparab_jparab_... are recognised "
                       "(H along b, j along b). A leading perpendicular sign means perpendicular to that axis "
                       "(e.g. perp b); other directions e.g. [110]."),
            self.tbl_orient,
            hbox("Set j", self.cb_o_j, "H", self.cb_o_H, "normal", self.cb_o_n, b_apply, b_all, b_guess),
            hbox(b_lib)],
            self.plot_orient)

    def _refresh_orient(self):
        """Rebuild the table from the file list (keeps what was entered)."""
        for p in self.files:
            self.orient.setdefault(p, hh.orientation_from_name(p.name))
        for p in list(self.orient):
            if p not in self.files:
                del self.orient[p]
        t = self.tbl_orient
        t.blockSignals(True)
        t.setRowCount(len(self.files))
        for r, p in enumerate(self.files):
            o = self.orient[p]
            it = QTableWidgetItem(p.name)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            t.setItem(r, 0, it)
            for c, val in ((1, o.j_axis), (2, o.H_axis), (3, o.normal)):
                cb = combo(hh.AXES, None, editable=True)
                cb.setCurrentText(val)
                cb.currentTextChanged.connect(lambda _=None, rr=r: self._on_orient_edit(rr))
                t.setCellWidget(r, c, cb)
            t.setItem(r, 4, QTableWidgetItem(o.contacts))
            rel = QTableWidgetItem(o.relation())
            rel.setFlags(rel.flags() & ~Qt.ItemIsEditable)
            t.setItem(r, 5, rel)
            self._mark_missing(r, o)
        t.resizeColumnsToContents()
        t.blockSignals(False)
        self._draw_orientation()

    def _mark_missing(self, r: int, o: hh.Orientation):
        """Rows without j and H are shown in yellow (a reminder; evaluating without is allowed)."""
        from PySide6.QtGui import QBrush, QColor
        missing = not o.label()
        brush = QBrush(QColor("#fff3bf")) if missing else QBrush()
        fg = QBrush(QColor("#18212B")) if missing else QBrush()
        for c in (0, 4, 5):
            it = self.tbl_orient.item(r, c)
            if it is not None:
                it.setBackground(brush)
                it.setForeground(fg)

    def series_title(self) -> str:
        """Heading of the evaluated measurements, e.g. 'Temperature series R(H) - H ∥ b, j ∥ a'."""
        return hh.series_title(self._sorted_sweeps(), list(self.rts.values()))

    def _remind_orientation(self) -> bool:
        """Ask once per run if some files have no orientation. True: go on with the run."""
        missing = [p.name for p in self.files if not (self.orient.get(p) and self.orient[p].label())]
        if not missing or QApplication.platformName() == "offscreen":
            return True
        from PySide6.QtWidgets import QMessageBox
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Orientation missing")
        box.setText(f"No crystal orientation (H and j) given for {len(missing)} of {len(self.files)} file(s).")
        box.setInformativeText("The orientation goes into the heading, the CSV files and the database. "
                               "You can also continue without it.")
        b_enter = box.addButton("Enter orientation", QMessageBox.AcceptRole)
        box.addButton("Continue without", QMessageBox.DestructiveRole)
        box.exec()
        if box.clickedButton() is b_enter:
            self.tabs.setCurrentWidget(self.tbl_orient.parentWidget())
            return False
        return True

    def _on_orient_item(self, item):
        if item.column() == 4:
            self._on_orient_edit(item.row())

    def _row_orientation(self, r: int) -> hh.Orientation:
        t = self.tbl_orient
        txt = lambda c: t.cellWidget(r, c).currentText().strip()
        o = hh.Orientation(j_axis=txt(1), H_axis=txt(2), normal=txt(3),
                           contacts=(t.item(r, 4).text().strip() if t.item(r, 4) else ""))
        old = self.orient.get(self.files[r]) if r < len(self.files) else None
        if old and (old.j_axis, old.H_axis, old.normal) == (o.j_axis, o.H_axis, o.normal):
            o.angle_jH, o.out_of_plane, o.source = old.angle_jH, old.out_of_plane, old.source   # from the library
        return o

    def _on_orient_edit(self, r: int):
        if not (0 <= r < len(self.files)):
            return
        o = self._row_orientation(r)
        self.orient[self.files[r]] = o
        self.tbl_orient.blockSignals(True)
        self.tbl_orient.item(r, 5).setText(o.relation())
        self._mark_missing(r, o)
        self.tbl_orient.blockSignals(False)
        self._orient_to_results(self.files[r], o)
        self._draw_orientation()

    def _orient_to_results(self, path: Path, o: hh.Orientation):
        """Orientation entered after the evaluation: update the evaluated sweeps of this file
        (database entry, headings, legend) and, shortly after, their CSV files."""
        hit = False
        for rt in self.rts.values():
            if not rt.table and hh.matches_file(rt, path):
                rt.orientation = o
        for key, res in self.sweeps.items():
            if hh.matches_file(res, path):
                hh.apply_orientation(res, o)
                self._orient_dirty.add(key)
                hit = True
        if hit:
            self._orient_timer.start()

    def _write_orient_files(self):
        keys, self._orient_dirty = self._orient_dirty, set()
        n = 0
        for key in keys:
            res = self.sweeps.get(key)
            if res is None or not res.csv_path:
                continue
            try:
                if hh.update_orientation_csv(res.csv_path, res.orientation or hh.Orientation()):
                    n += 1
            except OSError as e:
                self.log(f"  WARNING: orientation not written to {res.csv_path.name} ({e}); file open elsewhere?")
        if keys:
            lab = next((self.sweeps[k].orientation.label() for k in keys
                        if k in self.sweeps and self.sweeps[k].orientation), "")
            self.log(f"Orientation updated for {len(keys)} evaluated sweep(s)"
                     + (f" ({lab})" if lab else "") + f"; {n} CSV file(s) rewritten.")
            self._update_preview()
            self._replot_compare()

    def _apply_orient_selected(self, only_selected: bool = False):
        sel = sorted({i.row() for i in self.tbl_orient.selectedIndexes()})
        rows = sel if (only_selected and sel) else range(len(self.files))
        for r in rows:
            for c, cb in ((1, self.cb_o_j), (2, self.cb_o_H), (3, self.cb_o_n)):
                if cb.currentText().strip():
                    self.tbl_orient.cellWidget(r, c).setCurrentText(cb.currentText().strip())

    def _from_library(self):
        from evalprog.db import elab, library
        from .library_dialog import LibraryDialog
        cfg = elab.load_config()
        if not elab.is_configured(cfg):
            show_error(self, "Lab book", ValueError("Set up the elabFTW connection first "
                                                    "(Database tab, elabFTW, Connection)."))
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            client = elab.Client(cfg)
            libs = library.find_libraries(client)
        except Exception as exc:
            show_error(self, "Lab book", exc)
            return
        finally:
            QApplication.restoreOverrideCursor()
        if not libs:
            show_error(self, "Lab book", ValueError("No sample library entry (title with 'Probenbibliothek') found."))
            return
        dlg = LibraryDialog(client, libs, self.files, self)
        if not dlg.exec():
            return
        sel = sorted({i.row() for i in self.tbl_orient.selectedIndexes()})
        targets = [self.files[r] for r in sel] if sel else list(self.files)
        self._apply_orientations(dlg.assignments(targets))

    def _apply_orientations(self, assign: dict):
        """path -> Orientation (None: leave as it is); also updates already evaluated results."""
        n = 0
        for p, o in assign.items():
            if o is None:
                continue
            self.orient[p] = o
            n += 1
            self._orient_to_results(p, o)
        self._refresh_orient()
        self.log(f"Orientation from the sample library for {n} of {len(assign)} file(s).")

    def _guess_orientation(self, force=False):
        for p in self.files:
            g = hh.orientation_from_name(p.name)
            if force and not g.is_empty():
                o = self.orient[p]
                o.j_axis, o.H_axis = g.j_axis, g.H_axis
                self._orient_to_results(p, o)
        self._refresh_orient()

    def _draw_orientation(self):
        fig = self.plot_orient.figure
        rows = sorted({i.row() for i in self.tbl_orient.selectedIndexes()})
        r = rows[0] if rows else (0 if self.files else None)
        with hh.MPL_LOCK:
            if r is None or r >= len(self.files):
                fig.clear()
            else:
                hh.plot_orientation(fig, self.orient.get(self.files[r], hh.Orientation()), self.files[r].name)
        self.plot_orient.draw()

    # ================================================================ helpers
    def log(self, text):
        self.log_box.appendPlainText(text)
        QApplication.processEvents()

    def collect_settings(self) -> hh.Settings:
        s = hh.Settings(
            mode="voltage" if self.cb_out.currentIndex() == 0 else "rho",
            geometry="xx" if self.rb_xx.isChecked() else "xy",
            current_source="header" if self.rb_hdr.isChecked() else "measured",
            values=("auto", "voltage", "resistance")[self.cb_values.currentIndex()],
            L_um=self.sp_L.value(), w_um=self.sp_w.value(), t_um=self.sp_t.value(),
            field_step=self.sp_step.value(), method=_pick(hh.METHODS, self.cb_method.currentText(), "interp"),
            min_points=self.sp_minpts.value(),
            restart=_pick(hh.RESTART_MODES, self.cb_restart.currentText(), "last"),
            correct_delay=self.chk_delay.isChecked(), make_plots=self.chk_plots.isChecked(), dpi=self.sp_dpi.value())
        if s.mode == "rho" and hh.rho_factor_from(s) is None:
            raise ValueError("For output in ρ enter t (and L and w for the longitudinal geometry).")
        return s

    def _sample_of(self, path) -> str:
        return self.db.sample_for(path) or self.db.sample()

    def _t_um(self, r):
        """Thickness in µm of a sweep: as evaluated, else the one of its own sample (None: unknown)."""
        used = getattr(getattr(r, "used", None), "t_um", 0.0)
        return used or self.thick.value_for(self._sample_of(r.path)) * 1e-3 or None

    def _sorted_sweeps(self):
        return sorted(self.sweeps.values(), key=lambda r: (r.T_K is None, r.T_K or 0, r.path.name))

    def _fill_list(self, lw: QListWidget, items):
        keep = {it.data(Qt.UserRole) for it in lw.selectedItems()}
        lw.clear()
        for key, text in items:
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, key)
            lw.addItem(it)
            it.setSelected(key in keep)

    def _selected(self, lw: QListWidget):
        return [self.sweeps[it.data(Qt.UserRole)] for it in lw.selectedItems() if it.data(Qt.UserRole) in self.sweeps]

    def _row(self, r: hh.FileResult):
        extra = (" · Hall" if r.hall else "") + (" · ΔT" if r.heating is not None else "")
        steps = " · steps" if r.is_steps else ""
        return (f"{r.path.name}{steps}   T={hh.fmt(r.T_K, '.2f')} K, I={hh.fmt(r.current_A * 1e6 if r.current_A else None, '.3g')} µA, "
                f"f={hh.fmt(r.f_Hz, '.1f')} Hz, {hh.fmt(r.angle, '.1f')}°, {r.geometry}{extra}")

    def _unique_labels(self):
        """Two sweeps with the same label (same file name, T and I in different folders) get their folder name
        appended, so a label always identifies one measurement."""
        for r in self.sweeps.values():
            r.label_suffix = ""
        groups: dict = {}
        for r in self.sweeps.values():
            groups.setdefault(r.label, []).append(r)
        for rs in groups.values():
            if len(rs) > 1:
                for r in rs:
                    r.label_suffix = f"  [{r.path.parent.name or r.path.parent}]"
                if len({r.label for r in rs}) < len(rs):          # same folder name too: whole folder
                    for r in rs:
                        r.label_suffix = f"  [{r.path.parent}]"

    def refresh_lists(self):
        self._unique_labels()
        sw = [(str(r.path), self._row(r)) for r in self._sorted_sweeps()]
        for lw in (self.list_hall, self.list_cmp):
            self._fill_list(lw, sw)
        self._fill_list(self.list_rt, [(k, f"{rt.label}   B={hh.fmt((rt.B_oe or 0) / hh.OE_PER_T, '.3g')} T, "
                                            f"{rt.T.min():.1f}…{rt.T.max():.1f} K, {len(rt.T)} pts")
                                       for k, rt in self.rts.items()])
        self._fill_list(self.list_phi, [(k, f"{rp.label}   B={hh.fmt((rp.B_oe or 0) / hh.OE_PER_T, '.3g')} T, "
                                              f"T={hh.fmt(rp.T_K, '.2f')} K, {len(rp.phi)} pts")
                                         for k, rp in self.rphis.items()])
        cur = self.cb_prev_file.currentText()
        labels = [r.label for r in self._sorted_sweeps()]
        for cb in (self.cb_prev_file, self.cb_heat_file):
            t = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(labels)
            if t in labels:
                cb.setCurrentText(t)
            cb.blockSignals(False)
        t = self.cb_heat_rt.currentText()
        self.cb_heat_rt.clear()
        self.cb_heat_rt.addItems(["automatic"] + [rt.label for rt in self.rts.values()])
        self.cb_heat_rt.setCurrentText(t if t else "automatic")
        if self.cb_prev_file.currentText() != cur:
            self._on_prev_file()
        self.rh_page.refresh()
        self.ind_page.refresh()
        self.refresh_marks()

    # ---------------------------------------------------------- choose the measurement in the left column
    def sweeps_of_file(self, path) -> list:
        """Evaluated sweeps that came from a raw file (one file can give several: one per lock-in)."""
        p = Path(path)
        out = [r for r in self._sorted_sweeps() if r.path == p]
        if not out:
            out = [r for r in self._sorted_sweeps() if r.path.name.startswith(p.stem)]
        return sorted(out, key=lambda r: str(r.geometry).lower() != "xy")        # Hall first

    def _selected_left(self) -> list:
        """Sweeps of all raw files marked in the left column (Ctrl/Shift-click for several)."""
        out = []
        for i in sorted({i.row() for i in self.file_list.selectedIndexes()}):
            if i < len(self.files):
                out += [r for r in self.sweeps_of_file(self.files[i]) if r not in out]
        return out

    def _on_files_selected(self):
        rows = sorted({i.row() for i in self.file_list.selectedIndexes()})
        ress = []
        for r in rows:
            if r < len(self.files):
                ress += self.sweeps_of_file(self.files[r])
        if ress:
            self.select_sweeps(ress)

    def _on_ana_selected(self):
        """Analysed file clicked: the measurement with its phase and the fits of its later steps."""
        item = self.ana_list.currentItem()
        res = self._sweep_by_label(item.data(Qt.UserRole + 1)) if item is not None else None
        if res is None:
            return
        self.file_list.blockSignals(True)           # both lists show the same measurement
        for i, p in enumerate(self.files):
            self.file_list.item(i).setSelected(any(r is res for r in self.sweeps_of_file(p)))
        self.file_list.blockSignals(False)
        self.select_sweeps([res])
        self.ind_page.restore_steps(res)
        phi = ", ".join(f"{v:g}° ({k})" for k, v in res.hall_phi.items() if v) or "0°"
        self.log(f"{res.path.name}: φ = {phi};  {an.summary(self.records.status(self.key_of(res)))}")

    def _on_ana_open(self, item):
        res = self._sweep_by_label(item.data(Qt.UserRole + 1))
        if res is not None:
            self._ana_timer.stop()
            self._on_ana_selected()
            self.ind_page.open_next(res)

    def select_sweeps(self, ress):
        """The measurement(s) chosen in the left column: all pages and sub-tabs follow."""
        if not ress:
            return
        label = ress[0].label
        if self.cb_prev_file.findText(label) >= 0:
            self.cb_prev_file.setCurrentText(label)
        self.rh_page.select(ress)
        self.ind_page.select(label)
        self.ana_list.blockSignals(True)            # mark the same measurement among the analysed files
        self.ana_list.setCurrentRow(next((i for i in range(self.ana_list.count())
                                          if self.ana_list.item(i).data(Qt.UserRole + 1) == label), -1))
        self.ana_list.blockSignals(False)
        for lw in (self.list_hall,):
            for i in range(lw.count()):
                lw.item(i).setSelected(lw.item(i).data(Qt.UserRole) in {str(r.path) for r in ress})

    def refresh_marks(self):
        """Left column: colour of the raw files by state and the list of analysed files."""
        cur = self.ana_list.currentItem().data(Qt.UserRole + 1) if self.ana_list.currentItem() else None
        self.ana_list.blockSignals(True)
        self.ana_list.clear()
        for r in self._sorted_sweeps():
            if not self.records.has_phase(self.key_of(r)):
                continue
            st = self.records.status(self.key_of(r))
            it = QListWidgetItem(f"{r.label}\n    {an.summary(st)}")
            it.setData(Qt.UserRole + 1, r.label)
            if "stale" in st.values():
                it.setForeground(QBrush(QColor("#b36b00")))
            self.ana_list.addItem(it)
            if r.label == cur:
                self.ana_list.setCurrentItem(it)
        self.ana_list.blockSignals(False)
        for i, p in enumerate(self.files):
            it = self.file_list.item(i)
            if it is None:
                continue
            rs = self.sweeps_of_file(p)
            sts = [self.records.status(self.key_of(r)) for r in rs]
            old = [n for r in rs for n in self.outdated_fits(r)]
            it.setText(f"⚠ {p.name}" if old else p.name)
            it.setData(Qt.ForegroundRole, None)
            it.setToolTip("")
            if old:
                it.setForeground(QBrush(QColor("#b36b00")))
                it.setToolTip("Outdated, made with an older evaluation: " + ", ".join(dict.fromkeys(old)))
                continue
            if sts and any("stale" in s.values() for s in sts):
                it.setForeground(QBrush(QColor("#b36b00")))
                it.setToolTip("A later step was made with a different phase.")
            elif sts and all(s["phase"] == "done" for s in sts):
                it.setForeground(QBrush(QColor("#1f7a1f")))
                it.setToolTip("Phase applied (analysed file exists).")

    def outdated_fits(self, res) -> list:
        """Names of the fits of a sweep that were made with an older evaluation of it. They are kept
        and marked with ⚠; only the user fits again."""
        return self.hall_fit.outdated_of(res) + self.mr_fit.outdated_of(res)

    def key_of(self, res) -> str:
        return str(res.path)

    def sync_records(self):
        """Read the analysed files of the loaded sweeps; an applied phase becomes the φ of the sweep."""
        for k, r in self.sweeps.items():
            ap = self.records.load(self.key_of(r), r).get("phase")
            if ap and not any(r.hall_phi.values()):
                r.hall_phi.update(ap.get("hall_phi", {}))
            if ap and ap.get("h_max_T") and r.h_max_T is None and r.vloop_full is None:
                try:
                    r.cut_field(ap["h_max_T"])
                except ValueError as e:
                    self.log(f"{r.path.name}: stored high-field cut not applied – {e}")

    def apply_cut(self, res, h_max_T):
        """Leave out the high-field points of a measurement; fits made with the old points are dropped."""
        if h_max_T == res.h_max_T:
            return
        res.cut_field(h_max_T)
        path = str(res.path)
        for k in [k for k in self.hall_fit.runs if k[0] == path]:
            del self.hall_fit.runs[k]
        self.mr_fit.forget(path)
        self.log(f"{res.path.name}: " + (f"points above |µ0H| = {h_max_T:g} T left out." if h_max_T
                                         else "all field points used again."))
        self.hall_fit.on_phi(False)
        self.induction._on_sweep()

    def apply_step(self, step: str, ress, state: dict):
        """'Apply': write the step to the analysed file of every measurement (never the raw data)."""
        for r in ress:
            try:
                try:
                    curves = self._sweep_curves(r)
                except Exception as e:  # curves are an extra: the step itself is still stored
                    curves = None
                    self.log(f"  (curves of {r.path.name} not stored: {e})")
                p = self.records.put(self.key_of(r), r, step, state, curves)
            except OSError as e:
                show_error(self, "Apply", e)
                return
            self.log(f"{an.TITLES[step]} of {r.path.name} applied → {p}")
        self.refresh_marks()

    def _sweep_by_label(self, label):
        return next((r for r in self.sweeps.values() if r.label == label), None)

    # ================================================================ files / run
    def on_add(self):
        paths = open_files(self, "Add measurement files", "Data (*.txt *.dat *.csv *.lvm *.h5);;All files (*)",
                           multi=True, key="hh_dir")
        self.add_files(paths)

    def add_files(self, paths):
        paths = list(map(Path, paths))
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                self.file_list.addItem(p.name)
        self._drop_duplicate_files()
        self._quickscan(paths)
        self._refresh_orient()
        # every file gets its own sample (recognised now, asked on evaluation if unknown); the
        # field shows the sample of the last added file
        for p in paths:
            if p in self.files:
                self.db.set_source(p)

    def _quickscan(self, paths):
        """Lock-in program files: show what was measured and ask per lock-in whether it is
        converted as MR or Hall (answer in ``self.zi_geo``). Cancel = file is not added."""
        from evalprog.core import zi_lockin
        if not self.ask_zi_scan:
            return
        for p in paths:
            if p not in self.files or p in self.zi_geo or p.suffix.lower() not in (".h5", ".hdf5"):
                continue
            try:
                if not zi_lockin.is_zi_file(p):
                    continue
                from .zi_scan_dialog import CHOICES, ZIScanDialog
                dlg = ZIScanDialog(p, self)
            except Exception as exc:
                self.log(f"Quick scan of {p.name} failed: {exc}")
                continue
            if dlg.exec() != ZIScanDialog.Accepted:
                r = self.files.index(p)
                self.file_list.takeItem(r)
                del self.files[r]
                self.log(f"Skipped {p.name}")
                continue
            dlg.remember()
            self.zi_geo[p] = dlg.geometry()
            dims = dlg.info.get("dims", {})       # sample size from the file's wiring record (only empty fields)
            for sp_, k in ((self.sp_L, "length_um"), (self.sp_w, "width_um")):
                if k in dims and sp_.value() == 0:
                    sp_.setValue(dims[k])
                    self.log(f"  {k.split('_')[0]} = {dims[k]:g} µm taken from the file")
            if dims.get("thickness_nm"):          # used once the sample of the file is known
                self.file_t[_fkey(p)] = dims["thickness_nm"]
            names = {v: n for n, v in CHOICES.items()}
            self.log(f"{p.name}: " + ", ".join(f"{k} → {names[v]}" for k, v in self.zi_geo[p].items()))

    def _file_thickness(self, name, _info=None):
        """Thickness written in the lock-in file, for a sample without a known one."""
        t = self.file_t.get(_fkey(self.db._source)) if self.db._source else None
        if t and name and self.thick.known is None and not self.thick.value_for(name):
            self.thick.use(name, t, "from the measurement file")
            self.log(f"  {name}: thickness = {t:g} nm taken from the file")

    def _drop_duplicate_files(self):
        """The lock-in program writes <name>.h5, a CSV copy <name>.csv and the averaged steps
        <name>_steps.csv. Evaluating all three gives the same loop twice plus the steps as a
        separate loop; the steps are attached to <name> anyway (Preview: data = steps).
        Keeps the .h5 (or the .csv without .h5) and drops the others from the file list."""
        names = {(p.parent, p.name.lower()) for p in self.files}
        drop = {}
        for p in self.files:
            low = p.name.lower()
            if p.suffix.lower() == ".csv" and low.endswith("_steps.csv"):
                base = p.name[:-len("_steps.csv")]
                if any((p.parent, (base + ext).lower()) in names for ext in (".h5", ".hdf5", ".csv")):
                    drop[p] = f"averaged steps of {base} (attached automatically, Preview: data = steps)"
            elif p.suffix.lower() == ".csv":
                if any((p.parent, (p.stem + ext).lower()) in names for ext in (".h5", ".hdf5")):
                    drop[p] = f"CSV copy of {p.stem}.h5"
        if not drop:
            return
        for r in range(len(self.files) - 1, -1, -1):
            if self.files[r] in drop:
                self.log(f"Not added: {self.files[r].name} – {drop[self.files[r]]}")
                self.file_list.takeItem(r)
                del self.files[r]

    # ================================================================ database
    def _current_figure(self):
        """Figure of the visible sub-tab (Preview, R(T), Heating, Hall, Comparison)."""
        w = self.tabs.currentWidget()
        if w.isAncestorOf(self.cmp_stack):
            w = self.cmp_stack.currentWidget()
        plots = [w] if isinstance(w, PlotWidget) else w.findChildren(PlotWidget)
        if not plots:
            raise ValueError("No plot visible.")
        return plots[0].figure

    # ------------------------------------------------------------ analysis steps
    def _sweep_steps(self, r, part: str = "") -> list:
        """What was done to the curves of a field sweep before any fit."""
        s = getattr(r, "used", None) or self.settings_used
        out = []
        fd = (r.meta or {}).get("Filter delay corrected")
        if fd and not r.is_steps:
            out.append(step("lock-in delay correction", settings=str(fd)))
        if s is not None:
            out.append(step("field grid", method=hh.METHODS.get(s.method, s.method), step_Oe=r.field_step,
                            restart=hh.RESTART_MODES.get(s.restart, s.restart)))
        if r.unit == "µΩ cm":
            dim = {} if s is None else {"t_um": s.t_um, **({"L_um": s.L_um, "w_um": s.w_um}
                                                          if r.geometry == "xx" else {})}
            out.append(step("resistivity", geometry=r.geometry, **dim,
                            current=None if s is None or r.resistive else s.current_source))
        if r.h_max_T:
            out.append(step("high-field points removed", above_T=r.h_max_T))
        if part:
            out.append(step({"sym": "symmetrised", "antisym": "antisymmetrised"}[part]))
        return out

    @staticmethod
    def _rotation(r, col) -> list:
        phi = r.hall_phi.get(hh.pair_key(col), 0.0) if hh.pair_cols(col) else 0.0
        return [step("phase rotation", phi_deg=float(phi))] if phi else []

    @staticmethod
    def _hall_step(r, col, phi=None) -> dict:
        h = hh.rotated_hall_fit(r, col, phi)
        return step("normal Hall subtracted", signal=hh.short_name(col), B_min_T=h.get("bmin_T"),
                    model=hh.HALL_MODELS.get(h.get("model"), h.get("model")),
                    slope_V_per_T=h["slope_V_per_Oe"] * hh.OE_PER_T)

    def _sweep_curves(self, r) -> list:
        """Curves of a field sweep for the database: sym/antisym of every signal and what was made of
        them (phase rotation, normal Hall subtraction, inductance, Hall fit). The most processed
        one is the main curve, shown by the Comparison with 'Use evaluated data'."""
        up = r.loop[r.loop[hh.BRANCH] == "up"]
        B = up[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T
        curves = []
        for col in r.value_cols:
            name = hh.short_name(col)
            for part in ("sym", "antisym"):
                curves.append(Curve(f"{name} {part}", B, up[f"{col}_{part}"].to_numpy(float), "B (T)",
                                    f"{name} {part} ({r.unit})", single=True, steps=self._sweep_steps(r, part)))
        want = "antisym" if r.geometry == "xy" else "sym"
        first = [c for c in r.value_cols if hh.harmonic_of(c) == 1] or list(r.value_cols)
        names = [hh.short_name(c) for c in first]
        first = next((n for n in names if n in (hh.short_name(hh.ROT_R), hh.short_name(hh.RE1))),
                     names[0] if names else None)
        main = next((c for c in curves if c.name == f"{first} {want}"), None)

        quantity = {"V": "R" if r.resistive else "V", "Ω": "R"}.get(r.unit, "rho")

        def add(col, comp, name, steps, label=None, rotate=True):
            try:
                b, br, y, unit = hh.get_curve(r, col, comp, quantity, rotate)
            except (ValueError, KeyError):
                return None
            m = np.asarray(br) == "up"
            if not m.any():
                return None
            curves.append(Curve(name, np.asarray(b, float)[m] / hh.OE_PER_T, np.asarray(y, float)[m], "B (T)",
                                f"{label or name} ({unit})", single=True, steps=steps))
            return curves[-1]

        for col in hh.VOLTAGE_COLS:             # signals in volt, get_curve converts them
            rot, name = self._rotation(r, col), hh.short_name(col)
            for part in ("sym", "antisym") if rot else ():
                c = add(col, part, f"{name} {part} rotated", self._sweep_steps(r, part) + rot)
                if c is not None and name == first and part == want:
                    main = c
        for col in r.hall:
            c = add(col, "hall", f"{hh.short_name(col)} antisym - normal Hall",
                    self._sweep_steps(r, "antisym") + self._rotation(r, col) + [self._hall_step(r, col)])
            main = c or main
        if self.induction.evaluated(r):
            for col, name in (("Ind R [Ohm]", "R corrected"), ("Ind L [H]", "L")):
                for part in ("sym", "antisym"):
                    c = add(col, part, f"Inductance {name} {part}", self.induction.db_steps(r, part))
                    if c is not None and name == "L" and part == want:
                        main = c
        fits = self.hall_fit.db_curves(r)
        main = next((c for c in fits if c.main), None) or main
        curves += fits
        par = {k: (float(v), hh.PARAMS[k][1]) for k in ("T", "I", "f", "angle")
               for v in [hh.param_value(r, k)] if v is not None}
        for c in curves:
            c.params = dict(par)
            c.main = c is main
        return curves

    def db_record(self) -> list:
        """One database entry per evaluated field sweep (sym/antisym of every signal,
        Hall numbers if fitted) and per R(T) curve."""
        if not self.sweeps and not self.rts and not self.rphis:
            raise ValueError("Run the evaluation first.")
        out = []
        for r in self._sorted_sweeps():
            t_um = self._t_um(r)
            res = [Result("T", r.T_K, None, "K"), Result("I", r.current_A, None, "A"),
                   Result("f", r.f_Hz, None, "Hz"), Result("angle", r.angle, None, "deg"),
                   Result("B_max", float(np.abs(r.loop[hh.FIELD_COL]).max()) / hh.OE_PER_T, None, "T"),
                   Result("geometry", r.geometry)]
            res += [Result(k, v) for k, v in hh.orientation_results(r.orientation)]
            res += self.hall_fit.db_results(r) + self.mr_fit.db_results(r) + self.induction.db_results(r)
            for col in r.hall:
                fit = hh.rotated_hall_fit(r, col)
                rel = fit.get("slope_err", np.nan) / abs(fit["slope_V_per_Oe"] or np.nan)
                for k, v in hh.hall_numbers(r, fit, hh.hall_thickness(r, t_um)).items():
                    key, unit = (k.split(" [", 1) + [""])[:2]
                    e = None if isinstance(v, str) else _err(rel * abs(v))        # error of the slope only, t is exact
                    res.append(Result(key, v, e, unit.rstrip("]"), hh.short_name(col)))
            up = r.loop[r.loop[hh.BRANCH] == "up"]
            B = up[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T
            res += _standard_numbers(r, up, B, {x.key for x in res})
            mr_state = self.mr_fit.state(r)
            curves = self._sweep_curves(r)
            steps = [step("two-band fit" if c.get("kind") == "two_band" else "HLN fit",
                          **{k: v for k, v in c.items() if k != "kind"}) for c in mr_state]
            steps += self.hall_fit.db_steps(r)
            settings = {"unit": r.unit, "field_step_Oe": r.field_step,
                        "thickness_source": getattr(r, "t_source", "") or self.thick.source_for(self._sample_of(r.path))}
            settings.update({k: str(v) for k, v in (r.meta or {}).items()})
            old = self.outdated_fits(r)
            if old:
                settings["outdated"] = old                # warning before saving, note in entry and lab book
            hall_state = self.hall_fit.state(r)
            if hall_state:
                settings["_hall_fit"] = hall_state        # reopened by restore_saved()
            if mr_state:
                settings["_mr_fit"] = mr_state            # refitted by restore_saved()
            ind_state = self.induction.state(r)
            if ind_state:
                settings["_induction"] = ind_state        # reopened by restore_saved()
            files = [("evaluated csv", r.csv_path)] if r.csv_path else []
            if (r.path.parent / "output").is_dir():
                files.append(("output folder", r.path.parent / "output"))
            if r.heating is not None and "dT_2w [K]" in r.heating.columns:
                hu = r.heating[r.heating[hh.BRANCH] == "up"]
                dT = hu["dT_2w [K]"].to_numpy(float)
                res.append(Result("dT_2w max", float(np.nanmax(np.abs(dT))), None, "K"))
                curves.append(Curve("heating dT_2w", hu[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T, dT,
                                    "B (T)", "ΔT_2ω (K)", single=True,
                                    steps=self._sweep_steps(r) + [step("heating from the 3rd harmonic")]))
            out.append(Measurement(sample="", technique="R(H)", raw_path=str(r.path), label=r.tag,
                                   measured_at=file_date(r.path), settings=settings, curves=curves, steps=steps,
                                   results=[x for x in res if x.value is not None], files=files))
        for rt in self.rts.values():
            fd = (rt.meta or {}).get("Filter delay corrected")
            par = {"B": ((rt.B_oe or 0) / hh.OE_PER_T, "T")}
            if rt.current_A:
                par["I"] = (rt.current_A * 1e6, "µA")
            res = [Result("B", (rt.B_oe or 0) / hh.OE_PER_T, None, "T")]
            if rt.current_A:
                res.append(Result("I", rt.current_A, None, "A"))
            smp = self._sample_of(rt.path)
            settings = {"geometry factor (ρ/R)": rt.rho_factor, "I_A": rt.current_A, "f_Hz": rt.f_Hz,
                        "T_range_K": [round(float(np.nanmin(rt.T)), 1), round(float(np.nanmax(rt.T)), 1)]
                        if np.size(rt.T) else None}
            if self.thick.value_for(smp):
                settings.update(thickness_nm=self.thick.value_for(smp), thickness_source=self.thick.source_for(smp))
            settings = {k: v for k, v in settings.items() if v is not None}
            settings.update({k: str(v) for k, v in (rt.meta or {}).items() if k not in settings})
            out.append(Measurement(sample="", technique="R(T)", raw_path=str(rt.path), label=rt.label,
                                   measured_at=file_date(rt.path), results=res, settings=settings,
                                   curves=[Curve("R (Ohm)", rt.T, rt.R, "T (K)", "R (Ω)", kind="R (Ω)", main=True,
                                                 params=par, steps=[step("lock-in delay correction", settings=str(fd))]
                                                 if fd else [])]))
        for rp in self.rphis.values():
            try:
                col, q, kind, unit, fit = self._rphi_fit(rp)
            except ValueError:
                continue
            res = [Result("T", rp.T_K, None, "K"), Result("B", (rp.B_oe or 0) / hh.OE_PER_T, None, "T"),
                   Result("I", rp.current_A, None, "A"), Result("f", rp.f_Hz, None, "Hz"),
                   Result("signal", f"{hh.short_name(col)} ({q})")]
            res += [Result(k, v, None, u) for k, v, u in hh.rphi_results(fit, unit, kind)]
            y, _ = hh.rphi_signal(rp, col, q)
            pc, ym, _, _ = hh.bin_phi(rp.phi, y, self.sp_phi_bin.value())
            settings = {"quantity": q, "channel": kind, "fit orders": str(fit["orders"]), "R2": f"{fit['R2']:.5f}"}
            settings.update({k: str(v) for k, v in (rp.meta or {}).items()})
            nm, bin_ = hh.short_name(col), self.sp_phi_bin.value()
            how = [step("resistivity", rho_factor=rp.rho_factor)] if q == "rho" else []
            how += [step("binned", width_deg=bin_)] if bin_ else []
            par = {"B": ((rp.B_oe or 0) / hh.OE_PER_T, "T")}
            if rp.T_K is not None:
                par["T"] = (float(rp.T_K), "K")
            if rp.current_A:
                par["I"] = (rp.current_A * 1e6, "µA")
            out.append(Measurement(sample="", technique="R(φ)", raw_path=str(rp.path), label=rp.label,
                                   measured_at=file_date(rp.path), settings=settings,
                                   results=[x for x in res if x.value is not None],
                                   steps=[step("Fourier fit", signal=nm, channel=kind, orders=list(fit["orders"]))],
                                   curves=[Curve(f"{nm} ({unit})", pc, ym, "φ (°)", f"{unit}", main=True,
                                                 params=par, steps=how)]))
        return out

    def on_remove(self):
        rows = sorted({self.file_list.row(it) for it in self.file_list.selectedItems()}, reverse=True)
        for r in rows:
            self.file_list.takeItem(r)
            f = self.files.pop(r)
            self.zi_geo.pop(f, None)
            for d in (self.sweeps, self.rts, self.rphis):      # what was evaluated from this file
                for k in [k for k, x in d.items() if f in (Path(x.path), hh.real_path(x.path))]:
                    del d[k]
        self._refresh_orient()
        if rows:
            self.refresh_lists()

    def on_clear(self):
        self.zi_geo.clear()
        self.files.clear()
        self.file_list.clear()
        self._refresh_orient()
        self.sweeps.clear()
        self.rts.clear()
        self.rphis.clear()
        self.refresh_lists()

    def restore_saved(self, rows):
        """After 'Open' from the database (and the evaluation): rebuild the stored Hall fits
        (stages, excluded windows → THE residual) of the opened measurements."""
        from .db_widgets import current_db
        n = 0
        for row in rows:
            try:
                m = current_db().measurement(int(row["id"]))
            except Exception:
                continue
            mst = (m.get("settings") or {}).get("_mr_fit")
            path = str(row.get("raw_path") or m.get("raw_path") or "")
            mres = self.sweeps.get(path)
            if mst and mres is not None:
                k = self.mr_fit.restore(mres, mst)
                if k:
                    self.log(f"MR / two-band: {k} stored fit(s) of {mres.path.name} redone.")
            ist = (m.get("settings") or {}).get("_induction")
            ires = self.sweeps.get(path)
            if ist and ires is not None and self.induction.restore(ires, ist):
                self.log(f"Inductance: stored φ / C of {ires.path.name} restored.")
            st = (m.get("settings") or {}).get("_hall_fit")
            res = self.sweeps.get(path)
            if st and res is not None:
                n += self.hall_fit.restore(res, st)
        if n:
            self.log(f"Hall fit: {n} stored fit stage(s) restored (sub-tab 'Hall fit').")
            self.ind_page.show_method(self.hall_fit)
        return n

    def batch_evaluate(self):
        """Batch evaluation (Evaluation menu): the loaded files that have no result yet."""
        done = {hh.real_path(r.path) for d in (self.sweeps, self.rts, self.rphis) for r in d.values()}
        self.on_run(only=[p for p in self.files if p not in done])

    def on_run(self, *_, write=True, only=None):
        """Evaluate the loaded files (or ``only`` these). ``write=False`` (opened from the database): only
        show the result, no files are written into output/."""
        if not self.files:
            show_error(self, "No files", ValueError("Add measurement files first."))
            return
        try:
            s = self.collect_settings()
        except ValueError as e:
            show_error(self, "Invalid input", e)
            return
        if not self._remind_orientation():
            return
        self.settings_used = s
        if not write:
            s = replace(s, write_files=False, make_plots=False)
        self._save_config()
        self.btn_run.setEnabled(False)
        self.progress.setRange(0, len(self.files))
        self.log(f"=== Start: {len(self.files)} file(s), geometry {s.geometry}, output "
                 f"{'V' if s.mode == 'voltage' else 'ρ'}, {hh.METHODS[s.method]} ===")
        ok = 0
        try:
            files = list(self.files if only is None else only)
            for i, path in enumerate(files, 1):
                if path not in self.files:          # removed while the evaluation runs
                    continue
                self.progress.setValue(i - 1)
                self.log(f"[{i}/{len(self.files)}] {path.name}")
                try:
                    o = self.orient.get(path)
                    smp = self._sample_of(path)       # files of several samples: each with its own thickness
                    t_nm, t_src = self.thick.value_for(smp), self.thick.source_for(smp)
                    if s.mode == "rho" and not t_nm:
                        raise ValueError(f"no thickness known for {smp or 'this file'}: no ρ (group 2, t)")
                    if len(self.files) > 1 and t_nm:
                        self.log(f"  {smp}: t = {t_nm:g} nm ({t_src})")
                    sp = replace(s, t_um=t_nm * 1e-3, plots_later=True, orientation=o if o and not o.is_empty() else None,
                                 device_geometry=self.zi_geo.get(path))
                    for res in hh.process_path(path, sp, self.log):
                        res.t_source = t_src
                        res.used = sp           # settings of this evaluation (analysis steps)
                        if isinstance(res, hh.FileResult):
                            old = self.sweeps.get(str(res.path))
                            if not write and old is not None:
                                res.csv_path = old.csv_path         # written by an earlier 'Start'
                            self.sweeps[str(res.path)] = res
                            if res.csv_path:
                                self.log(f"  ✓ saved: output/{res.csv_path.name}")
                        elif isinstance(res, hh.RPhiCurve):
                            self.rphis[res.key] = res
                            self.log(f"  ✓ angle scan {res.label} loaded (R(φ) tab)")
                        else:
                            self.rts[res.key] = res
                            self.log(f"  ✓ R(T) curve {res.label} loaded (R(T) tab)")
                    ok += 1
                except ValueError as e:
                    self.log(f"  ✗ {e}")
                except Exception as e:  # keep going with the other files
                    self.log(f"  ✗ unexpected error {e!r}\n{traceback.format_exc()}")
        finally:
            self.progress.setValue(len(self.files))
            self.btn_run.setEnabled(True)
        self.log(f"=== Done: {ok}/{len(self.files)} files evaluated ===")
        if not write:
            self.log("Opened to look at: nothing written to output/. 'Start evaluation' writes the files.")
        self._watch_exports()
        self.refresh_lists()
        self.db.auto()
        if self.rphis and not self.sweeps and not self.rts:
            self.tabs.setCurrentWidget(self.list_phi.parentWidget())
            self.list_phi.selectAll()
            self.on_rphi(False, quiet=True)
        elif self.rts and not self.sweeps:
            self.tabs.setCurrentWidget(self.list_rt.parentWidget())
            self.on_rt_plot(False)

    def _watch_exports(self):
        """The figures are written in the background: say when they are done, or what failed."""
        from evalprog.core import export
        if getattr(self, "_export_timer", None) is None:
            self._export_timer = QTimer(self)
            self._export_timer.setInterval(500)
            self._export_timer.timeout.connect(self._watch_exports)
            self._exported = 0
        n, bad, waiting = export.finished_exports()
        self._exported += n
        for p, exc in bad:
            self.log(f"  ✗ figure {p.name} not saved: {exc}")
        if waiting:
            self._export_timer.start()
            return
        self._export_timer.stop()
        if self._exported:
            self.log(f"  ✓ {self._exported} figures saved in output/figures/")
        self._exported = 0

    def on_open_output(self):
        r = self._sweep_by_label(self.cb_prev_file.currentText())
        folder = r.path.parent / "output" if r else (self.files[0].parent / "output" if self.files else None)
        if not folder or not folder.exists():
            show_error(self, "Output folder", ValueError("There is no output folder yet."))
            return
        if sys.platform.startswith("win"):
            os.startfile(folder)  # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])

    # ================================================================ preview
    def _on_prev_file(self):
        r = self._sweep_by_label(self.cb_prev_file.currentText())
        self.cb_prev_col.blockSignals(True)
        self.cb_prev_col.clear()
        if r:
            self.cb_prev_col.addItems(r.value_cols)
        self.cb_prev_col.blockSignals(False)
        self._update_preview()

    def _sync_preview_controls(self, r):
        """Signal belongs to sym/antisym and raw data; quantity, harmonic and data to R(H)."""
        rh = self.rb_rh.isChecked()
        self.cb_prev_col.setEnabled(not rh)
        for w in (self.cb_quant, self.cb_harm):
            w.setEnabled(rh)
        has_steps = bool(r and (r.steps is not None or r.is_steps))
        self.cb_data.setEnabled(rh and bool(r and r.steps is not None))
        self.chk_err.setEnabled(rh and has_steps)
        self.cb_data.setToolTip("" if r is None or r.steps is not None or r.is_steps
                                else "No averaged steps found for this measurement "
                                     "(group 'steps' in the .h5 or <name>_steps.csv).")

    def _preview_title(self, r) -> str:
        o = r.orientation.label() if r.orientation else ""
        return f"{r.path.stem}   ({r.tag})" + (f"\n{o}" if o else "")

    def _update_preview(self):
        r = self._sweep_by_label(self.cb_prev_file.currentText())
        self._sync_preview_controls(r)
        col = self.cb_prev_col.currentText()
        fig = self.plot_prev.figure
        if not r or not col:
            fig.clear()
            self.plot_prev.draw()
            return
        with hh.MPL_LOCK:
            if self.rb_rh.isChecked():
                h = self.cb_harm.currentText()
                hh.plot_rh(fig, r, [1, 2, 3] if h == "all" else [int(h[0])],
                           self.cb_quant.currentText(), self._preview_title(r),
                           show=("continuous", "steps", "both")[self.cb_data.currentIndex()],
                           errorbars=self.chk_err.isChecked())
            elif self.rb_sym.isChecked():
                hh.plot_sym_antisym(fig, r.loop, col, hh.col_unit(r, col), self._preview_title(r))
            else:
                hh.plot_raw(fig, r, col)
        self.plot_prev.draw()

    # ================================================================ R(T)
    def on_rt_import(self):
        paths = open_files(self, "Import R(T) table", "Data (*.txt *.dat *.csv);;All files (*)", key="hh_dir")
        if not paths:
            return
        s = self.settings_used or self.collect_settings()
        try:
            rt = hh.load_rt_table(Path(paths[0]), self.sp_colT.value(), self.sp_colR.value(), hh.rho_factor_from(s))
        except ValueError as e:
            show_error(self, "R(T) import", e)
            return
        self.rts[rt.key] = rt
        self.log(f"R(T) table imported: {rt.label} ({rt.T.min():.2f} … {rt.T.max():.2f} K, {len(rt.T)} points)")
        self.refresh_lists()

    def on_rt_remove(self):
        for it in self.list_rt.selectedItems():
            self.rts.pop(it.data(Qt.UserRole), None)
        self.refresh_lists()

    def on_rt_plot(self, save=False):
        keys = [it.data(Qt.UserRole) for it in self.list_rt.selectedItems()] or list(self.rts)
        if not keys:
            show_error(self, "R(T)", ValueError("No R(T) curves loaded yet."))
            return
        rts = [self.rts[k] for k in keys if k in self.rts]
        col = self.cb_rt_sig.currentText()
        quantity = _pick(hh.QUANTITIES_RT, self.cb_rt_q.currentText(), "R")
        norm = _pick(hh.RT_NORMS, self.cb_rt_norm.currentText(), "none")
        param = _pick(hh.RT_PARAM_LABELS, self.cb_rt_param.currentText(), "B")
        n, T_ref, window = self.sp_rt_n.value(), self.sp_rt_tref.value(), self.sp_rt_win.value()
        if param != "idx":
            rts.sort(key=lambda r: (hh.rt_param_value(r, param) is None, hh.rt_param_value(r, param) or 0))
        curves, unit, skipped = hh.build_rt_comparison(rts, col, quantity, norm, n, T_ref, param, window)
        for sk in skipped:
            self.log(f"  WARNING: R(T) skipped – {sk}")
        if not curves:
            show_error(self, "R(T)", nothing_left("None of the marked curves can be shown", skipped))
            return
        if " / " in unit:
            self.log(f"  WARNING: different units ({unit})")
        ylabel = hh.rt_ylabel(col, quantity, norm)
        style = {"cmap": self.cb_rt_cmap.currentText(), "reverse": self.chk_rt_cmap_rev.isChecked(),
                 "lw": self.sp_rt_lw.value(), "ls": self.cb_rt_ls.currentText(),
                 "legend": self.cb_rt_legend.currentText(), "legend_size": self.sp_rt_leg.value(),
                 "legend_fields": [k for k, a in self.act_rt_leg.items() if a.isChecked()],
                 "legend_common": self.act_rt_leg_common.isChecked(),
                 "legend_note": self.ed_rt_legnote.text().replace("\\n", "\n").strip(),
                 "right_color": self.cb_rt_col2.currentText(), "right_reverse": self.chk_rt_col2_rev.isChecked()}
        marks = sorted({round(r.T_K, 2) for r in self.sweeps.values() if r.T_K is not None}) \
            if self.chk_rt_marks.isChecked() else []
        kw = {"style": style, "show_der": self.chk_rt_der.isChecked(), "show_raw": self.chk_rt_raw.isChecked(),
              "offset": self.sp_rt_off.value(), "marks": marks, "window": window,
              "title": hh.series_title([], [c["res"] for c in curves])}
        col2 = self.cb_rt_sig2.currentText()
        if col2 != "off" and col2 != col:
            curves2, unit2, skipped2 = hh.build_rt_comparison([c["res"] for c in curves], col2, quantity, norm,
                                                              n, T_ref, param, window, deriv=False)
            for sk in skipped2:
                self.log(f"  WARNING: right axis, skipped – {sk}")
            if curves2:
                kw["right"] = {"curves": curves2, "unit": unit2, "ylabel": hh.rt_ylabel(col2, quantity, norm)}
        args = (curves, unit, ylabel, param)
        with hh.MPL_LOCK:
            hh.plot_rt_comparison(self.plot_rt.figure, *args, **kw)
        self.plot_rt.draw()
        self._last_rt = {"args": args, "kw": kw, "curves": curves, "unit": unit, "ylabel": ylabel, "col": col,
                         "quantity": quantity, "norm": norm, "param": param, "window": window}
        self.log(f"R(T): {len(curves)} curve(s), {ylabel} [{unit}]")
        if save:
            base = hh.export_rt_comparison(self._last_rt, self.sp_dpi.value())
            self.log(f"R(T) saved: output/{base}_curves.csv, figure output/figures/comparison/{base}.png")

    # ================================================================ heating
    def on_heating(self, all_=False):
        targets = self._sorted_sweeps() if all_ else [r for r in [self._sweep_by_label(self.cb_heat_file.currentText())] if r]
        if not targets:
            show_error(self, "Heating", ValueError("Evaluate field sweeps first."))
            return
        if not self.rts:
            show_error(self, "Heating", ValueError("Load an R(T) curve first (evaluate a measurement file or "
                                                   "import a table in the R(T) tab)."))
            return
        fixed = next((rt for rt in self.rts.values() if rt.label == self.cb_heat_rt.currentText()), None)
        window = self.sp_heat_win.value()
        _, last = hh.run_heating(targets, list(self.rts.values()), window, fixed, self.sp_dpi.value(),
                                 self.log, write_summary=all_)
        if last:
            with hh.MPL_LOCK:
                hh.plot_heating(self.plot_heat.figure, *last, window)
            self.plot_heat.draw()
        self.refresh_lists()
        self.db.auto()

    # ================================================================ Hall
    def on_hall(self):
        sel = self._selected_left()
        if not sel:
            show_error(self, "Hall", ValueError("Mark at least one measurement in the left column (Measurement files)."))
            return
        col = self.cb_hall_sig.currentText()
        if col == hh.ROT_R and any(f"{col}_antisym" not in r.vloop.columns for r in sel):
            col = hh.RE1            # files without an in-phase signal (not from the lock-in program)
            self.log("Hall: no in-phase (R) signal in some files – using Re 1st harmonic.")
        model = _pick(hh.HALL_MODELS, self.cb_hall_model.currentText(), "sat")
        quantity = _pick(hh.HALL_QUANT, self.cb_hall_q.currentText(), "rho")
        bmin = self.sp_hall_bmin.value()
        items, unit = hh.run_hall(sel, col, bmin, model, quantity, self._t_um,
                                  self.sp_dpi.value(), self.log)
        if items:
            with hh.MPL_LOCK:
                hh.plot_hall(self.plot_hall.figure, items, unit, bmin, col)
            self.plot_hall.draw()
        self.refresh_lists()
        self.db.auto()

    def on_hall_clear(self):
        col = self.cb_hall_sig.currentText()
        for r in self._selected_left():
            r.hall.pop(col, None)
        self.refresh_lists()

    # ================================================================ comparison
    def _on_cmp_signal(self):
        n = hh.harmonic_of(self.cb_cmp_sig.currentText())
        self.sp_cmp_n.setValue(n)
        self.cb_cmp_comp.setCurrentText(hh.COMPONENTS["antisym" if n == 2 else "sym"])

    def on_select_series(self):
        sel = self._selected(self.list_cmp)
        if not sel:
            show_error(self, "Series", ValueError("Mark one measurement as reference first."))
            return
        vary = _pick(hh.SERIES_LABELS, self.cb_vary.currentText(), "T")
        ref = sel[0]
        members = {str(r.path) for r in self.sweeps.values() if hh.same_series(r, ref, vary)}
        for i in range(self.list_cmp.count()):
            it = self.list_cmp.item(i)
            it.setSelected(it.data(Qt.UserRole) in members)
        self.cb_cmp_param.setCurrentText(hh.PARAM_LABELS[vary])
        self.chk_loglog.setChecked(vary == "I")
        self.log(f"Series: {len(members)} measurement(s), varied: {hh.SERIES_LABELS[vary]}")

    def _the_of(self, r):
        """Hall fit residual of a measurement: the fit of this session, else the one in its analysed file
        (only if it was not made with an older phase)."""
        cur = self.hall_fit.the_curve(r)
        if cur is not None or self.records.status(self.key_of(r)).get("hallfit") != "done":
            return cur
        found = {}
        for name, c in self.records.curves(r).items():
            m = re.match(r"Hall fit .*\b(up|down)\b.*THE residual$", name)
            if m:
                unit = c["y_label"].partition("(")[2].rstrip(")")
                found[m[1]] = (c["x"], np.array(c["y"], float), unit)
        return the_tuple(found)

    def on_compare(self):
        sel = self._selected(self.list_cmp)
        if not sel:
            show_error(self, "Comparison", ValueError("Mark measurements in the list."))
            return
        col = self.cb_cmp_sig.currentText()
        comp = _pick(hh.COMPONENTS, self.cb_cmp_comp.currentText(), "sym")
        quantity = _pick(hh.QUANTITIES, self.cb_cmp_q.currentText(), "V")
        norm = _pick(hh.NORMS, self.cb_cmp_norm.currentText(), "none")
        param = _pick(hh.PARAM_LABELS, self.cb_cmp_param.currentText(), "T")
        n = self.sp_cmp_n.value() if norm == "In" else 0.0
        offset = self.sp_cmp_off.value()
        b0 = self.sp_cmp_b0.value() * hh.OE_PER_T if self.rb_b0.isChecked() else None
        if param != "idx":
            sel.sort(key=lambda r: (hh.param_value(r, param) is None, hh.param_value(r, param) or 0))
        if hh.THE_COL in (col, self.cb_cmp_sig2.currentText()):
            for r in sel:
                r.the_resid = self._the_of(r)
        curves, unit, skipped = hh.build_comparison(sel, col, comp, quantity, norm, n, param)
        for sk in skipped:
            self.log(f"  WARNING: skipped – {sk}")
        if not curves:
            show_error(self, "Comparison", nothing_left("None of the marked measurements can be evaluated", skipped))
            return
        if " / " in unit:
            self.log(f"  WARNING: different units ({unit})")
        dep = hh.dependence(curves, b0)
        loglog = self.chk_loglog.isChecked()
        fit = hh.power_fit(dep["x"].to_numpy(float), dep["y"].to_numpy(float)) if loglog and len(dep) else None
        ylabel = hh.comparison_ylabel(col, comp, quantity)
        args = (curves, unit, ylabel, param, offset, self.cb_cmp_branch.currentText(), dep, fit, loglog, b0)
        kw = {"show_right": self.chk_right_plot.isChecked(), "style": self._cmp_style(),
              "title": hh.series_title([c["res"] for c in curves])}
        xlim = (self.sp_fit_lo.value(), self.sp_fit_hi.value()) if self.chk_fit_lim.isChecked() else None
        pfit = hh.dep_fit(dep["x"].to_numpy(float), dep["y"].to_numpy(float),
                          self.cb_dep_fit.currentText(), xlim) if len(dep) else None
        if pfit:
            kw["dep_fit_res"] = pfit
        if self.chk_xlim2.isChecked():
            kw["xlim2"] = (self.sp_xlim2_lo.value(), self.sp_xlim2_hi.value())
        elif self.cb_dep_fit.currentText() != "none":
            self.log("  WARNING: fit not possible (too few values vs. parameter"
                     + (" in the fit range)" if xlim else ")"))
        col2 = self.cb_cmp_sig2.currentText()
        comp2 = _pick(hh.COMPONENTS, self.cb_cmp_comp2.currentText(), comp)
        if col2 != "off" and (col2 != col or comp2 != comp):
            curves2, unit2, skipped2 = hh.build_comparison(sel, col2, comp2, quantity, norm, n, param)
            for sk in skipped2:
                self.log(f"  WARNING: right axis, skipped – {sk}")
            if curves2:
                kw["right"] = {"curves": curves2, "unit": unit2,
                               "ylabel": hh.comparison_ylabel(col2, comp2, quantity)}
        with hh.MPL_LOCK:
            hh.plot_comparison(self.plot_cmp.figure, *args, **kw)
        self.plot_cmp.draw()
        self._last_cmp = {"args": args, "kw": kw, "col": col, "comp": comp, "quantity": quantity, "norm": norm,
                          "param": param, "first": sel[0], "n": n}
        pname, punit = hh.PARAMS[param]
        self.log(f"Comparison: {len(curves)} curves, {ylabel} [{unit}], colour/x = {pname}")
        if len(dep):
            where = f"at B = {b0 / hh.OE_PER_T:g} T" if b0 is not None else "maximum"
            for _, r in dep.sort_values("x").iterrows():
                self.log(f"  {pname} = {r['x']:8.4g} {punit:3s}  S({where}) = {r['y']:+.4e} {unit}")
        if fit:
            err = "" if np.isnan(fit["err"]) else f" ± {fit['err']:.3f}"
            self.log(f"  power law |S| ∝ {pname}^n:  n = {fit['n']:.3f}{err}")
        if pfit:
            r2 = "" if np.isnan(pfit["r2"]) else f",  R² = {pfit['r2']:.5f}"
            rng = f", {pfit['n_points']} points {pfit['range'][0]:g}…{pfit['range'][1]:g} {punit}" if xlim else ""
            self.log(f"  fit {pfit['kind']} (x = {pname} [{punit}], S in {unit}{rng}):  {pfit['text']}{r2}")
        Ts = [r.T_K for r in sel if r.T_K is not None]
        if param != "T" and Ts and max(Ts) - min(Ts) > 1.0:
            self.log(f"  Note: temperatures differ by {max(Ts) - min(Ts):.2f} K.")

    def _cmp_style(self) -> dict:
        return {"cmap": self.cb_cmap.currentText(), "reverse": self.chk_cmap_rev.isChecked(),
                "lw": self.sp_lw.value(), "ls": self.cb_ls.currentText(),
                "same_updown": self.chk_same_ud.isChecked(),
                "lw_up": self.sp_lw_up.value(), "ls_up": self.cb_ls_up.currentText(),
                "legend": self.cb_legend.currentText(), "legend_size": self.sp_leg.value(),
                "legend_fields": [k for k, a in self.act_leg.items() if a.isChecked()],
                "legend_note": self.ed_legnote.text().replace("\\n", "\n").strip(),
                "legend_common": self.act_leg_common.isChecked(),
                "right_color": self.cb_cmp_col2.currentText(), "right_reverse": self.chk_col2_rev.isChecked()}

    def _sync_cmp_style(self, *_):
        for w in (self.cb_ls_up, self.sp_lw_up):
            w.setEnabled(not self.chk_same_ud.isChecked())

    def _replot_compare(self, *_):
        """Right axis / right plot toggled: redraw if a comparison is shown."""
        if self._last_cmp and self._selected(self.list_cmp):
            self.on_compare()

    def on_compare_save(self):
        if not self._last_cmp:
            show_error(self, "Comparison", ValueError("Plot first."))
            return
        base = hh.export_comparison(self._last_cmp, self.sp_dpi.value())
        self.log(f"Comparison saved: output/{base}_curves.csv (+ _values.csv), figure output/figures/comparison/{base}.png")

    # ================================================================ config
    def _save_config(self):
        s = settings()
        s.beginGroup("harmonics")
        for k, w in {"L": self.sp_L, "w": self.sp_w, "step": self.sp_step}.items():
            s.setValue(k, w.value())
        s.setValue("geometry", "xy" if self.rb_xy.isChecked() else "xx")
        s.setValue("current", "measured" if self.rb_meas.isChecked() else "header")
        s.setValue("output", self.cb_out.currentIndex())
        s.setValue("values", self.cb_values.currentIndex())
        s.endGroup()

    def _load_config(self):
        s = settings()
        s.beginGroup("harmonics")
        try:
            for k, w in {"L": self.sp_L, "w": self.sp_w, "step": self.sp_step}.items():
                v = s.value(k)
                if v is not None:
                    w.setValue(float(v))
            if s.value("geometry") == "xy":
                self.rb_xy.setChecked(True)
            if s.value("current") == "measured":
                self.rb_meas.setChecked(True)
            if s.value("output") is not None:
                self.cb_out.setCurrentIndex(int(s.value("output")))
            if s.value("values") is not None:
                self.cb_values.setCurrentIndex(int(s.value("values")))
        except (TypeError, ValueError):
            pass
        s.endGroup()
