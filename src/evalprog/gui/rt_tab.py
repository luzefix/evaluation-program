"""R(T) tab: transport vs temperature (QD ETO / Resistivity option / lock-in)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QTabWidget, QWidget

from evalprog.core.rt import analysis as rta
from evalprog.core.rt.io import load_rt

from evalprog.db.evaluated import step
from evalprog.db.quality import OUTDATED
from evalprog.db.thickness import OWN
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import now, save_canvas, safe_name, write_frame, write_origin

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced, output_dir,
                     pair, remember, tab_page)
from .db_widgets import SaveToDB, _fkey, file_date, sample_names
from .rt_fit_panel import RTFitPanel
from .widgets import (PlotWidget, nothing_left, ResultsTable, combo, group, hbox, info_label, open_files,
                      scroll_panel, show_error, spin)

RESULT_NAMES = {0: ["Tc_onset", "Tc_mid", "Tc_zero", "Tc_onset_tangent", "dTc"],
                1: ["T_feature1", "T_feature2", "T_feature3", "T_feature4", None]}

MODES = ["Superconducting", "Magnetic / kinks", "Metal–insulator"]
QUANTITIES = ["R (Ω)", "ρ", "R_sheet (Ω/□)", "R / R(300 K)"]


class RTTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.datasets = []     # list of RTData
        self._loading = False  # several files: analysed and drawn after the last one
        self.results = []      # summary rows
        self.marker = None
        self.ask_zi_setup = True    # lock-in program files: ask for demodulators / geometry (False: tests)
        self.stored_setups = {}     # file key -> lock-in setup of a saved entry, used instead of asking
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_add, self.on_remove, self.on_clear, checkable=True,
                                   hint="Ticked curves are plotted in the Preview; the highlighted one is "
                                        "analysed and saved.")
        self.list = self.files.list
        self.list.itemChanged.connect(lambda *_: self.redraw())
        self.list.currentItemChanged.connect(lambda *_: (self._follow_sample(), self._loading or self.redraw()))
        lay.addWidget(self.files.group)
        self.chk_delay = QCheckBox("Correct filter delay (lock-in program, continuous ramps)")
        self.chk_delay.setChecked(True)
        self.chk_delay.setToolTip("Shifts T and H by the lock-in filter delay n·τ of each demodulator "
                                  "(T_corr(t) = T(t − n·τ)). Applies to files loaded afterwards.")
        self.files.group.layout().addRow(self.chk_delay)
        self.btn_zi = QPushButton("Lock-in setup …")
        self.btn_zi.setToolTip("Demodulators, MR / Hall and sample dimensions of the highlighted lock-in program "
                               "file. The file is loaded again with the new setup.")
        self.btn_zi.clicked.connect(self.on_zi_setup)
        self.files.group.layout().addRow(self.btn_zi)

        self.cb_geom = combo(["bar (L, w)", "van der Pauw", "none"])
        self.sp_t = spin(0.0, 0, 1e7, 2, 1, " nm")
        from .thickness import ThicknessField
        self.thick = ThicknessField(self, self.sp_t)
        self.sp_L = spin(1000.0, 0, 1e6, 1, 10, " µm")
        self.sp_w = spin(100.0, 0, 1e6, 1, 10, " µm")
        self.sp_f = spin(1.0, 0.01, 1.0, 4, 0.01)
        self.cb_unit = combo(list(rta.RHO_UNITS), "uOhm cm")
        later = debounced(self, self.redraw)    # redraw = all curves + derivatives
        for w in (self.sp_t, self.sp_L, self.sp_w, self.sp_f):
            w.valueChanged.connect(later)
        self.cb_geom.currentIndexChanged.connect(self.redraw)
        self.cb_unit.currentIndexChanged.connect(self.redraw)
        lay.addWidget(group("2  Sample && geometry", [
            ("Type", self.cb_geom), ("Thickness t", self.thick.row), self.thick.lbl, ("Length L (V contacts)", self.sp_L),
            ("Width w", self.sp_w), ("vdP factor f", self.sp_f), ("ρ unit", self.cb_unit),
            info_label("optional – for ρ and R_sheet")]))

        self.cb_mode = combo(MODES)
        self.sp_win = spin(1.0, 0.01, 100, 2, 0.1, " K")
        self.sp_tmin = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_tmax = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_tmax.setSpecialValueText("max")
        self.sp_on = spin(90, 1, 99.9, 1, 1, " %")
        self.sp_low = spin(10, 0.1, 99, 1, 1, " %")
        self.sp_zero = spin(1, 0.001, 50, 3, 0.5, " %")
        self.sp_rrr_hi = spin(300, 1, 1000, 1, 1, " K")
        self.btn_run = QPushButton("▶  Analyse highlighted curve")
        self.btn_run.clicked.connect(self.on_analyse)
        self.lbl_res = info_label("")
        self.lbl_old = info_label("")
        self.lbl_old.setStyleSheet("color: #b35c00; font-weight: bold;")
        self.lbl_old.setVisible(False)
        lay.addWidget(group("3  Evaluation", [
            ("Type", self.cb_mode), ("Derivative window", self.sp_win),
            ("T range", hbox(self.sp_tmin, self.sp_tmax)),
            ("SC: onset / low / zero", hbox(self.sp_on, self.sp_low, self.sp_zero)),
            ("RRR: T_high", self.sp_rrr_hi), self.btn_run, self.lbl_res, self.lbl_old,
            info_label("Click in the Preview plot to set a manual marker temperature.")]))

        self.btn_save_data = QPushButton("Save curve (.csv)")
        self.btn_save_data.clicked.connect(self.on_save_data)
        self.btn_save_res = QPushButton("Save results table (.csv)")
        self.btn_save_res.clicked.connect(self.on_save_results)
        self.btn_save_fig = QPushButton("Save figure (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_fig)
        self.export = ExportGroup(self._out_folder, [self.btn_save_data, self.btn_save_res, self.btn_save_fig])
        self.grp_export = self.export.group
        lay.addWidget(self.grp_export)
        self.db = SaveToDB("R(T)", self.db_record, self, figure=self._db_figure,
                           main_axes=lambda: self.ax1)
        self.db.sample_hooks.append(self.thick.set_sample)
        self.db.channel_hook = self._channel_sample      # one file may hold two samples (Ch1 / Ch2)
        self.ed_name = self.db.ed_sample          # sample name (used for file names and the table)
        lay.addWidget(self.db.group)
        self.analysed = {}     # (dataset, channel) -> {"values": {...}, "mode": str, "branch": str}

        # ---- right: Preview (plot, results, fits) | Comparison, log below
        self.cb_branch = combo(["all", "cooling", "warming"])
        self.cb_qty = combo(QUANTITIES)
        self.chk_d2 = QCheckBox("show d²/dT² instead of d/dT")
        for w in (self.cb_branch, self.cb_qty):
            w.currentIndexChanged.connect(self.redraw)
        self.chk_d2.toggled.connect(self.redraw)
        self.plot = PlotWidget(figsize=(9, 7))
        self.ax1 = self.plot.figure.add_subplot(211)
        self.ax2 = self.plot.figure.add_subplot(212, sharex=self.ax1)
        self.plot.canvas.mpl_connect("button_press_event", self._on_click)
        self.table = ResultsTable(["Sample", "Curve", "Branch", "Type", "T1 (K)", "T2 (K)", "T3 (K)",
                                   "T4 (K)", "ΔT (K)", "RRR", "ρ(300 K)", "Details"])
        prev = tab_page([hbox("Branch", self.cb_branch, "Quantity", self.cb_qty, self.chk_d2)], self.plot)
        # model fits over selectable T ranges (own module; results go into db_record)
        self.fit_panel = RTFitPanel(self)
        lay.insertWidget(lay.indexOf(self.grp_export), self.fit_panel.group)

        self.cb_cmp_branch = combo(["all", "cooling", "warming"])
        self.cb_cmp_qty = combo(QUANTITIES)
        self.chk_cmp_der = QCheckBox("derivative d/dT below")
        self.chk_cmp_der.setChecked(True)
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi,
                                   params={"B": "field", "I": "current"},
                                   legend_fields={"file": "file name", "channel": "signal (channel)",
                                                  "B": "field", "I": "current"},
                                   right_signals=[], default_param="idx", name="RT_comparison",
                                   legend_checked=("file", "channel"),
                                   data_page=pair([("Quantity", self.cb_cmp_qty), ("Branch", self.cb_cmp_branch)],
                                                  [("", self.chk_cmp_der)]))
        for w in (self.cb_cmp_branch, self.cb_cmp_qty):
            w.currentIndexChanged.connect(self.cmp.replot)
        self.chk_cmp_der.toggled.connect(self.cmp.replot)
        self.tabs = QTabWidget()
        self.tabs.addTab(prev, "Preview")          # the plot alone gets the whole height
        self.tabs.addTab(self.table, "Results")
        self.tabs.addTab(self.fit_panel.table, "Fits")
        self.tabs.addTab(self.cmp, "Comparison")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda _r, k, _t: self._cmp_file(k) if k is not None else None)
        self.last = None
        remember("rt", {"geom": self.cb_geom, "L": self.sp_L, "w": self.sp_w, "f": self.sp_f,
                        "unit": self.cb_unit, "win": self.sp_win, "rrr": self.sp_rrr_hi})

    def _db_figure(self):
        return self.fit_panel.labbook_figure() or self._current_figure()

    def _current_figure(self):
        return self.cmp.figure if self.tabs.currentWidget() is self.cmp else self.plot.figure

    def _out_folder(self):
        it = self.list.currentItem()
        if it is None:
            return None
        return output_dir(self.datasets[it.data(Qt.UserRole)[0]].path)

    def _cmp_file(self, key):
        di, ci = key
        d = self.datasets[di]
        return (d.path, d.channels[ci].name) if d is not None and ci < len(d.channels) else None

    def _refresh_cmp(self):
        items, names = [], []
        for di, d in enumerate(self.datasets):
            if d is None:
                continue
            for ci, ch in enumerate(d.channels):
                items.append(((di, ci), f"{Path(d.path).name} | {ch.name}"))
                names.append(ch.name)
        self.cmp.set_items(items)
        self.cmp.controls.set_right_signals(list(dict.fromkeys(names)))

    @staticmethod
    def _field_T(d):
        if d.field_oe is None:
            return None
        v = np.asarray(d.field_oe, float)
        return float(np.nanmean(v)) / 1e4 if np.isfinite(v).any() else None

    def _cmp_curves(self, keys, param, right_sig):
        """Comparison: all marked channels, colour by field / current / index."""
        q, br = self.cb_cmp_qty.currentIndex(), self.cb_cmp_branch.currentText()
        win = self.sp_win.value()
        curves, right, skipped, unit, first, units = [], [], [], "", None, []
        for di, ci in keys:
            d = self.datasets[di]
            c = self._curve(di, ci, br, q)
            if c is None or c[0].size < 6:
                skipped.append(f"{Path(d.path).name} | {d.channels[ci].name}: no data in branch '{br}'")
                continue
            T, y, label, unit = c
            units.append(unit)
            o = np.argsort(T)
            B = self._field_T(d)
            I = d.current_A * 1e6 if getattr(d, "current_A", None) else None
            parts = {"file": Path(d.path).stem, "channel": d.channels[ci].name}
            if B is not None:
                parts["B"] = f"{B:.3g} T"
            if I is not None:
                parts["I"] = f"{I:.3g} µA"
            p = {"B": B, "I": I}.get(param)
            if param != "idx" and p is not None:
                parts["param"] = parts.get(param, f"{p:g}")
            der = None
            if self.chk_cmp_der.isChecked():
                try:
                    g, _ys, d1, _d2 = rta.derivatives(T, y, win)
                    der = (g, d1)
                except ValueError:
                    pass
            curves.append({"x": T[o], "y": y[o], "p": p, "parts": parts, "name": label, "der": der,
                           "steps": self._data_steps(d, d.channels[ci], q, br, (di, ci))})
            first = first or d.path
            if right_sig:
                cj = next((j for j, ch in enumerate(d.channels) if ch.name == right_sig), None)
                rc = self._curve(di, cj, br, q) if cj is not None else None
                if rc is not None:
                    o2 = np.argsort(rc[0])
                    right.append({"x": rc[0][o2], "y": rc[1][o2], "unit": rc[3]})
        if not curves:
            raise nothing_left("None of the marked curves has data", skipped)
        qname = QUANTITIES[q].split(" (")[0]
        units = list(dict.fromkeys(units))
        unit = " / ".join(units)
        spec = {"notes": ["different units on one axis: " + unit] if len(units) > 1 else [],
                "curves": curves, "xlabel": "T (K)", "ylabel": f"{qname} ({unit})", "skipped": skipped,
                "param_units": {"B": "T", "I": "µA"}, "path": first,
                "columns": ("Temperature", "K", qname, unit),
                "deriv_label": f"d/dT ({unit}/K, ±{win:g} K)" if self.chk_cmp_der.isChecked() else None,
                "title": self.ed_name.text().strip()}
        if right:
            spec["right"] = {"curves": right, "ylabel": f"{right_sig} ({right[0]['unit']})"}
        return spec

    # --------------------------------------------------------------- data
    def on_add(self):
        paths = open_files(self, "Open R(T) files", "Data (*.dat *.txt *.csv *.lvm *.h5);;All files (*)",
                           multi=True, key="rt_dir")
        self.add_files(paths)

    def add_files(self, paths):
        """Loads several files; analysed and drawn once, after the last one."""
        n = len(self.datasets)
        self._loading = True
        try:
            for p in paths:
                self.add_file(p)
        finally:
            self._loading = False
        if len(self.datasets) > n:
            self.redraw()
            self._auto_analyse()
            self._refresh_cmp()

    @staticmethod
    def _is_zi(path) -> bool:
        from evalprog.core import zi_lockin
        return zi_lockin.is_zi_file(path)

    def add_file(self, path):
        if any(str(d.path) == str(path) for d in self.datasets):
            self.log(f"Already loaded: {Path(path).name}")
            return
        stored = self.stored_setups.pop(_fkey(path), None)
        if stored is None and self.ask_zi_setup and self._is_zi(path):
            stored = self._ask_zi_setup(path)
            if stored is None:
                self.log(f"Skipped {Path(path).name}")
                return
        try:
            d = self._load(path, stored)
        except Exception as exc:
            show_error(self, "Could not read file", exc, path=path)
            return
        self.datasets.append(d)
        di = len(self.datasets) - 1
        for ci, ch in enumerate(d.channels):
            self.files.add_item(f"{Path(path).name} | {ch.name}", (di, ci), checked=ci == 0)
        # the new file becomes the highlighted one (analysis, plot and sample follow it); the
        # sample is recognised from the file name or asked for, never the file name itself
        bad = (d.meta or {}).get("default_geometry", [])
        first = next((i for i, ch in enumerate(d.channels) if ch.name not in bad), 0)
        self.list.setCurrentRow(self.list.count() - len(d.channels) + first)
        self.db.set_source(path)
        self._log_channels(d, bad)
        if not self._loading:
            self._auto_analyse()
        self.log(f"Loaded {Path(path).name}: {d.source}, {len(d.channels)} channel(s), "
                 f"{np.nanmin(d.temperature):.2f}…{np.nanmax(d.temperature):.2f} K, {len(d.temperature)} points")
        if not self._loading:
            self._refresh_cmp()
        self.redraw()

    # ----------------------------------------------------- lock-in setup
    def _ask_zi_setup(self, path, current=None):
        """Setup dialog: {"setups": [...] or None (columns of the program), "delay": bool}, or None."""
        from .zi_setup_dialog import ZISetupDialog
        from evalprog.db.naming import guess_sample
        name = guess_sample(path, sample_names())
        dlg = ZISetupDialog(path, self, thickness_nm=self.thick.value_for(name) if name else 0.0, current=current)
        if dlg.exec() != ZISetupDialog.Accepted:
            return None
        dlg.remember()
        setups = dlg.setups()
        return {"setups": None if setups is None else [asdict(s) for s in setups],
                "delay": self.chk_delay.isChecked()}

    def _load(self, path, stored):
        """``stored``: lock-in setup as returned by :meth:`_ask_zi_setup` (also kept in the database
        entry, settings['_zi_setup']); None for all other files."""
        if stored is None:
            return load_rt(path, delay=self.chk_delay.isChecked(), log=self.log)
        from evalprog.core.zi_lockin import RTSetup
        setups = stored.get("setups")
        d = load_rt(path, delay=stored.get("delay", True), log=self.log,
                    setups=None if setups is None else [RTSetup(**s) for s in setups])
        d.meta = dict(d.meta or {}, zi_setup=stored)
        return d

    def _reload(self, di, stored):
        """Load dataset ``di`` again with another lock-in setup."""
        path = self.datasets[di].path
        self.on_remove([r for r in range(self.list.count()) if self.list.item(r).data(Qt.UserRole)[0] == di])
        self.stored_setups[_fkey(path)] = stored
        self.add_file(path)

    def use_setup(self, path, stored):
        """Setup of a saved entry for ``path``: used when the file is loaded (no dialog); a file that
        is loaded with another setup is loaded again."""
        for di, d in enumerate(self.datasets):
            if _fkey(d.path) == _fkey(path):
                if (d.meta or {}).get("zi_setup") != stored:
                    self._reload(di, stored)
                return
        self.stored_setups[_fkey(path)] = stored

    def on_zi_setup(self):
        it = self.list.currentItem()
        di = it.data(Qt.UserRole)[0] if it is not None else None
        if di is None or not self._is_zi(self.datasets[di].path):
            show_error(self, "Lock-in setup", ValueError("Highlight a curve of a lock-in program file (.h5) first."))
            return
        d = self.datasets[di]
        stored = self._ask_zi_setup(d.path, (d.meta or {}).get("zi_setup"))
        if stored is None:
            return
        try:
            self._load(d.path, stored)          # an unusable setup keeps the file as it is
        except Exception as exc:
            show_error(self, "Lock-in setup", exc, path=d.path)
            return
        self._reload(di, stored)

    def show_curves(self, wanted):
        """Tick the curves ``wanted`` = [(path, channel name)] instead of the default first channel
        of their files and highlight the last one (a saved measurement opened from the database)."""
        keys = {}                                   # (dataset, channel) in the order of ``wanted``
        for path, label in wanted:
            for di, d in enumerate(self.datasets):
                if _fkey(d.path) == _fkey(path):
                    keys.update({(di, ci): None for ci, ch in enumerate(d.channels) if ch.name == label})
        if not keys:
            return
        files = {di for di, _ in keys}
        current = None
        self._loading = True
        try:
            for row in range(self.list.count()):
                it = self.list.item(row)
                key = tuple(it.data(Qt.UserRole))
                if key[0] in files:
                    it.setCheckState(Qt.Checked if key in keys else Qt.Unchecked)
                if key == list(keys)[-1]:
                    current = it
            self.list.setCurrentItem(current)
        finally:
            self._loading = False
        self._follow_sample()
        self._auto_analyse()
        self.redraw()

    # ---- several samples in one file (PPMS resistivity option: one sample per bridge)
    def _channel_sample(self, path, label=None) -> tuple:
        """(channel, sample) of the curve ``label`` of ``path`` if the file name gives a sample for
        each channel ('Ch1_CIO39_Ch2_CIO40'), else ('', ''). Without ``label``: the highlighted curve."""
        from evalprog.db import naming
        named = naming.channel_samples(path, sample_names())
        if len({n.lower() for _c, n in named}) < 2:
            return "", ""
        d = next((d for d in self.datasets if d is not None and str(d.path) == str(path)), None)
        if label is None and d is not None:
            it = self.list.currentItem()
            key = it.data(Qt.UserRole) if it is not None else None
            hit = key is not None and key[0] < len(self.datasets) and self.datasets[key[0]] is d
            label = d.channels[key[1] if hit else 0].name
        ch = naming.channel_number(label or "")
        if ch is None:
            return "", ""
        measured = {naming.channel_number(c.name) for c in d.channels} - {None} if d is not None else {ch}
        return str(ch), naming.assign_channels(named, measured).get(ch, "")

    def _log_channels(self, d, bad):
        found = {}
        for ch in d.channels:
            part, name = self._channel_sample(d.path, ch.name)
            if part:
                found[ch.name.split(" Resist")[0]] = name or "not clear from the file name, will be asked"
        if found:
            self.log(f"{Path(d.path).name}: samples by channel: "
                     + ", ".join(f"{k} → {v}" for k, v in found.items()))
        if bad:
            self.log(f"  WARNING: {', '.join(bad)}: cross section and length were left at 1 in MultiVu, this is "
                     "not the resistivity of the sample. Use the resistance and set the geometry here.")

    def on_remove(self, rows):
        """Remove the files of the marked curves (all their channels)."""
        drop = {self.list.item(r).data(Qt.UserRole)[0] for r in rows if self.list.item(r) is not None}
        if not drop:
            return
        keep = [i for i in range(len(self.datasets)) if i not in drop]
        remap = {old: new for new, old in enumerate(keep)}
        checked = {self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                   if self.list.item(i).checkState() == Qt.Checked}
        for i in sorted(drop):
            self.log(f"Removed {Path(self.datasets[i].path).name}")
        self.files.clear()         # first: the signals below redraw and must not see old rows
        self.datasets = [self.datasets[i] for i in keep]
        self.analysed = {(remap[di], ci): v for (di, ci), v in self.analysed.items() if di in remap}
        fp = self.fit_panel
        idx = [i for i, k in enumerate(fp.keys) if k[0] in remap]
        fp.fits[:], fp.colors[:] = [fp.fits[i] for i in idx], [fp.colors[i] for i in idx]
        fp.keys[:] = [(remap[fp.keys[i][0]], fp.keys[i][1]) for i in idx]
        fp._refresh()
        for di, d in enumerate(self.datasets):
            old = keep[di]
            for ci, ch in enumerate(d.channels):
                self.files.add_item(f"{Path(d.path).name} | {ch.name}", (di, ci), checked=(old, ci) in checked)
        if self.list.count():
            self.list.setCurrentRow(0)
        self.last = None
        self._refresh_cmp()
        self.redraw()

    def on_clear(self):
        self.files.clear()         # first: clearing emits signals that still read the datasets
        self.datasets.clear()
        self.analysed.clear()
        self.last = None
        if getattr(self, "fit_panel", None) is not None:
            self.fit_panel.clear()
        self.marker = None
        self._refresh_cmp()
        self.redraw()

    def _sample_of(self, di, ci) -> str:
        d = self.datasets[di]
        return self.db.sample_for(d.path, d.channels[ci].name) or self.db.sample()

    def geometry(self, key=None):
        """Geometry of the curve ``key`` = (dataset, channel), with the thickness of its own sample."""
        t = self.thick.value_for(self._sample_of(*key)) if key is not None else self.sp_t.value()
        kind = {0: "bar", 1: "vdp", 2: "none"}[self.cb_geom.currentIndex()]
        return rta.Geometry(kind=kind, thickness_nm=t, length_um=self.sp_L.value(),
                            width_um=self.sp_w.value(), vdp_f=self.sp_f.value())

    def convert(self, ch, T, y, q=None, key=None):
        """Apply the selected quantity (R, rho, R_sheet, normalised). Returns (y, unit)."""
        q = self.cb_qty.currentIndex() if q is None else q
        unit = ch.unit
        if ch.kind == "R" and ch.unit == "Ohm":
            g = self.geometry(key)
            if q == 1 and g.kind != "none" and g.thickness_nm > 0:      # no thickness known: R stays R
                y = rta.resistivity(y, g, self.cb_unit.currentText())
                unit = self.cb_unit.currentText()
            elif q == 2 and g.kind != "none":
                y = y * g.sheet_factor()
                unit = "Ohm/sq"
        if q == 3:
            hi = np.abs(T - self.sp_rrr_hi.value()) < 2.5
            if hi.any():
                y = y / np.nanmean(y[hi])
                unit = "norm."
        return y, unit

    def y_scale(self, key, q: int):
        """Factor R -> ρ (q = 1, in Ω m) or R_sheet (2) of a curve with the present geometry; None if the
        quantity does not depend on it or cannot be calculated."""
        g = self.geometry(key)
        try:
            return float(g.factor_ohm_m() if q == 1 else g.sheet_factor()) if q in (1, 2) else None
        except (ValueError, ZeroDivisionError):
            return None

    def is_outdated(self, key, q: int, scale) -> bool:
        """Was a value of quantity ``q`` made with another geometry (t, L, w, f) than the present one?"""
        if scale is None:
            return False
        now = self.y_scale(key, q)
        return now is None or abs(now - scale) > 1e-9 * abs(scale)

    def outdated_of(self, key) -> list:
        """ρ(300 K) and fits of a curve that belong to an older geometry: kept and marked, not redone."""
        a = self.analysed.get(tuple(key))
        out = ["ρ(300 K)"] if a and "rho(300 K)" in a["values"] and self.is_outdated(key, 1, a.get("scale")) else []
        return out + self.fit_panel.outdated_of(key)

    def _show_outdated(self):
        it = self.list.currentItem()
        old = self.outdated_of(it.data(Qt.UserRole)) if it is not None else []
        self.lbl_old.setText("⚠ Outdated, made with another geometry: " + ", ".join(old)
                             + ". Analyse or fit again." if old else "")
        self.lbl_old.setVisible(bool(old))

    def curve(self, item, branch=None):
        """(T, y, label, unit) for a list item, branch- and quantity-converted."""
        di, ci = item.data(Qt.UserRole)
        return self._curve(di, ci, branch or self.cb_branch.currentText(), None, item.text())

    def _curve(self, di, ci, b, q=None, label=None):
        d = self.datasets[di]
        ch = d.channels[ci]
        T = d.temperature
        y, unit = self.convert(ch, T, ch.values, q, (di, ci))
        if b != "all":
            br = rta.split_branches(T, y, d.time)
            if b not in br:
                return None
            T, y = br[b]
        else:
            ok = np.isfinite(T) & np.isfinite(y)
            T, y = T[ok], y[ok]
        return T, y, label or f"{Path(d.path).name} | {ch.name}", unit

    def _follow_sample(self):
        """Sample field shows the sample of the highlighted file."""
        it = self.list.currentItem()
        if it is not None and it.data(Qt.UserRole) is not None:
            di = it.data(Qt.UserRole)[0]
            if 0 <= di < len(self.datasets):
                self.db.set_source(self.datasets[di].path)

    # --------------------------------------------------------------- plot
    def redraw(self):
        self.ax1.clear()
        self.ax2.clear()
        unit = ""
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() != Qt.Checked and it is not self.list.currentItem():
                continue
            c = self.curve(it)
            if c is None or c[0].size < 6:
                continue
            T, y, label, unit = c
            o = np.argsort(T)
            lw = 1.6 if it is self.list.currentItem() else 0.9
            (line,) = self.ax1.plot(T[o], y[o], lw=lw, label=label)
            try:
                g, ys, d1, d2 = rta.derivatives(T, y, self.sp_win.value())
                self.ax2.plot(g, d2 if self.chk_d2.isChecked() else d1, lw=lw, color=line.get_color())
            except ValueError:
                pass
        cur = self.list.currentItem()
        fd = self.datasets[cur.data(Qt.UserRole)[0]].meta.get("filter_delay") if cur is not None else ""
        if fd:
            self.ax1.set_title(f"filter delay corrected: {fd}", fontsize=8)
        self.ax1.set_ylabel(f"{self.cb_qty.currentText().split(' (')[0]} ({unit})" if unit else "")
        self.ax2.set_ylabel("d²/dT²" if self.chk_d2.isChecked() else "d/dT")
        self.ax2.set_xlabel("T (K)")
        for ax in (self.ax1, self.ax2):
            ax.grid(alpha=0.25)
        if getattr(self, "fit_panel", None) is not None:
            self.fit_panel.draw(self.ax1, self.ax2)
            self._show_outdated()
        self._draw_markers()
        self.plot.draw()

    def _draw_markers(self):
        if self.last:
            for t, lab, col in self.last.get("markers", []):
                if np.isfinite(t):
                    self.ax1.axvline(t, color=col, ls="--", lw=0.9, label=f"{lab}: {t:.2f} K")
                    self.ax2.axvline(t, color=col, ls="--", lw=0.9)
            nl = self.last.get("normal_line")
            if nl is not None:
                self.ax1.plot(*nl, "k:", lw=1, label="normal state")
        if self.marker is not None:
            self.ax1.axvline(self.marker, color="magenta", lw=1, label=f"manual: {self.marker:.2f} K")
            self.ax2.axvline(self.marker, color="magenta", lw=1)
        if self.ax1.lines:
            self.ax1.legend(fontsize=7, loc="best")

    def _on_click(self, ev):
        if self.fit_panel.picking() or ev.button != 1:     # right / middle drag moves the view
            return
        if ev.inaxes in (self.ax1, self.ax2) and ev.xdata is not None and \
                self.plot.toolbar.mode == "":
            self.marker = float(ev.xdata)
            self.redraw()

    # --------------------------------------------------------------- analysis
    @staticmethod
    def auto_mode(T, y) -> int:
        """Kind of analysis that fits the curve: 0 superconducting (R drops to ~0), 2 metal-insulator
        (R rises towards low T), else 1 (kinks / magnetic transitions)."""
        T, y = np.asarray(T, float), np.asarray(y, float)
        ok = np.isfinite(T) & np.isfinite(y)
        T, y = T[ok], y[ok]
        if T.size < 20 or np.ptp(T) <= 0:
            return 1
        o = np.argsort(T)
        T, y = T[o], np.abs(y[o])
        lo = T <= T[0] + 0.05 * np.ptp(T)
        hi = T >= T[-1] - 0.10 * np.ptp(T)
        r_lo, r_hi, r_max = float(np.median(y[lo])), float(np.median(y[hi])), float(np.max(y))
        if r_max > 0 and r_lo < 0.05 * r_max:
            return 0
        low_part = T <= T[0] + 0.15 * np.ptp(T)
        if low_part.sum() >= 5 and np.polyfit(T[low_part], y[low_part], 1)[0] < 0 and r_lo > 1.02 * np.min(y):
            return 2
        if r_lo > r_hi:
            return 2
        return 1

    def _auto_analyse(self):
        """After loading: analysis of the highlighted curve with the kind that fits the data."""
        it = self.list.currentItem()
        if it is None:
            return
        try:
            c = self.curve(it)
            if c is None:
                return
            self.cb_mode.setCurrentIndex(self.auto_mode(c[0], c[1]))
        except Exception:
            return
        self.on_analyse(quiet=True)

    def _fail(self, title, exc, quiet):
        if quiet:
            self.log(f"  {title}: {exc}")
        else:
            show_error(self, title, exc)

    def on_analyse(self, *_, quiet=False):
        it = self.list.currentItem()
        if it is None:
            return
        c = self.curve(it)
        if c is None:
            self._fail("No data", ValueError("This branch has no data."), quiet)
            return
        T, y, label, unit = c
        tmin = self.sp_tmin.value()
        tmax = self.sp_tmax.value() or float(np.max(T))
        rng = (tmin, tmax)
        mode = self.cb_mode.currentIndex()
        win = self.sp_win.value()
        # RRR and rho(300 K) always from resistance
        di, ci = it.data(Qt.UserRole)
        d = self.datasets[di]
        ch = d.channels[ci]
        rrr_v, rrr_lo = rta.rrr(d.temperature, ch.values, self.sp_rrr_hi.value()), None
        rho300 = float("nan")
        g = self.geometry((di, ci))
        if ch.kind == "R" and ch.unit == "Ohm" and g.kind != "none":
            try:
                m300 = np.abs(d.temperature - 300) < 2.5
                if m300.any():
                    rho300 = float(rta.resistivity(np.nanmean(ch.values[m300]), g, self.cb_unit.currentText()))
            except ValueError:
                pass
        row = [self.ed_name.text(), label, self.cb_branch.currentText(), MODES[mode]]
        try:
            if mode == 0:
                r = rta.superconducting_transition(T, y, window_K=win, onset_frac=self.sp_on.value() / 100,
                                                   low_frac=self.sp_low.value() / 100,
                                                   zero_frac=self.sp_zero.value() / 100, t_range=rng)
                rrr_v, rrr_lo = rta.rrr_normal(d.temperature, ch.values, r, self.sp_rrr_hi.value())
                s, i0 = r.normal_fit
                tt = np.linspace(r.t_low if np.isfinite(r.t_low) else T.min(), r.normal_range[1], 50)
                self.last = {"markers": [(r.t_onset, "onset", "tab:red"), (r.t_mid, "mid", "tab:orange"),
                                         (r.t_zero, "zero", "tab:green"),
                                         (r.t_onset_tangent, "tangent", "tab:purple")],
                             "normal_line": (tt, s * tt + i0)}
                txt = (f"T_c,onset ({self.sp_on.value():.0f} %) = {r.t_onset:.3f} K<br>"
                       f"T_c,mid (50 %) = {r.t_mid:.3f} K<br>"
                       f"T_c,zero ({self.sp_zero.value():g} %) = {r.t_zero:.3f} K<br>"
                       f"T_c,onset (tangent) = {r.t_onset_tangent:.3f} K<br>"
                       f"ΔT_c ({self.sp_on.value():.0f}–{self.sp_low.value():.0f} %) = {r.delta_tc:.3f} K<br>"
                       f"max dR/dT at {r.t_peak_deriv:.3f} K, R_n = {r.r_normal:.4g} {unit}")
                row += [r.t_onset, r.t_mid, r.t_zero, r.t_onset_tangent, r.delta_tc]
                details = f"normal state {r.normal_range[0]:.1f}-{r.normal_range[1]:.1f} K"
            elif mode == 1:
                feats = rta.transition_features(T, y, window_K=win, t_range=rng)
                cols = ["tab:red", "tab:blue", "tab:green", "tab:purple"]
                self.last = {"markers": [(f.temperature, f.kind, cols[i % 4]) for i, f in enumerate(feats[:4])]}
                txt = "<br>".join(f"{f.kind}: {f.temperature:.2f} K (prominence {f.prominence:.2f})"
                                  for f in feats[:6]) or "no features found"
                ts = [f.temperature for f in feats[:4]] + [float("nan")] * 4
                row += ts[:4] + [float("nan")]
                details = "; ".join(f"{f.kind} {f.temperature:.2f}" for f in feats[:4])
            else:
                rows_txt, markers, vals = [], [], []
                if self.cb_branch.currentText() == "all":
                    br = {}
                    for name in ("cooling", "warming"):
                        cb = self.curve(it, name)
                        if cb is not None and cb[0].size > 10:
                            br[name] = (cb[0], cb[1])
                    br = br or {"all": (T, y)}
                else:
                    br = {self.cb_branch.currentText(): (T, y)}
                for name, (tb, yb) in br.items():
                    m = (tb >= rng[0]) & (tb <= rng[1])
                    r = rta.mit_analysis(tb[m], yb[m], window_K=win, branch=name)
                    rows_txt.append(f"{name}: T_MI (max |dlnR/dT|) = {r.t_mit:.2f} K, R_min at {r.t_r_min:.2f} K")
                    markers.append((r.t_mit, f"T_MI {name}", "tab:red" if name == "cooling" else "tab:blue"))
                    vals += [r.t_mit, r.t_r_min]
                hyst = float("nan")
                tm = {n: v for (v, n, _) in markers}
                if "T_MI cooling" in tm and "T_MI warming" in tm:
                    hyst = tm["T_MI warming"] - tm["T_MI cooling"]
                    rows_txt.append(f"hysteresis width = {hyst:.2f} K")
                self.last = {"markers": markers}
                names = [f"{q} ({n})" for n in br for q in ("T_MI", "T_Rmin")][:4]
                names = (names + [None] * 4)[:4] + ["hysteresis"]
                txt = "<br>".join(rows_txt)
                vals = (vals + [float("nan")] * 4)[:4]
                row += vals + [hyst]
                details = ", ".join(br.keys())
        except Exception as exc:
            self._fail("Analysis failed", exc, quiet)
            return
        if np.isfinite(rrr_v):
            low = "T_min" if rrr_lo is None else f"{rrr_lo:.1f} K, just above T_c"
            txt += f"<br>RRR (R({self.sp_rrr_hi.value():.0f} K)/R({low})) = {rrr_v:.3f}"
        if np.isfinite(rho300):
            txt += f"<br>ρ(300 K) = {rho300:.4g} {self.cb_unit.currentText()}"
        if self.marker is not None:
            txt += f"<br>manual marker: {self.marker:.2f} K"
            details += f"; manual {self.marker:.2f} K"
        row += [rrr_v, rho300, details]
        names = RESULT_NAMES.get(mode) or names
        # column headers T1…T4/ΔT named after the last analysis (Tc_onset, Tc_mid, …)
        hdr = list(self.table.columns)
        for i, n in enumerate(list(names)[:5]):
            hdr[4 + i] = f"{n} (K)" if n else "–"
        self.table.setHorizontalHeaderLabels(hdr)
        vals = {n: v for n, v in zip(names, row[4:9]) if n and np.isfinite(v)}
        if np.isfinite(rrr_v):
            vals[f"RRR ({self.sp_rrr_hi.value():.0f} K)"] = rrr_v
        if np.isfinite(rho300):
            vals["rho(300 K)"] = rho300
        if self.marker is not None:
            vals["T_manual"] = self.marker
        self.analysed[(di, ci)] = {"values": vals, "mode": MODES[mode], "branch": self.cb_branch.currentText(),
                                   "rho_unit": self.cb_unit.currentText(), "scale": self.y_scale((di, ci), 1),
                                   "steps": self._analysis_steps(mode, rrr_v, rho300, rrr_lo)}
        self.lbl_res.setText(txt)
        self.log(f"Analysis {label} ({MODES[mode]}, {self.cb_branch.currentText()}): "
                 + txt.replace("<br>", "; "))
        self.results.append(row)
        self.table.set_rows(self.results)
        self.redraw()
        self.db.auto()

    # --------------------------------------------------------------- analysis steps
    def _rho_step(self, key=None) -> dict:
        if key is None and self.list.currentItem() is not None:
            key = self.list.currentItem().data(Qt.UserRole)
        g = self.geometry(key)
        geo = dict(type="van der Pauw", f=g.vdp_f) if g.kind == "vdp" else \
            dict(type="Hall bar", L_um=g.length_um, w_um=g.width_um)
        return step("resistivity", **geo, t_nm=g.thickness_nm)

    @staticmethod
    def _delay_steps(d) -> list:
        fd = (d.meta or {}).get("filter_delay")
        return [step("lock-in delay correction", settings=str(fd))] if fd else []

    def _data_steps(self, d, ch, qty: int, branch: str, key=None) -> list:
        """What :meth:`_curve` does to a channel for this quantity and branch."""
        out = self._delay_steps(d)
        g = self.geometry(key)
        if ch.kind == "R" and ch.unit == "Ohm" and g.kind != "none":
            if qty == 1:
                if g.thickness_nm > 0:             # as in convert(): without a thickness R stays R
                    out.append(self._rho_step(key))
            elif qty == 2:
                out.append(step("sheet resistance", factor=g.sheet_factor()))
        if qty == 3:
            out.append(step("normalised", T_K=self.sp_rrr_hi.value()))
        if branch != "all":
            out.append(step("branch", branch=branch))
        return out

    def _analysis_steps(self, mode: int, rrr_v: float, rho300: float, rrr_lo=None) -> list:
        """The evaluation of the highlighted curve with the settings used for it."""
        p = dict(branch=self.cb_branch.currentText(), quantity=self.cb_qty.currentText(),
                 derivative_window_K=self.sp_win.value(), T_min_K=self.sp_tmin.value() or None,
                 T_max_K=self.sp_tmax.value() or None)
        if mode == 0:
            p.update(onset_percent=self.sp_on.value(), low_percent=self.sp_low.value(),
                     zero_percent=self.sp_zero.value())
        out = [step(MODES[mode], **p)]
        if np.isfinite(rrr_v):
            out.append(step("RRR", T_high_K=self.sp_rrr_hi.value(), T_low_K=rrr_lo))
        if np.isfinite(rho300):
            out.append(self._rho_step())
        if self.marker is not None:
            out.append(step("manual marker", T_K=self.marker))
        return out

    # --------------------------------------------------------------- export
    def _base(self):
        """<data folder>/output/RT_<sample> – all exports go to the output folder (as R(H))."""
        it = self.list.currentItem()
        if it is None:
            return Path.home() / "rt"
        di, _ = it.data(Qt.UserRole)
        p = self.datasets[di].path
        name = self.ed_name.text().strip() or p.stem
        return output_dir(p) / f"RT_{name}"

    def on_save_data(self):
        it = self.list.currentItem()
        if it is None:
            return
        c = self.curve(it)
        if c is None:
            return
        T, y, label, unit = c
        p = f"{self._base()}_{safe_name(label.split(' | ')[-1])}.csv"
        g, ys, d1, d2 = rta.derivatives(T, y, self.sp_win.value())
        o = np.argsort(T)
        qn = self.cb_qty.currentText().split(" (")[0]
        meta = {"Content": "R(T) curve", "Evaluated": now(), "Sample": self.ed_name.text(), "Curve": label,
                "Geometry": str(self.geometry(self.list.currentItem().data(Qt.UserRole))), "Branch": self.cb_branch.currentText(),
                "Derivative window": f"{self.sp_win.value()} K"}
        fd = self.datasets[it.data(Qt.UserRole)[0]].meta.get("filter_delay")
        if fd:
            meta["Filter delay corrected"] = fd
        write_origin(p, meta, [("Temperature", "K", label, T[o]), (qn, unit, label, y[o]),
                               ("Temperature (grid)", "K", "", g), (f"{qn} smoothed", unit, label, ys),
                               (f"d{qn}/dT", f"{unit}/K", label, d1), (f"d2{qn}/dT2", f"{unit}/K2", label, d2)])
        self.log(f"Curve saved: {p}")
        self.db.attach(p, "curve csv")

    def db_record(self) -> Measurement:
        it = self.list.currentItem()
        if it is None:
            raise ValueError("Add a file and select a curve first.")
        di, ci = it.data(Qt.UserRole)
        d = self.datasets[di]
        ch = d.channels[ci]
        a = self.analysed.get((di, ci))
        res = []
        if a is not None:
            for k, v in a["values"].items():
                unit = a["rho_unit"] if k.startswith("rho") else ("" if k.startswith("RRR") else "K")
                old = k.startswith("rho") and self.is_outdated((di, ci), 1, a.get("scale"))
                res.append(Result((OUTDATED if old else "") + k, v, None, unit))
            res.append(Result("analysis", a["mode"]))
        res += self.fit_panel.db_results((di, ci))
        g = self.geometry((di, ci))
        settings = {"geometry": str(g), "thickness_nm": g.thickness_nm,
                    "thickness_source": self.thick.source_for(self._sample_of(di, ci)), "channel": ch.name,
                    "source": d.source, "branch": a["branch"] if a else None,
                    "derivative_window_K": self.sp_win.value(),
                    "fits": self.fit_panel.settings((di, ci)) or None}
        if (d.meta or {}).get("zi_setup"):
            settings["_zi_setup"] = d.meta["zi_setup"]   # opening the entry does not ask again
        if ch.kind != "R":              # ρ already in the file: made with the thickness given there
            own = ((d.meta or {}).get("thickness_nm") or {}).get(ch.name)
            settings.update(geometry="as in the file", thickness_nm=own or None,
                            thickness_source=f"{OWN}, typed for the lock-in" if own else f"{OWN}, not known (ρ from the file)")
        old = self.outdated_of((di, ci))
        if old:
            settings["outdated"] = old                # warning before saving, note in entry and lab book
        # measurement parameters for the lab book (see db/labbook_config.py)
        T = np.asarray(d.temperature, float)
        if np.isfinite(T).any():
            settings["T_range_K"] = [round(float(np.nanmin(T)), 1), round(float(np.nanmax(T)), 1)]
        if ch.name in (d.meta or {}).get("default_geometry", []):
            settings["default_geometry"] = True
        if d.current_A:
            settings["I_A"] = float(d.current_A)
        hdr = (d.meta or {}).get("instrument_header") or {}
        if isinstance(hdr, dict) and hdr.get("f_Hz"):
            settings["f_Hz"] = float(hdr["f_Hz"])
        if d.field_oe is not None and np.isfinite(d.field_oe).any():
            settings["B_T"] = round(float(np.nanmean(d.field_oe)) / 1e4, 4)
        par = {"B": (self._field_T(d), "T")} if self._field_T(d) is not None else {}
        if getattr(d, "current_A", None):
            par["I"] = (d.current_A * 1e6, "µA")
        data = f"{ch.kind} ({ch.unit})"
        curves = [Curve(data, d.temperature, ch.values, "T (K)", data, kind=data, params=par,
                        steps=self._delay_steps(d))]
        if ch.kind == "R" and ch.unit == "Ohm" and g.kind != "none":
            try:
                curves.append(Curve(f"rho ({self.cb_unit.currentText()})", d.temperature,
                                    rta.resistivity(ch.values, g, self.cb_unit.currentText()), "T (K)",
                                    f"ρ ({self.cb_unit.currentText()})", kind=f"ρ ({self.cb_unit.currentText()})",
                                    params=par, steps=self._delay_steps(d) + [self._rho_step()]))
            except ValueError:
                pass
        # the curve as it was evaluated, if it is not one of the two above (one branch, R_sheet, normalised)
        br, q = (a["branch"] if a else self.cb_branch.currentText()), self.cb_qty.currentIndex()
        try:
            c = self._curve(di, ci, br, q) if br != "all" or q > 1 else None
        except (ValueError, ZeroDivisionError):      # geometry incomplete
            c = None
        if c is not None and c[0].size:
            qn = QUANTITIES[q].split(" (")[0] if ch.kind == "R" else ch.kind
            curves.append(Curve(f"evaluated {qn} {br} ({c[3]})", c[0], c[1], "T (K)", f"{qn} ({c[3]})",
                                kind=f"{qn} ({c[3]})", params=par, steps=self._data_steps(d, ch, q, br, (di, ci))))
        main = curves[-1]
        main.main = True
        fits = self.fit_panel.db_curves((di, ci))
        for k in fits:
            # a fit belongs to the curve with its unit (R or ρ)
            unit = k.y_label.rsplit("(", 1)[-1].rstrip(")")
            k.fit_of = next((c.name for c in [main] + curves if c.y_label.endswith(f"({unit})")), "")
            k.kind = "" if k.fit_of else k.name
        curves += fits
        steps = list(a["steps"]) if a and a.get("steps") else []
        for f in self.fit_panel.fits_for((di, ci)):
            steps.append(step("fit", name=f.label, model=f.formula, T_min_K=f.t_min, T_max_K=f.t_max,
                              quantity=f.meta.get("quantity"), branch=f.meta.get("branch"),
                              outdated=self.fit_panel.is_outdated(f, (di, ci)) or None))
        return Measurement(steps=steps, sample="", technique="R(T)", raw_path=str(d.path), label=ch.name,
                           measured_at=file_date(d.path), settings=settings, results=res, curves=curves)

    def on_save_results(self):
        if not self.results:
            return
        p = f"{self._base()}_results.csv"
        write_frame(p, {"Content": "R(T) analysis results", "Evaluated": now()},
                    pd.DataFrame(self.results, columns=self.table.columns))
        self.log(f"Results saved: {p}")
        self.db.attach(p, "results csv")

    def on_save_fig(self):
        if self.list.currentItem() is None:
            return
        fig = self._current_figure()
        p = f"{self._base()}{'_comparison' if fig is not self.plot.figure else ''}.png"
        save_canvas(fig, p, self.export.dpi())
        self.log(f"Figure saved: {p}")
        self.db.attach(p, "figure")
