"""MPMS tab: magnetisation M(T), M(H) from Quantum Design MPMS3 .dat files (VSM / DC scan).

Implemented: reading, automatic segmentation into M(T) / M(H) sweeps and branches
(ZFC / FC, field up / down), unit conversion (emu, A·m², per volume, per mass, µB/f.u.),
plotting, export, database / elabFTW / chair-drive archive (shared SaveToDB group).
Evaluation (evalprog.core.mpms.analysis): background subtraction (linear high-field slope or
reference measurement), coercive field / remanence / saturation, Curie–Weiss fit, T_C / T_irr.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QSplitter, QTabWidget, QWidget

from evalprog.core.mpms import analysis as mpa
from evalprog.core.mpms import units as mu
from evalprog.core.mpms.io import RawFileError, read_mpms_dat

from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import now, save_canvas, write_frame

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced, output_dir,
                     pair, remember, tab_page)
from .db_widgets import SaveToDB, file_date
from .mpms_ac import ACPanel
from .widgets import (PlotWidget, nothing_left, ResultsTable, combo, group, hbox, info_label, open_files,
                      scroll_panel, show_error, spin)

AUTO = "auto"
PLOT_TYPES = ["auto (from segment)", "M(T)", "M(H)", "M(t)", "custom columns"]
NA_MU_B = 5585.0     # N_A * mu_B in emu/mol: chi_mol = NA_MU_B * M[muB/f.u.] / H


class MPMSTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.datasets = []     # list of (MPMSData, [Segment])
        self.results = []      # evaluation results for the database record
        self.eval_steps = {}   # (file, name of the evaluation) -> analysis step with its settings
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_add, self.on_remove, self.on_clear, checkable=True, min_height=160,
                                   hint="Ticked curves are plotted in the Preview; the highlighted one is "
                                        "exported and analysed. '?' = branch guessed from the measurement order.")
        self.list = self.files.list
        self.list.itemChanged.connect(lambda *_: self.redraw())
        self.list.currentItemChanged.connect(lambda *_: self._on_current())
        self.chk_seg = QCheckBox("split into sweeps (M(T) / M(H), ZFC / FC, up / down)")
        self.chk_seg.setChecked(True)
        self.chk_seg.toggled.connect(self._rebuild_list)
        self.lbl_head = info_label("")
        self.files.group.layout().addRow(self.chk_seg)
        self.files.group.layout().addRow(self.lbl_head)
        lay.addWidget(self.files.group)

        # ---- sample geometry
        self.sp_t = spin(0.0, 0, 1e7, 2, 1, " nm")
        from .thickness import ThicknessField
        self.thick = ThicknessField(self, self.sp_t)
        self.sp_area = spin(0.0, 0, 1e4, 3, 1, " mm²")
        self.sp_vol = spin(0.0, 0, 1e3, 6, 1e-3, " cm³")
        self.sp_vol.setSpecialValueText("from t × area")
        self.sp_mass = spin(0.0, 0, 1e6, 4, 0.1, " mg")
        self.sp_molar = spin(0.0, 0, 1e5, 3, 1, " g/mol")
        self.sp_cell = spin(0.0, 0, 1e5, 3, 1, " Å³")
        self.sp_fu = spin(1.0, 0.01, 1000, 2, 1)
        for w in (self.sp_t, self.sp_area, self.sp_vol, self.sp_mass, self.sp_molar, self.sp_cell,
                  self.sp_fu):
            w.valueChanged.connect(debounced(self, self.redraw))
        self.btn_hdr = QPushButton("Mass / volume from file header")
        self.btn_hdr.clicked.connect(self.on_from_header)
        lay.addWidget(group("2  Sample geometry", [
            ("Film thickness t", self.thick.row), self.thick.lbl, ("Area", self.sp_area), ("Volume (bulk)", self.sp_vol),
            ("Mass", self.sp_mass), ("Molar mass (per f.u.)", self.sp_molar),
            ("Unit cell volume", self.sp_cell), ("f.u. per cell", self.sp_fu), self.btn_hdr,
            info_label("Per volume: t × area (film) or volume. Per mass: mass. "
                       "µB/f.u.: mass + molar mass, or volume + unit cell.")]))

        # ---- background
        self.cb_bg = combo(["none", "linear (high-field slope)", "reference measurement"])
        self.sp_bg_h = spin(10000.0, 0, 1e6, 0, 1000, " Oe")
        self.btn_bg_ref = QPushButton("Load reference …")
        self.btn_bg_ref.clicked.connect(self.on_load_reference)
        self.lbl_ref = info_label("")
        self.sp_bg_scale = spin(1.0, -1e3, 1e3, 4, 0.01)
        self.ref = None          # (x, m_emu, kind, name)
        self.cb_bg.currentIndexChanged.connect(self.redraw)
        self.sp_bg_h.valueChanged.connect(debounced(self, self.redraw))      # background of every curve
        self.sp_bg_scale.valueChanged.connect(debounced(self, self.redraw))
        lay.addWidget(group("3  Background (substrate / holder)", [
            ("Method", self.cb_bg), ("|H| ≥ (linear)", self.sp_bg_h), self.btn_bg_ref, self.lbl_ref,
            ("Scale of reference", self.sp_bg_scale),
            info_label("Linear: fit of slope and offsets on |H| ≥ limit, per M(H) loop (all sweeps of the "
                       "file at the same temperature). Reference: same protocol (x axis), interpolated.")]))

        # ---- analysis
        self.btn_loop = QPushButton("Coercive field / remanence (M(H))")
        self.btn_loop.clicked.connect(self.on_loop)
        self.sp_cw_tmin = spin(100.0, 0, 1000, 1, 5, " K")
        self.sp_cw_tmax = spin(300.0, 0, 1000, 1, 5, " K")
        self.chk_cw_chi0 = QCheckBox("with χ0")
        self.chk_cw_chi0.setChecked(True)
        self.btn_cw = QPushButton("Curie–Weiss fit (M(T))")
        self.btn_cw.clicked.connect(self.on_cw)
        self.sp_tc_win = spin(2.0, 0.01, 100, 2, 0.5, " K")
        self.btn_tc = QPushButton("T_C / T_irr from M(T)")
        self.btn_tc.clicked.connect(self.on_tc)
        lay.addWidget(group("4  Evaluation", [self.btn_loop,
                                              ("Curie–Weiss T range", hbox(self.sp_cw_tmin, self.sp_cw_tmax)),
                                              self.chk_cw_chi0, self.btn_cw,
                                              ("Derivative window", self.sp_tc_win), self.btn_tc,
                                              info_label("Loop: highlighted M(H) curve (background as chosen). "
                                                         "Curie–Weiss: χ = M/H of the highlighted M(T) curve; "
                                                         "µ_eff only for M in µB/f.u. T_irr: ZFC + FC of the "
                                                         "same file and field are found automatically.")]))

        # ---- export
        self.btn_save_data = QPushButton("Save processed curve (.csv)")
        self.btn_save_data.clicked.connect(lambda: self.on_save_data())
        self.btn_save_all = QPushButton("Save all ticked curves (.csv)")
        self.btn_save_all.clicked.connect(lambda: self.on_save_data(all_checked=True))
        self.btn_save_fig = QPushButton("Save figure (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_fig)
        self.export = ExportGroup(self._out_folder, [self.btn_save_data, self.btn_save_all, self.btn_save_fig])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("MPMS", self.db_record, self, title=self._elab_title, figure=self._current_figure)
        self.db.sample_hooks.append(self.thick.set_sample)
        self.ed_name = self.db.ed_sample          # sample name (file names, CSV header)
        lay.addWidget(self.db.group)

        # ---- right: Preview | Comparison, log below
        self.cb_type = combo(PLOT_TYPES)
        self.cb_x = combo([AUTO])
        self.cb_y = combo([AUTO])
        self.cb_xunit = combo(list(mu.FIELD_UNITS), "H (Oe)")
        self.cb_qty = combo(list(mu.MOMENT_QUANTITIES), "m (emu)")
        self.chk_err = QCheckBox("error bars (M. Std. Err.)")
        for w in (self.cb_type, self.cb_x, self.cb_y, self.cb_xunit, self.cb_qty):
            w.currentIndexChanged.connect(self.redraw)
        self.chk_err.toggled.connect(self.redraw)
        self.cb_type.currentIndexChanged.connect(self._sync_column_enabled)
        self._sync_column_enabled()
        self.plot = PlotWidget(figsize=(9, 7))
        self.ax = self.plot.figure.add_subplot(111)
        self.table = ResultsTable(["File", "Segment", "Kind", "Branch", "Fixed", "Points", "x range",
                                   "Comment"])
        prev = QSplitter(Qt.Vertical)
        prev.addWidget(tab_page([hbox("Plot", self.cb_type, "x", self.cb_x, "y", self.cb_y),
                                 hbox("Field unit", self.cb_xunit, "Moment as", self.cb_qty, self.chk_err)],
                                self.plot))
        prev.addWidget(self.table)
        prev.setSizes([800, 110])
        prev.setStretchFactor(0, 10)    # the plot gets the height, tables stay small
        self.chk_cmp_err = QCheckBox("error bars")
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi,
                                   params={"H": "field (of M(T))", "T": "temperature (of M(H))"},
                                   legend_fields={"file": "file name", "segment": "segment", "branch": "branch",
                                                  "fixed": "fixed T / H"},
                                   default_param="idx", name="MPMS_comparison",
                                   legend_checked=("segment",),
                                   data_page=pair([("", info_label("Plot type, units and moment as in the "
                                                                   "Preview; only curves of the same kind "
                                                                   "as the first marked one."))],
                                                  [("", self.chk_cmp_err)]))
        self.chk_cmp_err.toggled.connect(self.cmp.replot)
        self.tabs = QTabWidget()
        self.tabs.addTab(prev, "Preview")
        self.tabs.addTab(self.cmp, "Comparison")
        self.ac = ACPanel(self)                  # AC susceptibility (MPMS3 AC option), see mpms_ac.py
        self.tabs.addTab(self.ac, "AC susceptibility")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda _r, k, _t: self._cmp_file(k) if k is not None else None)
        self.db.marks.add(self.ac.cb_file, lambda _r, _k, t: next(((d.path, None) for d, _ in self.datasets
                                                                   if d.path.name == t), None))
        remember("mpms", {"area": self.sp_area, "vol": self.sp_vol, "mass": self.sp_mass,
                          "molar": self.sp_molar, "cell": self.sp_cell, "fu": self.sp_fu,
                          "xunit": self.cb_xunit, "qty": self.cb_qty})

    def _current_figure(self):
        return self.cmp.figure if self.tabs.currentWidget() is self.cmp else self.plot.figure

    def _out_folder(self):
        it = self.list.currentItem()
        return output_dir(self._item(it)[0].path) if it is not None else None

    def _cmp_file(self, key):
        """Saved per file (one entry holds all its curves)."""
        di = key[0]
        return (self.datasets[di][0].path, None) if 0 <= di < len(self.datasets) else None

    def _cmp_curves(self, keys, param, right_sig):
        curves, skipped, first, kind_ref = [], [], None, None
        for key in keys:
            d, s = self._item_key(key)
            label = f"{d.path.name} | {s.label if s is not None else 'whole file'}"
            try:
                c = self.curve(None, key=key, label=label)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            if c is None or c["x"].size == 0:
                skipped.append(f"{label}: no data")
                continue
            axes = (c["x_label"], c["y_label"])
            if kind_ref is None:
                kind_ref = axes
            elif axes != kind_ref:
                skipped.append(f"{label}: other plot type ({axes[0]})")
                continue
            parts = {"file": d.path.stem}
            fixed_T = fixed_H = None
            if s is not None:
                parts["segment"] = s.label
                if s.branch:
                    parts["branch"] = s.branch
                if np.isfinite(s.fixed):
                    unit = "Oe" if s.kind == "M(T)" else "K"
                    parts["fixed"] = f"{s.fixed:g} {unit}"
                    if s.kind == "M(T)":
                        fixed_H = float(s.fixed)
                    else:
                        fixed_T = float(s.fixed)
            p = {"H": fixed_H, "T": fixed_T}.get(param)
            if p is not None:
                parts["param"] = parts.get("fixed", f"{p:g}")
            curves.append({"x": c["x"], "y": c["y"], "err": c["err"], "p": p, "parts": parts, "name": label,
                           "steps": c["steps"]})
            first = first or d.path
        if not curves:
            raise nothing_left("None of the marked curves can be shown", skipped)
        xl, yl = kind_ref
        return {"curves": curves, "xlabel": xl, "ylabel": yl, "skipped": skipped, "path": first,
                "param_units": {"H": "Oe", "T": "K"}, "columns": (xl, "", yl, ""),
                "errorbars": self.chk_cmp_err.isChecked(), "zero_lines": xl.startswith(("H", "µ0H")),
                "title": self.ed_name.text().strip()}

    # --------------------------------------------------------------- data
    def on_add(self):
        paths = open_files(self, "Open MPMS files", "MPMS data (*.dat);;All files (*)",
                           multi=True, key="mpms_dir")
        for p in paths:
            self.add_file(p)

    def load(self, path):
        """Entry point used by the Database tab ('open in tab')."""
        self.add_file(path)

    def add_file(self, path):
        if any(str(d.path) == str(path) for d, _ in self.datasets):
            return
        try:
            d = read_mpms_dat(path)
        except RawFileError as exc:
            show_error(self, "Raw-data file skipped", exc)
            return
        except Exception as exc:
            show_error(self, f"Could not read {Path(path).name}", exc)
            return
        try:
            segs = mpa.segment_data(d)
        except Exception:
            segs = []
        self.datasets.append((d, segs))
        self.log(f"Loaded {Path(path).name}: {d.option or 'QD'}, {len(d.table)} rows, "
                 f"{len(segs)} sweep(s): " + ", ".join(s.label for s in segs[:12])
                 + (" …" if len(segs) > 12 else ""))
        self._rebuild_list()
        # the new file becomes the highlighted one; its sample is recognised from the file name or
        # asked for, never the file name itself
        di = len(self.datasets) - 1
        for r in range(self.list.count()):
            if self.list.item(r).data(Qt.UserRole)[0] == di:
                self.list.setCurrentRow(r)
                break
        self.db.set_source(path)
        if self.sp_mass.value() == 0 and d.sample.mass_mg:
            self.sp_mass.setValue(d.sample.mass_mg)
        self.auto_evaluate(di)

    def on_remove(self, rows):
        """Remove the files of the marked curves."""
        drop = {self.list.item(r).data(Qt.UserRole)[0] for r in rows if self.list.item(r) is not None}
        for i in sorted(drop, reverse=True):
            self.log(f"Removed {self.datasets[i][0].path.name}")
            del self.datasets[i]
        if drop:
            self._rebuild_list()

    def on_clear(self):
        self.files.clear()
        self.datasets.clear()
        self.table.set_rows([])
        self.lbl_head.setText("")
        self.cmp.set_items([])
        self.redraw()

    def _rebuild_list(self):
        cur = self.list.currentRow()
        self.files.clear()
        rows, items = [], []
        for di, (d, segs) in enumerate(self.datasets):
            if self.chk_seg.isChecked() and segs:
                for si, s in enumerate(segs):
                    text = f"{d.path.name} | {s.label}"
                    self.files.add_item(text, (di, si), checked=s.kind != "M(t)", tip=s.comment)
                    items.append(((di, si), text))
                    x = self._x_of_kind(d, s.kind)
                    xr = x[s.slice] if x is not None else np.array([])
                    xr = xr[np.isfinite(xr)]
                    rows.append([d.path.name, si + 1, s.kind, s.branch + ("?" if s.guessed else ""),
                                 f"{s.fixed:g} {'Oe' if s.kind == 'M(T)' else 'K'}", s.n,
                                 f"{xr.min():.4g} … {xr.max():.4g}" if xr.size else "–", s.comment])
            else:
                text = f"{d.path.name} | whole file"
                self.files.add_item(text, (di, -1))
                items.append(((di, -1), text))
                rows.append([d.path.name, "–", mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d)),
                             "", "", len(d.table), "", ""])
        self.table.set_rows(rows)
        self.cmp.set_items(items)
        self.ac.refresh()
        if self.list.count():
            self.list.setCurrentRow(min(max(cur, 0), self.list.count() - 1))
        self._on_current()

    def _on_current(self):
        it = self.list.currentItem()
        if it is None:
            self.redraw()
            return
        d, s = self._item(it)
        self.db.set_source(d.path)            # sample field follows the highlighted file
        # column selectors: all numeric columns of this file
        for cb, default in ((self.cb_x, AUTO), (self.cb_y, AUTO)):
            old = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems([AUTO] + d.numeric_columns)
            i = cb.findText(old)
            cb.setCurrentIndex(i if i >= 0 else 0)
            cb.blockSignals(False)
        si = d.sample
        txt = [f"<b>{d.app or 'QD'}</b> {d.option}".strip()]
        if si.material:
            txt.append(f"material: {si.material}")
        if si.mass_mg:
            txt.append(f"mass (header): {si.mass_mg:g} mg")
        if si.volume_cm3:
            txt.append(f"volume (header): {si.volume_cm3:g}")
        if si.holder:
            txt.append(f"holder: {si.holder} {si.holder_detail}".strip())
        if si.comment:
            txt.append(f"comment: {si.comment}")
        nd = len(d.meta.get("dropped_columns", []))
        txt.append(f"{len(d.table)} rows, {len(d.table.columns)} columns ({nd} empty dropped)")
        self.lbl_head.setText("<br>".join(txt))
        self.redraw()

    def _item(self, it):
        return self._item_key(it.data(Qt.UserRole))

    def _item_key(self, key):
        di, si = key
        d, segs = self.datasets[di]
        return d, (segs[si] if si >= 0 else None)

    def _sync_column_enabled(self):
        custom = self.cb_type.currentText() == "custom columns"
        self.cb_x.setEnabled(custom)
        self.cb_y.setEnabled(custom)

    def on_from_header(self):
        it = self.list.currentItem()
        if it is None:
            return
        d, _ = self._item(it)
        if d.sample.mass_mg:
            self.sp_mass.setValue(d.sample.mass_mg)
        if d.sample.volume_cm3:
            self.sp_vol.setValue(d.sample.volume_cm3)

    # --------------------------------------------------------------- processing
    def geometry(self) -> mu.SampleGeometry:
        g = mu.SampleGeometry(thickness_nm=self.sp_t.value(), area_mm2=self.sp_area.value(),
                              volume_cm3=self.sp_vol.value(), mass_mg=self.sp_mass.value())
        g.formula_units = mu.formula_units(mass_mg=g.mass_mg, molar_mass_g_mol=self.sp_molar.value(),
                                           volume_cm3=g.volume_cm3_eff(),
                                           cell_volume_A3=self.sp_cell.value(),
                                           fu_per_cell=self.sp_fu.value())
        return g

    @staticmethod
    def _x_of_kind(d, kind):
        return {"M(T)": d.temperature, "M(H)": d.field_oe, "M(t)": d.time}.get(kind)

    def columns_for(self, d, s, auto=False):
        """(x column, y column) for a file/segment according to the plot type (``auto``: of the
        segment itself, whatever is plotted)."""
        kind = "auto" if auto else self.cb_type.currentText()
        if kind.startswith("auto"):
            kind = s.kind if s is not None else mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d))
        role = {"M(T)": "temperature", "M(H)": "field", "M(t)": "time"}.get(kind, "temperature")
        x = d.columns.get(role)
        y = d.columns.get("moment")
        if not auto and self.cb_type.currentText() == "custom columns":
            if self.cb_x.currentText() not in (AUTO, ""):
                x = self.cb_x.currentText()
            if self.cb_y.currentText() not in (AUTO, ""):
                y = self.cb_y.currentText()
        return x, y

    def curve(self, it, key=None, label=None, auto=False):
        """Processed data of a list item (or of ``key`` = (file, segment)): dict with x, y, err,
        x_label, y_label, label, ... Raises ValueError if a conversion needs missing sample data."""
        d, s = self._item(it) if key is None else self._item_key(key)
        xc, yc = self.columns_for(d, s, auto)
        if xc is None or yc is None or xc not in d.table or yc not in d.table:
            return None
        sl = s.slice if s is not None else slice(None)
        x = d.table[xc].to_numpy(float)[sl]
        y = d.table[yc].to_numpy(float)[sl]
        ec = d.error_column_for(yc)
        err = d.table[ec].to_numpy(float)[sl] if ec else None
        x_label, y_label = xc, yc
        if "emu" in yc.lower() and "moment" in yc.lower():
            y = self._background(d, s, xc, x, y)
        if xc == d.columns.get("field"):
            x = mu.field_convert(x, self.cb_xunit.currentText())
            x_label = self.cb_xunit.currentText()
        if "emu" in yc.lower() and "moment" in yc.lower():
            q = self.cb_qty.currentText()
            g = self.geometry()
            y = mu.moment_convert(y, q, g)
            if err is not None:
                err = np.abs(mu.moment_convert(err, q, g))
            y_label = q
        ok = np.isfinite(x) & np.isfinite(y)
        return {"x": x[ok], "y": y[ok], "err": err[ok] if err is not None else None,
                "steps": self._data_steps(d, xc, yc),
                "x_label": x_label, "y_label": y_label, "x_col": xc, "y_col": yc,
                "label": label or it.text(), "segment": s, "data": d,
                "T": _sel(d.temperature, sl, ok), "H": _sel(d.field_oe, sl, ok),
                "t": _sel(d.time, sl, ok), "m_emu": _sel(d.moment_emu, sl, ok)}

    def _bg_step(self, d, xc):
        """The background subtraction :meth:`_background` applies to a curve over ``xc``, or None
        (e.g. the linear field background does nothing for M(T))."""
        method = self.cb_bg.currentIndex()
        if xc is None:
            return None
        is_h = xc == d.columns.get("field")
        if method == 1 and is_h:
            return step("linear background", H_min_Oe=self.sp_bg_h.value())
        if method == 2 and self.ref is not None:
            want = "M(H)" if is_h else "M(T)" if xc == d.columns.get("temperature") else None
            if want == self.ref[2]:
                return step("reference background", file=self.ref[3], scale=self.sp_bg_scale.value())
        return None

    def _data_steps(self, d, xc, yc) -> list:
        """What :meth:`curve` does to the moment of a curve."""
        if not ("emu" in yc.lower() and "moment" in yc.lower()):
            return []
        bg, q, g = self._bg_step(d, xc), self.cb_qty.currentText(), self.geometry()
        out = [bg] if bg else []
        if q != "m (emu)":
            out.append(step("unit conversion", to=q, thickness_nm=g.thickness_nm or None,
                            area_mm2=g.area_mm2 or None, volume_cm3=g.volume_cm3_eff() or None,
                            mass_mg=g.mass_mg or None, formula_units=g.formula_units or None))
        return out

    # --------------------------------------------------------------- background
    def _segs_of(self, d):
        return next((ss for dd, ss in self.datasets if dd is d), [])

    def _loop_data(self, d, s):
        """H (Oe), m (emu), branch labels of all M(H) sweeps of the file at the temperature of
        segment ``s`` (whole M(H) data if the file is not segmented)."""
        segs = self._segs_of(d)
        H, m = d.field_oe, d.moment_emu
        if H is None or m is None:
            raise ValueError("The file has no field / moment column.")
        if s is None or not segs:
            return np.asarray(H, float), np.asarray(m, float), None
        sel = [q for q in segs if q.kind == "M(H)" and (not np.isfinite(s.fixed) or not np.isfinite(q.fixed)
                                                       or abs(q.fixed - s.fixed) < 0.5)]
        h = np.concatenate([np.asarray(H, float)[q.slice] for q in sel])
        mm = np.concatenate([np.asarray(m, float)[q.slice] for q in sel])
        br = np.concatenate([np.full(q.n, q.branch) for q in sel])
        return h, mm, br

    def _background(self, d, s, xc, x, y):
        """Raw moment y (emu) of a curve after the background chosen in group 3."""
        method = self.cb_bg.currentIndex()
        if method == 0:
            return y
        if method == 1:
            if xc != d.columns.get("field"):
                return y                       # linear field background only for M(H)
            h, m, _ = self._loop_data(d, s)
            bg = mpa.linear_background(h, m, self.sp_bg_h.value())
            return mpa.subtract_background(x, y, bg)
        if self.ref is None:
            raise ValueError("Load a reference measurement first (group 3).")
        rx, rm, kind, _ = self.ref
        want = "M(H)" if xc == d.columns.get("field") else "M(T)" if xc == d.columns.get("temperature") else None
        if want != kind:
            return y
        return mpa.subtract_reference(x, y, rx, rm, self.sp_bg_scale.value())

    def on_load_reference(self):
        paths = open_files(self, "Reference measurement (substrate / holder)",
                           "MPMS data (*.dat);;All files (*)", key="mpms_dir")
        if not paths:
            return
        try:
            d = read_mpms_dat(paths[0])
            kind = mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d))
            x = d.field_oe if kind == "M(H)" else d.temperature
            if kind not in ("M(H)", "M(T)") or x is None or d.moment_emu is None:
                raise ValueError("The reference must be an M(H) or M(T) measurement.")
        except Exception as exc:
            show_error(self, "Reference", exc)
            return
        self.ref = (np.asarray(x, float), np.asarray(d.moment_emu, float), kind, Path(paths[0]).name)
        self.lbl_ref.setText(f"{self.ref[3]} ({kind}, {len(x)} points)")
        self.log(f"Reference: {self.ref[3]} as {kind}")
        self.cb_bg.setCurrentIndex(2)
        self.redraw()

    # --------------------------------------------------------------- evaluation
    def _add_results(self, name, rows, path=None, how=None):
        """``how``: the analysis step (settings used). Log ``rows`` = [(key, value, unit)] and keep them for the database record of the file
        ``path`` (default: the file of the highlighted curve)."""
        if path is None:
            it = self.list.currentItem()
            path = self._item(it)[0].path if it is not None else ""
        path = str(path)
        self.eval_steps.pop((path, name), None)
        if how is not None:
            self.eval_steps[(path, name)] = how
        self.results = [(p, r) for p, r in self.results if not (p == path and r.label == name)]
        for k, v, u in rows:
            if v is not None and np.isfinite(v):
                self.results.append((path, Result(k, float(v), None, u, name)))
                self.log(f"  {name}: {k} = {v:.5g} {u}")

    def _fail(self, title, exc, quiet):
        if quiet:
            self.log(f"  {title}: {exc}")
        else:
            show_error(self, title, exc)

    def auto_evaluate(self, di):
        """Standard numbers of a newly loaded file without pressing buttons: loop parameters of
        every M(H) temperature, ordering temperature and Curie-Weiss fit of every M(T) field.
        Failures only go to the log; the buttons in group 4 redo them with other settings."""
        done = set()
        for r in range(self.list.count()):
            it = self.list.item(r)
            key = it.data(Qt.UserRole)
            if key is None or key[0] != di:
                continue
            try:
                d, sg = self._item(it)
            except Exception:
                continue
            if sg is None:
                continue
            tag = (sg.kind, round(float(sg.fixed), 3) if np.isfinite(sg.fixed) else None)
            if tag in done:
                continue
            done.add(tag)
            if sg.kind == "M(H)":
                self.on_loop(it, quiet=True)
            elif sg.kind == "M(T)":
                self.on_tc(it, quiet=True)
                self.on_cw(it, quiet=True)
        self.db.auto()

    def on_loop(self, it=None, quiet=False):
        it = it or self.list.currentItem()
        if it is None:
            return
        d, sg = self._item(it)
        try:
            if sg is not None and sg.kind != "M(H)":
                raise ValueError("Select an M(H) curve.")
            h, m, br = self._loop_data(d, sg)
            ok = np.isfinite(h) & np.isfinite(m)
            h, m = h[ok], m[ok]
            br = br[ok] if br is not None else None
            if br is not None:
                br = np.where(np.isin(br, ["down", "descending"]), "down", np.where(br == "up", "up", ""))
                if not set(br) >= {"down", "up"}:
                    br = None                       # branches unknown: from the sign of dH
            if self.cb_bg.currentIndex():
                m = self._background(d, sg, d.columns.get("field"), h, m)
            r = mpa.loop_parameters(h, m, br)
        except ValueError as exc:
            self._fail("Loop parameters", exc, quiet)
            return
        name = sg.label if sg is not None else "M(H)"
        self.log(f"Loop {d.path.name} | {name} (m in emu, H in Oe):")
        self._add_results(name, [("Hc", r.hc, "Oe"), ("Hc+", r.hc_plus, "Oe"), ("Hc-", r.hc_minus, "Oe"),
                                 ("H_EB", r.h_exchange_bias, "Oe"), ("Mr+", r.mr_plus, "emu"),
                                 ("Mr-", r.mr_minus, "emu"), ("Ms", r.ms, "emu"),
                                 ("Mr/Ms", r.squareness, "")], d.path,
                          how=step("loop parameters", curve=name, background=self.cb_bg.currentText(),
                                   H_min_Oe=self.sp_bg_h.value() if self.cb_bg.currentIndex() == 1 else None))

    def on_cw(self, it=None, quiet=False):
        it = it or self.list.currentItem()
        if it is None:
            return
        try:
            c = self.curve(it)
            d, sg = self._item(it)
            if c is None or sg is None or sg.kind != "M(T)" or not np.isfinite(sg.fixed) or sg.fixed == 0:
                raise ValueError("Select an M(T) curve measured in a constant field.")
            chi = c["y"] / sg.fixed
            r = mpa.curie_weiss_fit(c["x"], chi, (self.sp_cw_tmin.value(), self.sp_cw_tmax.value()),
                                    self.chk_cw_chi0.isChecked())
        except (ValueError, RuntimeError) as exc:
            self._fail("Curie–Weiss", exc, quiet)
            return
        name = sg.label
        self.log(f"Curie-Weiss {d.path.name} | {name}: χ = {c['y_label']}/Oe, T {r.t_range[0]:.1f}…{r.t_range[1]:.1f} K, "
                 f"R² = {r.r2:.4f}")
        rows = [("C", r.C, ""), ("theta_CW", r.theta, "K"), ("chi0", r.chi0, "")]
        if c["y_label"] == "M (µB/f.u.)" and r.C > 0:
            rows.append(("mu_eff", float(np.sqrt(8 * r.C * NA_MU_B)), "muB/f.u."))
        self._add_results("CW " + name, rows, d.path, how=step(
            "Curie-Weiss fit", curve=name, T_min_K=r.t_range[0], T_max_K=r.t_range[1],
            chi0=self.chk_cw_chi0.isChecked(), quantity=c["y_label"], background=self.cb_bg.currentText()))

    def on_tc(self, it=None, quiet=False):
        it = it or self.list.currentItem()
        if it is None:
            return
        try:
            c = self.curve(it)
            d, sg = self._item(it)
            if c is None or sg is None or sg.kind != "M(T)":
                raise ValueError("Select an M(T) curve.")
            zfc = fc = None
            di = it.data(Qt.UserRole)[0]
            segs = self._segs_of(d)
            for qi, q in enumerate(segs):
                if q.kind == "M(T)" and abs(q.fixed - sg.fixed) < 1e-6:
                    key = (di, qi)
                    cc = self.curve(it, key=key)
                    if cc is None:
                        continue
                    if q.branch == "ZFC":
                        zfc = (cc["x"], cc["y"])
                    elif q.branch in ("FC", "FCC", "FCW"):
                        fc = (cc["x"], cc["y"])
            r = mpa.transition_temperature(c["x"], c["y"], self.sp_tc_win.value(),
                                           zfc if (zfc and fc) else None, fc if (zfc and fc) else None)
        except ValueError as exc:
            self._fail("T_C", exc, quiet)
            return
        self.log(f"Ordering temperature {d.path.name} | {sg.label} ({c['y_label']}):")
        self._add_results("Tc " + sg.label, [("Tc (inflection)", r.tc_inflection, "K"),
                                             ("Tc (tangent)", r.tc_extrapolated, "K"),
                                             ("T_irr", r.t_irr, "K"), ("T_ZFC max", r.t_peak_zfc, "K")],
                          d.path, how=step("ordering temperature", curve=sg.label,
                                           derivative_window_K=self.sp_tc_win.value(), quantity=c["y_label"]))

    # --------------------------------------------------------------- plot
    def redraw(self):
        self.ax.clear()
        xl = yl = ""
        cur = self.list.currentItem()
        cur_axes = None
        if cur is not None:
            try:
                c = self.curve(cur)
                cur_axes = (c["x_label"], c["y_label"]) if c else None
            except ValueError as exc:
                self.ax.text(0.5, 0.5, str(exc), ha="center", va="center", transform=self.ax.transAxes,
                             wrap=True)
                self.plot.draw()
                return
        skipped = 0
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() != Qt.Checked and it is not cur:
                continue
            try:
                c = self.curve(it)
            except ValueError:
                continue
            if c is None or c["x"].size == 0:
                continue
            if cur_axes is not None and (c["x_label"], c["y_label"]) != cur_axes:
                skipped += 1          # different kind of plot than the selected curve
                continue
            lw = 1.6 if it is cur else 0.9
            if self.chk_err.isChecked() and c["err"] is not None:
                self.ax.errorbar(c["x"], c["y"], yerr=c["err"], lw=lw, ms=2, marker="o", capsize=0,
                                 label=c["label"])
            else:
                self.ax.plot(c["x"], c["y"], lw=lw, marker="o", ms=2, label=c["label"])
            xl, yl = c["x_label"], c["y_label"]
        self.ax.set_xlabel(xl)
        self.ax.set_ylabel(yl)
        self.ax.grid(alpha=0.25)
        if xl.startswith(("H", "µ0H")):
            self.ax.axhline(0, color="k", lw=0.5)
            self.ax.axvline(0, color="k", lw=0.5)
        if self.ax.lines or self.ax.collections:
            self.ax.legend(fontsize=7, loc="best")
        if skipped:
            self.ax.set_title(f"{skipped} ticked curve(s) of another type not shown", fontsize=8)
        self.plot.draw()

    # --------------------------------------------------------------- export
    def _base(self):
        it = self.list.currentItem()
        if it is None:
            return Path.home() / "mpms"
        d, _ = self._item(it)
        name = self.ed_name.text().strip() or d.path.stem
        return output_dir(d.path) / f"MPMS_{name}"

    def _elab_title(self):
        it = self.list.currentItem()
        if it is None:
            return "MPMS"
        d, s = self._item(it)
        return f"MPMS ({d.option or 'QD'}): {d.path.name}"

    def on_save_data(self, all_checked=False):
        it = self.list.currentItem()
        if it is None:
            return
        items = [self.list.item(i) for i in range(self.list.count())
                 if self.list.item(i).checkState() == Qt.Checked] if all_checked else [it]
        try:
            curves = [c for c in (self.curve(i) for i in items) if c is not None]
        except ValueError as exc:
            show_error(self, "Export", exc)
            return
        if not curves:
            return
        suffix = "_all" if all_checked else ""
        p = f"{self._base()}{suffix}.csv"
        g = self.geometry()
        frames = []
        for c in curves:
            df = pd.DataFrame({"segment": c["label"], "x": c["x"], "y": c["y"],
                               "y_err": c["err"] if c["err"] is not None else np.nan,
                               "T (K)": c["T"], "H (Oe)": c["H"], "time (s)": c["t"],
                               "m (emu)": c["m_emu"]})
            frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        c0 = curves[0]
        meta = {"Content": "MPMS processed curves", "Evaluated": now(), "Sample": self.ed_name.text(),
                "Source": ", ".join(dict.fromkeys(str(c["data"].path) for c in curves)),
                "x": f"{c0['x_label']} (column {c0['x_col']})", "y": f"{c0['y_label']} (column {c0['y_col']})",
                "Geometry": f"thickness {g.thickness_nm} nm, area {g.area_mm2} mm2, volume "
                            f"{g.volume_cm3_eff():.6g} cm3, mass {g.mass_mg} mg, f.u. {g.formula_units:.6g}",
                "Background": self.cb_bg.currentText()}
        names = {"x": c0["x_label"], "y": c0["y_label"], "y_err": "y error"}
        # x / y of the plot is often one of the raw columns: two columns must not get one name
        for raw in ("T (K)", "H (Oe)", "time (s)", "m (emu)"):
            if raw in (c0["x_label"], c0["y_label"]):
                quantity, unit = raw.split(" ", 1)
                names[raw] = f"{quantity} measured {unit}"
        write_frame(p, meta, out.rename(columns=names))
        self.log(f"Saved: {p}")
        self.db.attach(p, "curve csv")

    def on_save_fig(self):
        if self.list.currentItem() is None:
            return
        fig = self._current_figure()
        p = f"{self._base()}{'_comparison' if fig is not self.plot.figure else ''}.png"
        save_canvas(fig, p, self.export.dpi())
        self.log(f"Figure saved: {p}")
        self.db.attach(p, "figure")

    # --------------------------------------------------------------- database
    def db_record(self) -> Measurement:
        it = self.list.currentItem()
        if it is None:
            raise ValueError("Add a file and select a curve first.")
        d, _ = self._item(it)
        di = it.data(Qt.UserRole)[0]
        segs = self.datasets[di][1]
        g = self.geometry()
        curves = []
        only_time = all(s.kind == "M(t)" for s in segs)
        for si, s in enumerate(segs or [None]):
            kind = s.kind if s is not None else mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d))
            x = self._x_of_kind(d, kind)
            m = d.moment_emu
            if x is None or m is None:
                continue
            sl = s.slice if s is not None else slice(None)
            xu = {"M(T)": "T (K)", "M(H)": "H (Oe)", "M(t)": "t (s)"}.get(kind, "x")
            name = s.label if s is not None else kind
            par = {}
            if s is not None and np.isfinite(s.fixed):
                par = {"H": (float(s.fixed), "Oe")} if s.kind == "M(T)" else {"T": (float(s.fixed), "K")}
            info = dict(part=name, params=par)
            new = [Curve(f"m (emu) {name}", x[sl], m[sl], xu, "m (emu)", kind=f"{kind}: m (emu), raw", **info)]
            q = self.cb_qty.currentText()
            if q != "m (emu)":
                try:
                    conv = [st for st in self._data_steps(d, None, "moment (emu)")]
                    new.append(Curve(f"{q} {name}", x[sl], mu.moment_convert(m[sl], q, g), xu, q,
                                     kind=f"{kind}: {q}, without background subtraction", steps=conv, **info))
                except ValueError:
                    pass
            # the curve as it is evaluated: background subtracted, field unit as chosen
            try:
                c = self.curve(None, key=(di, si if s is not None else -1), label=name, auto=True)
            except ValueError as exc:
                c = None
                self.log(f"  {name}: saved without background / conversion ({exc})")
            if c is not None and c["x"].size:
                xl = c["x_label"] if kind == "M(H)" else xu
                new.append(Curve(f"evaluated {c['y_label']} {name}", c["x"], c["y"], xl, c["y_label"],
                                 kind=f"{kind}: {c['y_label']}", steps=c["steps"], **info))
            new[-1].main = kind != "M(t)" or only_time
            curves += new
        kinds = sorted({s.kind for s in segs if s.kind != "M(t)"}) or ["MPMS"]
        res = [Result("measurement", " + ".join(kinds)), *[r for p, r in self.results if p == str(d.path)],
               Result("segments", "; ".join(s.label for s in segs) if segs else "whole file")]
        si = d.sample
        steps = [st for (p, _n), st in self.eval_steps.items() if p == str(d.path)]
        settings = {"option": d.option, "app": d.app, "moment column": d.columns.get("moment"),
                    "thickness_nm": g.thickness_nm, "thickness_source": self.thick.source_for(), "area_mm2": g.area_mm2,
                    "volume_cm3": g.volume_cm3_eff(), "mass_mg": g.mass_mg,
                    "formula_units": g.formula_units, "quantity": self.cb_qty.currentText(),
                    "field unit": self.cb_xunit.currentText(), "background": self.cb_bg.currentText(),
                    "header": {"material": si.material, "mass_mg": si.mass_mg, "volume": si.volume_cm3,
                               "holder": si.holder, "holder_detail": si.holder_detail,
                               "comment": si.comment}}
        return Measurement(sample="", technique="MPMS", raw_path=str(d.path), label=d.option,
                           measured_at=file_date(d.path), settings=settings, results=res, curves=curves, steps=steps)


def _nz(v, d):
    return v if v is not None else np.zeros(len(d.table))


def _sel(v, sl, ok):
    if v is None:
        return np.full(int(ok.sum()), np.nan)
    return v[sl][ok]
