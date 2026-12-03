"""MPMS tab: magnetisation M(T), M(H) from Quantum Design MPMS3 .dat files (VSM / DC scan).

Implemented: reading, automatic segmentation into M(T) / M(H) sweeps and branches
(ZFC / FC, field up / down), unit conversion (emu, A·m², per volume, per mass, µB/f.u.),
plotting, export, database / elabFTW / chair-drive archive (shared SaveToDB group).
Prepared (controls disabled, see evalprog.core.mpms.analysis): background subtraction,
coercive field / remanence, Curie–Weiss fit, T_C from M(T).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QSplitter, QWidget)

from evalprog.core.mpms import analysis as mpa
from evalprog.core.mpms import units as mu
from evalprog.core.mpms.io import RawFileError, read_mpms_dat

from evalprog.db.store import Curve, Measurement, Result

from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, open_files,
                      save_file, scroll_panel, show_error, spin)

AUTO = "auto"
PLOT_TYPES = ["auto (from segment)", "M(T)", "M(H)", "M(t)", "custom columns"]
TODO_TIP = "Prepared, not implemented yet (see evalprog/core/mpms/analysis.py)."


class MPMSTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.datasets = []     # list of (MPMSData, [Segment])
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.btn_add = QPushButton("Add files …")
        self.btn_add.clicked.connect(self.on_add)
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.on_clear)
        lay.addWidget(hbox(self.btn_add, self.btn_clear))
        self.chk_seg = QCheckBox("split into sweeps (M(T) / M(H), ZFC / FC, up / down)")
        self.chk_seg.setChecked(True)
        self.chk_seg.toggled.connect(self._rebuild_list)
        lay.addWidget(self.chk_seg)
        self.list = QListWidget()
        self.list.setMinimumHeight(160)
        self.list.itemChanged.connect(lambda *_: self.redraw())
        self.list.currentItemChanged.connect(lambda *_: self._on_current())
        lay.addWidget(info_label("Tick curves to plot; the selected (highlighted) one is exported "
                                 "and analysed. '?' = branch guessed from the measurement order."))
        lay.addWidget(self.list)
        self.lbl_head = info_label("")
        lay.addWidget(self.lbl_head)

        # ---- display
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("sample name")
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
        lay.addWidget(group("Display", [("Sample", self.ed_name), ("Plot", self.cb_type),
                                        ("x column", self.cb_x), ("y column", self.cb_y),
                                        ("Field unit", self.cb_xunit), ("Moment as", self.cb_qty),
                                        self.chk_err]))
        self._sync_column_enabled()

        # ---- sample geometry
        self.sp_t = spin(0.0, 0, 1e7, 2, 1, " nm")
        self.sp_area = spin(0.0, 0, 1e4, 3, 1, " mm²")
        self.sp_vol = spin(0.0, 0, 1e3, 6, 1e-3, " cm³")
        self.sp_vol.setSpecialValueText("from t × area")
        self.sp_mass = spin(0.0, 0, 1e6, 4, 0.1, " mg")
        self.sp_molar = spin(0.0, 0, 1e5, 3, 1, " g/mol")
        self.sp_cell = spin(0.0, 0, 1e5, 3, 1, " Å³")
        self.sp_fu = spin(1.0, 0.01, 1000, 2, 1)
        for w in (self.sp_t, self.sp_area, self.sp_vol, self.sp_mass, self.sp_molar, self.sp_cell,
                  self.sp_fu):
            w.valueChanged.connect(self.redraw)
        self.btn_hdr = QPushButton("Mass / volume from file header")
        self.btn_hdr.clicked.connect(self.on_from_header)
        lay.addWidget(group("Sample geometry", [
            ("Film thickness t", self.sp_t), ("Area", self.sp_area), ("Volume (bulk)", self.sp_vol),
            ("Mass", self.sp_mass), ("Molar mass (per f.u.)", self.sp_molar),
            ("Unit cell volume", self.sp_cell), ("f.u. per cell", self.sp_fu), self.btn_hdr,
            info_label("Per volume: t × area (film) or volume. Per mass: mass. "
                       "µB/f.u.: mass + molar mass, or volume + unit cell.")]))

        # ---- background (prepared)
        self.cb_bg = combo(["none", "linear (high-field slope)", "reference measurement"])
        self.sp_bg_h = spin(10000.0, 0, 1e6, 0, 1000, " Oe")
        self.btn_bg_ref = QPushButton("Load reference …")
        self.sp_bg_scale = spin(1.0, -1e3, 1e3, 4, 0.01)
        g = group("Background (substrate / holder)", [
            ("Method", self.cb_bg), ("|H| ≥", self.sp_bg_h), self.btn_bg_ref, ("Scale", self.sp_bg_scale),
            info_label("<i>Not implemented yet.</i>")])
        _disable(g)
        lay.addWidget(g)

        # ---- analysis (prepared)
        self.btn_loop = QPushButton("Coercive field / remanence (M(H))")
        self.sp_cw_tmin = spin(100.0, 0, 1000, 1, 5, " K")
        self.sp_cw_tmax = spin(300.0, 0, 1000, 1, 5, " K")
        self.chk_cw_chi0 = QCheckBox("with χ0")
        self.btn_cw = QPushButton("Curie–Weiss fit (M(T))")
        self.sp_tc_win = spin(2.0, 0.01, 100, 2, 0.5, " K")
        self.btn_tc = QPushButton("T_C / T_irr from M(T)")
        g = group("Analysis", [self.btn_loop,
                               ("Curie–Weiss T range", hbox(self.sp_cw_tmin, self.sp_cw_tmax)),
                               self.chk_cw_chi0, self.btn_cw,
                               ("Derivative window", self.sp_tc_win), self.btn_tc,
                               info_label("<i>Not implemented yet.</i>")])
        _disable(g)
        lay.addWidget(g)

        # ---- export
        self.btn_save_data = QPushButton("Save processed curve (.csv)")
        self.btn_save_data.clicked.connect(lambda: self.on_save_data())
        self.btn_save_all = QPushButton("Save all ticked curves (.csv)")
        self.btn_save_all.clicked.connect(lambda: self.on_save_data(all_checked=True))
        self.btn_save_fig = QPushButton("Save figure (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_fig)
        lay.addWidget(group("Export", [self.btn_save_data, self.btn_save_all, self.btn_save_fig]))
        self.db = SaveToDB("MPMS", self.db_record, self, name_edit=self.ed_name,
                           title=self._elab_title)
        self.db.group.setTitle("Database (sample name: see Display)")
        lay.addWidget(self.db.group)

        right = QSplitter(Qt.Vertical)
        self.plot = PlotWidget(figsize=(9, 7))
        self.ax = self.plot.figure.add_subplot(111)
        right.addWidget(self.plot)
        self.table = ResultsTable(["File", "Segment", "Kind", "Branch", "Fixed", "Points", "x range",
                                   "Comment"])
        right.addWidget(self.table)
        right.setSizes([650, 200])
        main = QHBoxLayout(self)
        main.addWidget(panel)
        main.addWidget(right, 1)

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
        self._rebuild_list()
        if not self.ed_name.text():
            self.db.set_source(path)
        if not self.ed_name.text():
            self.ed_name.setText(Path(path).stem)
        if self.sp_mass.value() == 0 and d.sample.mass_mg:
            self.sp_mass.setValue(d.sample.mass_mg)

    def on_clear(self):
        self.list.clear()
        self.datasets.clear()
        self.table.set_rows([])
        self.lbl_head.setText("")
        self.redraw()

    def _rebuild_list(self):
        cur = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        rows = []
        for di, (d, segs) in enumerate(self.datasets):
            if self.chk_seg.isChecked() and segs:
                for si, s in enumerate(segs):
                    it = QListWidgetItem(f"{d.path.name} | {s.label}")
                    it.setData(Qt.UserRole, (di, si))
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(Qt.Checked if s.kind != "M(t)" else Qt.Unchecked)
                    if s.comment:
                        it.setToolTip(s.comment)
                    self.list.addItem(it)
                    x = self._x_of_kind(d, s.kind)
                    xr = x[s.slice] if x is not None else np.array([])
                    xr = xr[np.isfinite(xr)]
                    rows.append([d.path.name, si + 1, s.kind, s.branch + ("?" if s.guessed else ""),
                                 f"{s.fixed:g} {'Oe' if s.kind == 'M(T)' else 'K'}", s.n,
                                 f"{xr.min():.4g} … {xr.max():.4g}" if xr.size else "–", s.comment])
            else:
                it = QListWidgetItem(f"{d.path.name} | whole file")
                it.setData(Qt.UserRole, (di, -1))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked)
                self.list.addItem(it)
                rows.append([d.path.name, "–", mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d)),
                             "", "", len(d.table), "", ""])
        self.list.blockSignals(False)
        self.table.set_rows(rows)
        if self.list.count():
            self.list.setCurrentRow(min(max(cur, 0), self.list.count() - 1))
        self._on_current()

    def _on_current(self):
        it = self.list.currentItem()
        if it is None:
            self.redraw()
            return
        d, s = self._item(it)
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
        di, si = it.data(Qt.UserRole)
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

    def columns_for(self, d, s):
        """(x column, y column) for a file/segment according to the plot type."""
        kind = self.cb_type.currentText()
        if kind.startswith("auto"):
            kind = s.kind if s is not None else mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d))
        role = {"M(T)": "temperature", "M(H)": "field", "M(t)": "time"}.get(kind, "temperature")
        x = d.columns.get(role)
        y = d.columns.get("moment")
        if self.cb_type.currentText() == "custom columns":
            if self.cb_x.currentText() not in (AUTO, ""):
                x = self.cb_x.currentText()
            if self.cb_y.currentText() not in (AUTO, ""):
                y = self.cb_y.currentText()
        return x, y

    def curve(self, it):
        """Processed data of a list item: dict with x, y, err, x_label, y_label, label, ...
        Raises ValueError if a conversion needs missing sample data."""
        d, s = self._item(it)
        xc, yc = self.columns_for(d, s)
        if xc is None or yc is None or xc not in d.table or yc not in d.table:
            return None
        sl = s.slice if s is not None else slice(None)
        x = d.table[xc].to_numpy(float)[sl]
        y = d.table[yc].to_numpy(float)[sl]
        ec = d.error_column_for(yc)
        err = d.table[ec].to_numpy(float)[sl] if ec else None
        x_label, y_label = xc, yc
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
                "x_label": x_label, "y_label": y_label, "x_col": xc, "y_col": yc,
                "label": it.text(), "segment": s, "data": d,
                "T": _sel(d.temperature, sl, ok), "H": _sel(d.field_oe, sl, ok),
                "t": _sel(d.time, sl, ok), "m_emu": _sel(d.moment_emu, sl, ok)}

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
        return d.path.parent / f"MPMS_{name}"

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
        p = save_file(self, "Save processed data", f"{self._base()}{suffix}.csv", "CSV (*.csv)")
        if not p:
            return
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
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"# sample: {self.ed_name.text()}\n")
            f.write(f"# source: {', '.join(dict.fromkeys(str(c['data'].path) for c in curves))}\n")
            f.write(f"# x: {c0['x_label']} (column {c0['x_col']})\n# y: {c0['y_label']} (column {c0['y_col']})\n")
            f.write(f"# geometry: thickness {g.thickness_nm} nm, area {g.area_mm2} mm2, "
                    f"volume {g.volume_cm3_eff():.6g} cm3, mass {g.mass_mg} mg, f.u. {g.formula_units:.6g}\n")
            f.write("# background: none (not implemented yet)\n")
            out.to_csv(f, index=False)
        self.db.attach(p, "curve csv")

    def on_save_fig(self):
        p = save_file(self, "Save figure", f"{self._base()}.png", "PNG (*.png);;PDF (*.pdf)")
        if p:
            self.plot.figure.savefig(p, dpi=300)
            if self.list.currentItem() is not None:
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
        for s in segs or [None]:
            kind = s.kind if s is not None else mpa.classify(_nz(d.temperature, d), _nz(d.field_oe, d))
            x = self._x_of_kind(d, kind)
            m = d.moment_emu
            if x is None or m is None:
                continue
            sl = s.slice if s is not None else slice(None)
            xu = {"M(T)": "T (K)", "M(H)": "H (Oe)", "M(t)": "t (s)"}.get(kind, "x")
            name = s.label if s is not None else kind
            curves.append(Curve(f"m (emu) {name}", x[sl], m[sl], xu, "m (emu)"))
            q = self.cb_qty.currentText()
            if q != "m (emu)":
                try:
                    curves.append(Curve(f"{q} {name}", x[sl], mu.moment_convert(m[sl], q, g), xu, q))
                except ValueError:
                    pass
        kinds = sorted({s.kind for s in segs if s.kind != "M(t)"}) or ["MPMS"]
        res = [Result("measurement", " + ".join(kinds)),
               Result("segments", "; ".join(s.label for s in segs) if segs else "whole file")]
        si = d.sample
        settings = {"option": d.option, "app": d.app, "moment column": d.columns.get("moment"),
                    "thickness_nm": g.thickness_nm, "area_mm2": g.area_mm2,
                    "volume_cm3": g.volume_cm3_eff(), "mass_mg": g.mass_mg,
                    "formula_units": g.formula_units, "quantity": self.cb_qty.currentText(),
                    "field unit": self.cb_xunit.currentText(), "background": "none",
                    "header": {"material": si.material, "mass_mg": si.mass_mg, "volume": si.volume_cm3,
                               "holder": si.holder, "holder_detail": si.holder_detail,
                               "comment": si.comment}}
        return Measurement(sample="", technique="MPMS", raw_path=str(d.path), label=d.option,
                           measured_at=file_date(d.path), settings=settings, results=res, curves=curves)


def _disable(g):
    """Grey out a group of prepared-but-unimplemented controls."""
    g.setEnabled(False)
    g.setToolTip(TODO_TIP)


def _nz(v, d):
    return v if v is not None else np.zeros(len(d.table))


def _sel(v, sl, ok):
    if v is None:
        return np.full(int(ok.sum()), np.nan)
    return v[sl][ok]
