"""XRD tab: symmetric 2theta-omega scans with substrate-based correction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import SpanSelector
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)
from PySide6.QtCore import QObject, Qt, Signal

from evalprog import materials
from evalprog.core.xrd import io as xio
from evalprog.core.xrd.film import combine_lattice, make_film_peak, out_of_plane_strain
from evalprog.core.xrd.auto import auto_analyze
from evalprog.core.xrd.peaks import bragg_two_theta, fit_peaks, fit_with_extra_peak, ka2_position
from evalprog.core.xrd.substrate import EMPYREAN_RADIUS_MM, Correction, find_and_fit, fit_correction

from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import now, save_canvas, write_frame, write_origin

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, output_dir, pair,
                     remember, run_async)
from .db_widgets import SaveToDB, current_db, file_date, sample_names
from .xrd_fringe_panel import FringePanel
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin,
                      open_files, scroll_panel, show_error, spin)

def _pos(e) -> float | None:
    """An error for the database: None if it is undefined."""
    return float(e) if e is not None and np.isfinite(e) and e > 0 else None


class _Progress(QObject):
    """Thread-safe progress text (the signal is delivered queued in the GUI thread)."""
    text = Signal(str)


COLORS = ["tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown"]


class XRDTab(QWidget):
    STATE = ("scan", "sub_result", "correction", "film_peaks", "last_fit", "span_range")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scan: xio.Scan1D | None = None
        self.sub_result = None
        self.correction = Correction()
        self.film_peaks = []
        self.span = None
        self.span_range = None
        self.last_fit = None
        self.entries: list[dict] = []     # one per loaded scan: its own substrate fit, correction, film peaks
        self._cur = -1
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_load, self.on_remove, self.on_clear, min_height=90,
                                   hint="The highlighted scan is shown and evaluated; each scan keeps its own "
                                        "substrate fit, correction and film peaks.")
        self.list = self.files.list
        self.list.currentRowChanged.connect(self._on_current)
        self.lbl_file = info_label("No file loaded.")
        self.files.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files.group)

        AUTO = "auto (sample record / detect)"
        self.cb_auto_sub = combo([AUTO] + materials.substrate_names())
        self.cb_auto_film = combo([AUTO] + materials.film_names())
        self.sp_ctol = spin(5.0, 1, 15, 1, 0.5, " %")
        self.chk_autorun = QCheckBox("run automatically when a scan is loaded")
        self.chk_autorun.setChecked(True)
        self.btn_auto = QPushButton("▶  Auto-analyse (substrate + film peaks)")
        self.btn_auto.clicked.connect(lambda: self.on_auto(force=True))
        self.lbl_auto = info_label("")
        lay.addWidget(group("1b  Automatic analysis", [
            info_label("Substrate and film phase are taken from the sample record / sample name (e.g. CIO9 → "
                       "CaIrO3); unknown ones are proposed from the peaks. Choose a material to override."),
            ("Substrate", self.cb_auto_sub), ("Film", self.cb_auto_film), ("c range ±", self.sp_ctol),
            self.chk_autorun, self.btn_auto, self.lbl_auto]))

        self.cb_sub = combo(materials.substrate_names(), "SrTiO3")
        self.cb_orient = combo([])
        self.cb_sub.currentTextChanged.connect(self._update_orientations)
        self._update_orientations()
        self.sp_npeaks = ispin(4, 1, 8)
        self.sp_search = spin(1.0, 0.05, 5, 2, 0.1, " °")
        self.chk_split = QCheckBox("asymmetric (split) pseudo-Voigt")
        self.chk_split.setChecked(True)
        self.chk_extra = QCheckBox("allow one extra peak in the window (film / shoulder)")
        self.chk_extra.setChecked(True)
        self.cb_model = combo(["auto", "zero shift only", "zero shift + sample height", "none"])
        self.sp_radius = spin(EMPYREAN_RADIUS_MM, 50, 1000, 1, 1, " mm")
        self.btn_sub = QPushButton("▶  Find && fit substrate peaks")
        self.btn_sub.clicked.connect(self.on_fit_substrate)
        self.cb_model.currentIndexChanged.connect(self._recompute_correction)
        self.sp_radius.valueChanged.connect(self._recompute_correction)
        self.lbl_corr = info_label("")
        lay.addWidget(group("2  Substrate", [
            ("Substrate", self.cb_sub), ("Orientation", self.cb_orient),
            ("Max. peaks", self.sp_npeaks), ("Search ±", self.sp_search),
            self.chk_split, self.chk_extra,
            ("Correction", self.cb_model), ("Goniometer R", self.sp_radius),
            self.btn_sub, self.lbl_corr]))

        self.cb_phase = combo(materials.film_names(), "SrRuO3", editable=True)
        self.sp_h, self.sp_k, self.sp_l = ispin(0, -20, 20), ispin(0, -20, 20), ispin(1, -20, 20)
        self.cb_fmodel = combo(["00l", "cubic"])
        self.chk_fextra = QCheckBox("allow one extra peak")
        self.btn_film = QPushButton("▶  Fit selected range")
        self.btn_film.clicked.connect(self.on_fit_film)
        self.btn_del = QPushButton("Remove selected")
        self.btn_del.clicked.connect(self.on_remove_film)
        self.lbl_film = info_label("")
        lay.addWidget(group("3  Film peak (drag a range in the upper plot)", [
            ("Phase", self.cb_phase), ("h k l", hbox(self.sp_h, self.sp_k, self.sp_l)),
            ("Model", self.cb_fmodel), self.chk_fextra, hbox(self.btn_film, self.btn_del), self.lbl_film]))

        self.btn_save_tab = QPushButton("Save results (.csv)")
        self.btn_save_tab.clicked.connect(self.on_save_results)
        self.btn_save_xy = QPushButton("Save corrected scan (.csv)")
        self.btn_save_xy.clicked.connect(self.on_save_xy)
        self.btn_save_fig = QPushButton("Save figure (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_fig)
        self.export = ExportGroup(lambda: output_dir(self.scan.path) if self.scan and self.scan.path else None,
                                  [self.btn_save_tab, self.btn_save_xy, self.btn_save_fig])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("XRD", self.db_record, self, figure=self._current_figure,
                           main_axes=lambda: self.ax_main,
                           kind=lambda: "XRF" if self.tabs.currentWidget() is self.fringes else None)
        from .presets import Presets
        self.presets = Presets(self, substrate=self.cb_sub, orientation=self.cb_orient, phase=self.cb_phase)
        self.db.sample_hooks.append(self.presets.apply)
        lay.addWidget(self.db.group)

        self.plot = PlotWidget(figsize=(9, 7))
        gs = self.plot.figure.add_gridspec(3, 1, height_ratios=[2.2, 1.4, 0.5])
        self.ax_main = self.plot.figure.add_subplot(gs[0])
        self.ax_zoom = self.plot.figure.add_subplot(gs[1])
        self.ax_res = self.plot.figure.add_subplot(gs[2], sharex=self.ax_zoom)
        tables = QWidget()
        tl = QHBoxLayout(tables)
        tl.setContentsMargins(0, 0, 0, 0)
        self.tab_sub = ResultsTable(["Substrate", "2θ calc", "2θ meas", "Δ2θ", "FWHM", "R_wp"],
                                    formats=[None, ".4f", ".4f", "+.4f", ".4f", ".4f"])
        self.tab_film = ResultsTable(["Phase", "hkl", "2θ corr", "± ", "FWHM", "d (Å)", "c (Å)", "± (Å)"],
                                     formats=[None, None, ".4f", ".4f", ".4f", ".5f", ".4f", ".4f"])
        v1, v2 = QVBoxLayout(), QVBoxLayout()
        v1.addWidget(QLabel("Substrate peaks"))
        v1.addWidget(self.tab_sub)
        v2.addWidget(QLabel("Film peaks"))
        v2.addWidget(self.tab_film)
        tl.addLayout(v1)
        tl.addLayout(v2)
        prev = QSplitter(Qt.Vertical)
        prev.addWidget(self.plot)
        prev.addWidget(tables)
        prev.setSizes([800, 110])
        prev.setStretchFactor(0, 10)    # the plot gets the height, tables stay small

        self.chk_c_corr = QCheckBox("corrected 2θ (own correction of each scan)")
        self.chk_c_corr.setChecked(True)
        self.chk_c_norm = QCheckBox("normalise to maximum")
        self.chk_c_log = QCheckBox("log. intensity")
        self.chk_c_log.setChecked(True)
        self.chk_c_marks = QCheckBox("film peaks of the scans as lines")
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi, params={},
                                   legend_fields={"file": "file name", "sample": "sample (name box)"},
                                   default_param="idx", name="XRD_comparison", legend_checked=("file",),
                                   data_page=pair([("", self.chk_c_corr), ("", self.chk_c_norm)],
                                                  [("", self.chk_c_log), ("", self.chk_c_marks)]))
        for w in (self.chk_c_corr, self.chk_c_norm, self.chk_c_log, self.chk_c_marks):
            w.toggled.connect(self.cmp.replot)
        self.tabs = QTabWidget()
        self.tabs.addTab(prev, "Preview")
        self.tabs.addTab(self.cmp, "Comparison")
        self.fringes = FringePanel(self)
        self.tabs.addTab(self.fringes, "Fringes / superlattice")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.entries[r]["scan"].path, None)
                          if r < len(self.entries) else None)
        remember("xrd", {"sub": self.cb_sub, "orient": self.cb_orient, "model": self.cb_model,
                         "radius": self.sp_radius, "phase": self.cb_phase,
                         "auto_sub": self.cb_auto_sub, "auto_film": self.cb_auto_film, "ctol": self.sp_ctol,
                         "autorun": self.chk_autorun})
        self._empty_plot()

    def _current_figure(self):
        if self.tabs.currentWidget() is self.fringes:
            return self.fringes.plot.figure
        return self.cmp.figure if self.tabs.currentWidget() is self.cmp else self.plot.figure

    # ------------------------------------------------------------- several scans
    def _store(self):
        if 0 <= self._cur < len(self.entries):
            self.entries[self._cur].update({k: getattr(self, k) for k in self.STATE})

    def _on_current(self, row):
        self._store()
        self._cur = row
        if 0 <= row < len(self.entries):
            for k in self.STATE:
                setattr(self, k, self.entries[row][k])
            sc = self.scan
            self.lbl_file.setText(f"{Path(sc.path).name if sc.path else ''}  ({sc.two_theta.size} points, "
                                  f"{sc.two_theta.min():.2f}–{sc.two_theta.max():.2f}°, λ = {sc.wavelength:.5f} Å)")
            self.lbl_corr.setText(self.correction.describe() if self.sub_result is not None else "")
            self.lbl_auto.setText(self.entries[row].get("auto_text", ""))
            if sc.path:
                self.db.set_source(sc.path)
        else:
            self.scan, self.sub_result, self.correction = None, None, Correction()
            self.film_peaks, self.last_fit, self.span_range = [], None, None
            self.lbl_file.setText("No file loaded.")
            self.lbl_corr.setText("")
            self.lbl_auto.setText("")
        self._refresh()

    def on_remove(self, rows):
        self._store()
        for r in rows:
            if 0 <= r < len(self.entries):
                del self.entries[r]
                self.files.take(r)
        self._cur = -1
        self._refresh_cmp()
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.entries.clear()
        self.files.clear()
        self._cur = -1
        self._refresh_cmp()
        self._on_current(-1)

    def _refresh_cmp(self):
        self.cmp.set_items([(id(e), Path(e["scan"].path).name if e["scan"].path else f"scan {i + 1}")
                            for i, e in enumerate(self.entries)])

    def _cmp_curves(self, keys, param, right_sig):
        self._store()
        by_id = {id(e): e for e in self.entries}
        corr, norm, log = self.chk_c_corr.isChecked(), self.chk_c_norm.isChecked(), self.chk_c_log.isChecked()
        curves, marks, first = [], [], None
        for k in keys:
            e = by_id.get(k)
            if e is None:
                continue
            sc = e["scan"]
            x = e["correction"].apply(sc.two_theta) if corr else sc.two_theta
            y = sc.intensity.astype(float)
            if norm and np.nanmax(y) > 0:
                y = y / np.nanmax(y)
            if log:
                y = np.clip(y, (0.5 / np.nanmax(sc.intensity)) if norm else 0.5, None)
            name = Path(sc.path).stem if sc.path else "scan"
            parts = {"file": name}
            if self.db.sample():
                parts["sample"] = self.db.sample()
            curves.append({"x": x, "y": y, "p": None, "parts": parts, "name": name,
                           "steps": self._corr_steps(e["correction"]) if corr else []})
            if self.chk_c_marks.isChecked():
                marks += [fp["peak"].two_theta for fp in e["film_peaks"]]
            first = first or sc.path
        if not curves:
            raise ValueError("No scans marked.")
        return {"curves": curves, "xlabel": "2θ (°)" + (" corrected" if corr else ""),
                "ylabel": "Intensity" + (" (normalised)" if norm else " (counts)"), "ylog": log,
                "marks": marks, "path": first, "columns": ("2theta", "deg", "Intensity", "norm." if norm else "counts")}

    def _update_orientations(self):
        self.cb_orient.clear()
        name = self.cb_sub.currentText()
        if name:
            self.cb_orient.addItems(materials.orientations(name))

    def _empty_plot(self):
        for ax in (self.ax_main, self.ax_zoom, self.ax_res):
            ax.clear()
        self.ax_main.set_title("Load a scan")
        self.plot.draw()

    # ------------------------------------------------------------- actions
    def on_load(self):
        paths = open_files(self, "Open XRD scans", "XRD scans (*.xy *.txt *.csv *.dat *.xrdml);;All files (*)",
                           multi=True, key="xrd_dir")
        for p in paths:
            self.load(p)

    def load(self, path):
        try:
            scan = xio.load_scan(path)
            if isinstance(scan, xio.AreaScan):
                raise ValueError("This file is a 2D map: open it in the RSM tab")
        except Exception as exc:
            self.log(f"  ✗ {Path(path).name}: {exc}")
            show_error(self, "Could not read file", exc, path=path)
            return
        self._store()
        self.entries.append({"scan": scan, "sub_result": None, "correction": Correction(), "film_peaks": [],
                             "last_fit": None, "span_range": None})
        self.files.add_item(Path(path).name)
        self.log(f"Loaded {Path(path).name}: {scan.two_theta.size} points, "
                 f"{scan.two_theta.min():.2f}–{scan.two_theta.max():.2f}°, λ = {scan.wavelength:.5f} Å, "
                 f"Kα2: {scan.meta.get('ka2', '?')}")
        self._refresh_cmp()
        self._cur = -1                       # the new entry is complete, nothing to store
        self.list.setCurrentRow(len(self.entries) - 1)
        if self.list.currentRow() == len(self.entries) - 1 and self._cur != len(self.entries) - 1:
            self._on_current(len(self.entries) - 1)
        if self.chk_autorun.isChecked():
            self._queue_auto(self.entries[-1]["scan"])

    def corrected_x(self):
        return self.correction.apply(self.scan.two_theta)

    def on_fit_substrate(self):
        if self.scan is None:
            return
        try:
            sub = materials.get_substrate(self.cb_sub.currentText(), self.cb_orient.currentText())
        except Exception as exc:
            show_error(self, "Substrate fit failed", exc)
            return
        # read all widgets / data here: the job itself only touches plain data
        scan, entry_idx = self.scan, self._cur
        kw = dict(wavelength=scan.wavelength, wavelength2=scan.wavelength2 or xio.CU_KA2,
                  ka2_ratio=scan.ka2_ratio, search=self.sp_search.value(), split=self.chk_split.isChecked(),
                  max_peaks=self.sp_npeaks.value(), extra_peaks=1 if self.chk_extra.isChecked() else 0)
        prog = _Progress(self)
        prog.text.connect(self.lbl_corr.setText)
        self.lbl_corr.setText("Searching substrate peaks ...")

        def fit_substrate():
            def progress(k, n, label):
                prog.text.emit(f"Fitting substrate peak {k + 1}/{n} ({label}) ...")
            return find_and_fit(scan.two_theta, scan.intensity, sub, progress=progress, **kw)

        def done(result):
            prog.text.disconnect()
            if self.scan is not scan or self._cur != entry_idx:
                return                       # another scan was selected meanwhile
            self.sub_result = result
            if not self.sub_result.peaks:
                self.lbl_corr.setText("No substrate peak found. Check substrate / orientation or the search window.")
            self._recompute_correction()
            self.log(f"Substrate {self.sub_result.substrate.label}: {len(self.sub_result.peaks)} peak(s); "
                     f"{self.correction.describe()}")

        run_async(self, fit_substrate, done, buttons=[self.btn_sub])

    def batch_evaluate(self):
        """Batch evaluation (Evaluation menu): automatic substrate / film peak analysis of every
        loaded scan that has not been evaluated yet."""
        for e in self.entries:
            if e.get("sub_result") is None and "auto_text" not in e:
                self._queue_auto(e["scan"])

    # ------------------------------------------------------------- automatic analysis
    def on_auto(self, force=False):
        """Auto-analyse the highlighted scan (button)."""
        if self.scan is None:
            return
        self._queue_auto(self.scan, force=force)

    def _queue_auto(self, scan, force=False):
        queue = self.__dict__.setdefault("_auto_queue", [])
        if any(s is scan for s in queue):
            return
        queue.append(scan)
        self._run_next_auto()

    def _run_next_auto(self):
        queue = self._auto_queue
        if getattr(self, "_auto_busy", False) or not queue:
            return
        scan = queue.pop(0)
        entry = next((e for e in self.entries if e["scan"] is scan), None)
        if entry is None:
            return self._run_next_auto()
        self._auto_busy = True
        # read all widgets / data here: the job itself only touches plain data
        AUTO = 0
        from evalprog.db.naming import guess_sample
        name = self.db.sample() if scan is self.scan else ""
        if not name and scan.path:
            try:
                name = guess_sample(scan.path, sample_names())
            except Exception:
                name = ""
        try:
            info = current_db().get_sample(name) if name else None
        except Exception:
            info = None
        sub_name = None if self.cb_auto_sub.currentIndex() == AUTO else self.cb_auto_sub.currentText()
        film_name = None if self.cb_auto_film.currentIndex() == AUTO else self.cb_auto_film.currentText()
        model = {0: "auto", 1: "zero", 2: "zero+height", 3: "none"}[self.cb_model.currentIndex()]
        kw = dict(sample_name=name, sample_info=info, substrate_name=sub_name, film_name=film_name,
                  wavelength=scan.wavelength, wavelength2=scan.wavelength2 or xio.CU_KA2,
                  ka2_ratio=scan.ka2_ratio, search=self.sp_search.value(), split=self.chk_split.isChecked(),
                  max_peaks=self.sp_npeaks.value(), extra_peaks=1 if self.chk_extra.isChecked() else 0,
                  correction_model=model, radius_mm=self.sp_radius.value(), c_tol=self.sp_ctol.value() / 100.0)
        prog = _Progress(self)
        prog.text.connect(self.lbl_auto.setText)
        self.lbl_auto.setText("Searching peaks ...")

        def auto_job():
            def progress(k, n, label):
                prog.text.emit(f"Fitting substrate peak {k + 1}/{n} ({label}) ...")
            return auto_analyze(scan.two_theta, scan.intensity, progress=progress, **kw)

        def done(result):
            try:
                prog.text.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._auto_busy = False
            self._apply_auto(scan, result, name)
            self._run_next_auto()

        if not run_async(self, auto_job, done, buttons=[self.btn_auto, self.btn_sub]):
            self._auto_busy = False
            queue.insert(0, scan)           # a job is still running: try again after it
            from PySide6.QtCore import QTimer
            QTimer.singleShot(500, self._run_next_auto)

    def _apply_auto(self, scan, res, sample):
        idx = next((i for i, e in enumerate(self.entries) if e["scan"] is scan), None)
        if idx is None:
            return                           # the scan was removed meanwhile
        text = res.summary()
        e = self.entries[idx]
        e["auto_text"] = text
        label = Path(scan.path).name if scan.path else f"scan {idx + 1}"
        self.log(f"Auto-analysis {label}: substrate {res.substrate.label if res.substrate else '?'}, "
                 f"film {res.film_name or '?'} ({len(res.film_peaks)} peak(s))")
        if idx != self._cur:
            e.update(sub_result=res.sub_result, correction=res.correction, film_peaks=res.film_peaks,
                     last_fit=res.film_peaks[-1]["fit"] if res.film_peaks else None)
            return
        self.lbl_auto.setText(text)
        self.sub_result, self.film_peaks = res.sub_result, res.film_peaks
        self.last_fit = res.film_peaks[-1]["fit"] if res.film_peaks else None
        if res.substrate is not None:
            self.cb_sub.setCurrentText(res.substrate.name)
            self.cb_orient.setCurrentText(res.substrate.orientation)
        if res.film_name:
            self.cb_phase.setCurrentText(res.film_name)
        self.correction = res.correction
        if self.sub_result is not None:
            self._recompute_correction()
        else:
            self._refresh()
            self.db.auto()

    def _recompute_correction(self):
        if self.sub_result is None:
            return
        model = {0: "auto", 1: "zero", 2: "zero+height", 3: "none"}[self.cb_model.currentIndex()]
        if model == "none":
            self.correction = Correction(radius_mm=self.sp_radius.value())
        else:
            self.correction = fit_correction(self.sub_result.peaks, radius_mm=self.sp_radius.value(),
                                             model=model)
        txt = self.correction.describe()
        if self.correction.model != "none" and np.isfinite(self.correction.residual_rms):
            txt += f"\nresidual rms {self.correction.residual_rms * 1e3:.1f} m°"
        if self.sub_result.skipped:
            txt += "\nskipped: " + ", ".join(f"{l} ({r})" for l, r in self.sub_result.skipped)
        self.lbl_corr.setText(txt)
        # re-evaluate film peaks with the new correction
        self.film_peaks = [self._refit_film(fp) for fp in self.film_peaks]
        self._refresh()
        self.db.auto()

    def _refit_film(self, fp):
        raw = fp["raw_center"]
        tt = float(self.correction.apply(raw))
        peak = make_film_peak(fp["peak"].phase, fp["peak"].hkl, tt, fp["peak"].two_theta_err,
                              fp["peak"].fwhm, self.scan.wavelength, fp["model"],
                              shift_err=self.correction.shift_err(raw))
        return dict(fp, peak=peak)

    def _on_span(self, lo, hi):
        if hi - lo <= 0:
            return
        self.span_range = (lo, hi)
        self._draw_zoom(lo, hi)
        self.plot.draw()

    def on_fit_film(self):
        if self.scan is None or not getattr(self, "span_range", None):
            show_error(self, "No range", ValueError("Drag a range around the film peak in the upper plot."))
            return
        lo, hi = self.span_range
        xc = self.corrected_x()
        m = (xc >= lo) & (xc <= hi)
        try:
            hkl = (self.sp_h.value(), self.sp_k.value(), self.sp_l.value())
            xr, yr = self.scan.two_theta[m], self.scan.intensity[m]
            # substrate peaks inside the range are fitted together with the film peak
            sub_c = []
            if self.sub_result is not None:
                for sp in self.sub_result.peaks:
                    if xr.min() < sp.tt_meas < xr.max():
                        sub_c.append((sp.tt_meas, sp.fit.main.fwhm))
            free = np.ones(xr.size, bool)
            for c, w in sub_c:
                c2 = ka2_position(c, self.scan.wavelength, self.scan.wavelength2 or xio.CU_KA2)
                free &= (np.abs(xr - c) > 4 * max(w, 0.01)) & (np.abs(xr - c2) > 4 * max(w, 0.01))
            if not free.any():
                raise ValueError("The range only contains the substrate peak")
            film_guess = xr[free][np.argmax(yr[free])]
            kw = dict(split=False, wavelength=self.scan.wavelength,
                      wavelength2=self.scan.wavelength2 or xio.CU_KA2, ka2_ratio=self.scan.ka2_ratio)
            if sub_c:
                lo_b = [(xr.min(), xr.max())] + [(c - 0.05, c + 0.05) for c, _ in sub_c]
                fr = fit_peaks(xr, yr, [film_guess] + [c for c, _ in sub_c], center_bounds=lo_b, **kw)
            else:
                fr = fit_with_extra_peak(xr, yr, film_guess,
                                         max_extra=1 if self.chk_fextra.isChecked() else 0, **kw)
            raw = fr.main.center
            tt = float(self.correction.apply(raw))
            peak = make_film_peak(self.cb_phase.currentText().strip() or "film", hkl, tt, fr.main.center_err,
                                  fr.main.fwhm, self.scan.wavelength, self.cb_fmodel.currentText(),
                                  shift_err=self.correction.shift_err(raw))
        except Exception as exc:
            show_error(self, "Film fit failed", exc)
            return
        entry = {"peak": peak, "raw_center": raw, "model": self.cb_fmodel.currentText(), "fit": fr}
        same = next((i for i, fp in enumerate(self.film_peaks)           # refit of a peak already found:
                     if fp["peak"].phase == peak.phase and fp["peak"].hkl_label == peak.hkl_label), None)
        if same is None:                                                 # replace it, do not duplicate
            self.film_peaks.append(entry)
        else:
            self.film_peaks[same] = entry
        self.last_fit = fr
        self.log(f"Film peak {peak.phase} {peak.hkl_label}: 2θ = {peak.two_theta:.4f}°, FWHM = {peak.fwhm:.3f}°, "
                 f"d = {peak.d:.5f} Å, c = {peak.lattice:.4f} Å, R_wp = {fr.r_wp:.3f}")
        self._refresh(zoom=(lo, hi))
        self.db.auto()

    def on_remove_film(self):
        i = self.tab_film.selected_row()
        if i is None and self.film_peaks:
            i = len(self.film_peaks) - 1
        if i is not None and 0 <= i < len(self.film_peaks):
            del self.film_peaks[i]
            self._refresh()
            self.db.auto()

    # --------------------------------------------------------------- plots
    def _refresh(self, zoom=None):
        ax = self.ax_main
        ax.clear()
        if self.scan is None:
            self._empty_plot()
            self.fringes.refresh()
            return
        self.fringes.refresh()
        x = self.corrected_x()
        y = self.scan.intensity
        ax.semilogy(x, np.clip(y, 0.5, None), "k-", lw=0.8)
        ax.set_xlabel("2θ (°)" + (" corrected" if self.correction.model != "none" else ""))
        ax.set_ylabel("Intensity")
        ax.set_title(Path(self.scan.path).name if self.scan.path else "")
        ax.grid(alpha=0.25)
        if self.sub_result is not None:
            for n, d, label in self.sub_result.substrate.reflections():
                tt = bragg_two_theta(d, self.scan.wavelength)
                if np.isfinite(tt) and x.min() < tt < x.max():
                    ax.axvline(tt, color="tab:cyan", lw=0.8, ls="--")
                    ax.text(tt, ax.get_ylim()[1], f" {label}", color="tab:cyan", fontsize=8,
                            rotation=90, va="top", ha="right")
        for i, fp in enumerate(self.film_peaks):
            p = fp["peak"]
            ax.axvline(p.two_theta, color=COLORS[i % len(COLORS)], lw=0.9)
            ax.text(p.two_theta, ax.get_ylim()[1], f" {p.phase} {p.hkl_label}", rotation=90, va="top",
                    ha="left", fontsize=8, color=COLORS[i % len(COLORS)])
        self.span = SpanSelector(ax, self._on_span, "horizontal", useblit=True, interactive=True,
                                 props=dict(alpha=0.2, facecolor="tab:orange"))
        self._update_tables()
        if zoom is not None:
            self._draw_zoom(*zoom)
        elif self.sub_result is not None and self.sub_result.peaks:
            self._draw_substrate_fits()
        else:
            self.ax_zoom.clear()
            self.ax_res.clear()
        self.plot.draw()

    def _draw_fit(self, fr, color="tab:red", label=None):
        xc = self.correction.apply(fr.x)
        self.ax_zoom.semilogy(xc, np.clip(fr.y, 0.5, None), ".", ms=2, color="0.4")
        self.ax_zoom.semilogy(xc, np.clip(fr.y_fit, 0.5, None), "-", color=color, lw=1.4, label=label)
        sig = np.sqrt(np.maximum(fr.y, 1))
        self.ax_res.plot(xc, (fr.y - fr.y_fit) / sig, "-", color=color, lw=0.7)

    def _draw_substrate_fits(self):
        self.ax_zoom.clear()
        self.ax_res.clear()
        # show the strongest substrate peak fit, others are in the table
        for i, sp in enumerate(self.sub_result.peaks):
            self._draw_fit(sp.fit, COLORS[i % len(COLORS)],
                           f"{sp.label}: Δ = {sp.delta * 1e3:+.1f} m°, Rwp = {sp.fit.r_wp:.3f}")
        self.ax_zoom.set_xlim(min(sp.fit.x.min() for sp in self.sub_result.peaks[:1]),
                              max(sp.fit.x.max() for sp in self.sub_result.peaks[:1]))
        self.ax_zoom.legend(fontsize=8)
        self.ax_zoom.set_title("Substrate fit (zoom with the toolbar to the other peaks)")
        self.ax_res.set_ylabel("res./σ")
        self.ax_res.axhline(0, color="k", lw=0.5)
        self.ax_res.yaxis.set_major_locator(MaxNLocator(3))

    def _draw_zoom(self, lo, hi):
        self.ax_zoom.clear()
        self.ax_res.clear()
        x = self.corrected_x()
        m = (x >= lo) & (x <= hi)
        self.ax_zoom.semilogy(x[m], np.clip(self.scan.intensity[m], 0.5, None), "k.", ms=2)
        fr = self.last_fit
        if fr is not None and self.correction.apply(fr.x).min() >= lo - 1e-9:
            self._draw_fit(fr, "tab:red", "fit")
            fp = self.film_peaks[-1]["peak"] if self.film_peaks else None
            if fp:
                self.ax_zoom.axvline(fp.two_theta, color="tab:red", ls=":")
                self.ax_zoom.set_title(f"{fp.phase} {fp.hkl_label}: 2θ = {fp.two_theta:.4f}°, "
                                       f"FWHM = {fp.fwhm:.3f}°, c = {fp.lattice:.4f} Å, "
                                       f"R_wp = {fr.r_wp:.3f}", fontsize=9)
        self.ax_zoom.set_xlim(lo, hi)
        self.ax_res.axhline(0, color="k", lw=0.5)
        self.ax_res.set_ylabel("res./σ")
        self.ax_res.yaxis.set_major_locator(MaxNLocator(3))
        self.ax_res.set_xlabel("2θ (°)")

    def _update_tables(self):
        rows = []
        if self.sub_result is not None:
            for sp in self.sub_result.peaks:
                rows.append([sp.label, sp.tt_calc, sp.tt_meas, sp.delta, sp.fit.main.fwhm, sp.fit.r_wp])
        self.tab_sub.set_rows(rows)
        self.tab_film.set_rows([[fp["peak"].phase, fp["peak"].hkl_label, fp["peak"].two_theta,
                                 fp["peak"].two_theta_err, fp["peak"].fwhm, fp["peak"].d,
                                 fp["peak"].lattice, fp["peak"].lattice_err] for fp in self.film_peaks])
        lines = []
        for phase in dict.fromkeys(fp["peak"].phase for fp in self.film_peaks):
            pk = [fp["peak"] for fp in self.film_peaks if fp["peak"].phase == phase]
            c, ce = combine_lattice(pk)
            txt = f"<b>{phase}</b>: c = {c:.4f} ± {ce:.4f} Å from {len(pk)} peak(s)"
            if phase in materials.film_names():
                f = materials.get_film(phase)
                txt += f", ε_zz = {out_of_plane_strain(c, f.c) * 100:+.2f} % (bulk {f.c:.4f} Å)"
            lines.append(txt)
        self.lbl_film.setText("<br>".join(lines))

    # --------------------------------------------------------------- export
    def _base(self):
        """<data folder>/output/<scan name> – exports go to the output folder (as R(H))."""
        if self.scan and self.scan.path:
            return output_dir(self.scan.path) / Path(self.scan.path).stem
        return Path.home() / "scan"

    def results_frame(self) -> pd.DataFrame:
        rows = []
        if self.sub_result is not None:
            for sp in self.sub_result.peaks:
                rows.append({"type": "substrate", "phase": self.sub_result.substrate.label, "hkl": sp.label,
                             "two_theta_calc": sp.tt_calc, "two_theta_meas": sp.tt_meas,
                             "two_theta_corr": float(self.correction.apply(sp.tt_meas)),
                             "fwhm": sp.fit.main.fwhm, "r_wp": sp.fit.r_wp})
        for fp in self.film_peaks:
            p = fp["peak"]
            rows.append({"type": "film", "phase": p.phase, "hkl": p.hkl_label,
                         "two_theta_meas": fp["raw_center"], "two_theta_corr": p.two_theta,
                         "two_theta_err": p.two_theta_err, "fwhm": p.fwhm, "d": p.d,
                         "lattice": p.lattice, "lattice_err": p.lattice_err, "r_wp": fp["fit"].r_wp})
        df = pd.DataFrame(rows)
        df.attrs["correction"] = self.correction.describe()
        return df

    def db_record(self) -> Measurement:
        if self.scan is None:
            raise ValueError("Load a scan first.")
        res = []
        c = self.correction
        if self.sub_result is not None:
            res.append(Result("substrate", self.sub_result.substrate.label))
        res.append(Result("zero shift Z", c.zero_shift, c.zero_err, "deg"))
        if c.model == "zero+height":
            res.append(Result("sample height", c.sample_height_um, None, "um"))
        for phase in dict.fromkeys(fp["peak"].phase for fp in self.film_peaks):
            pk = [fp["peak"] for fp in self.film_peaks if fp["peak"].phase == phase]
            cc, ce = combine_lattice(pk)
            res.append(Result("c", cc, ce, "Å", phase))
            if phase in materials.film_names():
                res.append(Result("eps_zz", out_of_plane_strain(cc, materials.get_film(phase).c) * 100,
                                  _pos(ce / materials.get_film(phase).c * 100), "%", phase))
            for fp in (fp for fp in self.film_peaks if fp["peak"].phase == phase):
                p = fp["peak"]
                lab = f"{phase} {p.hkl_label}"
                res.append(Result("2theta", p.two_theta, p.two_theta_err, "deg", lab))
                res.append(Result("FWHM", p.fwhm, _pos(getattr(fp["fit"].main, "fwhm_err", np.nan)), "deg", lab))
        if self.sub_result is not None:
            for sp in self.sub_result.peaks:
                res.append(Result("FWHM substrate", sp.fit.main.fwhm, _pos(sp.fit.main.fwhm_err), "deg", sp.label))
        res += self.fringes.db_results()
        settings = {"correction": c.describe(), "wavelength": self.scan.wavelength,
                    "substrate": self.cb_sub.currentText(), "orientation": self.cb_orient.currentText(),
                    "ka2": self.scan.meta.get("ka2", "in the data")}
        if self.sub_result is not None and self.sub_result.peaks:
            settings["substrate_rwp"] = round(max(sp.fit.r_wp for sp in self.sub_result.peaks), 3)
        steps = []
        if self.sub_result is not None:
            steps.append(step("substrate peaks", substrate=self.sub_result.substrate.label,
                              peaks=[sp.label for sp in self.sub_result.peaks],
                              search_window_deg=self.sp_search.value(), max_peaks=self.sp_npeaks.value(),
                              split_profile=self.chk_split.isChecked(), extra_peak=self.chk_extra.isChecked()))
        for fp in self.film_peaks:
            steps.append(step("film peak fit", peak=f"{fp['peak'].phase} {fp['peak'].hkl_label}",
                              two_theta_deg=fp["raw_center"], model=fp["model"]))
        steps += self.fringes.db_steps()
        return Measurement(sample="", technique="XRD", raw_path=str(self.scan.path) if self.scan.path else None,
                           measured_at=file_date(self.scan.path), settings=settings, results=res, steps=steps,
                           curves=[Curve("2theta-omega (corrected)", self.corrected_x(), self.scan.intensity,
                                         "2θ (°)", "Intensity (counts)", kind="2θ-ω scan", main=True, axes="logy",
                                         steps=self._corr_steps(c))]
                           + self.fringes.db_curves("2theta-omega (corrected)"))

    @staticmethod
    def _corr_steps(c) -> list:
        """The 2θ correction from the substrate peaks (nothing if it was not corrected)."""
        if c.model == "none":
            return []
        return [step("2θ correction", model=c.model, zero_shift_deg=c.zero_shift,
                     displacement_deg=c.displacement if c.model == "zero+height" else None,
                     radius_mm=c.radius_mm if c.model == "zero+height" else None)]

    def _cmp_file(self, key):
        e = next((e for e in self.entries if id(e) == key), None)
        return (e["scan"].path, None) if e is not None else None

    def on_save_results(self):
        if self.scan is None:
            return
        p = f"{self._base()}_xrd_results.csv"
        df = self.results_frame()
        write_frame(p, {"Content": "XRD fit results", "Evaluated": now(), "File": self.scan.path,
                        "Correction": self.correction.describe()}, df)
        self.log(f"Results saved: {p}")
        self.db.attach(p, "results csv")

    def on_save_xy(self):
        if self.scan is None:
            return
        p = f"{self._base()}_corrected.csv"
        write_origin(p, {"Content": "corrected 2theta-omega scan", "Evaluated": now(), "File": self.scan.path,
                         "Correction": self.correction.describe()},
                     [("2theta corrected", "deg", "", self.corrected_x()),
                      ("Intensity", "counts", "", self.scan.intensity)])
        self.log(f"Corrected scan saved: {p}")
        self.db.attach(p, "corrected scan")

    def on_save_fig(self):
        if self.scan is None:
            return
        fig = self._current_figure()
        suffix = {id(self.cmp.figure): "_comparison", id(self.fringes.plot.figure): "_fringes"}.get(id(fig), "")
        p = f"{self._base()}_xrd{suffix}.png"
        save_canvas(fig, p, self.export.dpi())
        self.log(f"Figure saved: {p}")
        self.db.attach(p, "figure")
