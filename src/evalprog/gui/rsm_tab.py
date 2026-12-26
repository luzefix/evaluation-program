"""RSM tab: reciprocal space maps, substrate offset correction, strain."""

from __future__ import annotations

from evalprog import errlog

import copy
from pathlib import Path

import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QSplitter, QTabWidget, QWidget
from scipy.ndimage import gaussian_filter

from evalprog import materials
from evalprog.core.rsm import analysis as ra
from evalprog.core.xrd import io as xio

from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import MAP_SIZE, now, save_canvas, write_frame

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced,
                     output_dir, pair, remember, run_async, tab_page)
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin,
                      open_files, scroll_panel, show_error, spin)


def _strain_err(eps, lattice, err) -> float | None:
    """Error (%) of a strain from the error of the measured lattice parameter (bulk value exact)."""
    e = abs((1 + eps) * err / lattice) * 100 if lattice and err is not None else np.nan
    return float(e) if np.isfinite(e) and e > 0 else None


class RSMTab(QWidget):
    STATE = ("rsm", "path", "offset", "peaks", "roi")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries: list[dict] = []     # one per loaded map: its own offset correction and peaks
        self._cur = -1
        self.rsm: ra.RSMap | None = None
        self.path = None
        self.offset = None
        self.peaks = []   # dicts: phase, hkl, peak, strain
        self.roi = None
        self.selector = None
        self._cbar = None
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_load, self.on_remove, self.on_clear, min_height=90,
                                   hint="RSM (.xrdml / .csv). The highlighted map is shown and evaluated; each "
                                        "map keeps its own offset correction and film peaks.")
        self.list = self.files.list
        self.list.currentRowChanged.connect(self._on_current)
        self.lbl_file = info_label("No file loaded.")
        self.files.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files.group)

        self.cb_scale = combo(["log10", "linear"])
        self.cb_smooth = combo(["raw", "smooth 0.6", "smooth 1.0"])
        self.cb_cmap = combo(["magma", "inferno", "viridis", "plasma", "cividis", "turbo", "gray"])
        self.sp_vmin = spin(0, -10, 1e9, 2)
        self.sp_vmax = spin(0, -10, 1e9, 2)
        self.sp_vmin.setSpecialValueText("auto")
        self.sp_vmax.setSpecialValueText("auto")
        self.sp_vmin.setMinimum(0)
        self.sp_vmax.setMinimum(0)
        for w in (self.cb_scale, self.cb_smooth):
            w.currentIndexChanged.connect(self.redraw)
        # contrast / colour map: only the colour scale of the existing map changes (no
        # smoothing, no new mesh); spin boxes debounced
        self.cb_cmap.currentIndexChanged.connect(self._restyle)
        restyle = debounced(self, self._restyle, 120)
        for w in (self.sp_vmin, self.sp_vmax):
            w.valueChanged.connect(restyle)
        self._mesh = None
        self._disp_cache = (None, None, None)   # (rsm, display options, z)

        self.cb_sub = combo(materials.substrate_names(), "SrTiO3")
        self.cb_orient = combo([])
        self.cb_dir = combo([])
        self.cb_sub.currentTextChanged.connect(self._update_orient)
        self.cb_orient.currentTextChanged.connect(self._update_dirs)
        self._update_orient()
        self.sh, self.sk, self.sl = ispin(1, -20, 20), ispin(0, -20, 20), ispin(3, -40, 40)
        self.btn_offset = QPushButton("Find substrate peak && correct offset")
        self.btn_offset.clicked.connect(self.on_offset)
        self.btn_offset_roi = QPushButton("Use current ROI as substrate peak")
        self.btn_offset_roi.clicked.connect(lambda: self.on_offset(use_roi=True))
        self.btn_reset = QPushButton("Remove correction")
        self.btn_reset.clicked.connect(self.on_reset_offset)
        self.lbl_offset = info_label("")
        lay.addWidget(group("2  Substrate reference", [
            ("Substrate", self.cb_sub), ("Orientation", self.cb_orient), ("In-plane dir.", self.cb_dir),
            ("h k l", hbox(self.sh, self.sk, self.sl)), self.btn_offset, self.btn_offset_roi,
            self.btn_reset, self.lbl_offset]))

        self.cb_phase = combo(materials.film_names(), "SrRuO3", editable=True)
        self.fh, self.fk, self.fl = ispin(1, -20, 20), ispin(0, -20, 20), ispin(3, -40, 40)
        self.cb_weight = combo(["poisson", "log", "none"])
        self.chk_sub = QCheckBox("subtract fitted substrate peak")
        self.chk_sub.setChecked(True)
        self.chk_robust = QCheckBox("robust loss (outliers, streaks)")
        self.btn_fit = QPushButton("Fit ROI (drag a rectangle)")
        self.btn_fit.clicked.connect(self.on_fit)
        self.btn_del = QPushButton("Remove selected")
        self.btn_del.clicked.connect(self.on_delete)
        self.lbl_fit = info_label("")
        lay.addWidget(group("3  Film peak", [
            ("Phase", self.cb_phase), ("h k l (film cell)", hbox(self.fh, self.fk, self.fl)),
            ("Weighting", self.cb_weight), self.chk_sub, self.chk_robust,
            hbox(self.btn_fit, self.btn_del), self.lbl_fit]))

        self.btn_save = QPushButton("Save results (.csv) and figure")
        self.btn_save.clicked.connect(self.on_save)
        self.export = ExportGroup(lambda: output_dir(self.path) if self.path else None, [self.btn_save])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("RSM", self.db_record, self)
        from .presets import Presets
        self.presets = Presets(self, substrate=self.cb_sub, orientation=self.cb_orient, phase=self.cb_phase)
        self.db.sample_hooks.append(self.presets.apply)
        lay.addWidget(self.db.group)

        self.plot = PlotWidget(figsize=(9, 8))
        self.plot.figure.evalprog_export_size = MAP_SIZE
        gs = self.plot.figure.add_gridspec(2, 2, height_ratios=[2.4, 1])
        self.ax = self.plot.figure.add_subplot(gs[0, :])
        self.ax_cx = self.plot.figure.add_subplot(gs[1, 0])
        self.ax_cz = self.plot.figure.add_subplot(gs[1, 1])
        self.table = ResultsTable(["Phase", "hkl", "Qx", "Qz", "a_ip (Å)", "c (Å)", "ε_xx %", "ε_zz %",
                                   "R %", "a_relaxed", "R(ν) %", "ν_eff", "R²", "rel.RMSE", "χ²_red"],
                                  formats=[None, None, ".4f", ".4f", ".4f", ".4f", "+.3f", "+.3f", ".1f",
                                           ".4f", ".1f", ".3f", ".4f", ".4f", ".2f"])
        self.table.itemSelectionChanged.connect(self._show_cuts)
        prev = QSplitter(Qt.Vertical)
        prev.addWidget(tab_page([hbox("Scale", self.cb_scale, "Smoothing", self.cb_smooth, "Colour map",
                                      self.cb_cmap, "min / max", self.sp_vmin, self.sp_vmax)], self.plot))
        prev.addWidget(self.table)
        prev.setSizes([800, 110])
        prev.setStretchFactor(0, 10)    # the plot gets the height, tables stay small
        self.tabs = QTabWidget()
        self.tabs.addTab(prev, "Map")
        self.cb_c_what = combo(["Qz profile (summed over Qx)", "Qx profile (summed over Qz)",
                                "Qz cut through 1st fitted peak", "Qx cut through 1st fitted peak"])
        self.chk_c_log = QCheckBox("log intensity")
        self.chk_c_log.setChecked(True)
        self.chk_c_norm = QCheckBox("normalise to maximum")
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi, params={},
                                   legend_fields={"file": "file"}, default_param="idx", name="rsm_comparison",
                                   legend_checked=("file",),
                                   data_page=pair([("Show", self.cb_c_what)],
                                                  [("", self.chk_c_log), ("", self.chk_c_norm)]))
        self.cb_c_what.currentIndexChanged.connect(self.cmp.replot)
        for w in (self.chk_c_log, self.chk_c_norm):
            w.toggled.connect(self.cmp.replot)
        self.tabs.addTab(self.cmp, "Comparison")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.entries[r]["path"], None)
                          if r < len(self.entries) else None)
        remember("rsm", {"scale": self.cb_scale, "smooth": self.cb_smooth, "cmap": self.cb_cmap,
                         "sub": self.cb_sub, "orient": self.cb_orient, "phase": self.cb_phase,
                         "weight": self.cb_weight})

    # ------------------------------------------------------------- several maps
    # ------------------------------------------------------------- comparison
    def _cmp_items(self):
        self.cmp.set_items([(id(e), e["path"].name) for e in self.entries])

    def _cmp_file(self, key):
        e = next((e for e in self.entries if id(e) == key), None)
        return (e["path"], None) if e is not None else None

    @staticmethod
    def _profile(rsm, along: str):
        """Mean intensity of the whole map over ``along`` = 'Qz' / 'Qx' (300 bins)."""
        qx, qz = rsm.q()
        q = (qz if along == "Qz" else qx).ravel()
        inten = np.asarray(rsm.intensity, float).ravel()
        ok = np.isfinite(q) & np.isfinite(inten)
        edges = np.linspace(q[ok].min(), q[ok].max(), 301)
        s, _ = np.histogram(q[ok], edges, weights=inten[ok])
        n, _ = np.histogram(q[ok], edges)
        x = 0.5 * (edges[1:] + edges[:-1])
        with np.errstate(invalid="ignore", divide="ignore"):
            y = s / n
        good = n > 0
        return x[good], y[good]

    @staticmethod
    def _offset_steps(offset) -> list:
        return [] if offset is None else [step("offset correction (substrate peak)", d2theta_deg=offset.d_two_theta,
                                               domega_deg=offset.d_omega)]

    def _cmp_curves(self, keys, param, right_sig):
        """Q profiles or cuts of several maps (each with its own offset correction)."""
        self._store()
        what = self.cb_c_what.currentText()
        along = "Qz" if what.startswith("Qz") else "Qx"
        curves, skipped, path = [], [], None
        for e in self.entries:
            if id(e) not in keys:
                continue
            rsm, name = e["rsm"], e["path"].name
            if "cut" in what:
                if not e["peaks"]:
                    skipped.append(f"{name}: no fitted peak")
                    continue
                (qx, yx, _), (qz, yz, _) = ra.line_cuts(rsm, e["peaks"][0]["peak"])
                x, y = (qz, yz) if along == "Qz" else (qx, yx)
            else:
                x, y = self._profile(rsm, along)
            y = np.asarray(y, float)
            if self.chk_c_norm.isChecked() and np.nanmax(y) > 0:
                y = y / np.nanmax(y)
            path = path or e["path"]
            curves.append({"x": np.asarray(x, float), "y": np.clip(y, 1e-6, None) if self.chk_c_log.isChecked()
                           else y, "p": None, "err": None, "fit": None, "parts": {"file": name}, "name": name,
                           "steps": self._offset_steps(e["offset"])})
        if not curves:
            raise ValueError("No map marked" + (" (" + "; ".join(skipped) + ")" if skipped else "."))
        return {"curves": curves, "xlabel": f"{along} (1/Å)",
                "ylabel": "intensity (norm.)" if self.chk_c_norm.isChecked() else "intensity (counts)",
                "ylog": self.chk_c_log.isChecked(), "path": path, "skipped": skipped,
                "columns": (along, "1/A", "I", "norm." if self.chk_c_norm.isChecked() else "counts")}

    def _store(self):
        if 0 <= self._cur < len(self.entries):
            self.entries[self._cur].update({k: getattr(self, k) for k in self.STATE})

    def _on_current(self, row):
        self._store()
        self._cur = row
        if 0 <= row < len(self.entries):
            for k in self.STATE:
                setattr(self, k, self.entries[row][k])
            a = self.entries[row]["area"]
            self.lbl_file.setText(f"{self.path.name}: {a.intensity.shape[0]} × {a.intensity.shape[1]} points, "
                                  f"λ = {a.wavelength:.5f} Å")
            o = self.offset
            self.lbl_offset.setText("" if o is None else f"Δ2θ = {o.d_two_theta:+.4f}°, Δω = {o.d_omega:+.4f}°")
            self.db.set_source(self.path)
            self._update_table()
            self.redraw(keep_view=False)
        else:
            self.rsm, self.path, self.offset, self.peaks, self.roi = None, None, None, [], None
            self.lbl_file.setText("No file loaded.")
            self.lbl_offset.setText("")
            self._update_table()
            for ax in (self.ax, self.ax_cx, self.ax_cz):
                ax.clear()
            if self._cbar is not None:
                try:
                    self._cbar.remove()
                except Exception:
                    pass
                self._cbar = None
            self.plot.draw()

    def on_remove(self, rows):
        self._store()
        for r in rows:
            if 0 <= r < len(self.entries):
                del self.entries[r]
                self.files.take(r)
        self._cmp_items()
        self._cur = -1
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.entries.clear()
        self.files.clear()
        self._cmp_items()
        self._cur = -1
        self._on_current(-1)

    def _update_orient(self):
        self.cb_orient.clear()
        self.cb_orient.addItems(materials.orientations(self.cb_sub.currentText()))
        self._update_dirs()

    def _update_dirs(self):
        self.cb_dir.clear()
        name, o = self.cb_sub.currentText(), self.cb_orient.currentText()
        if name and o:
            s = materials.get_substrate(name, o)
            self.cb_dir.addItems([f"{d.label}  ({d.spacing:.4f} Å)" for d in s.inplane])

    def substrate(self):
        return materials.get_substrate(self.cb_sub.currentText(), self.cb_orient.currentText())

    def direction(self):
        t = self.cb_dir.currentText()
        return t.split("  (")[0] if t else None

    # ------------------------------------------------------------- loading
    def on_load(self):
        paths = open_files(self, "Open RSM", "RSM (*.xrdml *.csv);;All files (*)", multi=True, key="rsm_dir")
        for p in paths:
            self.load(p)

    def load(self, path):
        try:
            area = xio.load_area(path)
            rsm = ra.RSMap.from_area(area)
        except Exception as exc:
            self.log(f"  ✗ {Path(path).name}: {exc}")
            show_error(self, "Could not read RSM", exc, path=path)
            return
        self._store()
        self.entries.append({"rsm": rsm, "path": Path(path), "offset": None, "peaks": [], "roi": None,
                             "area": area})
        self.files.add_item(Path(path).name)
        self._cmp_items()
        self.log(f"Loaded {Path(path).name}: {area.intensity.shape[0]} × {area.intensity.shape[1]} points, "
                 f"λ = {area.wavelength:.5f} Å")
        self._cur = -1
        n = len(self.entries) - 1
        self.list.setCurrentRow(n)
        if self._cur != n:
            self._on_current(n)

    # ------------------------------------------------------------- drawing
    def _display(self):
        opts = (self.cb_scale.currentText(), self.cb_smooth.currentText())
        rsm, o, z = self._disp_cache
        if rsm is self.rsm and o == opts:
            return z
        z = self._display_uncached()
        self._disp_cache = (self.rsm, opts, z)
        return z

    def _clim(self, z):
        fin = z[np.isfinite(z)]
        return (self.sp_vmin.value() or float(np.percentile(fin, 1)),
                self.sp_vmax.value() or float(np.percentile(fin, 99.7)))

    def _restyle(self, *_):
        if self.rsm is None or self._mesh is None:
            return self.redraw()
        self._mesh.set_clim(*self._clim(self._display()))
        self._mesh.set_cmap(self.cb_cmap.currentText())
        if self._cbar is not None:
            self._cbar.update_normal(self._mesh)
        self.plot.draw()

    def _display_uncached(self):
        z = np.array(self.rsm.intensity, float)
        if self.cb_scale.currentText() == "log10":
            z = np.log10(np.clip(z, 0, None) + 1)
        sm = self.cb_smooth.currentText()
        if sm != "raw":
            z = gaussian_filter(z, float(sm.split()[1]))
        return z

    def redraw(self, keep_view=True):
        ax = self.ax
        view = (ax.get_xlim(), ax.get_ylim()) if (keep_view and getattr(self, "_has_view", False)) else None
        ax.clear()
        if self.rsm is None:
            self.plot.draw()
            return
        qx, qz = self.rsm.q()
        z = self._display()
        vmin, vmax = self._clim(z)
        cmap = self.cb_cmap.currentText()
        try:
            mesh = ax.pcolormesh(qx, qz, z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                                 rasterized=True)
        except Exception:
            tri = mtri.Triangulation(qx.ravel(), qz.ravel())
            mesh = ax.tripcolor(tri, z.ravel(), cmap=cmap, vmin=vmin, vmax=vmax)
        self._mesh = mesh
        if self._cbar is None:
            self._cbar = self.plot.figure.colorbar(mesh, ax=ax)
        else:
            self._cbar.update_normal(mesh)
        self._cbar.set_label("log10(I + 1)" if self.cb_scale.currentText() == "log10" else "I")
        ax.set_xlabel("Qx (1/Å)")
        ax.set_ylabel("Qz (1/Å)")
        title = self.path.name if self.path else ""
        if self.offset is not None:
            title += f"   (corrected: Δ2θ = {self.offset.d_two_theta:+.4f}°, Δω = {self.offset.d_omega:+.4f}°)"
        ax.set_title(title, fontsize=9)
        if self.offset is not None:
            ax.plot(self.offset.qx_expected, self.offset.qz_expected, "+", color="cyan", ms=14, mew=1.5)
            self._draw_peak(self.offset.peak, "cyan", "substrate")
        for p in self.peaks:
            self._draw_peak(p["peak"], "red", f"{p['phase']} {p['hkl_label']}")
        if self.roi is not None:
            x1, x2, z1, z2 = self.roi
            ax.add_patch(Rectangle((x1, z1), x2 - x1, z2 - z1, fill=False, ec="white", ls="--", lw=1))
        if view is None:
            pad_x, pad_z = 0.02 * np.ptp(qx), 0.02 * np.ptp(qz)
            view = ((np.nanmin(qx) - pad_x, np.nanmax(qx) + pad_x), (np.nanmin(qz) - pad_z, np.nanmax(qz) + pad_z))
        ax.set_xlim(*view[0])
        ax.set_ylim(*view[1])
        self._has_view = True
        self.selector = RectangleSelector(ax, self._on_select, useblit=True, button=[1],
                                          minspanx=1e-4, minspany=1e-4, spancoords="data",
                                          interactive=True)
        ax.set_autoscale_on(False)
        self.plot.draw()

    def _draw_peak(self, pk, color, label):
        ax = self.ax
        ax.plot(pk.qx, pk.qz, "o", ms=5, mec="black", mfc=color)
        ax.add_patch(Ellipse((pk.qx, pk.qz), 4 * pk.hwhm_x, 4 * pk.hwhm_z, angle=pk.theta_deg,
                             fill=False, ec=color, lw=1.2))
        ax.annotate(label, (pk.qx, pk.qz), xytext=(8, 6), textcoords="offset points", fontsize=8,
                    color="black", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    def _on_select(self, e1, e2):
        if e1.xdata is None or e2.xdata is None:
            return
        self.roi = (min(e1.xdata, e2.xdata), max(e1.xdata, e2.xdata),
                    min(e1.ydata, e2.ydata), max(e1.ydata, e2.ydata))

    # ------------------------------------------------------------- actions
    def _hkl_sub(self):
        return (self.sh.value(), self.sk.value(), self.sl.value())

    def _fit_kw(self):
        return dict(weighting=self.cb_weight.currentText(), robust=self.chk_robust.isChecked())

    def on_offset(self, use_roi=False):
        if self.rsm is None:
            return
        if use_roi and self.roi is None:
            show_error(self, "No ROI", ValueError("Drag a rectangle around the substrate peak first."))
            return
        try:
            roi = None
            if use_roi:
                # ROI was drawn in the currently displayed (maybe corrected) coordinates
                qx, qz = self.rsm.q()
                x1, x2, z1, z2 = self.roi
                m = (qx >= x1) & (qx <= x2) & (qz >= z1) & (qz <= z2)
                raw = copy.copy(self.rsm)
                raw.d_two_theta = raw.d_omega = 0.0
                qx0, qz0 = raw.q()
                roi = (qx0[m].min(), qx0[m].max(), qz0[m].min(), qz0[m].max())
            rsm, args, kw = self.rsm, (self.substrate(), self._hkl_sub(), self.direction()), self._fit_kw()
        except Exception as exc:
            show_error(self, "Offset correction failed", exc)
            return
        work = copy.copy(rsm)            # the fit moves the offsets of its map: not those on screen
        before = (rsm.d_two_theta, rsm.d_omega)

        def fit_offset():
            return ra.correct_offset(work, *args, roi=roi, **kw)

        def done(offset):
            if self.rsm is not rsm or (rsm.d_two_theta, rsm.d_omega) != before:
                self.log("Offset correction discarded: another map or correction was chosen meanwhile.")
                return
            rsm.d_two_theta, rsm.d_omega = offset.d_two_theta, offset.d_omega
            self.offset = offset
            self._offset_done()

        if run_async(self, fit_offset, done, buttons=[self.btn_offset, self.btn_offset_roi]):
            self.lbl_offset.setText("Fitting the substrate peak …")

    def _offset_done(self):
        pk = self.offset.peak
        self.lbl_offset.setText(
            f"Δ2θ = {self.offset.d_two_theta:+.4f}°, Δω = {self.offset.d_omega:+.4f}°<br>"
            f"expected Q = ({self.offset.qx_expected:.4f}, {self.offset.qz_expected:.4f}) 1/Å<br>"
            f"substrate fit: R² = {pk.r2:.4f}, rel. RMSE = {pk.rel_rmse:.4f}")
        self.log(f"Offset {self.path.name}: Δ2θ = {self.offset.d_two_theta:+.4f}°, Δω = {self.offset.d_omega:+.4f}°, "
                 f"substrate fit R² = {pk.r2:.4f}")
        self.roi = None
        self._refit_all()
        self.redraw(keep_view=False)

    def on_reset_offset(self):
        if self.rsm is None:
            return
        self.rsm.d_two_theta = self.rsm.d_omega = 0.0
        self.offset = None
        self.lbl_offset.setText("")
        self._refit_all()
        self.redraw(keep_view=False)

    def _refit_all(self):
        """Peaks were fitted in the old coordinates: refit them in the new ones."""
        new = []
        for p in self.peaks:
            try:
                new.append(self._fit(p["roi_angles"], p["phase"], p["hkl"]))
            except Exception as exc:
                errlog.log.warning("RSM refit of %s %s failed", p["phase"], p["hkl"], exc_info=True)
                self.log(f"  ✗ peak {p['phase']} {p['hkl']} could not be refitted and was removed: {exc}")
        self.peaks = new
        self._update_table()

    def _roi_to_angles(self, roi):
        """Store a ROI as the set of point indices (independent of the correction)."""
        qx, qz = self.rsm.q()
        x1, x2, z1, z2 = roi
        return (qx >= x1) & (qx <= x2) & (qz >= z1) & (qz <= z2)

    def _fit(self, mask, phase, hkl):
        qx, qz = self.rsm.q()
        y = self.rsm.intensity[mask].astype(float)
        if self.chk_sub.isChecked() and self.offset is not None:
            p = np.array(self.offset.peak.params, float)
            p[7:] = 0
            y = y - ra.pv2d(qx[mask], qz[mask], *p)
        pk = ra.fit_peak_2d(qx[mask], qz[mask], y, **self._fit_kw())
        film = materials.get_film(phase) if phase in materials.film_names() else None
        a_sub = self.substrate().inplane_spacing(self.direction())
        st = ra.strain_analysis(pk, hkl, film, a_substrate=a_sub)
        return {"phase": phase, "hkl": hkl, "hkl_label": "({} {} {})".format(*hkl), "peak": pk,
                "strain": st, "roi_angles": mask}

    def on_fit(self):
        if self.rsm is None or self.roi is None:
            show_error(self, "No ROI", ValueError("Drag a rectangle around the film peak first."))
            return
        try:
            mask = self._roi_to_angles(self.roi)
            res = self._fit(mask, self.cb_phase.currentText().strip() or "film",
                            (self.fh.value(), self.fk.value(), self.fl.value()))
        except Exception as exc:
            show_error(self, "Fit failed", exc)
            return
        self.peaks.append(res)
        pk, st = res["peak"], res["strain"]
        txt = (f"a_ip = {st.a_inplane:.4f} ± {st.a_inplane_err:.4f} Å, c = {st.c_out:.4f} ± {st.c_out_err:.4f} Å"
               f"<br>R² = {pk.r2:.4f}, rel. RMSE = {pk.rel_rmse:.4f}, χ²_red = {pk.chi2_red:.2f}")
        if np.isfinite(st.relaxation):
            txt += (f"<br>ε_xx = {st.eps_xx * 100:+.2f} %, ε_zz = {st.eps_zz * 100:+.2f} %, "
                    f"relaxation R = {st.relaxation * 100:.1f} %")
        self.lbl_fit.setText(txt)
        self.log(f"Film peak {self.path.name}: " + txt.replace("<br>", "; "))
        self.roi = None
        self._update_table()
        self.table.selectRow(len(self.peaks) - 1)
        self.redraw()
        self.db.auto()

    def on_delete(self):
        i = self.table.selected_row()
        if i is not None and 0 <= i < len(self.peaks):
            del self.peaks[i]
            self._update_table()
            self.redraw()
            if self.peaks:
                self.db.auto()

    def _update_table(self):
        rows = []
        for p in self.peaks:
            pk, st = p["peak"], p["strain"]
            rows.append([p["phase"], p["hkl_label"], pk.qx, pk.qz, st.a_inplane, st.c_out,
                         st.eps_xx * 100, st.eps_zz * 100, st.relaxation * 100, st.a_relaxed,
                         st.relaxation_poisson * 100, st.poisson_eff, pk.r2, pk.rel_rmse, pk.chi2_red])
        self.table.set_rows(rows)

    def _show_cuts(self):
        i = self.table.selected_row()
        for ax in (self.ax_cx, self.ax_cz):
            ax.clear()
        if i is None or i >= len(self.peaks) or self.rsm is None:
            self.plot.draw()
            return
        pk = self.peaks[i]["peak"]
        (x, yx, mx), (z, yz, mz) = ra.line_cuts(self.rsm, pk)
        for ax, q, y, m, lab in ((self.ax_cx, x, yx, mx, "Qx"), (self.ax_cz, z, yz, mz, "Qz")):
            ax.semilogy(q, np.clip(y, 0.5, None), ".", ms=3, color="0.3", label="data")
            ax.semilogy(q, np.clip(m, 0.5, None), "-", color="tab:red", lw=1.2, label="fit")
            ax.axvline(pk.qx if lab == "Qx" else pk.qz, color="k", ls="--", lw=0.7)
            ax.set_xlabel(f"{lab} (1/Å)")
            ax.legend(fontsize=7)
        self.ax_cx.set_ylabel("Intensity")
        self.plot.draw()

    # ------------------------------------------------------------- export
    def results_frame(self):
        rows = []
        for p in self.peaks:
            pk, st = p["peak"], p["strain"]
            rows.append({"phase": p["phase"], "hkl": p["hkl_label"], "qx": pk.qx, "qz": pk.qz,
                         "qx_err": pk.qx_err, "qz_err": pk.qz_err, "a_inplane": st.a_inplane,
                         "a_inplane_err": st.a_inplane_err, "c_out": st.c_out, "c_out_err": st.c_out_err,
                         "eps_xx": st.eps_xx, "eps_zz": st.eps_zz, "relaxation": st.relaxation,
                         "a_relaxed_poisson": st.a_relaxed, "relaxation_poisson": st.relaxation_poisson,
                         "poisson_eff": st.poisson_eff, "a_substrate": st.a_substrate,
                         "hwhm_x": pk.hwhm_x, "hwhm_z": pk.hwhm_z, "tilt_deg": pk.theta_deg, "eta": pk.eta,
                         "r2": pk.r2, "rel_rmse": pk.rel_rmse, "chi2_red": pk.chi2_red,
                         "weighting": pk.weighting})
        return pd.DataFrame(rows)

    def db_record(self) -> Measurement:
        if self.rsm is None:
            raise ValueError("Load an RSM first.")
        if not self.peaks:
            raise ValueError("Fit at least one film peak first.")
        res = []
        if self.offset is not None:
            res += [Result("delta 2theta", self.offset.d_two_theta, None, "deg"),
                    Result("delta omega", self.offset.d_omega, None, "deg")]
        for p in self.peaks:
            pk, st = p["peak"], p["strain"]
            lab = f"{p['phase']} {p['hkl_label']}"
            res += [Result("Qx", pk.qx, pk.qx_err, "1/Å", lab), Result("Qz", pk.qz, pk.qz_err, "1/Å", lab),
                    Result("a_ip", st.a_inplane, st.a_inplane_err, "Å", lab),
                    Result("c", st.c_out, st.c_out_err, "Å", lab),
                    Result("eps_xx", st.eps_xx * 100, _strain_err(st.eps_xx, st.a_inplane, st.a_inplane_err), "%", lab),
                    Result("eps_zz", st.eps_zz * 100, _strain_err(st.eps_zz, st.c_out, st.c_out_err), "%", lab),
                    Result("relaxation", st.relaxation * 100, None, "%", lab),
                    Result("relaxation (Poisson)", st.relaxation_poisson * 100, None, "%", lab),
                    Result("a_relaxed", st.a_relaxed, None, "Å", lab),
                    Result("R2", pk.r2, None, "", lab)]
        # several reflections of one phase: weighted means as the main values (label = phase)
        for phase in dict.fromkeys(p["phase"] for p in self.peaks):
            sts = [p["strain"] for p in self.peaks if p["phase"] == phase]
            if len(sts) < 2:
                continue
            for key, attr, err, scale, unit in (("a_ip", "a_inplane", "a_inplane_err", 1, "Å"),
                                                 ("c", "c_out", "c_out_err", 1, "Å"),
                                                 ("eps_xx", "eps_xx", None, 100, "%"),
                                                 ("eps_zz", "eps_zz", None, 100, "%"),
                                                 ("relaxation", "relaxation", None, 100, "%")):
                v = np.array([getattr(s, attr) for s in sts], float) * scale
                ok = np.isfinite(v)
                if not ok.any():
                    continue
                e = np.array([getattr(s, err) for s in sts], float) if err else np.full(v.size, np.nan)
                if err and np.all(np.isfinite(e[ok]) & (e[ok] > 0)):
                    w = 1 / e[ok] ** 2
                    mean, sig = float(np.sum(w * v[ok]) / w.sum()), float(1 / np.sqrt(w.sum()))
                else:
                    mean = float(v[ok].mean())
                    sig = float(v[ok].std(ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else None
                res.append(Result(key, mean, sig, unit, phase))
        settings = {"substrate": self.substrate().label, "direction": self.direction(),
                    "hkl_substrate": str(self._hkl_sub()), "weighting": self.cb_weight.currentText()}
        off = self._offset_steps(self.offset)
        curves = []
        for i, p in enumerate(self.peaks):
            lab = f"{p['phase']} {p['hkl_label']}"
            (qx, yx, mx), (qz, yz, mz) = ra.line_cuts(self.rsm, p["peak"])
            for ax_, q, y, m in (("Qz", qz, yz, mz), ("Qx", qx, yx, mx)):
                n = f"{ax_} cut {lab}" + (f" #{i + 1}" if any(c.name == f"{ax_} cut {lab}" for c in curves) else "")
                curves.append(Curve(n, q, y, f"{ax_} (1/Å)", "Intensity (counts)", kind=f"{ax_} cut through the film peak",
                                    part=lab, main=ax_ == "Qz" and i == 0, axes="logy", steps=off))
                curves.append(Curve(f"fit {n}", q, m, f"{ax_} (1/Å)", "Intensity (counts)", fit_of=n))
        for ax_ in ("Qz", "Qx"):
            x, y = self._profile(self.rsm, ax_)
            curves.append(Curve(f"{ax_} profile", x, y, f"{ax_} (1/Å)", "Intensity (counts)",
                                kind=f"{ax_} profile (whole map)", axes="logy", steps=off))
        steps = []
        if self.offset is not None:
            steps.append(step("substrate peak", substrate=self.substrate().label, hkl=list(self._hkl_sub()),
                              direction=str(self.direction())))
        for p in self.peaks:
            steps.append(step("film peak fit", peak=f"{p['phase']} {p['hkl_label']}", weighting=p["peak"].weighting))
        return Measurement(sample="", technique="RSM", raw_path=str(self.path), measured_at=file_date(self.path),
                           settings=settings, results=res, curves=curves, steps=steps)

    def on_save(self):
        if self.rsm is None:
            return
        if not self.peaks:
            show_error(self, "Save results", ValueError("No results yet: fit a film peak first."))
            return
        base = output_dir(self.path) / self.path.stem if self.path else Path.home() / "rsm"
        p = f"{base}_rsm_results.csv"
        meta = {"Content": "RSM fit results", "Evaluated": now(), "File": self.path}
        if self.offset is not None:
            meta["Substrate"] = f"{self.substrate().label}, hkl {self._hkl_sub()}"
            meta["Offset"] = f"d2theta = {self.offset.d_two_theta:.5f} deg, domega = {self.offset.d_omega:.5f} deg"
        write_frame(p, meta, self.results_frame())
        save_canvas(self.plot.figure, Path(p).with_suffix(".png"), self.export.dpi())
        self.log(f"Saved: {p} and {Path(p).with_suffix('.png').name}")
        if self.peaks:
            self.db.attach(p, "results csv")
            self.db.attach(Path(p).with_suffix(".png"), "figure")
