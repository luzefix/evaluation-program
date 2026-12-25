"""TEM tab: (S)TEM images of thin-film cross sections (Gatan .dm3 / .dm4).

Image viewer with scale bar, profile across the interfaces (thickness, interface width),
lattice repeats of every layer and the strain relative to the substrate. The analysis is
in :mod:`evalprog.core.tem` and runs in a background thread.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QSplitter, QTabWidget, QWidget

from evalprog import materials
from evalprog.core.export import now, save_canvas, write_frame, write_origin
from evalprog.core.tem import analysis as A
from evalprog.core.tem import load_dm
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import (ExportGroup, FileListGroup, LatestRunner, LogPanel, analysis_layout,
                     evaluated_comparison, remember)
from .db_widgets import SaveToDB, file_date
from .tem_spectra import SpectroscopyPanel
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin, open_files,
                      scroll_panel, show_error, spin)

CMAPS = ["gray", "inferno", "magma", "viridis", "cividis"]
DIRECTIONS = ["automatic (lattice planes)", "automatic (intensity)", "manual"]
REFERENCES = ["auto", "first", "last"]
LAYER_COLOURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]


class TEMTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.files: list = []           # DMFile
        self.file = None
        self.image = None               # DMImage shown
        self.img = None                 # 2D float array
        self.px = None                  # pixel size (nm)
        self.result = None              # analysis.ProfileResult
        self.roi = None                 # (x0, x1, y0, y1) nm
        self.results = []
        self.manual: list = []          # interfaces set by hand (nm along the profile)
        self._drag = None
        self._rect = None
        self._build()

    # --------------------------------------------------------------- layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files_grp = FileListGroup(self.on_load, self.on_remove, self.on_clear, min_height=90,
                                       hint="Gatan DigitalMicrograph .dm3 / .dm4: STEM / TEM images, EDS / "
                                            "EELS spectra and maps; spectrum images are summed over the "
                                            "energy for the image and analysed in group 5 (EDX / EELS).")
        self.list = self.files_grp.list
        self.list.currentRowChanged.connect(self._on_current)
        self.cb_image = combo([])
        self.cb_image.currentIndexChanged.connect(self.on_image)
        self.lbl_file = info_label("")
        self.files_grp.group.layout().addRow("Image", self.cb_image)
        self.files_grp.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files_grp.group)

        self.cb_cmap = combo(CMAPS)
        self.sp_lo = spin(0.5, 0, 49, 1, 0.5, " %")
        self.sp_hi = spin(99.5, 51, 100, 1, 0.5, " %")
        self.chk_bar = QCheckBox("Scale bar")
        self.chk_bar.setChecked(True)
        self.chk_marks = QCheckBox("Show interfaces and region")
        self.chk_marks.setChecked(True)
        for w in (self.cb_cmap,):
            w.currentIndexChanged.connect(self.draw_image)
        for w in (self.sp_lo, self.sp_hi):
            w.valueChanged.connect(self.draw_image)
        for w in (self.chk_bar, self.chk_marks):
            w.toggled.connect(self.draw_image)
        lay.addWidget(group("2  Display", [("Colour map", self.cb_cmap),
                                           ("Contrast (percentiles)", hbox(self.sp_lo, self.sp_hi)),
                                           hbox(self.chk_bar, self.chk_marks)]))

        self.cb_dir = combo(DIRECTIONS)
        self.sp_angle = spin(0.0, -360, 360, 2, 0.5, " °")
        self.sp_angle.setToolTip("Direction of the interface normal (profile direction), from +x towards +y "
                                 "(downwards in the image). 0° = interfaces vertical, 90° = horizontal.")
        self.chk_rev = QCheckBox("Reverse profile direction")
        self.btn_clear_roi = QPushButton("Clear region")
        self.btn_clear_roi.clicked.connect(self.clear_roi)
        self.sp_smooth = spin(0.0, 0, 100, 3, 0.05, " nm")
        self.sp_smooth.setSpecialValueText("one lattice repeat")
        self.sp_smooth.setToolTip("Moving average before the step search. Default: one repeat of the "
                                  "atomic planes (removes the atomic contrast, keeps the interfaces).")
        self.sp_contrast = spin(10.0, 0.5, 100, 1, 1, " %")
        self.sp_contrast.setToolTip("Smallest step, in % of the intensity range of the (detrended) profile")
        self.sp_n = ispin(0, 0, 50)
        self.sp_n.setSpecialValueText("all")
        self.sp_edge = spin(0.5, 0, 20, 2, 0.1, " nm")
        self.sp_edge.setToolTip("Margin to the interfaces left out of the lattice analysis of a layer")
        self.chk_merge = QCheckBox("Merge steps inside amorphous regions")
        self.chk_merge.setChecked(True)
        self.chk_merge.setToolTip("A step between two segments without lattice (protective layer, glue) "
                                  "is not counted as an interface")
        self.sp_cryst = spin(1000.0, 1, 1e7, 0, 100)
        self.sp_cryst.setToolTip("Lattice contrast (strongest reflection / background in the power spectrum) "
                                 "above which a layer counts as crystalline")
        for w in (self.sp_angle, self.sp_smooth, self.sp_contrast, self.sp_n, self.sp_edge, self.sp_cryst):
            w.valueChanged.connect(self._changed)
        for w in (self.chk_rev, self.chk_merge):
            w.toggled.connect(self._changed)
        self.cb_dir.currentIndexChanged.connect(self._on_dir)
        self.chk_manual = QCheckBox("Set interfaces by hand (click in the profile)")
        self.chk_manual.setToolTip("Starts from the interfaces found. In 'Profile & layers' a click adds an "
                                   "interface, a click on one removes it (e.g. a step inside the protective layer).")
        self.chk_manual.toggled.connect(self._on_manual)
        lay.addWidget(group("3  Interfaces", [
            ("Profile direction", self.cb_dir), ("Normal angle", self.sp_angle), self.chk_rev,
            info_label("Drag a rectangle in the image to evaluate only that region (e.g. without the "
                       "protective layer or a bent part). Toolbar zoom / pan must be off."),
            self.btn_clear_roi,
            ("Smoothing", self.sp_smooth), ("Min. step", self.sp_contrast), ("Interfaces (strongest)", self.sp_n),
            self.chk_merge, self.chk_manual]))

        self.cb_ref = combo(REFERENCES)
        self.cb_ref.setToolTip("Segment used as reference for the strain: auto = the end segment with the "
                               "clearest lattice (normally the substrate)")
        self.cb_sub = combo(["none (pixel calibration)"] + materials.substrate_names())
        self.cb_sub.setToolTip("Fills the known substrate repeats; lengths are then calibrated on the "
                               "substrate lattice instead of the pixel size of the file")
        self.cb_sub.currentIndexChanged.connect(self._on_substrate)
        self.sp_ref_perp = spin(0.0, 0, 10, 4, 0.01, " nm")
        self.sp_ref_perp.setSpecialValueText("not used")
        self.sp_ref_par = spin(0.0, 0, 10, 4, 0.01, " nm")
        self.sp_ref_par.setSpecialValueText("not used")
        self.chk_lattice = QCheckBox("Lattice repeats per layer")
        self.chk_lattice.setChecked(True)
        self.chk_lattice.toggled.connect(self._changed)
        for w in (self.cb_ref,):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.sp_ref_perp, self.sp_ref_par):
            w.valueChanged.connect(self._changed)
        lay.addWidget(group("4  Lattice and strain", [
            self.chk_lattice, ("Reference segment", self.cb_ref), ("Crystalline above", self.sp_cryst),
            ("Edge margin", self.sp_edge), ("Substrate", self.cb_sub),
            ("Known repeat ⊥ / ∥", hbox(self.sp_ref_perp, self.sp_ref_par)),
            info_label("Repeats come from the profile along / across the lattice planes of each layer. "
                       "Film / substrate ratios do not depend on the calibration. With a known substrate "
                       "repeat (the image may show c/2 or c/4: the harmonic is found automatically) all "
                       "lengths are scaled to it.")]))

        self.chk_auto = QCheckBox("Evaluate automatically after every change")
        self.chk_auto.setChecked(True)
        self.btn_eval = QPushButton("Evaluate")
        self.btn_eval.clicked.connect(lambda: self.runner.request(0))
        self.lbl_state = info_label("")
        self.runner = LatestRunner(self, self._make_job, delay_ms=500, title="TEM evaluation")
        self.runner.busy.connect(self._on_busy)
        lay.addWidget(group("", [hbox(self.btn_eval, self.chk_auto), self.lbl_state]))

        self.spectro = SpectroscopyPanel(self)          # EDX / EELS (groups here, plots in the tabs below)
        for g in self.spectro.groups()[:-1]:
            lay.addWidget(g)

        self.btn_save_res = QPushButton("Save results (.csv)")
        self.btn_save_res.clicked.connect(self.on_save_results)
        self.btn_save_prof = QPushButton("Save profile (.csv)")
        self.btn_save_prof.clicked.connect(self.on_save_profile)
        self.btn_save_fig = QPushButton("Save figures (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_figs)
        self.export = ExportGroup(lambda: self._out_dir() if self.file is not None else None,
                                  [self.btn_save_prof, self.btn_save_res, self.btn_save_fig])
        lay.addWidget(self.export.group)
        lay.addWidget(self.spectro.groups()[-1])
        self.db = SaveToDB("TEM", self.db_record, self, figure=self._current_figure)
        lay.addWidget(self.db.group)

        self.tabs = QTabWidget()
        self.plot = PlotWidget(figsize=(7, 7))
        self.ax_img = self.plot.figure.add_subplot(111)
        self.plot.canvas.mpl_connect("button_press_event", self._press)
        self.plot.canvas.mpl_connect("motion_notify_event", self._motion)
        self.plot.canvas.mpl_connect("button_release_event", self._release)
        self.tabs.addTab(self.plot, "Image")
        self.plot_prof = PlotWidget(figsize=(8, 6))
        self.plot_prof.canvas.mpl_connect("button_press_event", self._press_profile)
        gs = self.plot_prof.figure.add_gridspec(2, 1, height_ratios=[3, 2])
        self.ax_prof = self.plot_prof.figure.add_subplot(gs[0])
        self.ax_rep = self.plot_prof.figure.add_subplot(gs[1], sharex=self.ax_prof)
        self.tabs.addTab(self.plot_prof, "Profile && layers")
        self.plot_fft = PlotWidget(figsize=(7, 7))
        self.ax_fft = self.plot_fft.figure.add_subplot(111)
        self.tabs.addTab(self.plot_fft, "FFT")
        self.plot_spec = PlotWidget(figsize=(8, 5))
        self.ax_spec = self.plot_spec.figure.add_subplot(111)
        self.tabs.addTab(self.plot_spec, "Spectrum")
        for page, title in self.spectro.pages():
            self.tabs.addTab(page, title)
        self.cmp = evaluated_comparison(self.log, self.export.dpi, "tem_comparison")
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(lambda *_: self._draw_visible())

        top = QSplitter(Qt.Vertical)
        top.addWidget(self.tabs)
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit", "Note"])
        top.addWidget(self.table)
        top.setSizes([700, 240])
        analysis_layout(self, panel, top, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.files[r].path, None) if r < len(self.files) else None)
        remember("tem", {"cmap": self.cb_cmap, "dir": self.cb_dir, "contrast": self.sp_contrast,
                         "edge": self.sp_edge, "cryst": self.sp_cryst, "merge": self.chk_merge})
        self._on_dir()

    # --------------------------------------------------------------- files
    def on_load(self):
        paths = open_files(self, "Open TEM images", "DigitalMicrograph (*.dm3 *.dm4);;All files (*)",
                           multi=True, key="tem_dir")
        for p in paths:
            self.load(p)

    def load(self, path):
        try:
            f = load_dm(path)
        except Exception as exc:
            self.log(f"  ✗ {Path(path).name}: {exc}")
            show_error(self, "Load TEM file", exc, path=path)
            return
        self.files.append(f)
        self.files_grp.add_item(Path(path).name, tip=str(path))
        self.log(f"Loaded {Path(path).name}: {len(f.images)} data set(s)")
        n = len(self.files) - 1
        if self.list.currentRow() == n:
            self._on_current(n)
        else:
            self.list.setCurrentRow(n)

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.files):
                del self.files[r]
                self.files_grp.take(r)
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.files.clear()
        self.files_grp.clear()
        self._on_current(-1)

    def _on_current(self, row):
        self.roi = None
        self.cb_image.blockSignals(True)
        self.cb_image.clear()
        if not (0 <= row < len(self.files)):
            self.file = self.image = self.img = self.result = None
            self.spectro.set_image(None)
            self.cb_image.blockSignals(False)
            self.lbl_file.setText("")
            self.table.set_rows([])
            for ax in (self.ax_img, self.ax_prof, self.ax_rep, self.ax_fft, self.ax_spec):
                ax.clear()
            for pw in (self.plot, self.plot_prof, self.plot_fft, self.plot_spec):
                pw.draw()
            return
        self.file = self.files[row]
        self.cb_image.addItems([im.label() for im in self.file.images])
        self.cb_image.setCurrentIndex(self.file.images.index(self.file.main_image()))
        self.cb_image.blockSignals(False)
        self.db.set_source(self.file.path)
        self.on_image()

    def on_image(self, *_):
        if self.file is None or self.cb_image.currentIndex() < 0:
            return
        self.image = self.file.images[self.cb_image.currentIndex()]
        self.result = None
        self.manual = []
        self.chk_manual.blockSignals(True)
        self.chk_manual.setChecked(False)
        self.chk_manual.blockSignals(False)
        self.roi = None
        mic = self.image.microscope()
        txt = [f"{self.file.path.name}", f"{self.image.kind}, {self.image.signal or '–'}"]
        try:
            self.img, self.px = A.image_2d(self.image)
            ny, nx = self.img.shape
            txt.append(f"{nx}×{ny} px, pixel {self.px * 1e3:.2f} pm, field {nx * self.px:.1f} × {ny * self.px:.1f} nm")
        except ValueError as exc:
            self.img = self.px = None
            txt.append(str(exc))
        for k in ("Microscope", "High tension (kV)", "Magnification", "Detector", "Camera length (mm)", "Date"):
            if k in mic:
                v = mic[k]
                txt.append(f"{k}: {v:g}" if isinstance(v, float) else f"{k}: {v}")
        self.lbl_file.setText("\n".join(txt))
        self.draw_image()
        self.draw_spectrum()
        self.spectro.set_image(self.image)
        if self.img is not None:
            self.runner.request(0)
        else:
            self.table.set_rows([])
            self.tabs.setCurrentWidget(self.spectro.page_spec if self.image.kind == "spectrum" else self.plot)

    # --------------------------------------------------------------- settings
    def _on_dir(self, *_):
        manual = self.cb_dir.currentIndex() == 2
        self.sp_angle.setEnabled(manual)
        self._changed()

    def _on_substrate(self, *_):
        i = self.cb_sub.currentIndex()
        if i <= 0:
            self.sp_ref_perp.setValue(0.0)
            self.sp_ref_par.setValue(0.0)
            return
        try:
            s = materials.get_substrate(self.cb_sub.currentText())
            self.sp_ref_par.blockSignals(True)
            self.sp_ref_par.setValue(s.inplane_spacing() / 10 if s.inplane else 0.0)
            self.sp_ref_par.blockSignals(False)
            self.sp_ref_perp.setValue(s.d_oop / 10)
        except Exception as exc:
            show_error(self, "Substrate", exc)

    def _on_manual(self, on):
        self.manual = [i.position for i in self.result.interfaces] if on and self.result is not None else []
        if self.img is not None:
            self.runner.request(0)

    def _press_profile(self, ev):
        if not (self.chk_manual.isChecked() and ev.button == 1 and ev.inaxes is self.ax_prof
                and self.result is not None and not str(self.plot_prof.toolbar.mode)):
            return
        lo, hi = self.ax_prof.get_xlim()
        near = [x for x in self.manual if abs(x - ev.xdata) < 0.012 * (hi - lo)]
        if near:
            self.manual.remove(near[0])
        else:
            self.manual.append(float(ev.xdata))
        self.runner.request(0)

    def settings(self) -> A.Settings:
        d = self.cb_dir.currentIndex()
        return A.Settings(
            angle=self.sp_angle.value() if d == 2 else None, align_lattice=d == 0, reverse=self.chk_rev.isChecked(),
            positions=tuple(sorted(self.manual)) if self.chk_manual.isChecked() else None,
            roi=self.roi, smooth_nm=self.sp_smooth.value() or None, min_contrast=self.sp_contrast.value() / 100,
            n_interfaces=self.sp_n.value(), edge_nm=self.sp_edge.value(), crystal_min=self.sp_cryst.value(),
            lattice=self.chk_lattice.isChecked(), merge_amorphous=self.chk_merge.isChecked(),
            reference=self.cb_ref.currentText(), ref_perp_nm=self.sp_ref_perp.value(),
            ref_par_nm=self.sp_ref_par.value())

    def _changed(self, *_):
        if self.img is None:
            return
        if self.chk_auto.isChecked():
            self.runner.request()
        else:
            self.lbl_state.setText("Settings changed – press 'Evaluate'.")

    def _on_busy(self, busy):
        if busy:
            self.lbl_state.setText("Evaluating …")
        elif self.lbl_state.text().startswith("Evaluating"):
            self.lbl_state.setText("")

    def wait(self, timeout=60.0):
        return self.runner.wait(timeout)

    # --------------------------------------------------------------- evaluation
    def _make_job(self):
        if self.img is None:
            return None
        img, px, st, im = self.img, self.px, self.settings(), self.image

        def evaluate():
            return im, A.evaluate(img, px, st)

        return evaluate, self._evaluated

    def _evaluated(self, out):
        im, res = out
        if im is not self.image:
            return
        self.result = res
        if self.cb_dir.currentIndex() != 2:
            self.sp_angle.blockSignals(True)
            self.sp_angle.setValue(res.angle)
            self.sp_angle.blockSignals(False)
        self.results = res.rows()
        self.table.set_rows(self.results)
        for n in res.notes:
            self.log(f"  note: {n}")
        mr = res.main_results()
        if "thickness" in mr:
            t, e, _ = mr["thickness"]
            extra = "".join(f", {k} {v[0]:+.2f} %" for k, v in mr.items() if k.startswith("strain"))
            self.log(f"{self.file.path.name}: {len(res.interfaces)} interface(s), film {t:.2f} ± {e:.2f} nm{extra}")
        else:
            self.log(f"{self.file.path.name}: {len(res.interfaces)} interface(s)")
        self.draw_image()
        self._draw_visible(all_=True)
        self.db.auto()

    # --------------------------------------------------------------- plots
    def _draw_visible(self, all_=False):
        w = self.tabs.currentWidget()
        if all_ or w is self.plot_prof:
            self.draw_profile()
        if all_ or w is self.plot_fft:
            self.draw_fft()

    def _extent(self):
        ny, nx = self.img.shape
        return [0, nx * self.px, ny * self.px, 0]

    def draw_image(self, *_):
        ax = self.ax_img
        ax.clear()
        if self.image is None:
            self.plot.draw()
            return
        if self.img is None:
            ax.text(0.5, 0.5, "No calibrated image (see the Spectrum tab)", ha="center", va="center",
                    transform=ax.transAxes)
            self.plot.draw()
            return
        lo, hi = np.nanpercentile(self.img, [self.sp_lo.value(), self.sp_hi.value()])
        ax.imshow(self.img, cmap=self.cb_cmap.currentText(), vmin=lo, vmax=hi, extent=self._extent(),
                  interpolation="nearest" if self.img.shape[0] < 256 else "antialiased")
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        ax.set_title(self.image.name, fontsize="medium")
        if self.chk_bar.isChecked():
            self._scale_bar(ax)
        if self.chk_marks.isChecked():
            if self.roi is not None:
                x0, x1, y0, y1 = self.roi
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="c", lw=1.2, ls="--"))
            if self.result is not None:
                self._draw_interfaces(ax)
        ext = self._extent()
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        self.plot.draw()

    def _scale_bar(self, ax):
        ny, nx = self.img.shape
        w, h = nx * self.px, ny * self.px
        L = A.scale_bar_length(w)
        x0, y0 = 0.05 * w, 0.93 * h
        ax.plot([x0, x0 + L], [y0, y0], "-", color="w", lw=4, solid_capstyle="butt")
        ax.text(x0 + L / 2, y0 - 0.025 * h, f"{L:g} nm" if L >= 1 else f"{L * 1e3:g} pm", color="w",
                ha="center", va="bottom", fontsize="medium", fontweight="bold")

    def _draw_interfaces(self, ax):
        """Interfaces as lines across the evaluated region (perpendicular to the normal)."""
        r = self.result
        ny, nx = self.img.shape
        x0, x1, y0, y1 = self.roi if self.roi is not None else (0, nx * self.px, 0, ny * self.px)
        th = np.radians(r.angle)
        n = np.array([np.cos(th), np.sin(th)])
        t = np.array([-n[1], n[0]])
        o = np.array(r.profile.origin)
        L = 2 * np.hypot(x1 - x0, y1 - y0)
        for itf in r.interfaces:
            c = o + n * itf.position         # profile positions are measured from the origin
            p0, p1 = c - t * L, c + t * L
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color="#ff4040", lw=1.2, alpha=0.9)
        # arrow: profile direction
        a0 = o + n * 0.0
        ax.annotate("", xy=tuple(a0 + n * 0.12 * (x1 - x0 + y1 - y0) / 2), xytext=tuple(a0),
                    arrowprops=dict(arrowstyle="->", color="#ffd040", lw=1.5))
        ax.set_xlim(0, nx * self.px)
        ax.set_ylim(ny * self.px, 0)

    def draw_profile(self):
        a, b = self.ax_prof, self.ax_rep
        a.clear()
        b.clear()
        r = self.result
        if r is None:
            self.plot_prof.draw()
            return
        p = r.profile
        a.plot(p.s, p.y, "-", color="0.65", lw=0.7, label="profile")
        a.plot(p.s, r.smoothed, "-", color="k", lw=1.2,
               label=f"smoothed ({r.smooth_nm:.3f} nm)" if r.smooth_nm else "profile")
        for itf in r.interfaces:
            if itf.popt is not None:          # None: set by hand
                m = (p.s >= itf.window[0]) & (p.s <= itf.window[1])
                a.plot(p.s[m], A.step_model(p.s[m], *itf.popt), "-", color="#d62728", lw=1.6)
            a.axvline(itf.position, color="#d62728", ls=":", lw=1)
        for k, L in enumerate(r.layers):
            col = LAYER_COLOURS[k % len(LAYER_COLOURS)]
            a.axvspan(L.start, L.end, color=col, alpha=0.08, lw=0)
            lab = f"{L.index}" + ("\nref" if k == r.reference else "")
            if L.bounded:
                lab += f"\n{L.thickness * r.scale_perp:.2f} nm"
            a.text((L.start + L.end) / 2, 0.98, lab, transform=a.get_xaxis_transform(), ha="center", va="top",
                   fontsize="small", color=col)
        a.set_ylabel("intensity (a.u.)")
        a.legend(loc="lower right", fontsize="small")
        a.set_title(f"profile along the normal ({r.angle:.2f}°)", fontsize="medium")
        # repeats per layer, relative to the reference
        ref = r.reference_layer
        any_ = False
        for k, L in enumerate(r.layers):
            col = LAYER_COLOURS[k % len(LAYER_COLOURS)]
            for which, mk in (("perp", "o"), ("par", "s")):
                rep = getattr(L, which)
                if not rep.ok:
                    continue
                if ref is not None and ref is not L:
                    val, err = r.ratio(L, which)
                    val, err = 100 * (val - 1), 100 * err
                elif ref is L:
                    val, err = 0.0, 0.0
                else:
                    continue
                if not np.isfinite(val):
                    continue
                b.errorbar([(L.start + L.end) / 2], [val], yerr=[err], xerr=[(L.end - L.start) / 2], fmt=mk,
                           color=col, mfc=col if which == "perp" else "white", capsize=3)
                any_ = True
        # local spacing of the planes found in the profile, averaged over two neighbouring
        # spacings (many oxides alternate two plane distances, e.g. rock-salt / perovskite blocks)
        for k, L in enumerate(r.layers):
            if L.planes is not None and len(L.planes) > 3 and ref is not None and ref.perp.ok:
                d = (L.planes[2:] - L.planes[:-2]) / 2
                mid = L.planes[1:-1]
                # planes of the layer are spaced by its repeat / harmonic: compare at the same harmonic
                base = ref.perp.period / (L.perp.harmonic if L.perp.ok else 1)
                keep = np.abs(d / base - 1) < 0.3
                if keep.sum():
                    b.plot(mid[keep], 100 * (d[keep] / base - 1), ".", ms=3,
                           color=LAYER_COLOURS[k % len(LAYER_COLOURS)], alpha=0.5)
        b.axhline(0, color="0.5", lw=0.8)
        b.set_xlabel("position along the normal (nm)")
        b.set_ylabel("repeat vs. reference (%)")
        if any_:
            b.plot([], [], "o", color="0.3", label="⊥ (layer mean)")
            b.plot([], [], "s", color="0.3", mfc="white", label="∥ (layer mean)")
            b.plot([], [], ".", color="0.3", label="⊥ local (2 plane spacings)")
            b.legend(loc="best", fontsize="small")
        self.plot_prof.draw()

    def draw_fft(self):
        ax = self.ax_fft
        ax.clear()
        if self.img is None:
            self.plot_fft.draw()
            return
        try:
            P, dk = A.power_spectrum(self.img, self.px, self.roi)
        except ValueError as exc:
            ax.text(0.5, 0.5, str(exc), ha="center", transform=ax.transAxes)
            self.plot_fft.draw()
            return
        n = P.shape[0]
        kmax = n / 2 * dk
        lo, hi = np.percentile(P, [50, 99.98])
        ax.imshow(P, cmap="inferno", vmin=lo, vmax=hi, extent=[-kmax, kmax, kmax, -kmax])
        lim = min(kmax, 1 / 0.15)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(lim, -lim)
        ax.set_xlabel("k_x (1/nm)")
        ax.set_ylabel("k_y (1/nm)")
        ax.set_title("power spectrum" + (" of the region" if self.roi else ""), fontsize="medium")
        if self.result is not None:
            th = np.radians(self.result.angle)
            for sgn in (1, -1):
                ax.plot([0, sgn * lim * np.cos(th)], [0, sgn * lim * np.sin(th)], "--", color="c", lw=0.8)
        self.plot_fft.draw()

    def draw_spectrum(self):
        ax = self.ax_spec
        ax.clear()
        im = self.image
        if im is None or im.kind not in ("spectrum", "spectrum image"):
            ax.text(0.5, 0.5, "No spectrum in this data set", ha="center", va="center", transform=ax.transAxes)
            self.plot_spec.draw()
            return
        d = np.asarray(im.data, float)
        y = d if d.ndim == 1 else d.reshape(d.shape[0], -1).sum(axis=1)
        ax_e = im.axes[0]
        ax.plot(ax_e.values(), y, "-", lw=1)
        ax.set_xlabel(f"energy ({ax_e.units})")
        ax.set_ylabel("counts" + (" (sum over the map)" if d.ndim > 1 else ""))
        ax.set_title(f"{im.name} ({im.signal})", fontsize="medium")
        self.plot_spec.draw()

    # --------------------------------------------------------------- mouse: region
    def _toolbar_idle(self):
        return not str(self.plot.toolbar.mode)

    def _press(self, ev):
        if ev.inaxes is self.ax_img and ev.button == 1 and self._toolbar_idle() and self.img is not None:
            self._drag = (ev.xdata, ev.ydata)
            self._rect = Rectangle(self._drag, 0, 0, fill=False, ec="c", lw=1.2)
            self.ax_img.add_patch(self._rect)

    def _motion(self, ev):
        if self._drag is None or ev.inaxes is not self.ax_img or self._rect is None:
            return
        x0, y0 = self._drag
        self._rect.set_bounds(min(x0, ev.xdata), min(y0, ev.ydata), abs(ev.xdata - x0), abs(ev.ydata - y0))
        self.plot.canvas.draw_idle()

    def _release(self, ev):
        if self._drag is None:
            return
        p0, self._drag = self._drag, None
        if self._rect is not None:
            self._rect.remove()
            self._rect = None
        if ev.inaxes is not self.ax_img or ev.xdata is None:
            self.draw_image()
            return
        if min(abs(ev.xdata - p0[0]), abs(ev.ydata - p0[1])) < 4 * self.px:
            self.draw_image()
            return
        self.set_roi((p0[0], ev.xdata, p0[1], ev.ydata))

    def set_roi(self, roi_nm):
        x0, x1 = sorted(roi_nm[:2])
        y0, y1 = sorted(roi_nm[2:])
        self.roi = (x0, x1, y0, y1)
        self.log(f"Region x {x0:.1f}–{x1:.1f} nm, y {y0:.1f}–{y1:.1f} nm")
        self.draw_image()
        self.runner.request(0)
        self.spectro.on_roi()

    def clear_roi(self):
        if self.roi is None:
            return
        self.roi = None
        self.draw_image()
        self.runner.request(0)
        self.spectro.on_roi()

    # --------------------------------------------------------------- export / database
    def _out_dir(self):
        d = self.file.path.parent / "output"
        d.mkdir(exist_ok=True)
        return d

    def _stem(self):
        return self.file.path.stem + (f"_{self.image.index}" if len(self.file.images) > 1 else "")

    def _meta(self, content):
        r = self.result
        meta = {"Content": content, "Evaluated": now(), "File": self.file.path.name, "Image": self.image.name,
                "Pixel size (nm)": f"{self.px:.6g}", "Normal angle (deg)": f"{r.angle:.3f}"}
        if self.roi is not None:
            meta["Region (nm)"] = "x %.2f-%.2f, y %.2f-%.2f" % self.roi
        meta.update({k: str(v) for k, v in self.image.microscope().items()})
        return meta

    def on_save_results(self):
        self.runner.wait()
        if self.result is None:
            return
        p = self._out_dir() / f"{self._stem()}_TEM_results.csv"
        df = pd.DataFrame(self.results, columns=["Quantity", "Value", "Error", "Unit", "Note"])
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        df["Error"] = pd.to_numeric(df["Error"], errors="coerce")
        write_frame(p, self._meta("TEM cross-section results"), df)
        self.log(f"Results saved: {p}")
        self.db.attach(p, "results csv")

    def on_save_profile(self):
        self.runner.wait()
        if self.result is None:
            return
        r = self.result
        p = self._out_dir() / f"{self._stem()}_TEM_profile.csv"
        cols = [("Position", "nm", "along the normal", r.profile.s), ("Intensity", "a.u.", "mean", r.profile.y),
                ("Error", "a.u.", "standard error", r.profile.sem), ("Smoothed", "a.u.", f"{r.smooth_nm:.4f} nm",
                                                                      r.smoothed)]
        write_origin(p, self._meta("TEM profile"), cols)
        self.log(f"Profile saved: {p}")
        self.db.attach(p, "profile csv")

    def on_save_figs(self):
        self.runner.wait()
        if self.img is None:
            return
        self.draw_image()
        self.draw_profile()
        self.draw_fft()
        p = self._out_dir() / f"{self._stem()}_TEM.png"
        dpi = self.export.dpi()
        save_canvas(self.plot.figure, p, dpi, size=(7, 7))
        if self.result is not None:
            save_canvas(self.plot_prof.figure, p.with_name(p.stem + "_profile.png"), dpi, size=(8, 6))
        save_canvas(self.plot_fft.figure, p.with_name(p.stem + "_fft.png"), dpi, size=(6, 6))
        self.log(f"Figures saved: {p.name} (+ _profile, _fft) in {p.parent}")
        self.db.attach(p, "figure")

    def _current_figure(self):
        w = self.tabs.currentWidget()
        return w.figure if isinstance(w, PlotWidget) or w is self.cmp else self.plot.figure

    def _spectrum_record(self, r) -> Measurement:
        """EDX / EELS of a spectrum or spectrum image: composition and the summed spectrum."""
        kind = "EDX" if self.spectro.edx is not None else "EELS"
        res = [Result(k, float(v), float(e) if np.isfinite(e) else None, u)
               for k, (v, e, u) in r.main_results().items()]
        s = r.spectrum
        curves = [Curve(f"{kind} spectrum", s.e_ev, s.y, "energy (eV)", "counts", single=True,
                        kind=f"{kind} spectrum", main=True,
                        steps=[step(f"{kind} spectrum", pixels=s.pixels, roi_nm=self.roi)])]
        st = r.settings
        if kind == "EDX":
            steps = [step("EDX quantification", elements=", ".join(f.label for f in r.elements),
                          not_quantified=", ".join(st.exclude) or None, k_factors=st.k or "all 1")]
        else:
            steps = [step("EELS quantification", edges=", ".join(x.edge.label for x in r.edges),
                          beta_mrad=st.beta_mrad, delta_eV=st.delta_ev, kappa=st.kappa or "all 1")]
        return Measurement(sample="", technique="TEM", raw_path=str(self.file.path),
                           label=f"{self.image.name} ({kind})", measured_at=file_date(self.file.path),
                           settings={"image": self.image.name, "analysis": kind, "roi": self.roi},
                           results=res, curves=curves, steps=steps)

    def db_record(self) -> Measurement:
        sp = self.spectro
        sres = sp.edx or sp.eels
        if self.image is not None and self.image.kind != "image" and sres is not None:
            return self._spectrum_record(sres)
        if self.result is None:
            raise ValueError("Load and evaluate an image first.")
        r = self.result
        res = [Result(k, float(v), float(e) if np.isfinite(e) else None, u)
               for k, (v, e, u) in r.main_results().items()]
        res.append(Result("interfaces", float(len(r.interfaces)), None, ""))
        res.append(Result("pixel size", float(self.px), None, "nm"))
        mic = self.image.microscope()
        if "Magnification" in mic:
            res.append(Result("magnification", float(mic["Magnification"]), None, ""))
        curves = [Curve("profile", r.profile.s, r.profile.y, "position along the normal (nm)",
                        "intensity (a.u.)", single=True, kind="intensity profile", main=True,
                        steps=[step("intensity profile", normal_angle_deg=r.angle,
                                    angle="automatic" if r.settings.angle is None else "manual",
                                    reversed=r.settings.reverse or None, roi_nm=self.roi)])]
        st = r.settings
        steps = [step("interfaces", smooth_nm=r.smooth_nm, min_contrast=st.min_contrast,
                      number=st.n_interfaces or "automatic", merge_amorphous=st.merge_amorphous)]
        if st.lattice:
            steps.append(step("lattice of the layers", edge_margin_nm=st.edge_nm, crystal_min=st.crystal_min,
                              reference=st.reference, ref_perp_nm=st.ref_perp_nm or None,
                              ref_par_nm=st.ref_par_nm or None))
        settings = {"image": self.image.name, "angle": r.angle, "roi": self.roi, "smooth_nm": r.smooth_nm,
                    "min_contrast": st.min_contrast, "reference": st.reference,
                    "ref_perp_nm": st.ref_perp_nm, "ref_par_nm": st.ref_par_nm,
                    "detector": mic.get("Detector", ""), "high tension kV": mic.get("High tension (kV)")}
        return Measurement(sample="", technique="TEM", raw_path=str(self.file.path), label=self.image.name,
                           measured_at=file_date(self.file.path), settings=settings, results=res, curves=curves,
                           steps=steps)
