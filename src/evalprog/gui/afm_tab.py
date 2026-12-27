"""AFM tab: topography images (Bruker NanoScope .spm, ASCII matrices)."""

from __future__ import annotations

from evalprog import errlog

import dataclasses
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QSlider, QSplitter, QTabWidget, QWidget

from evalprog.core import afm

from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import AFM_SIZE, now, save_canvas, write_frame, write_origin

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LatestRunner, LogPanel, analysis_layout, pair,
                     remember, run_async, tab_page)
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin,
                      open_files, scroll_panel, show_error, spin)

CMAPS = ["afmhot", "viridis", "gray", "cividis", "inferno", "RdBu_r"]
ROWS = ["none"] + list(afm.ROW_METHODS)
ZERO = ["median", "minimum", "mean", "none"]
CACHE_BYTES = 400e6     # corrected images kept (switching images / undoing a setting is instant)


# ------------------------------------------------------------------ background work (plain data only)
def image_stats(res: afm.Corrected, dx, dy) -> dict:
    """Quantities that depend only on the corrected image (computed once per correction)."""
    z = res.z
    st = {"rough": afm.roughness(z), "rough_masked": afm.roughness(z, res.mask) if res.mask.any() else None,
          "rough_err": afm.roughness_errors(z),
          "rough_masked_err": afm.roughness_errors(z, res.mask) if res.mask.any() else {}, "corr_len": None}
    try:
        st["corr_len"] = afm.correlation_length(z, dx)
    except Exception:
        errlog.log.info("AFM correlation length failed", exc_info=True)
    st["psd_fast"] = afm.psd_1d(z, dx, axis=1)
    st["psd_slow"] = afm.psd_1d(z, dy, axis=0)
    return st


def analyse_image(z, dx, dy, a: dict) -> dict:
    """Histogram / level fit (whole image or region) and profile staircase fit."""
    out = {"profile": None, "prof_steps": None}
    out["flat"] = None
    zv = zh = z                              # zv: profile / image view, zh: histogram
    if a.get("flat") or a.get("flat_hist"):
        # display / step-analysis aid only: the corrected image itself stays untouched
        out["flat"] = afm.flatten_terraces(z, a.get("mask"))
        if a.get("flat"):
            zv = out["flat"].z
        if a.get("flat_hist"):
            zh = out["flat"].z
    za, region = zh, False
    if a["roi"] is not None:
        sub = afm.crop(zh, dx, dy, a["roi"])
        if sub.size >= 16:
            za, region = (afm.level_terraces(sub) if a["relevel"] else sub), True
    out["region"] = region
    hist = afm.height_histogram(za, bins=a["bins"], prominence=a["prom"])
    out["hist"] = hist
    out["levelfit"] = afm.fit_levels(hist, a["ref"]) if len(hist.levels) else None
    if a["line"] is not None:
        p0, p1 = a["line"]
        s, h = afm.line_profile(zv, dx, dy, p0, p1, width=a["width"])
        out["profile"] = (s, h, p0, p1)
        try:
            edge = afm.edge_exclusion_for(s, h, a["edge"], a["ref"])
            out["prof_steps"] = afm.profile_steps(s, h, a["minstep"], edge, reference_step=a["ref"])
        except Exception as exc:
            errlog.log.info("AFM profile step fit failed", exc_info=True)
            out["prof_steps_error"] = str(exc)
    return out


class AFMTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.file = None
        self.channel = None
        self.result = None          # afm.Corrected
        self.features = None
        self.hist = None
        self.profile = None         # (s, h, p0, p1)
        self.prof_steps = None      # afm.ProfileSteps
        self.levelfit = None        # afm.LevelFit
        self.auto = None            # afm.AutoProfile
        self.roi = None             # (x0, x1, y0, y1) in nm
        self.prof_line = None       # (p0, p1) in nm: profile requested by the user
        self.stats = None           # image_stats() of self.result
        self.flat = None            # afm.FlatTerraces (display aid, never used for Sq / PSD / miscut)
        self.flat_view = False      # image & profile show the flattened data
        self.flat_hist = False      # histogram / level fit from the flattened data
        self.region = False         # histogram of a region (True) or the whole image
        self.step_lines = [None, None]   # user-drawn step edges ((x0, y0), (x1, y1)) in nm
        self.linefit = None         # afm.LineStepFit of step_lines
        self._tilt_key = None       # cache key of the last tilted image (older ones are dropped)
        self.results = []
        self._key = None            # cache key of self.result
        self._cache = OrderedDict() # (id(channel), repr(corrections)) -> [Corrected, stats or None]
        self._dirty = set()         # plots that are out of date but not visible
        self._im = None
        self._drag = None
        self._line = None
        self._blit_bg = None
        self._build()

    # --------------------------------------------------------------- layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files_grp = FileListGroup(self.on_load, self.on_remove, self.on_clear, min_height=90,
                                       hint="Bruker NanoScope .spm or ASCII matrix. The highlighted image is "
                                            "shown and evaluated.")
        self.list = self.files_grp.list
        self.list.currentRowChanged.connect(self._on_current)
        self.images: list = []         # loaded AFM files
        self.cb_channel = combo([])
        self.cb_channel.currentIndexChanged.connect(self.on_channel)
        self.lbl_file = info_label("")
        self.files_grp.group.layout().addRow("Channel", self.cb_channel)
        self.files_grp.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files_grp.group)

        self.chk_scars = QCheckBox("Remove scars (streaks along fast axis)")
        self.chk_scars.setChecked(True)
        self.sp_scar = spin(3.0, 0.5, 50, 1, 0.5, " σ")
        self.sp_scar_len = ispin(12, 1, 10000)
        self.cb_bg = combo(afm.BACKGROUNDS, "plane")
        self.cb_bow = combo(["0", "2", "3"], "2")
        self.cb_bow.setToolTip("Only for 'terraces (facet level)': 2D polynomial (piezo bow) fitted "
                               "inside the terraces with an own offset per terrace; 0 = off")
        self.cb_rows = combo(ROWS, "median")
        self.chk_mask = QCheckBox("Exclude pits/particles from fits")
        self.chk_mask.setChecked(True)
        self.sp_mask = spin(2.5, 0.5, 20, 1, 0.5, " σ")
        self.chk_outl = QCheckBox("Remove spikes")
        self.sp_outl = spin(6.0, 1, 50, 1, 0.5, " σ")
        self.cb_smooth = combo(afm.SMOOTHING)
        self.sp_smooth = spin(5.0, 0.1, 1e4, 1, 1, " nm")
        self.cb_zero = combo(ZERO, "median")
        for w in (self.chk_scars, self.chk_mask, self.chk_outl):
            w.toggled.connect(self.apply)
        for w in (self.sp_scar, self.sp_scar_len, self.sp_mask, self.sp_outl, self.sp_smooth):
            w.valueChanged.connect(self.apply)
        for w in (self.cb_bg, self.cb_bow, self.cb_rows, self.cb_zero, self.cb_smooth):
            w.currentIndexChanged.connect(self.apply)
        # evaluation runs in a background thread, debounced: typing "12" or scrolling a spin box
        # starts one evaluation with the final value, the window never freezes
        self.chk_auto = QCheckBox("Evaluate automatically after every change")
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip("Off: changes are collected and evaluated only with 'Evaluate'")
        self.btn_eval = QPushButton("Evaluate")
        self.btn_eval.clicked.connect(lambda: self.runner.request(0))
        self.lbl_state = info_label("")
        self.runner = LatestRunner(self, self._make_job, delay_ms=400, title="AFM evaluation")
        self.runner.busy.connect(self._on_busy)
        lay.addWidget(group("2  Corrections (applied in this order)", [
            self.chk_scars, ("Scar threshold / min. length", hbox(self.sp_scar, self.sp_scar_len)),
            ("Background", self.cb_bg), ("Terrace bow order", self.cb_bow),
            ("Line alignment", self.cb_rows),
            self.chk_mask, ("Mask threshold", self.sp_mask),
            self.chk_outl, ("Spike threshold", self.sp_outl),
            ("Smoothing (σ / window)", hbox(self.cb_smooth, self.sp_smooth)),
            ("Zero level", self.cb_zero),
            hbox(self.btn_eval, self.chk_auto), self.lbl_state]))
        lay.addWidget(info_label(
            "Terraces / step edges: use 'terraces (facet level)' and 'median of differences'. "
            "Rough films and particles: 'plane' or 'polynomial 2' and 'median'. "
            "Smoothing reduces noise for step heights but lowers Sq."))

        # manual tilt: rotate the image about x / y until the terraces are flat (live preview)
        self.sp_tilt = {}
        self.sl_tilt = {}
        for ax_ in "xy":
            sp = spin(0.0, -30.0, 30.0, 3, 0.005, " °")
            sl = QSlider(Qt.Horizontal)
            sl.setRange(-2000, 2000)            # ±2° in steps of 0.001°; larger angles: type into the box
            sl.setSingleStep(1)
            sl.setPageStep(50)
            sl.valueChanged.connect(lambda v, sp=sp: sp.setValue(v / 1000.0))
            sp.valueChanged.connect(lambda v, sl=sl: self._sync_slider(sl, v))
            sp.valueChanged.connect(self._tilt_changed)
            self.sp_tilt[ax_], self.sl_tilt[ax_] = sp, sl
        self.btn_tilt_reset = QPushButton("Reset tilt")
        self.btn_tilt_reset.clicked.connect(lambda: self.set_tilt(0.0, 0.0))
        self.btn_tilt_prof = QPushButton("Flatten along profile")
        self.btn_tilt_prof.setToolTip("Adds the residual slope of the staircase fit along the current profile "
                                      "line to the tilt, so that the terraces become flat along that line")
        self.btn_tilt_prof.clicked.connect(self.on_tilt_from_profile)
        lay.addWidget(group("2b  Manual tilt (rotation about x / y)", [
            ("Tilt about y-axis (slope along x)", hbox(self.sl_tilt["x"], self.sp_tilt["x"])),
            ("Tilt about x-axis (slope along y)", hbox(self.sl_tilt["y"], self.sp_tilt["y"])),
            hbox(self.btn_tilt_prof, self.btn_tilt_reset),
            info_label("Subtracts a plane from the corrected image (centre fixed, heights in nm). "
                       "Applied as the last correction, on top of the background above (use "
                       "'plane' or 'none' there), and shown live: turn the sliders until the steps "
                       "are level, or use 'Flatten along profile'. Slider ±2°, larger angles in the box.")]))

        self.cb_cmap = combo(CMAPS)
        self.sp_lo = spin(1.0, 0, 49, 1, 0.5, " %")
        self.sp_hi = spin(99.5, 51, 100, 1, 0.5, " %")
        self.chk_showmask = QCheckBox("Show excluded area")
        for w in (self.sp_lo, self.sp_hi):
            w.valueChanged.connect(self._restyle_image)     # contrast only: no re-evaluation
        self.cb_cmap.currentIndexChanged.connect(self._restyle_image)
        self.chk_showmask.toggled.connect(lambda *_: self._refresh("img"))

        self.cb_mouse = combo(["profile line", "region (rectangle)", "step line 1", "step line 2"])
        self.btn_clear_roi = QPushButton("Clear region")
        self.btn_clear_roi.clicked.connect(self.clear_roi)
        self.sp_width = ispin(3, 1, 5000)
        self.sp_width.valueChanged.connect(self._width_changed)
        self.sp_ref = spin(0.3905, 0.01, 100, 4, 0.01, " nm")
        self.sp_bins = ispin(300, 20, 5000)
        self.sp_prom = spin(5.0, 0.5, 90, 1, 1, " %")
        self.chk_relevel = QCheckBox("Re-level terraces inside region")
        self.chk_flat = QCheckBox("Flatten terraces (slope 0 on every terrace) – image && profile")
        self.chk_flat.setToolTip("Display / step-analysis aid: a plane is fitted to every terrace and its "
                                 "tilt is subtracted (terrace heights and step heights are kept). "
                                 "The corrected image, roughness, PSD and miscut stay on the original data.")
        self.chk_flat_hist = QCheckBox("Height histogram / level fit from flattened terraces")
        self.chk_flat_hist.setToolTip("Sharper level peaks if the terraces are tilted or bowed. "
                                      "Level and step values are then marked '(flattened)'.")
        self.sp_minstep = spin(0.195, 0.001, 100, 3, 0.05, " nm")
        self.btn_auto = QPushButton("Profile ⟂ steps (auto)")
        self.btn_auto.setToolTip("Line through the centre perpendicular to the step edges "
                                 "(structure tensor), width = 0.4 × terrace width")
        self.btn_auto.clicked.connect(self.on_auto_profile)
        self.sp_edge = spin(60.0, 0, 1e4, 1, 5, " nm")
        self.sp_edge.setToolTip("Width around every step edge that is left out of the staircase fit. The edges are "
                                "smeared over some 10 nm; a value that is too small makes the steps too low. For "
                                "terraces narrower than 200 nm it is reduced automatically to 0.3 × terrace "
                                "width, but not below 30 nm.")
        for w in (self.sp_ref, self.sp_bins, self.sp_prom):
            w.valueChanged.connect(self.analyse)
        self.chk_relevel.toggled.connect(self.analyse)
        self.chk_flat.toggled.connect(self.analyse)
        self.chk_flat_hist.toggled.connect(self.analyse)
        for w in (self.sp_minstep, self.sp_edge):
            w.valueChanged.connect(self._width_changed)
        lay.addWidget(group("3  Steps and terraces", [
            ("Mouse in image", hbox(self.cb_mouse, self.btn_clear_roi)),
            self.btn_auto,
            info_label("Profile line: drag across the steps (perpendicular). The profile is "
                       "averaged over 'width' pixels along the steps and fitted with a "
                       "staircase. Region: the histogram and the level fit use only the "
                       "rectangle (e.g. 2–4 clean terraces). Toolbar zoom/pan must be off."),
            ("Profile width (px, along steps)", self.sp_width),
            ("Min. step / edge exclusion", hbox(self.sp_minstep, self.sp_edge)),
            ("Reference step (unit cell)", self.sp_ref),
            ("Histogram bins", self.sp_bins), ("Level detection: prominence", self.sp_prom),
            self.chk_relevel,
            self.chk_flat, self.chk_flat_hist,
            info_label("Terrace flattening removes the real tilt and bow of the terraces (miscut "
                       "remainder, sample bending). It is a display / step-height aid only: "
                       "roughness (Sq …), PSD and miscut are always computed from the unflattened "
                       "corrected image, and flattened values are marked in the results.")]))

        self.btn_line = [QPushButton("Draw line 1"), QPushButton("Draw line 2")]
        for k, b in enumerate(self.btn_line):
            b.setToolTip("Then drag a line along a step edge in the image (toolbar zoom/pan must be off)")
            b.clicked.connect(lambda _=False, k=k: self.cb_mouse.setCurrentIndex(2 + k))
        self.btn_clear_lines = QPushButton("Clear lines")
        self.btn_clear_lines.clicked.connect(self.clear_step_lines)
        self.chk_refine = QCheckBox("Refine line position and angle")
        self.chk_refine.setChecked(True)
        self.chk_sep_tilt = QCheckBox("Own tilt for every terrace")
        self.chk_sep_tilt.setToolTip("Off: one common plane for all terraces (sample tilt), only the heights differ")
        self.btn_fit_lines = QPushButton("Fit steps from lines")
        self.btn_fit_lines.clicked.connect(self.on_fit_lines)
        self.btn_apply_line_tilt = QPushButton("Apply fitted tilt to image")
        self.btn_apply_line_tilt.clicked.connect(self.on_apply_line_tilt)
        lay.addWidget(group("3b  Step lines (two-line fit)", [
            info_label("Draw one line along each of two step edges (or one line for a single step). "
                       "The fit finds the terrace planes and the step heights; with 'refine' the "
                       "lines are also moved and rotated onto the real edges."),
            hbox(self.btn_line[0], self.btn_line[1], self.btn_clear_lines),
            self.chk_refine, self.chk_sep_tilt,
            hbox(self.btn_fit_lines, self.btn_apply_line_tilt)]))

        self.cb_kind = combo(["pits", "islands"])
        self.sp_thr = spin(1.0, 0.001, 1e4, 3, 0.1, " nm")
        self.sp_minpx = ispin(4, 1, 100000)
        self.sp_win = spin(250.0, 0, 1e6, 0, 50, " nm")
        self.sp_win.setSpecialValueText("global median")
        self.btn_feat = QPushButton("Find pits / islands")
        self.btn_feat.clicked.connect(self.on_features)
        lay.addWidget(group("4  Pits / islands (relative to local level)", [
            ("Type", self.cb_kind), ("Threshold", self.sp_thr), ("Min. size (px)", self.sp_minpx),
            ("Local reference window", self.sp_win), self.btn_feat]))

        self.btn_save_z = QPushButton("Save corrected image (.txt, Gwyddion)")
        self.btn_save_z.clicked.connect(self.on_save_image)
        self.btn_save_res = QPushButton("Save results (.csv)")
        self.btn_save_res.clicked.connect(self.on_save_results)
        self.btn_save_prof = QPushButton("Save profile (.csv)")
        self.btn_save_prof.clicked.connect(self.on_save_profile)
        self.btn_save_fig = QPushButton("Save figures (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_figs)
        self.export = ExportGroup(lambda: self._out_dir() if self.file is not None else None,
                                  [self.btn_save_z, self.btn_save_prof, self.btn_save_res, self.btn_save_fig])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("AFM", self.db_record, self, figure=self._current_figure,
                           labbook_figures=self._labbook_figures)
        lay.addWidget(self.db.group)
        self.lbl_log = info_label("")      # corrections log (also in the log below)

        self.tabs = QTabWidget()
        self.plot = PlotWidget(figsize=(8, 9))
        self.plot.figure.evalprog_export_size = AFM_SIZE
        gs = self.plot.figure.add_gridspec(2, 1, height_ratios=[3, 1])
        self.ax_img = self.plot.figure.add_subplot(gs[0])
        self.ax_prof = self.plot.figure.add_subplot(gs[1])
        self.cbar = None
        self.plot.canvas.mpl_connect("button_press_event", self._press)
        self.plot.canvas.mpl_connect("motion_notify_event", self._motion)
        self.plot.canvas.mpl_connect("button_release_event", self._release)
        self._tab_img = self.tabs.addTab(tab_page([hbox("Colour map", self.cb_cmap, "Contrast (percentiles)", self.sp_lo,
                                        self.sp_hi, self.chk_showmask)], self.plot), "Image && profile")
        self.plot_hist = PlotWidget()
        self.ax_hist = self.plot_hist.figure.add_subplot(111)
        self._tab_hist = self.tabs.addTab(self.plot_hist, "Histogram")
        self.plot_psd = PlotWidget()
        self.ax_psd = self.plot_psd.figure.add_subplot(111)
        self._tab_psd = self.tabs.addTab(self.plot_psd, "PSD")
        self.feat_table = ResultsTable(["#", "x (nm)", "y (nm)", "Area (nm²)", "d_eq (nm)",
                                        "Depth/height (nm)", "Volume (nm³)"],
                                       formats=[None, ".0f", ".0f", ".0f", ".1f", ".3f", ".0f"])
        self.tabs.addTab(self.feat_table, "Pits / islands")
        self.cb_c_what = combo(["Height histogram", "PSD fast axis", "PSD slow axis"])
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi, params={},
                                   legend_fields={"file": "file", "channel": "channel"},
                                   default_param="idx", name="afm_comparison", legend_checked=("file",),
                                   data_page=pair([("Show", self.cb_c_what)],
                                                  [("", info_label("Height channel of every image, with the "
                                                                   "corrections set in 2."))]))
        self.cb_c_what.currentIndexChanged.connect(self.cmp.replot)
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(self._on_tab)

        top = QSplitter(Qt.Vertical)
        top.addWidget(self.tabs)
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit", "Note"])
        top.addWidget(self.table)
        top.setSizes([700, 220])
        analysis_layout(self, panel, top, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.images[r].path, None) if r < len(self.images) else None)
        remember("afm", {"bg": self.cb_bg, "rows": self.cb_rows, "zero": self.cb_zero, "cmap": self.cb_cmap,
                         "ref": self.sp_ref})

    # --------------------------------------------------------------- comparison
    def _cmp_items(self):
        self.cmp.set_items([(id(f), Path(f.path).name) for f in self.images])

    def _corrected(self, ch, corr):
        """Corrected image from the cache (computed and stored if missing)."""
        key = (id(ch), repr(corr))
        hit = self._cache.get(key)
        if hit is None:
            hit = [afm.correct(ch.data, corr, ch.dx, ch.dy), None]
            self._store(key, hit)
        return hit[0]

    def _store(self, key, entry):
        self._cache[key] = entry
        self._cache.move_to_end(key)
        size = lambda e: e[0].z.nbytes + e[0].mask.nbytes + e[0].scars.nbytes + e[0].outliers.nbytes
        while len(self._cache) > 1 and sum(size(e) for e in self._cache.values()) > CACHE_BYTES:
            self._cache.popitem(last=False)

    def _cmp_file(self, key):
        f = next((f for f in self.images if id(f) == key), None)
        return (f.path, None) if f is not None else None

    @staticmethod
    def _corr_steps(c) -> list:
        """The corrections of group 2 as analysis steps, in the order they are applied."""
        out = []
        if c.scars:
            out.append(step("scar removal", threshold=c.scar_threshold, max_length=c.scar_length))
        if c.background != "none":
            out.append(step("background", method=c.background,
                            bow_order=c.terrace_bow if c.background.startswith("terraces") else None))
        if c.rows != "none":
            out.append(step("row alignment", method=c.rows))
        if c.mask_features and (c.background != "none" or c.rows != "none"):
            out.append(step("features excluded from the fits", sigma=c.mask_sigma))
        if c.outliers:
            out.append(step("outlier removal", sigma=c.outlier_sigma))
        if c.smooth != "none":
            out.append(step("smoothing", method=c.smooth, size_nm=c.smooth_nm))
        if c.tilt_x_deg or c.tilt_y_deg:
            out.append(step("manual tilt", x_deg=c.tilt_x_deg, y_deg=c.tilt_y_deg))
        out.append(step("height zero", at=c.zero))
        return out

    def _cmp_curves(self, keys, param, right_sig):
        """Histogram or PSD of the height channel of several images (corrections of group 2)."""
        what = self.cb_c_what.currentText()
        corr = self.corrections()
        curves, unit, path = [], "nm", None
        for f in self.images:
            if id(f) not in keys:
                continue
            ch = f.height_channel()
            z = self._corrected(ch, corr).z
            unit, path = ch.unit, path or f.path
            if what == "Height histogram":
                h = afm.height_histogram(z, bins=self.sp_bins.value(), prominence=self.sp_prom.value() / 100)
                x, y = h.centers, h.counts / max(h.counts.max(), 1)
            else:
                axis = 1 if "fast" in what else 0
                fx, y = afm.psd_1d(z, ch.dx if axis else ch.dy, axis=axis)
                x = fx * 1e3
            name = Path(f.path).name
            curves.append({"x": np.asarray(x, float), "y": np.asarray(y, float), "p": None, "err": None,
                           "fit": None, "parts": {"file": name, "channel": ch.label}, "name": name,
                           "steps": self._corr_steps(corr)})
        if not curves:
            raise ValueError("No image marked.")
        if what == "Height histogram":
            return {"curves": curves, "xlabel": f"height ({unit})", "ylabel": "counts (normalised)",
                    "path": path, "columns": ("height", unit, "counts", "norm.")}
        return {"curves": curves, "xlabel": "spatial frequency (µm⁻¹)", "ylabel": f"PSD ({unit}² nm)",
                "xlog": True, "ylog": True, "path": path,
                "columns": ("f", "1/um", "PSD", f"{unit}^2 nm")}

    def _labbook_figures(self) -> list:
        """Figures of one lab book row: the image with the profile (or the drawn step lines), and the
        height histogram if a step height was fitted to it. The histogram or PSD is also sent if
        its tab is open, the comparison alone."""
        if self.result is None or self.tabs.currentWidget() is self.cmp:
            return [self._current_figure()]
        self.flush_plots()
        idx = self.tabs.currentIndex()
        figs = [self.plot.figure]
        if idx == self._tab_hist or (self.levelfit is not None and self.levelfit.ladder):
            figs.append(self.plot_hist.figure)
        if idx == self._tab_psd:
            figs.append(self.plot_psd.figure)
        return figs

    def _current_figure(self):
        w = self.tabs.currentWidget()
        plots = [w] if isinstance(w, PlotWidget) else w.findChildren(PlotWidget)
        return plots[0].figure if plots else self.plot.figure

    # --------------------------------------------------------------- data
    def on_load(self):
        paths = open_files(self, "Open AFM images",
                           "AFM (*.spm *.0* *.txt *.asc *.dat);;All files (*)", multi=True, key="afm_dir")
        for p in paths:
            self.load(p)

    def load(self, path):
        try:
            f = afm.load_afm(path)
        except Exception as exc:
            self.log(f"  ✗ {Path(path).name}: {exc}")
            show_error(self, "Load AFM image", exc, path=path)
            return
        self.images.append(f)
        self.files_grp.add_item(Path(path).name)
        self._cmp_items()
        self.log(f"Loaded {Path(path).name}: {len(f.channels)} channel(s)")
        n = len(self.images) - 1
        if self.list.currentRow() == n:
            self._on_current(n)
        else:
            self.list.setCurrentRow(n)

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.images):
                del self.images[r]
                self.files_grp.take(r)
        self._cmp_items()
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.images.clear()
        self.files_grp.clear()
        self._cmp_items()
        self._on_current(-1)

    def _on_current(self, row):
        self.prof_line = self.profile = self.prof_steps = self.roi = self.auto = None
        self.step_lines, self.linefit = [None, None], None
        if not (0 <= row < len(self.images)):
            self.file = self.channel = self.result = self.features = self.stats = self.hist = None
            self.levelfit = self._key = self._im = None
            self.cb_channel.blockSignals(True)
            self.cb_channel.clear()
            self.cb_channel.blockSignals(False)
            self.lbl_file.setText("")
            self.lbl_state.setText("")
            self.table.set_rows([])
            for ax in (self.ax_img, self.ax_prof, self.ax_hist, self.ax_psd):
                ax.clear()
            for pw in (self.plot, self.plot_hist, self.plot_psd):
                pw.draw()
            return
        self.file = self.images[row]
        path = self.file.path
        self.cb_channel.blockSignals(True)
        self.cb_channel.clear()
        self.cb_channel.addItems([f"{i + 1}: {c.label} [{c.unit}]" for i, c in enumerate(self.file.channels)])
        h = self.file.height_channel()
        self.cb_channel.setCurrentIndex(self.file.channels.index(h))
        self.cb_channel.blockSignals(False)
        hdr = self.file.header
        info = ", ".join(f"{k}: {v}" for k, v in hdr.items() if k in ("Date", "Microscope", "Scan Rate"))
        self.lbl_file.setText(f"{Path(path).name}\n{info}")
        self.db.set_source(path)
        self.on_channel()

    def on_channel(self, *_):
        if self.file is None or self.cb_channel.currentIndex() < 0:
            return
        self.channel = self.file.channels[self.cb_channel.currentIndex()]
        self.features = None
        self.runner.request(0)          # a new image is always evaluated, also in manual mode

    def corrections(self) -> afm.Corrections:
        return afm.Corrections(
            scars=self.chk_scars.isChecked(), scar_threshold=self.sp_scar.value(),
            scar_length=self.sp_scar_len.value(), background=self.cb_bg.currentText(),
            rows=self.cb_rows.currentText(), mask_features=self.chk_mask.isChecked(),
            mask_sigma=self.sp_mask.value(), outliers=self.chk_outl.isChecked(),
            outlier_sigma=self.sp_outl.value(), smooth=self.cb_smooth.currentText(),
            smooth_nm=self.sp_smooth.value(), zero=self.cb_zero.currentText(),
            terrace_bow=int(self.cb_bow.currentText()),
            tilt_x_deg=self.sp_tilt["x"].value(), tilt_y_deg=self.sp_tilt["y"].value())

    # --------------------------------------------------------------- manual tilt
    @staticmethod
    def _sync_slider(sl, v):
        sl.blockSignals(True)
        sl.setValue(int(round(max(-2.0, min(2.0, v)) * 1000)))
        sl.blockSignals(False)

    def _tilt_changed(self, *_):
        if self.channel is not None:
            self._changed(120)             # short delay: live preview while a slider is moved

    def set_tilt(self, tx_deg, ty_deg):
        for ax_, v in (("x", tx_deg), ("y", ty_deg)):
            self.sp_tilt[ax_].blockSignals(True)
            self.sp_tilt[ax_].setValue(v)
            self.sp_tilt[ax_].blockSignals(False)
            self._sync_slider(self.sl_tilt[ax_], v)
        if self.channel is not None:
            self.runner.request(0)

    def _add_tilt(self, gx, gy):
        """Add the gradient (gx, gy) (height per nm) of the image to the tilt that removes it."""
        t = [np.tan(np.radians(self.sp_tilt[a].value())) + g for a, g in (("x", gx), ("y", gy))]
        self.set_tilt(float(np.degrees(np.arctan(t[0]))), float(np.degrees(np.arctan(t[1]))))

    def on_tilt_from_profile(self):
        if self.profile is None or self.prof_steps is None:
            self.log("Tilt along profile: draw a profile line across the steps first.")
            return
        if self.channel.unit != "nm":
            self.log("Tilt along profile: only for height channels in nm.")
            return
        if self.flat_view:
            self.log("Tilt along profile: switch off 'Flatten terraces' (the profile must come from the corrected image).")
            return
        p0, p1 = self.profile[2], self.profile[3]
        L = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L <= 0:
            return
        sl = self.prof_steps.slope                   # height per nm along the profile
        self._add_tilt(sl * (p1[0] - p0[0]) / L, sl * (p1[1] - p0[1]) / L)
        self.log(f"Tilt: residual profile slope {sl * 1e3:.3g} nm/µm removed.")

    # --------------------------------------------------------------- evaluation (background)
    def _changed(self, delay=None):
        """A setting changed: evaluate (debounced) or, in manual mode, only flag it."""
        if self.channel is None:
            return
        if self.chk_auto.isChecked():
            self.runner.request(delay)
        else:
            self.lbl_state.setText("Settings changed – press 'Evaluate'.")

    def apply(self, *_):
        """Corrections changed (the expensive part: debounced)."""
        self._changed()

    def analyse(self, *_):
        """Only histogram / profile settings changed (fast: shorter delay)."""
        self._changed(150)

    def _on_busy(self, busy):
        if busy:
            self.lbl_state.setText("Evaluating …")
        elif self.lbl_state.text().startswith("Evaluating"):
            self.lbl_state.setText("")

    def wait(self, timeout=60.0):
        """Block (processing events) until the evaluation is up to date."""
        return self.runner.wait(timeout)

    def _make_job(self):
        """Runs in the GUI thread: snapshot of all settings, then the work in the background."""
        if self.channel is None:
            return None
        ch, corr = self.channel, self.corrections()
        key = (id(ch), repr(corr))
        hit = self._cache.get(key)
        res0, st0 = (hit if hit is not None else (None, None))
        tilted = bool(corr.tilt_x_deg or corr.tilt_y_deg)
        base_corr = dataclasses.replace(corr, tilt_x_deg=0.0, tilt_y_deg=0.0)
        bkey = (id(ch), repr(base_corr))
        base_hit = self._cache.get(bkey) if (tilted and res0 is None) else None
        if base_hit is not None:
            self._cache.move_to_end(bkey)
        data, dx, dy = ch.data, ch.dx, ch.dy
        a = {"roi": self.roi, "relevel": self.chk_relevel.isChecked(), "bins": self.sp_bins.value(),
             "prom": self.sp_prom.value() / 100, "ref": self.sp_ref.value(), "line": self.prof_line,
             "width": self.sp_width.value(), "minstep": self.sp_minstep.value(), "edge": self.sp_edge.value(),
             "flat": self.chk_flat.isChecked(), "flat_hist": self.chk_flat_hist.isChecked()}

        def evaluate():                      # background thread: no widget access
            extra = None
            if res0 is not None:
                res = res0
            elif tilted:                     # only a plane to subtract: keep the untilted image
                base = base_hit[0] if base_hit is not None else afm.correct(data, base_corr, dx, dy)
                if base_hit is None:
                    extra = (bkey, base)
                res = afm.retilt(base, corr, dx, dy)
            else:
                res = afm.correct(data, corr, dx, dy)
            a["mask"] = res.mask if res.mask.any() else None
            st = st0 if st0 is not None else image_stats(res, dx, dy)
            return key, res, st, analyse_image(res.z, dx, dy, a), res0 is None, extra, tilted

        return evaluate, self._evaluated

    def _evaluated(self, out):
        key, res, st, an, fresh, extra, tilted = out
        if self.channel is None or key[0] != id(self.channel):
            return                           # image closed meanwhile
        if extra is not None:
            self._store(extra[0], [extra[1], None])
        self._store(key, [res, st])
        if tilted:                           # every slider position would otherwise stay in the cache
            if self._tilt_key is not None and self._tilt_key != key:
                self._cache.pop(self._tilt_key, None)
            self._tilt_key = key
        if key != self._key:
            self.features = None             # pits / islands belong to the old image
            self.linefit = None              # the step-line fit belongs to the old image
            if (fresh and not tilted) or self._key is None or key[0] != self._key[0]:
                self.log(f"Corrections {self.file.path.name} / {self.channel.label}: " + "; ".join(res.log))
        self._key, self.result, self.stats = key, res, st
        self.lbl_log.setText("\n".join(res.log))
        self.hist, self.levelfit, self.region = an["hist"], an["levelfit"], an["region"]
        self.flat = an["flat"]
        self.flat_view = self.flat is not None and self.chk_flat.isChecked()
        self.flat_hist = self.flat is not None and self.chk_flat_hist.isChecked()
        self.profile, self.prof_steps = an["profile"], an["prof_steps"]
        if an.get("prof_steps_error"):
            self.log(f"  ✗ step fit along the profile failed: {an['prof_steps_error']}")
        self._show()

    def _show(self):
        """Results table + plots from the evaluated state (no calculation)."""
        self.results = self._rows()
        self.table.set_rows(self.results)
        self.redraw()
        self.db.auto()

    def _rows(self):
        ch, u, st = self.channel, self.channel.unit, self.stats
        rows = []
        r, rm = st["rough"], st["rough_masked"]
        for k, note in (("Sq", "RMS roughness; error: scatter over 4 × 4 parts of the image"), ("Sa", "mean abs. deviation"), ("Sz", "peak to valley"),
                        ("Ssk", "skewness (<0: pits dominate)"), ("Sku", "kurtosis (3 = Gaussian)")):
            rows.append((k, r[k], st["rough_err"].get(k, ""), "" if k in ("Ssk", "Sku") else u, note))
        if rm is not None:
            rows.append(("Sq (without excluded features)", rm["Sq"], st["rough_masked_err"].get("Sq", ""), u, "terrace / matrix roughness"))
        if st["corr_len"] is not None:
            rows.append(("Correlation length (fast axis)", st["corr_len"], "", "nm", "ACF = 1/e"))
        ref = self.sp_ref.value()
        where = "region" if self.region else "whole image"
        fl = self.flat
        if fl is not None:
            tilt = ""
            if u == "nm" and fl.n_terraces:
                t = np.degrees(np.arctan(fl.tilt_rms / min(ch.dx, ch.dy)))
                tilt = f"; rms tilt removed {t:.4f}°"
            rows.append(("Terrace flattening (display aid)", fl.n_terraces, "", "",
                         f"terraces fitted; {fl.n_skipped} too small/narrow, left unchanged{tilt}. "
                         "Sq, PSD, miscut: unflattened data"))
        if self.flat_hist:
            where += ", flattened terraces"
        lf = self.levelfit
        if lf is not None:
            for i, (c, e, w) in enumerate(zip(lf.centers, lf.errors, lf.widths)):
                rows.append((f"Level {i + 1}", c, e, u, f"{where}, Gaussian fit, σ = {w:.3f} {u}"))
            for i, (st_, e) in enumerate(zip(lf.steps, lf.step_errors)):
                rows.append((f"Step {i + 1}→{i + 2} (histogram)", st_, e, u, f"= {st_ / ref:.2f} × reference"))
            if lf.ladder:
                d, e = lf.ladder["step"], lf.ladder["error"]
                rows.append(("Step height, all levels (histogram)", d, e, u,
                             f"= {d / ref:.3f} × reference; linear fit L = L0 + n·d"))
        elif self.hist is not None:
            for i, lv in enumerate(self.hist.levels):
                rows.append((f"Level {i + 1}", lv, "", u, where))
        if self.profile is not None:
            s_, h_ = self.profile[0], self.profile[1]
            rows.append(("Profile length", s_[-1], "", "nm", f"width {self.sp_width.value()} px"))
            if self.auto is not None and self.auto.p0 == self.profile[2]:
                sd = self.auto.steps
                rows.append(("Step normal (auto)", sd.angle_deg, "", "deg",
                             f"coherence {sd.coherence:.2f}; 0° = +x, 90° = down"))
                if sd.terrace_nm <= max(self.channel.width_nm, self.channel.height_nm):
                    # wider than the image: the levelling has removed the slope, the value means nothing
                    rows.append(("Terrace width (mean slope)", sd.terrace_nm, "", "nm",
                                 f"reference step / mean slope; miscut {sd.miscut_deg:.3f}°"))
            ps = self.prof_steps
            fl_note = " (flattened)" if self.flat_view else ""
            if ps is not None and len(ps.heights):
                for k, (e_, hgt, err) in enumerate(zip(ps.edges, ps.heights, ps.errors)):
                    skipped = "" if ps.counted[k] else ", not counted"
                    rows.append((f"Profile step {k + 1} at {e_:.0f} nm", hgt, err, u,
                                 f"= {hgt / ref:.2f} × reference" + skipped + fl_note))
                hs = np.abs(ps.heights[ps.counted])
                n = len(hs)
                if n:
                    sem = hs.std(ddof=1) / np.sqrt(n) if n > 1 else float(ps.errors[ps.counted][0])
                    rows.append(("Mean |step| (profile)", hs.mean(), sem, u,
                                 f"{n} of {len(ps.heights)} edges (main direction, at least half the reference; "
                                 f"no independent check of it), ± = std/√N; = {hs.mean() / ref:.3f} × reference" + fl_note))
                if len(ps.terraces):
                    tw = ps.terraces.mean()
                    tw_e = ps.terraces.std(ddof=1) / np.sqrt(len(ps.terraces)) if len(ps.terraces) > 1 else np.nan
                    rows.append(("Mean terrace width (profile)", tw, tw_e, "nm", "profile ⟂ steps"))
                    if u == "nm":
                        ang = np.degrees(np.arctan(hs.mean() / tw))
                        rows.append(("Miscut angle", ang, "", "deg", "atan(step / terrace width)"))
                rows.append(("Profile fit: residual RMS", ps.residual_rms, "", u,
                             f"residual slope {ps.slope * 1e3:.3g} {u}/µm" + fl_note))
            else:
                rows.append(("Profile peak-to-valley", float(np.ptp(h_)), "", u, "no steps found"))
        lf2 = self.linefit
        if lf2 is not None:
            for k, (hgt, err) in enumerate(zip(lf2.heights, lf2.errors)):
                rows.append((f"Line step {k + 1} (line fit)", hgt, err, u,
                             f"= {hgt / ref:.2f} × reference; line moved {lf2.shifts_nm[k]:+.1f} nm, "
                             f"rotated {lf2.rotations_deg[k]:+.2f}°"))
            if len(lf2.heights) > 1:
                hs = np.abs(lf2.heights)
                rows.append(("Mean |step| (line fit)", hs.mean(), hs.std(ddof=1) / np.sqrt(len(hs)), u,
                             f"{len(hs)} steps, ± = std/√N; = {hs.mean() / ref:.3f} × reference"))
            if u == "nm":
                rows.append(("Line fit: terrace tilt x", lf2.tilt_deg[0], "", "deg",
                             "mean plane" + ("s (own tilt per terrace)" if lf2.separate_tilt else "")))
                rows.append(("Line fit: terrace tilt y", lf2.tilt_deg[1], "", "deg", ""))
            rows.append(("Line fit: residual RMS", lf2.rms, "", u,
                         f"edge width σ {lf2.sigma_nm:.1f} nm, {lf2.n_points} px; ± are statistical only"))
        if self.features is not None:
            s = self.features.summary
            k = self.features.kind
            rows.append((f"{k}: count", s["count"], "", "", f"threshold {self.features.threshold:g} {u}"))
            rows.append((f"{k}: density", s["density_um2"], "", "µm⁻²", ""))
            rows.append((f"{k}: area fraction", 100 * s["area_fraction"], "", "%", ""))
            if "mean_d_eq_nm" in s:
                rows.append((f"{k}: mean diameter", s["mean_d_eq_nm"], "", "nm", "equivalent disc"))
                rows.append((f"{k}: mean depth/height", s["mean_extreme_nm"], "", u, "vs. reference level"))
                rows.append((f"{k}: max depth/height", s["max_extreme_nm"], "", u, ""))
        return rows

    def on_features(self):
        if self.result is None:
            return
        z, dx, dy = self.result.z, self.channel.dx, self.channel.dy
        key = self._key
        args = (self.sp_thr.value(), self.cb_kind.currentText())
        kw = {"min_pixels": self.sp_minpx.value(), "window_nm": self.sp_win.value()}

        def find_features():                 # no widget access in the background thread
            return afm.find_features(z, dx, dy, *args, **kw)

        def done(feat):
            if key != self._key:
                return                       # image / corrections changed meanwhile
            self.features = feat
            self.feat_table.set_rows([(r["#"], r["x_nm"], r["y_nm"], r["area_nm2"], r["d_eq_nm"],
                                       r["extreme_nm"], r["volume_nm3"]) for r in feat.table])
            self._show()

        run_async(self, find_features, done, buttons=[self.btn_feat])

    # --------------------------------------------------------------- mouse: profile / region
    def _toolbar_idle(self):
        return not str(self.plot.toolbar.mode)

    def _region_mode(self):
        return self.cb_mouse.currentIndex() == 1

    def _press(self, ev):
        if ev.inaxes is self.ax_img and ev.button == 1 and self._toolbar_idle() and self.result is not None:
            self._drag = (ev.xdata, ev.ydata)
            # rubber band with blitting: only the line is redrawn while dragging, not the image
            (self._line,) = self.ax_img.plot([], [], "c-", lw=1.5, animated=True)
            try:
                self._blit_bg = self.plot.canvas.copy_from_bbox(self.ax_img.bbox)
            except Exception:
                self._blit_bg = None

    def _motion(self, ev):
        if self._drag is None or ev.inaxes is not self.ax_img or self._line is None:
            return
        x0, y0 = self._drag
        x1, y1 = ev.xdata, ev.ydata
        xs, ys = ([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]) if self._region_mode() else ([x0, x1], [y0, y1])
        self._line.set_data(xs, ys)
        canvas = self.plot.canvas
        if self._blit_bg is not None:
            canvas.restore_region(self._blit_bg)
            self.ax_img.draw_artist(self._line)
            canvas.blit(self.ax_img.bbox)
        else:
            self._line.set_animated(False)
            self.plot.draw()

    def _end_drag(self):
        if self._line is not None:
            try:
                self._line.remove()
            except (ValueError, NotImplementedError):
                pass
        self._line = self._blit_bg = None

    def _release(self, ev):
        if self._drag is None:
            return
        p0 = self._drag
        self._drag = None
        self._end_drag()
        if ev.inaxes is not self.ax_img or ev.xdata is None:
            self.plot.draw()
            return
        p1 = (ev.xdata, ev.ydata)
        if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-3 * self.channel.width_nm / 1e3:
            self.plot.draw()
            return
        # axes are in µm
        mode = self.cb_mouse.currentIndex()
        if mode >= 2:
            self.set_step_line(mode - 2, (p0[0] * 1e3, p0[1] * 1e3), (p1[0] * 1e3, p1[1] * 1e3))
        elif self._region_mode():
            self.set_roi((p0[0] * 1e3, p1[0] * 1e3, p0[1] * 1e3, p1[1] * 1e3))
        else:
            self.set_profile((p0[0] * 1e3, p0[1] * 1e3), (p1[0] * 1e3, p1[1] * 1e3))

    def set_roi(self, roi_nm):
        x0, x1 = sorted(roi_nm[:2])
        y0, y1 = sorted(roi_nm[2:])
        self.roi = (x0, x1, y0, y1)
        self.runner.request(0)              # explicit user action: always evaluated

    def clear_roi(self):
        self.roi = None
        self.runner.request(0)

    def on_auto_profile(self):
        if self.result is None:
            return
        z, dx, dy = self.result.z, self.channel.dx, self.channel.dy

        def auto_profile():                  # background thread
            return afm.auto_profile(z, dx, dy)

        def done(ap):
            self.auto = ap
            self.sp_width.blockSignals(True)
            self.sp_width.setValue(ap.width_px)
            self.sp_width.blockSignals(False)
            self.set_profile(ap.p0, ap.p1)

        run_async(self, auto_profile, done, buttons=[self.btn_auto])

    # --------------------------------------------------------------- step lines
    def set_step_line(self, k, p0_nm, p1_nm):
        self.step_lines[k] = (tuple(p0_nm), tuple(p1_nm))
        self.linefit = None
        self.redraw()
        self._show_rows()

    def clear_step_lines(self):
        self.step_lines, self.linefit = [None, None], None
        if self.result is not None:
            self.redraw()
            self._show_rows()

    def _show_rows(self):
        if self.result is not None:
            self.results = self._rows()
            self.table.set_rows(self.results)

    def on_fit_lines(self):
        lines = [ln for ln in self.step_lines if ln is not None]
        if self.result is None:
            return
        if not lines:
            self.log("Step lines: press 'Draw line 1' and drag a line along a step edge in the image.")
            return
        z, dx, dy = self.result.z, self.channel.dx, self.channel.dy
        mask = self.result.mask if self.result.mask.any() else None
        refine, sep, key = self.chk_refine.isChecked(), self.chk_sep_tilt.isChecked(), self._key

        def fit_step_lines():                # background thread: plain data only
            return afm.fit_step_lines(z, dx, dy, lines, mask, refine=refine, separate_tilt=sep)

        def done(fit):
            if key != self._key:
                return                       # image / corrections changed meanwhile
            self.linefit = fit
            self.log("Step lines: " + ", ".join(f"{h:.3f} ± {e:.3f} {self.channel.unit}"
                                                for h, e in zip(fit.heights, fit.errors))
                     + f"; residual rms {fit.rms:.3f}")
            self.redraw()
            self._show_rows()

        run_async(self, fit_step_lines, done, buttons=[self.btn_fit_lines])

    def on_apply_line_tilt(self):
        fit = self.linefit
        if fit is None:
            self.log("Step lines: run 'Fit steps from lines' first.")
            return
        if self.channel.unit != "nm":
            self.log("Step lines: tilt can only be applied to height channels in nm.")
            return
        gx, gy = (np.tan(np.radians(a)) for a in fit.tilt_deg)
        self.step_lines = (list(fit.lines) + [None, None])[:2]      # keep the refined lines
        self._add_tilt(gx, gy)               # re-evaluates; the fit belongs to the old image and is dropped
        self.log(f"Tilt: terrace plane x {fit.tilt_deg[0]:+.4f}°, y {fit.tilt_deg[1]:+.4f}° added.")

    def set_profile(self, p0_nm, p1_nm):
        self.prof_line = (tuple(p0_nm), tuple(p1_nm))
        self.runner.request(0)

    def _width_changed(self, *_):
        if self.prof_line is not None:
            self._changed(150)

    # --------------------------------------------------------------- drawing
    def _on_tab(self, idx):
        for name, i in (("img", self._tab_img), ("hist", self._tab_hist), ("psd", self._tab_psd)):
            if i == idx and name in self._dirty:
                self._refresh(name)

    def _refresh(self, name, force=False):
        """Redraw one plot – only if it is visible (or ``force``); otherwise it is marked and
        drawn when its sub-tab is opened."""
        if self.result is None:
            return
        idx = {"img": self._tab_img, "hist": self._tab_hist, "psd": self._tab_psd}[name]
        if not force and self.tabs.currentIndex() != idx:
            self._dirty.add(name)
            return
        self._dirty.discard(name)
        {"img": self._draw_image, "hist": self._draw_hist, "psd": self._draw_psd}[name]()

    def redraw(self, *_):
        for name in ("img", "hist", "psd"):
            self._refresh(name)

    def flush_plots(self):
        """Bring every plot up to date (before saving figures)."""
        self.runner.wait()
        for name in list(self._dirty):
            self._refresh(name, force=True)

    def _view_z(self):
        """Image shown: the flattened terraces (display aid) or the corrected image."""
        return self.flat.z if self.flat_view and self.flat is not None else self.result.z

    def _clim(self):
        return np.nanpercentile(self._view_z(), [self.sp_lo.value(), self.sp_hi.value()])

    def _restyle_image(self, *_):
        """Colour map / contrast: only the colour scaling of the existing image changes."""
        if self.result is None or self._im is None:
            return self._refresh("img")
        lo, hi = self._clim()
        self._im.set_clim(lo, hi)
        self._im.set_cmap(self.cb_cmap.currentText())
        if self.cbar is not None:
            self.cbar.update_normal(self._im)
        self.plot.draw()

    def _draw_image(self):
        ch, z = self.channel, self._view_z()
        fig = self.plot.figure
        self.ax_img.clear()
        self._line = None
        lo, hi = self._clim()
        ext = (0, ch.width_nm / 1e3, ch.height_nm / 1e3, 0)
        im = self.ax_img.imshow(z, cmap=self.cb_cmap.currentText(), vmin=lo, vmax=hi, extent=ext,
                                interpolation="nearest")
        self._im = im
        if self.cbar is None:
            self.cbar = fig.colorbar(im, ax=self.ax_img, shrink=0.9)
        else:
            self.cbar.update_normal(im)
        self.cbar.set_label(f"{ch.name} ({ch.unit})" + (" – terraces flattened" if self.flat_view else ""))
        if self.chk_showmask.isChecked() and self.result.mask.any():
            ov = np.ma.masked_where(~self.result.mask, np.ones_like(z))
            self.ax_img.imshow(ov, cmap="cool", alpha=0.35, extent=ext, interpolation="nearest")
        if self.features is not None and self.features.table:
            self.ax_img.contour(self.features.labels > 0, levels=[0.5], colors="c", linewidths=0.6,
                                extent=ext, origin="upper")
        self.ax_img.set_xlabel("x (µm)")
        self.ax_img.set_ylabel("y (µm)")
        self.ax_img.set_title(f"{self.file.path.stem}\n{ch.label}"
                              + ("\nTERRACES FLATTENED (display aid, not for roughness / miscut)"
                                 if self.flat_view else ""), fontsize=8)
        self.ax_prof.clear()
        fit = self.linefit
        for k, ln in enumerate(self.step_lines):
            if ln is not None:
                col = ("yellow", "orange")[k]
                self.ax_img.plot([ln[0][0] / 1e3, ln[1][0] / 1e3], [ln[0][1] / 1e3, ln[1][1] / 1e3],
                                 "--" if fit is not None else "-", color=col, lw=0.8 if fit is not None else 1.4)
        if fit is not None:
            for k, ln in enumerate(fit.lines):
                self.ax_img.plot([ln[0][0] / 1e3, ln[1][0] / 1e3], [ln[0][1] / 1e3, ln[1][1] / 1e3],
                                 "-", color="white", lw=1.4)
                self.ax_img.annotate(f"{fit.heights[k]:+.3f}", ((ln[0][0] + ln[1][0]) / 2e3, (ln[0][1] + ln[1][1]) / 2e3),
                                     fontsize=7, color="white", xytext=(4, 4), textcoords="offset points")
        if self.roi is not None:
            x0, x1, y0, y1 = (v / 1e3 for v in self.roi)
            self.ax_img.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", color="lime", lw=1.2)
        if self.profile is not None:
            s, h, p0, p1 = self.profile
            self.ax_img.plot([p0[0] / 1e3, p1[0] / 1e3], [p0[1] / 1e3, p1[1] / 1e3], "c-", lw=1.2)
            self.ax_img.plot([p0[0] / 1e3], [p0[1] / 1e3], "co", ms=4)
            wpx = self.sp_width.value()
            L = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if wpx > 1 and L > 0:
                half = 0.5 * wpx * min(ch.dx, ch.dy)
                nx_, ny_ = -(p1[1] - p0[1]) / L * half, (p1[0] - p0[0]) / L * half
                bx = [p0[0] + nx_, p1[0] + nx_, p1[0] - nx_, p0[0] - nx_, p0[0] + nx_]
                by = [p0[1] + ny_, p1[1] + ny_, p1[1] - ny_, p0[1] - ny_, p0[1] + ny_]
                self.ax_img.plot(np.array(bx) / 1e3, np.array(by) / 1e3, "c--", lw=0.8)
            self.ax_prof.plot(s, h, "k-", lw=1, label="profile")
            ps = self.prof_steps
            if ps is not None and len(ps.heights):
                self.ax_prof.plot(s, ps.model, "-", color="tab:red", lw=1, label="staircase fit")
                for e_, hgt, counted in zip(ps.edges, ps.heights, ps.counted):
                    col = "tab:red" if counted else "0.6"
                    self.ax_prof.axvline(e_, color=col, lw=0.5, ls=":")
                    self.ax_prof.annotate(f"{hgt:+.3f}", (e_, np.interp(e_, s, ps.model)), fontsize=7,
                                          color=col, xytext=(3, 3), textcoords="offset points")
                self.ax_prof.legend(loc="best", fontsize=7)
            self.ax_prof.set_xlabel("distance (nm)")
            self.ax_prof.set_ylabel(f"height ({ch.unit})" + (" (flattened)" if self.flat_view else ""))
        else:
            self.ax_prof.text(0.5, 0.5, "drag a line in the image", ha="center", va="center",
                              transform=self.ax_prof.transAxes, color="0.5")
            self.ax_prof.set_axis_off()
        self.plot.draw()

    def _draw_hist(self):
        ch = self.channel
        a = self.ax_hist
        a.clear()
        if self.hist is not None:
            hst = self.hist
            w = hst.centers[1] - hst.centers[0]
            a.bar(hst.centers, hst.counts, width=w, color="0.7", label="histogram")
            lf = self.levelfit
            levels = lf.centers if lf is not None else hst.levels
            if lf is not None:
                a.plot(hst.centers, lf.model, "k-", lw=1, label="Gaussian fit")
            else:
                a.plot(hst.centers, hst.smooth, "k-", lw=1, label="smoothed")
            for lv in levels:
                a.axvline(lv, color="tab:red", lw=0.8)
                a.text(lv, a.get_ylim()[1] * 0.95, f" {lv:.3f}", color="tab:red", va="top", fontsize=8)
            a.set_xlabel(f"height ({ch.unit})" + (" – flattened terraces" if self.flat_hist else ""))
            a.set_ylabel("counts")
            ref = self.sp_ref.value()
            where = "region" if self.region else "whole image"
            if lf is not None and lf.ladder:
                a.set_title(f"{where}: step = {lf.ladder['step']:.4f} ± {lf.ladder['error']:.4f} {ch.unit} "
                            f"({lf.ladder['step'] / ref:.3f} u.c.)")
            elif len(hst.steps):
                a.set_title(f"{where}: steps " + ", ".join(f"{s:.3f}" for s in hst.steps) + f" {ch.unit}")
            a.legend(loc="best")
        self.plot_hist.draw()

    def _draw_psd(self):
        ch = self.channel
        a = self.ax_psd
        a.clear()
        f, p = self.stats["psd_fast"]
        a.loglog(f * 1e3, p, "k-", lw=1, label="fast axis")
        f2, p2 = self.stats["psd_slow"]
        a.loglog(f2 * 1e3, p2, "-", color="tab:blue", lw=1, alpha=0.7, label="slow axis")
        a.set_xlabel("spatial frequency (µm⁻¹)")
        a.set_ylabel(f"PSD ({ch.unit}² nm)")
        a.legend()
        self.plot_psd.draw()

    # --------------------------------------------------------------- export
    def _out_dir(self):
        d = self.file.path.parent / "output"
        d.mkdir(exist_ok=True)
        return d

    def _stem(self):
        return f"{self.file.path.stem}_{self.channel.name.replace(' ', '')}"

    def on_save_image(self):
        self.runner.wait()               # results of the newest settings
        if self.result is None:
            return
        p = self._out_dir() / f"{self._stem()}_corrected.txt"
        afm.save_ascii_matrix(p, self.result.z, self.channel.width_nm, self.channel.height_nm,
                              self.channel.name, self.channel.unit)
        self.log(f"Corrected image saved: {p}")
        self.db.attach(p, "corrected image")

    def on_save_profile(self):
        self.runner.wait()               # results of the newest settings
        if self.profile is None:
            return
        p = self._out_dir() / f"{self._stem()}_profile.csv"
        if p:
            self.log(f"Profile saved: {p}")
            s, h, p0, p1 = self.profile
            u = self.channel.unit
            cols = [("Distance", "nm", "", s), ("Height", u, "", h)]
            if self.prof_steps is not None and len(self.prof_steps.heights):
                cols.append(("Staircase fit", u, "", self.prof_steps.model))
            write_origin(p, {"Content": "AFM profile" + (" (terraces flattened)" if self.flat_view else ""),
                             "Evaluated": now(), "File": self.file.path.name,
                             "Profile": f"({p0[0]:.1f}, {p0[1]:.1f}) -> ({p1[0]:.1f}, {p1[1]:.1f}) nm, "
                                        f"width {self.sp_width.value()} px"}, cols)
            self.db.attach(p, "profile csv")

    def db_record(self) -> Measurement:
        if self.result is None:
            raise ValueError("Load an image first.")
        res = []
        for q, v, e, u, note in self.results:
            if q.startswith("Profile step ") or q.startswith("Level "):
                continue      # position-dependent rows: kept in the CSV export only
            res.append(Result(q, v, e if e != "" else None, u))
        curves, steps, u = [], [], self.channel.unit
        corr = self._corr_steps(self.corrections())
        flat = [step("terraces flattened")]
        if self.hist is not None:
            c = np.asarray(self.hist.counts, float)
            curves.append(Curve("height histogram", self.hist.centers, c / max(float(c.max()), 1.0), f"height ({u})",
                                "counts (normalised)", kind="Height histogram", main=True,
                                steps=corr + (flat if self.flat_hist else [])
                                + ([step("region", roi=str(self.roi))] if self.region else [])))
            steps.append(step("histogram", bins=self.sp_bins.value(), prominence_percent=self.sp_prom.value(),
                              reference_step_nm=self.sp_ref.value()))
        if self.profile is not None:
            curves.append(Curve("profile", self.profile[0], self.profile[1], "distance (nm)", f"height ({u})",
                                kind="Line profile", steps=corr + (flat if self.flat_view else [])))
            steps.append(step("line profile", line_nm=[float(v) for p in self.profile[2:4] for v in p],
                              width_px=self.sp_width.value(), min_step=self.sp_minstep.value(),
                              counted_min_step_nm=0.5 * self.sp_ref.value(),
                              **({} if self.prof_steps is None
                                 else {"edge_exclusion_nm": round(self.prof_steps.edge_exclusion_nm, 1)})))
        for k, name in (("psd_fast", "PSD fast axis"), ("psd_slow", "PSD slow axis")):
            fx, p = self.stats[k]
            curves.append(Curve(name, np.asarray(fx, float) * 1e3, p, "spatial frequency (µm⁻¹)", f"PSD ({u}² nm)",
                                kind=name, axes="loglog", steps=corr, single=True))
        settings = {"channel": self.channel.label, "corrections": self._key[1],
                    "terrace_flattening": ("profile+image " if self.flat_view else "")
                                          + ("histogram" if self.flat_hist else "") or "off",
                    "width_nm": self.channel.width_nm, "height_nm": self.channel.height_nm}
        return Measurement(sample="", technique="AFM", raw_path=str(self.file.path), label=self.channel.label,
                           measured_at=file_date(self.file.path), settings=settings, results=res, curves=curves,
                           steps=steps)

    def on_save_results(self):
        self.runner.wait()               # results of the newest settings
        if self.result is None:
            return
        p = self._out_dir() / f"{self._stem()}_results.csv"
        if p:
            self.log(f"Results saved: {p}")
            df = pd.DataFrame(self.results, columns=["Quantity", "Value", "Error", "Unit", "Note"])
            meta = {"Content": "AFM results", "Evaluated": now(), "File": self.file.path.name,
                    "Channel": self.channel.label, "Corrections": self._key[1]}
            if self.flat_view or self.flat_hist:
                meta["Terrace flattening"] = ("display aid: " + ("image/profile " if self.flat_view else "")
                                              + ("histogram" if self.flat_hist else ""))
            if self.roi is not None:
                meta["Histogram region (nm)"] = "x %.0f-%.0f, y %.0f-%.0f" % self.roi
            if self.profile is not None:
                p0, p1 = self.profile[2], self.profile[3]
                meta["Profile"] = (f"({p0[0]:.0f}, {p0[1]:.0f}) -> ({p1[0]:.0f}, {p1[1]:.0f}) nm, "
                                   f"width {self.sp_width.value()} px")
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            write_frame(p, meta, df)
            self.db.attach(p, "results csv")
            if self.features is not None and self.features.table:
                fp = Path(p).with_name(Path(p).stem + f"_{self.features.kind}.csv")
                write_frame(fp, {"Content": f"AFM {self.features.kind}", "Evaluated": now(),
                                 "File": self.file.path.name}, pd.DataFrame(self.features.table))
                self.db.attach(fp, f"{self.features.kind} csv")

    def on_save_figs(self):
        if self.result is None:
            return
        self.flush_plots()
        p = self._out_dir() / f"{self._stem()}.png"
        dpi = self.export.dpi()
        save_canvas(self.plot.figure, p, dpi)
        save_canvas(self.plot_hist.figure, p.with_name(p.stem + "_histogram.png"), dpi)
        save_canvas(self.plot_psd.figure, p.with_name(p.stem + "_psd.png"), dpi)
        self.log(f"Figures saved: {p.name} (+ _histogram, _psd) in {p.parent}")
        self.db.attach(p, "figure")
