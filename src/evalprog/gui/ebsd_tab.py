"""EBSD tab: orientation maps (EDAX .ang, Oxford .ctf / .h5oina).

Maps (IPF x/y/z, phase, confidence index, image quality, grains, grain size, KAM), grain
segmentation with size statistics, misorientation distribution and pole figures. The analysis is
in :mod:`evalprog.core.ebsd` (no GUI) and runs in a background thread. Background on EBSD:
``docs/EBSD_Grundlagen.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QSplitter, QTabWidget, QWidget

from evalprog.core.ebsd import analysis as A
from evalprog.core.ebsd import ipf as I
from evalprog.core.ebsd import load_ebsd
from evalprog.core.export import now, save_canvas, write_frame
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import (ExportGroup, FileListGroup, LatestRunner, LogPanel, analysis_layout, evaluated_comparison,
                     remember)
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin, open_files,
                      scroll_panel, show_error, spin)

MAPS = ["IPF colour", "Phase", "Quality (CI / MAD)", "Image quality / band contrast", "Grains (random colours)",
        "Grain size (ECD)", "KAM (local misorientation)", "GOS (grain orientation spread)"]
IPF_DIRS = ["z (sample normal)", "y", "x"]
PF_SOURCE = ["Grain means (area weighted)", "All points"]


class EBSDTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.maps: list = []            # EBSDMap
        self.map = None
        self.result = None              # analysis.Result
        self.results = []
        self._cache: dict = {}
        self._build()

    # --------------------------------------------------------------- layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files_grp = FileListGroup(
            self.on_load, self.on_remove, self.on_clear, min_height=90,
            hint="Orientation maps exported from the EBSD software: EDAX .ang, Oxford .ctf or .h5oina "
                 "(Euler angles in the file are Bunge angles). HDF5 files of OIM Analysis: export .ang there.")
        self.list = self.files_grp.list
        self.list.currentRowChanged.connect(self._on_current)
        self.lbl_file = info_label("")
        self.files_grp.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files_grp.group)

        self.cb_phase = combo(["largest phase"])
        self.sp_ci = spin(0.1, 0, 1, 2, 0.05)
        self.sp_ci.setToolTip("EDAX: confidence index below which a point is ignored (0.1 is a common limit)")
        self.sp_mad = spin(1.5, 0.1, 10, 2, 0.1, " °")
        self.sp_mad.setToolTip("Oxford: mean angular deviation above which a point is ignored")
        lay.addWidget(group("2  Data quality", [
            ("Phase", self.cb_phase), ("Min. confidence index", self.sp_ci), ("Max. MAD", self.sp_mad),
            info_label("Points that are not indexed (phase 0) are always ignored.")]))

        self.cb_map = combo(MAPS)
        self.cb_dir = combo(IPF_DIRS)
        self.chk_gb = QCheckBox("Grain boundaries")
        self.chk_gb.setChecked(True)
        self.chk_key = QCheckBox("Colour key")
        self.chk_key.setChecked(True)
        self.chk_bar = QCheckBox("Scale bar")
        self.chk_bar.setChecked(True)
        lay.addWidget(group("3  Map", [
            ("Show", self.cb_map), ("IPF direction", self.cb_dir), hbox(self.chk_gb, self.chk_key, self.chk_bar),
            info_label("IPF: the colour tells which crystal direction points along the chosen sample direction "
                       "(cubic: red [001], green [011], blue [111]).")]))

        self.sp_thr = spin(5.0, 0.5, 60, 1, 0.5, " °")
        self.sp_thr.setToolTip("Neighbouring points with a smaller misorientation belong to the same grain "
                               "(2–5° sub-grains, 15° high-angle grains)")
        self.sp_min = ispin(5, 1, 100000)
        self.sp_min.setToolTip("Grains with fewer points are not counted (noise, mis-indexed points)")
        self.chk_edge = QCheckBox("Leave out grains touching the map edge")
        self.chk_edge.setChecked(True)
        self.sp_bmin = spin(2.0, 0.1, 10, 1, 0.5, " °")
        self.sp_bmin.setToolTip("Smallest angle counted as boundary segment in the misorientation distribution "
                                "(below: orientation noise)")
        lay.addWidget(group("4  Grains", [
            ("Boundary threshold", self.sp_thr), ("Min. points per grain", self.sp_min), self.chk_edge,
            ("Noise limit (misorientation)", self.sp_bmin)]))

        self.ed_fam = QLineEdit()
        self.ed_fam.setPlaceholderText("e.g. 001, 011, 111  (hexagonal: 0001, 10-10)")
        self.ed_fam.setToolTip("Plane families of the pole figures, separated by commas; empty = defaults of the "
                               "crystal system. Four-index Miller-Bravais indices work (1 0 -1 0).")
        self.cb_src = combo(PF_SOURCE)
        self.sp_pfs = spin(6.0, 1, 30, 1, 1, " °")
        lay.addWidget(group("5  Pole figures", [
            ("Families", self.ed_fam), ("Orientations from", self.cb_src), ("Smoothing", self.sp_pfs),
            info_label("Equal-area projection, density in multiples of a random distribution (mrd); "
                       "x to the right, y up (sample frame).")]))

        for w in (self.sp_ci, self.sp_mad, self.sp_thr, self.sp_min, self.sp_bmin, self.sp_pfs):
            w.valueChanged.connect(self._changed)
        for w in (self.cb_phase, self.cb_src):
            w.currentIndexChanged.connect(self._changed)
        self.chk_edge.toggled.connect(self._changed)
        self.ed_fam.editingFinished.connect(self._changed)
        for w in (self.cb_map, self.cb_dir):
            w.currentIndexChanged.connect(self._redraw)
        for w in (self.chk_gb, self.chk_key, self.chk_bar):
            w.toggled.connect(self._redraw)

        self.btn_eval = QPushButton("Evaluate")
        self.btn_eval.clicked.connect(lambda: self.runner.request(0))
        self.lbl_state = info_label("")
        self.runner = LatestRunner(self, self._make_job, delay_ms=600, title="EBSD evaluation")
        self.runner.busy.connect(self._on_busy)
        lay.addWidget(group("", [self.btn_eval, self.lbl_state]))

        self.btn_save_res = QPushButton("Save results (.csv)")
        self.btn_save_res.clicked.connect(self.on_save_results)
        self.btn_save_gr = QPushButton("Save grain table (.csv)")
        self.btn_save_gr.clicked.connect(self.on_save_grains)
        self.btn_save_fig = QPushButton("Save figures (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_figs)
        self.export = ExportGroup(lambda: self._out_dir() if self.map is not None else None,
                                  [self.btn_save_gr, self.btn_save_res, self.btn_save_fig])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("EBSD", self.db_record, self, figure=self._current_figure)
        lay.addWidget(self.db.group)

        self.tabs = QTabWidget()
        self.plot = PlotWidget(figsize=(8, 6))
        self.ax_map = self.plot.figure.add_subplot(111)
        self.tabs.addTab(self.plot, "Map")
        self.plot_gr = PlotWidget(figsize=(8, 6))
        gs = self.plot_gr.figure.add_gridspec(1, 2)
        self.ax_size = self.plot_gr.figure.add_subplot(gs[0])
        self.ax_asp = self.plot_gr.figure.add_subplot(gs[1])
        self.tabs.addTab(self.plot_gr, "Grain size")
        self.plot_mis = PlotWidget(figsize=(8, 5))
        self.ax_mis = self.plot_mis.figure.add_subplot(111)
        self.tabs.addTab(self.plot_mis, "Misorientation")
        self.plot_pf = PlotWidget(figsize=(10, 4))
        self.tabs.addTab(self.plot_pf, "Pole figures")
        self.plot_q = PlotWidget(figsize=(8, 5))
        self.ax_q = self.plot_q.figure.add_subplot(111)
        self.tabs.addTab(self.plot_q, "Quality")
        self.cmp = evaluated_comparison(self.log, self.export.dpi, "ebsd_comparison")
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(lambda *_: self._draw_visible())

        top = QSplitter(Qt.Vertical)
        top.addWidget(self.tabs)
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit", "Note"])
        top.addWidget(self.table)
        top.setSizes([700, 240])
        analysis_layout(self, panel, top, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.maps[r].path, None) if r < len(self.maps) else None)
        remember("ebsd", {"ci": self.sp_ci, "mad": self.sp_mad, "thr": self.sp_thr, "min": self.sp_min,
                          "edge": self.chk_edge, "bmin": self.sp_bmin, "pfs": self.sp_pfs, "map": self.cb_map})

    # --------------------------------------------------------------- files
    def on_load(self):
        paths = open_files(self, "Open EBSD maps", "EBSD maps (*.ang *.ctf *.h5oina);;All files (*)", multi=True,
                           key="ebsd_dir")
        for p in paths:
            self.load(p)

    def load(self, path):
        try:
            m = load_ebsd(path)
        except Exception as exc:
            self.log(f"  ✗ {Path(path).name}: {exc}")
            show_error(self, "Load EBSD map", exc, path=path)
            return
        self.maps.append(m)
        self.files_grp.add_item(Path(path).name, tip=str(path))
        ny, nx = m.shape
        self.log(f"Loaded {Path(path).name}: {nx} × {ny} points, step {m.step:g} µm, "
                 f"{len(m.phases)} phase(s): {', '.join(p.name for p in m.phases.values())}")
        n = len(self.maps) - 1
        if self.list.currentRow() == n:
            self._on_current(n)
        else:
            self.list.setCurrentRow(n)

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.maps):
                del self.maps[r]
                self.files_grp.take(r)
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.maps.clear()
        self.files_grp.clear()
        self._on_current(-1)

    def _on_current(self, row):
        self._cache.clear()
        self.result = None
        self.cb_phase.blockSignals(True)
        self.cb_phase.clear()
        self.cb_phase.addItem("largest phase")
        if not (0 <= row < len(self.maps)):
            self.map = None
            self.cb_phase.blockSignals(False)
            self.lbl_file.setText("")
            self.table.set_rows([])
            for pw in (self.plot, self.plot_gr, self.plot_mis, self.plot_pf, self.plot_q):
                pw.figure.clear()
                pw.draw()
            self.ax_map = self.plot.figure.add_subplot(111)
            return
        self.map = self.maps[row]
        for p in self.map.phases.values():
            self.cb_phase.addItem(f"{p.index}: {p.name}")
        self.cb_phase.blockSignals(False)
        m = self.map
        ny, nx = m.shape
        txt = [m.path.name, f"{nx} × {ny} points, step {m.step:g} × {m.step_y:g} µm, "
                            f"field {nx * m.step:.0f} × {ny * m.step_y:.0f} µm"]
        for p in m.phases.values():
            txt.append(f"phase {p.index}: {p.name}, {p.laue} ({p.system}), a = {p.lattice[0]:.3f} Å")
        self.lbl_file.setText("\n".join(txt))
        self.sp_ci.setEnabled(m.ci is not None)
        self.sp_mad.setEnabled(m.ci is None and m.mad is not None)
        self.db.set_source(m.path)
        self.runner.request(0)

    # --------------------------------------------------------------- evaluation
    def settings(self) -> A.Settings:
        i = self.cb_phase.currentIndex()
        phase = 0
        if i > 0:
            phase = int(self.cb_phase.currentText().split(":")[0])
        fams = tuple(s.strip() for s in self.ed_fam.text().split(",") if s.strip())
        return A.Settings(min_ci=self.sp_ci.value(), max_mad=self.sp_mad.value(), threshold=self.sp_thr.value(),
                          min_points=self.sp_min.value(), exclude_edge=self.chk_edge.isChecked(),
                          boundary_min=self.sp_bmin.value(), phase=phase, families=fams,
                          pf_source="grains" if self.cb_src.currentIndex() == 0 else "points",
                          pf_sigma=self.sp_pfs.value())

    def _changed(self, *_):
        if self.map is not None:
            self.runner.request()

    def _on_busy(self, busy):
        if busy:
            self.lbl_state.setText("Evaluating …")
        elif self.lbl_state.text().startswith("Evaluating"):
            self.lbl_state.setText("")

    def wait(self, timeout=120.0):
        return self.runner.wait(timeout)

    def _make_job(self):
        if self.map is None:
            return None
        m, st, cache = self.map, self.settings(), self._cache

        def evaluate():
            return m, A.evaluate(m, st, cache)

        return evaluate, self._evaluated

    def _evaluated(self, out):
        m, res = out
        if m is not self.map:
            return
        self.result = res
        self.results = res.rows()
        self.table.set_rows(self.results)
        for n in res.notes:
            self.log(f"  note: {n}")
        s = res.stats
        if "ECD mean" in s:
            self.log(f"{m.path.name}: {s['grains'][0]} grains, ECD {s['ECD mean'][0]:.2f} µm (median "
                     f"{s['ECD median'][0]:.2f} µm), low-angle boundaries {s['low-angle boundaries'][0]:.0f} %"
                     if "low-angle boundaries" in s else f"{m.path.name}: {s['grains'][0]} grains")
        self._redraw()
        self._draw_visible(all_=True)
        self.db.auto()

    # --------------------------------------------------------------- plots
    def _ipf_direction(self):
        return ("z", "y", "x")[self.cb_dir.currentIndex()]

    def _redraw(self, *_):
        self.draw_map()

    def _draw_visible(self, all_=False):
        w = self.tabs.currentWidget()
        if all_ or w is self.plot_gr:
            self.draw_sizes()
        if all_ or w is self.plot_mis:
            self.draw_mis()
        if all_ or w is self.plot_pf:
            self.draw_pf()
        if all_ or w is self.plot_q:
            self.draw_quality()

    def draw_map(self):
        fig = self.plot.figure
        fig.clear()
        ax = self.ax_map = fig.add_subplot(111)
        r, m = self.result, self.map
        if r is None or m is None:
            self.plot.draw()
            return
        kind = self.cb_map.currentText()
        ext = list(m.extent)
        title = m.path.name
        cbar = None
        if kind == MAPS[0]:
            img = A.ipf_image(r, self._ipf_direction())
            ax.imshow(img, extent=ext, interpolation="nearest")
            title += f"  –  IPF-{self._ipf_direction().upper()}"
        elif kind == MAPS[1]:
            cols = np.array([[0, 0, 0], [0.30, 0.45, 0.70], [0.87, 0.52, 0.32], [0.33, 0.66, 0.41],
                             [0.77, 0.32, 0.33], [0.51, 0.45, 0.70], [0.58, 0.47, 0.38]])
            ph = np.clip(m.phase, 0, len(cols) - 1)
            ax.imshow(cols[ph], extent=ext, interpolation="nearest")
            for p in m.phases.values():
                ax.plot([], [], "s", color=cols[min(p.index, len(cols) - 1)], label=p.name)
            ax.plot([], [], "s", color="k", label="not indexed")
            ax.legend(loc="upper right", fontsize="small", framealpha=0.8)
        elif kind == MAPS[2]:
            q, name = (m.ci, "confidence index") if m.ci is not None else (m.mad, "MAD (°)")
            if q is None:
                ax.text(0.5, 0.5, "No quality column in this file", ha="center", va="center", transform=ax.transAxes)
            else:
                im = ax.imshow(q, extent=ext, cmap="viridis" if m.ci is not None else "viridis_r",
                               interpolation="nearest")
                cbar = fig.colorbar(im, ax=ax, label=name, shrink=0.8)
        elif kind == MAPS[3]:
            q = m.iq if m.iq is not None else None
            if q is None:
                ax.text(0.5, 0.5, "No image-quality / band-contrast column in this file", ha="center", va="center",
                        transform=ax.transAxes)
            else:
                lo, hi = np.nanpercentile(q, [1, 99])
                ax.imshow(q, extent=ext, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        elif kind == MAPS[4]:
            ax.imshow(A.random_grain_colors(r.labels), extent=ext, interpolation="nearest")
        elif kind == MAPS[5]:
            ecd = np.concatenate([[np.nan], r.grains["ecd"]])
            img = np.where(r.labels > 0, ecd[r.labels], np.nan)
            im = ax.imshow(img, extent=ext, cmap="magma", interpolation="nearest")
            cbar = fig.colorbar(im, ax=ax, label="grain size ECD (µm)", shrink=0.8)
        elif kind == MAPS[6]:
            im = ax.imshow(r.kam, extent=ext, cmap="inferno", vmin=0, vmax=np.nanpercentile(r.kam, 99) if
                           np.isfinite(r.kam).any() else 1, interpolation="nearest")
            cbar = fig.colorbar(im, ax=ax, label="KAM (°)", shrink=0.8)
        else:
            gos = np.concatenate([[np.nan], r.grains["gos"]])
            img = np.where(r.labels > 0, gos[r.labels], np.nan)
            im = ax.imshow(img, extent=ext, cmap="inferno", interpolation="nearest")
            cbar = fig.colorbar(im, ax=ax, label="GOS (°)", shrink=0.8)
        if self.chk_gb.isChecked() and kind != MAPS[1]:
            b = A.grain_boundary_mask(r.labels)
            ov = np.zeros(b.shape + (4,))
            ov[b] = (0, 0, 0, 0.55)
            ax.imshow(ov, extent=ext, interpolation="nearest")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_title(title, fontsize="medium")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        if self.chk_bar.isChecked():
            self._scale_bar(ax, ext)
        if kind == MAPS[0] and self.chk_key.isChecked():
            self._draw_key(ax, r.laue)
        self.plot.draw()

    @staticmethod
    def _scale_bar(ax, ext):
        w, h = ext[1] - ext[0], ext[2] - ext[3]
        L = _nice(w / 5)
        x0, y0 = ext[0] + 0.04 * w, ext[2] - 0.05 * h
        ax.plot([x0, x0 + L], [y0, y0], "-", color="k", lw=5, solid_capstyle="butt")
        ax.plot([x0, x0 + L], [y0, y0], "-", color="w", lw=2.5, solid_capstyle="butt")
        ax.text(x0 + L / 2, y0 - 0.02 * h, f"{L:g} µm", color="k", ha="center", va="bottom", fontsize="small",
                fontweight="bold", bbox=dict(fc="w", ec="none", alpha=0.6, pad=1))

    def _draw_key(self, ax, laue):
        ins = ax.inset_axes([0.78, 0.0, 0.22, 0.22])
        img, ext = I.key_image(laue)
        ins.imshow(img, extent=[ext[0], ext[1], ext[2], ext[3]], origin="lower")
        ins.set_xticks([])
        ins.set_yticks([])
        for s in ins.spines.values():
            s.set_visible(False)
        ins.patch.set_alpha(0.0)
        if laue in ("m-3m", "m-3"):
            ins.text(0.0, -0.02, "001", transform=ins.transData, ha="center", va="top", fontsize="x-small")
            ins.text(0.0, 0.43, "011", transform=ins.transData, ha="center", va="bottom", fontsize="x-small")
            ins.text(0.40, 0.37, "111", transform=ins.transData, ha="left", va="center", fontsize="x-small")

    def draw_sizes(self):
        fig = self.plot_gr.figure
        fig.clear()
        self.ax_size, self.ax_asp = fig.subplots(1, 2)
        r = self.result
        if r is None:
            self.plot_gr.draw()
            return
        ok = r.grains["counted"]
        if not ok.any():
            self.ax_size.text(0.5, 0.5, "No grains counted", ha="center", va="center", transform=self.ax_size.transAxes)
            self.plot_gr.draw()
            return
        e = r.grains["ecd"][ok]
        edges, h = A.size_histogram(r)
        self.ax_size.bar(edges[:-1], h, width=np.diff(edges), align="edge", color="#4C72B0", ec="w", label="number")
        self.ax_size.set_xlabel("grain size ECD (µm)")
        self.ax_size.set_ylabel("number of grains")
        ax2 = self.ax_size.twinx()
        e2, h2 = A.size_histogram(r, area_weighted=True)
        ax2.step(np.append(e2[:-1], e2[-1]), np.append(h2, h2[-1]) if len(h2) else [], where="post", color="#C44E52")
        ax2.set_ylabel("area fraction (%)", color="#C44E52")
        self.ax_size.axvline(float(np.median(e)), color="k", ls="--", lw=1)
        self.ax_size.set_title(f"median {np.median(e):.2f} µm, mean {e.mean():.2f} µm", fontsize="medium")
        asp = r.grains["aspect"][ok]
        self.ax_asp.hist(asp[np.isfinite(asp)], bins=25, color="#55A868", ec="w")
        self.ax_asp.set_xlabel("aspect ratio (long / short axis)")
        self.ax_asp.set_ylabel("number of grains")
        self.plot_gr.draw()

    def draw_mis(self):
        ax = self.ax_mis
        ax.clear()
        r = self.result
        if r is None:
            self.plot_mis.draw()
            return
        c, meas, rnd = r.mis_hist
        ax.bar(c, meas, width=1.0, color="#4C72B0", alpha=0.85, label="measured boundaries")
        ax.plot(c, rnd, "-", color="#C44E52", lw=2, label="random crystals (Mackenzie-type)")
        ax.axvline(15, color="gray", ls=":", lw=1)
        ax.set_xlabel("misorientation angle (°)")
        ax.set_ylabel("probability density (1/°)")
        ax.set_title(f"{r.stats.get('boundary segments', (0,))[0]} boundary segments, threshold "
                     f"{r.settings.boundary_min:g}°", fontsize="medium")
        if r.sigma_frac:
            ax.text(0.98, 0.62, "\n".join(f"{k}: {v * 100:.1f} %" for k, v in r.sigma_frac.items()),
                    transform=ax.transAxes, ha="right", va="top", fontsize="small",
                    bbox=dict(fc="w", ec="0.7", alpha=0.8))
        ax.legend(loc="upper right")
        self.plot_mis.draw()

    def draw_pf(self):
        fig = self.plot_pf.figure
        fig.clear()
        r = self.result
        if r is None or not r.pole_figures:
            self.plot_pf.draw()
            return
        n = len(r.pole_figures)
        axs = fig.subplots(1, n, squeeze=False)[0]
        t = np.linspace(0, 2 * np.pi, 200)
        for ax, (name, grid, ext, mx) in zip(axs, r.pole_figures):
            im = ax.imshow(grid, extent=ext, origin="lower", cmap="jet", vmin=0, interpolation="bilinear")
            ax.plot(np.cos(t), np.sin(t), "k", lw=1)
            ax.plot([-1, 1], [0, 0], "k", lw=0.5)
            ax.plot([0, 0], [-1, 1], "k", lw=0.5)
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{name}  (max {mx:.1f} mrd)", fontsize="medium")
            ax.text(1.04, 0, "x", va="center", ha="left", fontsize="small")
            ax.text(0, 1.04, "y", va="bottom", ha="center", fontsize="small")
            fig.colorbar(im, ax=ax, shrink=0.7, label="mrd")
        self.plot_pf.draw()

    def draw_quality(self):
        ax = self.ax_q
        ax.clear()
        m = self.map
        if m is None:
            self.plot_q.draw()
            return
        if m.ci is not None:
            q, name, lim = m.ci[m.phase > 0], "confidence index", self.sp_ci.value()
        elif m.mad is not None:
            q, name, lim = m.mad[m.phase > 0], "MAD (°)", self.sp_mad.value()
        else:
            q, name, lim = None, "", None
        if q is None or len(q) == 0:
            ax.text(0.5, 0.5, "No quality column in this file", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.hist(q, bins=60, color="#8172B3", ec="w")
            ax.axvline(lim, color="r", ls="--", label=f"limit {lim:g}")
            ax.set_xlabel(name)
            ax.set_ylabel("points")
            ax.legend()
        self.plot_q.draw()

    # --------------------------------------------------------------- export / database
    def _out_dir(self):
        d = self.map.path.parent / "output"
        d.mkdir(exist_ok=True)
        return d

    def _meta(self, content):
        m, st = self.map, self.result.settings
        return {"Content": content, "Evaluated": now(), "File": m.path.name, "Step (um)": f"{m.step:g}",
                "Boundary threshold (deg)": f"{st.threshold:g}", "Min. points per grain": str(st.min_points),
                "Edge grains excluded": str(st.exclude_edge), "Phase": self.result.stats["phase"][0]}

    def on_save_results(self):
        self.runner.wait()
        if self.result is None:
            return
        p = self._out_dir() / f"{self.map.path.stem}_EBSD_results.csv"
        df = pd.DataFrame(self.results, columns=["Quantity", "Value", "Error", "Unit", "Note"])
        write_frame(p, self._meta("EBSD results"), df)
        self.log(f"Results saved: {p}")
        self.db.attach(p, "results csv")

    def on_save_grains(self):
        self.runner.wait()
        if self.result is None:
            return
        r = self.result
        gr = r.grains
        e = np.degrees(_euler(gr["g"]))
        df = pd.DataFrame({"grain": np.arange(1, len(gr["npx"]) + 1), "x (um)": gr["x"], "y (um)": gr["y"],
                           "points": gr["npx"], "area (um2)": gr["area"], "ECD (um)": gr["ecd"],
                           "aspect ratio": gr["aspect"], "long axis angle (deg)": gr["angle"],
                           "GOS (deg)": gr["gos"], "touches edge": gr["edge"].astype(int),
                           "counted": gr["counted"].astype(int), "phi1 (deg)": e[:, 0], "Phi (deg)": e[:, 1],
                           "phi2 (deg)": e[:, 2]})
        p = self._out_dir() / f"{self.map.path.stem}_EBSD_grains.csv"
        write_frame(p, self._meta("EBSD grain table (mean orientations as Bunge angles)"), df)
        self.log(f"Grain table saved: {p}")
        self.db.attach(p, "grain table csv")

    def on_save_figs(self):
        self.runner.wait()
        if self.result is None:
            return
        self._draw_visible(all_=True)
        stem = self._out_dir() / self.map.path.stem
        dpi = self.export.dpi()
        names = []
        for pw, tag, size in ((self.plot, "map", (8, 6)), (self.plot_gr, "grainsize", (8, 5)),
                              (self.plot_mis, "misorientation", (8, 5)), (self.plot_pf, "polefigures", (10, 4))):
            save_canvas(pw.figure, stem.with_name(f"{stem.name}_EBSD_{tag}.png"), dpi, size=size)
            names.append(tag)
        self.log(f"Figures saved: {', '.join(names)} in {stem.parent}")
        self.db.attach(stem.with_name(f"{stem.name}_EBSD_map.png"), "figure")

    def _current_figure(self):
        w = self.tabs.currentWidget()
        return w.figure if isinstance(w, PlotWidget) or w is self.cmp else self.plot.figure

    def db_record(self) -> Measurement:
        if self.result is None:
            raise ValueError("Load and evaluate a map first.")
        r, m = self.result, self.map
        res = []
        for k, (v, u, *_n) in r.stats.items():
            if isinstance(v, str):
                res.append(Result(k, v, None, u))
            elif np.isfinite(v):
                res.append(Result(k, float(v), None, u))
        curves, st = [], r.settings
        steps = [step("point selection", min_CI=st.min_ci, max_MAD_deg=st.max_mad, phase=r.stats["phase"][0]),
                 step("grains", threshold_deg=st.threshold, min_points=st.min_points, exclude_edge=st.exclude_edge)]
        if r.grains["counted"].any():
            edges, h = A.size_histogram(r)
            curves.append(Curve("grain size distribution", 0.5 * (edges[1:] + edges[:-1]), h, "ECD (µm)",
                                "number of grains", single=True, kind="grain size distribution", main=True,
                                steps=steps))
        c, meas, rnd = r.mis_hist
        curves.append(Curve("misorientation distribution", c, meas, "angle (°)", "density (1/°)", single=True,
                            kind="misorientation distribution",
                            steps=steps + [step("boundaries", min_angle_deg=st.boundary_min)]))
        settings = {"format": m.fmt, "step_um": m.step, "threshold_deg": st.threshold, "min_points": st.min_points,
                    "exclude_edge": st.exclude_edge, "min_ci": st.min_ci, "max_mad": st.max_mad,
                    "phase": r.stats["phase"][0], "laue": r.laue}
        return Measurement(sample="", technique="EBSD", raw_path=str(m.path), label=m.path.stem,
                           measured_at=file_date(m.path), settings=settings, results=res, curves=curves)


def _nice(x):
    e = 10 ** np.floor(np.log10(max(x, 1e-12)))
    for f in (1, 2, 5, 10):
        if f * e >= x * 0.7:
            return float(f * e)
    return float(10 * e)


def _euler(g):
    from evalprog.core.ebsd.symmetry import matrix_to_euler
    return matrix_to_euler(g)
