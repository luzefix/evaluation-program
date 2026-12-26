"""EDX and EELS part of the TEM tab.

The controls (two groups for the left panel) and the plot pages (spectrum + results table,
maps / line scan) are built here and added to :class:`~evalprog.gui.tem_tab.TEMTab`; the
analysis is in :mod:`evalprog.core.tem.edx` and :mod:`evalprog.core.tem.eels`.

Data: a spectrum or spectrum image of the loaded .dm3 / .dm4 file (Image list), or a separate
spectrum file (.msa / .emsa / two-column text). For a spectrum image the sum over the region
drawn in the Image tab (or the whole map) is analysed; element maps and the profile across a
film are computed from the full map.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QSplitter

from evalprog.core.export import now, save_canvas, write_frame, write_origin
from evalprog.core.tem import edx as E
from evalprog.core.tem import eels as L
from evalprog.core.tem import spectra as S

from .common import debounced, remember, run_async
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, open_files, show_error,
                      spin)

COLOURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]
MODES = ["EDX", "EELS"]
HEADER = ["Quantity", "Value", "±", "Unit", "Note"]


class SpectroscopyPanel:
    """Controls and plots of the EDX / EELS analysis for a :class:`TEMTab` (``tem``)."""

    def __init__(self, tem):
        self.tem = tem
        self.low_im = self.low_cube = None      # dual EELS: low-loss partner of the shown data set
        self.image = None
        self.cube = None                # S.Cube of the shown spectrum image
        self.ext = None                 # S.Spectrum loaded from a separate file
        self.ext_path: Path | None = None
        self.spec = None                # spectrum analysed last
        self.edx = None
        self.eels = None
        self.maps = None                # dict: maps, scan, kind, ...
        self._building = True
        self._build_controls()
        self._build_pages()
        self._building = False
        self._show_mode()

    # --------------------------------------------------------------- controls
    def _build_controls(self):
        t = self.tem
        self.cb_mode = combo(MODES)
        self.cb_mode.currentIndexChanged.connect(self._on_mode)
        self.btn_open = QPushButton("Open spectrum file …")
        self.btn_open.setToolTip("Separate spectrum: .msa / .emsa, or a text / csv file with energy and counts "
                                 "(energies up to 40 are taken as keV)")
        self.btn_open.clicked.connect(self.on_open)
        self.lbl_src = info_label("")
        self.chk_region = QCheckBox("Spectrum image: use the region drawn in the Image tab")
        self.chk_region.setChecked(True)
        self.chk_region.setToolTip("Sum of the spectra inside the region (whole map if none is drawn)")
        self.sp_shift = spin(0.0, -500, 500, 2, 0.5, " eV")
        self.sp_shift.setToolTip("Added to the energy axis before the lines / edges are assigned "
                                 "(calibration offset)")
        self.chk_log = QCheckBox("Logarithmic intensity")
        self.chk_log.setChecked(True)
        self.btn_run = QPushButton("Analyse spectrum")
        self.btn_run.clicked.connect(lambda: self.analyse(quiet=False))
        self.grp_common = group("5  Spectroscopy (EDX / EELS)", [
            ("Analysis", self.cb_mode), self.btn_open, self.lbl_src, self.chk_region,
            ("Energy offset", self.sp_shift), self.chk_log, self.btn_run])

        # ---- EDX
        self.ed_elems = QLineEdit()
        self.ed_elems.setPlaceholderText("empty = find automatically, e.g. Sr, Ti, O or Sr L, Ti K")
        self.ed_elems.setToolTip("Elements to fit (optionally with the line family K / L / M). Default family: "
                                 "K up to Ge, else L.")
        self.btn_take = QPushButton("Take over the elements found")
        self.btn_take.clicked.connect(self._take_elements)
        self.sp_fwhm = spin(130.0, 60, 300, 0, 5, " eV")
        self.sp_fwhm.setToolTip("Detector resolution (FWHM) at Mn Kα; the width at other energies follows")
        self.sp_bgw = spin(200.0, 50, 2000, 0, 25, " eV")
        self.sp_bgw.setToolTip("Clipping window of the SNIP background: about 1–2 peak widths")
        self.sp_emin = spin(0.25, 0, 5, 2, 0.05, " keV")
        self.sp_emax = spin(15.0, 1, 60, 1, 1, " keV")
        self.sp_sig = spin(3.0, 1, 10, 1, 0.5, " σ")
        self.sp_sig.setToolTip("Smallest net intensity / error of an element in the automatic search")
        self.ed_excl = QLineEdit()
        self.ed_excl.setPlaceholderText("e.g. C, Cu")
        self.ed_excl.setToolTip("Elements that are fitted but left out of the quantification (support film, "
                                "grid, holder, oxygen for cation ratios)")
        self.ed_k = QLineEdit()
        self.ed_k.setPlaceholderText("e.g. Sr=1.8, Ti=1.0 (default 1)")
        self.ed_k.setToolTip("Cliff–Lorimer k-factors (w_i ∝ k_i · I_i) relative to one common reference. "
                             "Without them the composition is only a first guess.")
        self.ed_ref = QLineEdit()
        self.ed_ref.setPlaceholderText("known composition, e.g. Sr=1, Ti=1")
        self.btn_cal = QPushButton("Calibrate k from this spectrum")
        self.btn_cal.setToolTip("k-factors that give the known composition for the current spectrum "
                                "(e.g. the substrate); they are written into the k-factor field")
        self.btn_cal.clicked.connect(self.on_calibrate)
        self.sp_bin = spin(1, 1, 16, 0, 1, " px")
        self.sp_bin.setToolTip("Average maps over n × n pixels (counts per pixel stay the same)")
        self.sp_angle = spin(0.0, -360, 360, 1, 5, " °")
        self.sp_angle.setToolTip("Direction of the line profile, 0° = along x (rows averaged), 90° = along y")
        self.btn_angle = QPushButton("← interface normal")
        self.btn_angle.setToolTip("Take the direction of the profile of the image analysis")
        self.btn_angle.clicked.connect(self._take_angle)
        self.sp_bnm = spin(0.0, 0, 100, 2, 0.1, " nm")
        self.sp_bnm.setSpecialValueText("pixel size")
        self.btn_maps = QPushButton("Element maps && line scan")
        self.btn_maps.setToolTip("Maps of all fitted elements and the composition across the film "
                                 "(spectrum image needed)")
        self.btn_maps.clicked.connect(self.on_maps)
        self.grp_edx = group("EDX", [
            ("Elements", self.ed_elems), self.btn_take, ("Resolution Mn Kα", self.sp_fwhm),
            ("Background window", self.sp_bgw), ("Energy range", hbox(self.sp_emin, self.sp_emax)),
            ("Detection limit", self.sp_sig), ("Not quantified", self.ed_excl), ("k-factors", self.ed_k),
            ("Reference (at.)", self.ed_ref), self.btn_cal])

        # ---- EELS
        self.sp_e0 = spin(200.0, 20, 400, 0, 10, " kV")
        self.sp_beta = spin(20.0, 0.1, 200, 1, 1, " mrad")
        self.sp_beta.setToolTip("Collection semi-angle of the spectrometer entrance aperture")
        self.ed_edges = QLineEdit()
        self.ed_edges.setPlaceholderText("empty = find automatically, e.g. C K, Ti L, O K")
        self.ed_edges.setToolTip("Edges to evaluate: element and shell (K, L = L2,3, M = M4,5)")
        self.btn_take_e = QPushButton("Take over the edges found")
        self.btn_take_e.clicked.connect(self._take_edges)
        self.sp_pre = spin(0.0, 0, 300, 0, 5, " eV")
        self.sp_pre.setSpecialValueText("automatic")
        self.sp_pre.setToolTip("Width of the pre-edge window of the power-law background fit")
        self.sp_gap = spin(5.0, 0, 50, 1, 1, " eV")
        self.sp_gap.setToolTip("Distance of the background window to the edge onset")
        self.sp_delta = spin(60.0, 10, 500, 0, 5, " eV")
        self.sp_delta.setToolTip("Integration window after the onset (Δ); shortened before the next edge")
        self.sp_lam = spin(0.0, 0, 2000, 1, 5, " nm")
        self.sp_lam.setSpecialValueText("Malis estimate")
        self.sp_lam.setToolTip("Inelastic mean free path for the absolute thickness; default: Malis formula "
                               "from the quantified composition")
        self.sp_cut = spin(200.0, 50, 2000, 0, 50, " eV")
        self.sp_cut.setToolTip("Upper limit of the total intensity in t/λ = ln(I_total / I_zero-loss)")
        self.ed_kappa = QLineEdit()
        self.ed_kappa.setPlaceholderText("e.g. O K=1.1, Ti L=0.9 (default 1)")
        self.ed_kappa.setToolTip("Sensitivity factors κ multiplying I/σ of an edge (from a reference)")
        self.ed_sigma = QLineEdit()
        self.ed_sigma.setPlaceholderText("cross sections in barn, e.g. O K=1500")
        self.ed_sigma.setToolTip("Own cross sections σ(β, Δ) in barn instead of the rough built-in model")
        self.ed_ref_e = QLineEdit()
        self.ed_ref_e.setPlaceholderText("known composition, e.g. Sr=1, Ti=1, O=3")
        self.btn_cal_e = QPushButton("Calibrate κ from this spectrum")
        self.btn_cal_e.clicked.connect(self.on_calibrate)
        self.btn_tmap = QPushButton("t/λ map (low loss)")
        self.btn_tmap.setToolTip("Relative thickness of every pixel of a low-loss spectrum image")
        self.btn_tmap.clicked.connect(self.on_thickness_map)
        self.grp_eels = group("EELS", [
            ("High tension", self.sp_e0), ("Collection angle", self.sp_beta),
            ("Edges", self.ed_edges), self.btn_take_e, ("Background window", self.sp_pre),
            ("Gap to onset", self.sp_gap), ("Integration Δ", self.sp_delta),
            ("t/λ up to", self.sp_cut), ("λ", self.sp_lam), ("κ factors", self.ed_kappa),
            ("σ (barn)", self.ed_sigma), ("Reference (at.)", self.ed_ref_e), self.btn_cal_e,
            info_label("Without own cross sections the composition uses a rough dipole model (±30–50 %). "
                       "Ratios between regions are more reliable than absolute values; calibrate on a "
                       "reference of known composition for quotable numbers. Core-loss quantification "
                       "needs t/λ < 0.8.")])

        # ---- maps and line scan (both modes)
        self.grp_maps = group("Maps && line scan (spectrum image)", [
            info_label("EDX: main line of every fitted element (window minus side bands). EELS: integrated "
                       "edge with a power-law background per pixel; bin noisy maps."),
            ("Smoothing", self.sp_bin), ("Profile direction", hbox(self.sp_angle, self.btn_angle)),
            ("Profile bin", self.sp_bnm), self.btn_maps, self.btn_tmap])

        # ---- export
        self.btn_save_spec = QPushButton("Save spectrum + fit (.csv, .png)")
        self.btn_save_spec.clicked.connect(self.on_save_spectrum)
        self.btn_save_res = QPushButton("Save EDX / EELS results (.csv)")
        self.btn_save_res.clicked.connect(self.on_save_results)
        self.btn_save_maps = QPushButton("Save maps / line scan (.csv, .png)")
        self.btn_save_maps.clicked.connect(self.on_save_maps)
        self.grp_export = group("Spectroscopy export", [self.btn_save_spec, self.btn_save_res, self.btn_save_maps])

        self._changed = debounced(self.tem, lambda: self.analyse(quiet=True), 500)
        for w in (self.sp_shift, self.sp_fwhm, self.sp_bgw, self.sp_emin, self.sp_emax, self.sp_sig, self.sp_e0,
                  self.sp_beta, self.sp_pre, self.sp_gap, self.sp_delta, self.sp_lam, self.sp_cut):
            w.valueChanged.connect(self._changed)
        for w in (self.ed_elems, self.ed_excl, self.ed_k, self.ed_edges, self.ed_kappa, self.ed_sigma):
            w.editingFinished.connect(self._changed)
        self.chk_region.toggled.connect(self._changed)
        self.chk_log.toggled.connect(lambda *_: self.draw())
        remember("tem_spectra", {"mode": self.cb_mode, "fwhm": self.sp_fwhm, "bgw": self.sp_bgw,
                                 "emin": self.sp_emin, "emax": self.sp_emax, "sig": self.sp_sig,
                                 "excl": self.ed_excl, "k": self.ed_k, "e0": self.sp_e0,
                                 "beta": self.sp_beta, "delta": self.sp_delta, "gap": self.sp_gap,
                                 "cut": self.sp_cut, "kappa": self.ed_kappa, "sigma": self.ed_sigma,
                                 "region": self.chk_region, "log": self.chk_log})

    def groups(self) -> list:
        return [self.grp_common, self.grp_edx, self.grp_eels, self.grp_maps, self.grp_export]

    # --------------------------------------------------------------- pages
    def _build_pages(self):
        self.plot = PlotWidget(figsize=(8, 6))
        gs = self.plot.figure.add_gridspec(2, 1, height_ratios=[3, 1])
        self.ax = self.plot.figure.add_subplot(gs[0])
        self.ax_sub = self.plot.figure.add_subplot(gs[1])
        self.table = ResultsTable(HEADER)
        page = QSplitter(Qt.Vertical)
        page.addWidget(self.plot)
        page.addWidget(self.table)
        page.setSizes([560, 200])
        self.page_spec = page
        self.plot_maps = PlotWidget(figsize=(9, 6))
        self.pages_list = [(self.page_spec, "EDX / EELS"), (self.plot_maps, "Maps && line scan")]

    def pages(self) -> list:
        return self.pages_list

    # --------------------------------------------------------------- mode, source
    def mode(self) -> str:
        return self.cb_mode.currentText()

    def _show_mode(self):
        edx = self.mode() == "EDX"
        self.grp_edx.setVisible(edx)
        self.grp_eels.setVisible(not edx)
        self.btn_tmap.setVisible(not edx)

    def _on_mode(self, *_):
        self._show_mode()
        if not self._building:
            self.analyse(quiet=True)

    def set_mode(self, kind: str):
        if kind in MODES and kind != self.mode():
            self.cb_mode.blockSignals(True)
            self.cb_mode.setCurrentText(kind)
            self.cb_mode.blockSignals(False)
            self._show_mode()

    def set_image(self, image):
        """A data set was selected in the Image list of the TEM tab."""
        self.image, self.cube, self.ext, self.ext_path = image, None, None, None
        self.low_im = self.low_cube = None
        self.spec = self.edx = self.eels = self.maps = None
        if image is not None and S.is_spectral(image):
            kind = S.guess_kind(image)
            self.low_im = S.low_loss_partner(self.tem.file.images, image) if self.tem.file else None
            linked = f"\nDual EELS, energy shift from: {self.low_im.label()}" if self.low_im else ""
            self.lbl_src.setText(f"{image.label()} – {kind or 'unknown signal'}{linked}")
            self.set_mode(kind)
            self.analyse(quiet=True)
        else:
            self.lbl_src.setText("The selected data set has no energy axis: pick a spectrum or spectrum image "
                                 "in the Image list, or open a spectrum file.")
            self._clear()

    def on_roi(self):
        """The region in the Image tab was drawn or cleared."""
        if self.chk_region.isChecked() and self.ext is None and self.image is not None \
                and self.image.kind == "spectrum image":
            self.analyse(quiet=True)

    def on_open(self):
        paths = open_files(self.tem, "Open spectrum", "Spectra (*.msa *.emsa *.txt *.csv *.dat);;All files (*)",
                           multi=False, key="tem_spec_dir")
        if not paths:
            return
        p = paths[0] if isinstance(paths, (list, tuple)) else paths
        try:
            sp = S.load_spectrum_file(p)
        except Exception as exc:
            show_error(self.tem, "Open spectrum", exc, path=p)
            return
        self.ext, self.ext_path, self.cube = sp, Path(p), None
        self.low_im = self.low_cube = None
        self.lbl_src.setText(f"{Path(p).name}: {len(sp.y)} channels, {sp.e_ev[0]:.0f}–{sp.e_ev[-1]:.0f} eV"
                             f", {sp.kind or 'unknown signal'}")
        for k, w in (("E0_kV", self.sp_e0), ("beta_mrad", self.sp_beta)):
            if sp.meta.get(k):
                w.setValue(float(sp.meta[k]))
        self.set_mode(sp.kind)
        self.tem.log(f"Spectrum loaded: {Path(p).name}")
        self.analyse(quiet=False)

    def _current_spectrum(self) -> S.Spectrum:
        if self.ext is not None:
            return self.ext
        im = self.image
        if im is None or not S.is_spectral(im):
            raise ValueError("Select a spectrum or spectrum image in the Image list, or open a spectrum file.")
        if im.kind == "spectrum image":
            if self.cube is None:
                self.cube = S.cube_of(im)
            roi = self.tem.roi if self.chk_region.isChecked() else None
            return self.cube.spectrum(roi)
        return S.spectrum_of(im)

    def _low_spectrum(self):
        """Low-loss spectrum of a dual-EELS acquisition (same region), or None."""
        if self.ext is not None or self.low_im is None:
            return None
        if self.low_im.kind == "spectrum image":
            if self.low_cube is None:
                self.low_cube = S.cube_of(self.low_im)
            return self.low_cube.spectrum(self.tem.roi if self.chk_region.isChecked() else None)
        return S.spectrum_of(self.low_im)

    def _ensure_cube(self):
        if self.cube is None and self.image is not None and self.image.kind == "spectrum image" \
                and S.is_spectral(self.image):
            self.cube = S.cube_of(self.image)
        if self.cube is None:
            raise ValueError("Maps and line scans need a spectrum image (energy, y, x) from a .dm3 / .dm4 file.")
        return self.cube

    # --------------------------------------------------------------- settings
    def _names(self, text: str) -> tuple:
        return tuple(s for s, _ in E.parse_elements(text)) if text.strip() else ()

    def edx_settings(self) -> E.Settings:
        return E.Settings(fwhm_mn=self.sp_fwhm.value(), bg_width_ev=self.sp_bgw.value(),
                          e_min_ev=self.sp_emin.value() * 1e3, e_max_ev=self.sp_emax.value() * 1e3,
                          min_sig=self.sp_sig.value(), shift_ev=self.sp_shift.value(),
                          exclude=self._names(self.ed_excl.text()), k=E.parse_k_factors(self.ed_k.text()))

    def eels_settings(self) -> L.Settings:
        return L.Settings(E0_kV=self.sp_e0.value(), beta_mrad=self.sp_beta.value(), shift_ev=self.sp_shift.value(),
                          pre_ev=self.sp_pre.value(), gap_ev=self.sp_gap.value(), delta_ev=self.sp_delta.value(),
                          min_sig=self.sp_sig.value(), kappa=L.parse_floats(self.ed_kappa.text()),
                          sigma_barn=L.parse_floats(self.ed_sigma.text()), lam_nm=self.sp_lam.value(),
                          cutoff_ev=self.sp_cut.value())

    # --------------------------------------------------------------- analysis
    def analyse(self, quiet=False):
        if self._building:
            return
        try:
            spec = self._current_spectrum()
        except ValueError as exc:
            if not quiet:
                show_error(self.tem, "Spectrum", exc)
            return
        try:
            if self.mode() == "EDX":
                self._run_edx(spec)
            else:
                self._run_eels(spec)
        except Exception as exc:
            if quiet:
                self.tem.log(f"  spectrum analysis: {exc}")
            else:
                show_error(self.tem, "Spectrum analysis", exc)
            return
        self.draw()

    def _run_edx(self, spec: S.Spectrum):
        st = self.edx_settings()
        text = self.ed_elems.text().strip()
        elems = E.parse_elements(text) if text else None
        res = E.evaluate(spec, elems, st)
        self.spec, self.edx, self.eels = spec, res, None
        found = ", ".join(f"{f.symbol} {f.family}" for f in res.elements)
        self.ed_elems.setPlaceholderText(f"found: {found}" if (elems is None and found) else
                                         "empty = find automatically, e.g. Sr, Ti, O or Sr L, Ti K")
        self.table.set_rows(res.rows())
        for n in res.notes:
            self.tem.log(f"  EDX note: {n}")
        comp = ", ".join(f"{c.symbol} {c.at:.1f} %" for c in res.composition)
        self.tem.log(f"EDX {spec.name or ''}: {found or 'no element above the detection limit'}"
                     + (f" | atomic: {comp}" if comp else ""))

    def _run_eels(self, spec: S.Spectrum):
        st = self.eels_settings()
        text = self.ed_edges.text().strip()
        edges = L.parse_edges(text) if text else None
        res = L.evaluate(spec, edges, st, low=self._low_spectrum())
        self.spec, self.eels, self.edx = spec, res, None
        found = ", ".join(r.edge.label for r in res.edges)
        self.ed_edges.setPlaceholderText(f"found: {found}" if (edges is None and found) else
                                         "empty = find automatically, e.g. C K, Ti L, O K")
        self.table.set_rows(res.rows())
        for n in res.notes:
            self.tem.log(f"  EELS note: {n}")
        bits = [f"t/λ {res.t_over_lambda:.2f}"] if np.isfinite(res.t_over_lambda) else []
        bits += [f"{c.label} {c.at:.1f} %" for c in res.composition]
        self.tem.log(f"EELS {spec.name or ''}: {found or 'no edge found'}" + (f" | {', '.join(bits)}" if bits else ""))

    def _take_elements(self):
        if self.edx is not None and self.edx.elements:
            self.ed_elems.setText(", ".join(f"{f.symbol} {f.family}" for f in self.edx.elements))
            self.ed_elems.editingFinished.emit()

    def _take_edges(self):
        if self.eels is not None and self.eels.edges:
            self.ed_edges.setText(", ".join(r.edge.label for r in self.eels.edges))
            self.ed_edges.editingFinished.emit()

    def _take_angle(self):
        r = getattr(self.tem, "result", None)
        if r is None:
            show_error(self.tem, "Profile direction", ValueError("Evaluate an image of the same region first."))
            return
        self.sp_angle.setValue(float(r.angle))

    def on_calibrate(self):
        try:
            if self.mode() == "EDX":
                if self.edx is None:
                    raise ValueError("Analyse a spectrum of the reference first.")
                known = E.parse_k_factors(self.ed_ref.text())
                if not known:
                    raise ValueError("Enter the known composition of the reference, e.g. Sr=1, Ti=1.")
                nets = {f.symbol: f.net for f in self.edx.elements}
                k = E.calibrate_k(nets, known)
                self.ed_k.setText(", ".join(f"{s}={v:.3f}" for s, v in k.items()))
                self.ed_k.editingFinished.emit()
                self.tem.log("k-factors from the reference: " + self.ed_k.text())
            else:
                if self.eels is None:
                    raise ValueError("Analyse a spectrum of the reference first.")
                known = E.parse_k_factors(self.ed_ref_e.text())
                if not known:
                    raise ValueError("Enter the known composition of the reference, e.g. Sr=1, Ti=1, O=3.")
                k = L.calibrate_kappa(self.eels.edges, self.eels.settings, known)
                self.ed_kappa.setText(", ".join(f"{s}={v:.3f}" for s, v in k.items()))
                self.ed_kappa.editingFinished.emit()
                self.tem.log("κ factors from the reference: " + self.ed_kappa.text())
        except Exception as exc:
            show_error(self.tem, "Calibration", exc)

    # --------------------------------------------------------------- maps and line scans
    def _px(self):
        c = self.cube
        return (c.pixel_nm, "nm") if c.pixel_nm else (1.0, "px")

    def on_maps(self):
        try:
            cube = self._ensure_cube()
            mode = self.mode()
            px, unit = self._px()
            angle, bin_px = self.sp_angle.value(), int(self.sp_bin.value())
            bnm = self.sp_bnm.value() or None
            roi = self.tem.roi if (self.chk_region.isChecked() and cube.pixel_nm) else None
            if mode == "EDX":
                st = self.edx_settings()
                items = ([(f.symbol, f.family) for f in self.edx.elements] if self.edx is not None and
                         self.edx.elements else E.parse_elements(self.ed_elems.text()))
                if not items:
                    raise ValueError("No elements: analyse the spectrum first or enter the elements.")
                job = self._edx_job(cube, items, st, bin_px, px, angle, roi, bnm, unit)
            else:
                st = self.eels_settings()
                edges = ([r.edge for r in self.eels.edges] if self.eels is not None and self.eels.edges
                         else L.parse_edges(self.ed_edges.text()))
                if not edges:
                    raise ValueError("No edges: analyse the spectrum first or enter the edges.")
                low = self._low_spectrum()
                lz = L.zero_loss(low) if low is not None else None
                if lz is not None and lz.ok:              # dual EELS: same shift as for the spectrum
                    st = replace(st, shift_ev=st.shift_ev - lz.position)
                job = self._eels_job(cube, edges, st, bin_px, px, angle, roi, bnm, unit)
        except Exception as exc:
            show_error(self.tem, "Maps", exc)
            return
        self.tem.log("Computing maps …")
        run_async(self.tem, job, self._maps_done, buttons=(self.btn_maps,))

    @staticmethod
    def _edx_job(cube, items, st, bin_px, px, angle, roi, bnm, unit):
        def spectral_maps():
            maps = {}
            for sym, fam in items:
                m = E.element_map(cube, sym, fam, st)
                maps[f"{sym} {fam}"] = E.smooth_map(m, bin_px)
            by_sym = {k.split()[0]: v for k, v in maps.items()}
            scan = E.composition_profile(by_sym, px, angle, roi, bnm, st)
            return {"kind": "EDX", "maps": maps, "scan": scan, "unit": unit, "px": px,
                    "py": cube.pixel_y_nm or px, "label": "net counts per pixel", "angle": angle,
                    "roi": roi}
        return spectral_maps

    @staticmethod
    def _eels_job(cube, edges, st, bin_px, px, angle, roi, bnm, unit):
        def spectral_maps():
            maps, emap = {}, {}
            for k, ed in enumerate(edges):
                prev = edges[k - 1].onset if k > 0 else None
                nxt = edges[k + 1].onset if k + 1 < len(edges) else None
                maps[ed.name] = L.edge_map(cube, ed, st, bin_px, prev, nxt)
                emap[ed.label] = maps[ed.name]
            scan = L.composition_profile(emap, {e.label: e for e in edges}, px, st, angle, roi, bnm)
            return {"kind": "EELS", "maps": maps, "scan": scan, "unit": unit, "px": px,
                    "py": cube.pixel_y_nm or px, "label": "edge intensity (counts per pixel)",
                    "angle": angle, "roi": roi}
        return spectral_maps

    def on_thickness_map(self):
        try:
            cube = self._ensure_cube()
            st = self.eels_settings()
            px, unit = self._px()
            cut = st.cutoff_ev
            lam = st.lam_nm
        except Exception as exc:
            show_error(self.tem, "t/λ map", exc)
            return

        def thickness_job():
            t = L.thickness_map(cube, cut)
            maps = {"t/λ": t}
            if lam > 0:
                maps["thickness (nm)"] = t * lam
            return {"kind": "t/λ", "maps": maps, "scan": None, "unit": unit, "px": px,
                    "py": cube.pixel_y_nm or px, "label": "", "angle": 0.0, "roi": None}
        self.tem.log("Computing t/λ map …")
        run_async(self.tem, thickness_job, self._maps_done, buttons=(self.btn_tmap,))

    def _maps_done(self, res):
        self.maps = res
        self.tem.log(f"{res['kind']} maps: " + ", ".join(res["maps"]))
        self.draw_maps()
        self.tem.tabs.setCurrentWidget(self.plot_maps)

    # --------------------------------------------------------------- plots
    def _clear(self):
        for ax in (self.ax, self.ax_sub):
            ax.clear()
        self.plot.draw()
        self.table.set_rows([])
        self.plot_maps.figure.clear()
        self.plot_maps.draw()

    def draw(self):
        if not hasattr(self, "ax"):       # a remembered check box fires before the plot pages exist
            return
        for ax in (self.ax, self.ax_sub):
            ax.clear()
        if self.edx is not None:
            self._draw_edx()
        elif self.eels is not None:
            self._draw_eels()
        self.plot.draw()
        if self.maps is not None:
            self.draw_maps()

    def _log_axes(self, ax, y):
        if self.chk_log.isChecked():
            pos = y[y > 0]
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(0.5, float(pos.min()) * 0.8) if pos.size else 0.5)
        else:
            ax.set_yscale("linear")

    def _draw_edx(self):
        r, ax, sub = self.edx, self.ax, self.ax_sub
        s = r.spectrum
        e = s.e_kev
        shift = r.settings.shift_ev
        ax.plot(e, s.y, "-", color="0.6", lw=0.8, label="spectrum")
        ax.plot(e, r.background, "--", color="#55A868", lw=1.0, label="background (SNIP)")
        ax.plot(e, r.model, "-", color="#C44E52", lw=1.2, label="fit")
        lo, hi = r.fit_range
        top = float(max(s.y[(s.e_ev >= lo) & (s.e_ev <= hi)].max(initial=1.0), 1.0))
        for k, f in enumerate(r.elements):
            col = COLOURS[k % len(COLOURS)]
            for lab, e0, w in f.lines:
                x = (e0 + shift) / 1e3
                if not (lo / 1e3 <= x <= hi / 1e3):
                    continue
                i = int(np.argmin(np.abs(e - x)))
                yv = max(r.model[i], s.y[i], 1.0)
                ax.plot([x, x], [r.background[i], yv], "-", color=col, lw=0.7, alpha=0.8)
                ax.annotate(lab.split()[0] + " " + lab.split()[1], (x, yv), xytext=(0, 3),
                            textcoords="offset points", rotation=90, ha="center", va="bottom",
                            fontsize="x-small", color=col)
        ax.set_xlim(lo / 1e3, hi / 1e3)
        ax.set_ylabel("counts")
        ax.set_title(f"EDX {s.name}" + (f" ({s.pixels} pixels)" if s.pixels > 1 else ""), fontsize="medium")
        ax.legend(loc="upper right", fontsize="small")
        self._log_axes(ax, s.y)
        if not self.chk_log.isChecked():
            ax.set_ylim(0, top * 1.35)
        m = (s.e_ev >= lo) & (s.e_ev <= hi)
        res = (s.y - r.model)[m] / np.sqrt(np.maximum(r.model[m], 1.0))
        sub.axhline(0, color="0.5", lw=0.8)
        sub.plot(e[m], res, "-", color="0.3", lw=0.7)
        sub.set_xlim(lo / 1e3, hi / 1e3)
        sub.set_xlabel("energy (keV)")
        sub.set_ylabel("residual (σ)")

    def _draw_eels(self):
        r, ax, sub = self.eels, self.ax, self.ax_sub
        s = r.spectrum
        e = s.e_ev + r.settings.shift_ev
        ax.plot(e, s.y, "-", color="0.25", lw=0.9, label="spectrum")
        for k, er in enumerate(r.edges):
            col = COLOURS[k % len(COLOURS)]
            ax.axvspan(er.pre[0], er.pre[1], color="0.5", alpha=0.12, lw=0)
            ax.axvspan(er.post[0], er.post[1], color=col, alpha=0.15, lw=0)
            m = (e >= er.pre[0]) & (e <= er.post[1])
            ax.plot(e[m], r.background_curve(er, e[m]), "-", color="#C44E52", lw=1.2,
                    label="power-law background" if k == 0 else None)
            ax.annotate(er.edge.name, (er.edge.onset, float(np.interp(er.edge.onset, e, s.y))), xytext=(0, 14),
                        textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize="small",
                        color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
            net = (s.y - r.background_curve(er, e))[(e >= er.pre[1]) & (e <= er.post[1])]
            sub.plot(e[(e >= er.pre[1]) & (e <= er.post[1])], net, "-", color=col, lw=1.0, label=er.edge.name)
        ax.set_ylabel("counts")
        z = r.zlp
        tt = f"EELS {s.name}" + (f"   t/λ = {r.t_over_lambda:.2f}" if np.isfinite(r.t_over_lambda) else "")
        ax.set_title(tt, fontsize="medium")
        ax.set_xlim(e[0], e[-1])
        if r.edges:
            ax.legend(loc="upper right", fontsize="small")
        self._log_axes(ax, s.y)
        sub.axhline(0, color="0.5", lw=0.8)
        sub.set_xlim(e[0], e[-1])
        sub.set_xlabel("energy loss (eV)")
        sub.set_ylabel("net counts")
        if r.edges:
            sub.legend(loc="upper right", fontsize="x-small", ncol=min(len(r.edges), 4))
        if z is not None and z.ok:
            ax.annotate(f"ZLP FWHM {z.fwhm:.2f} eV", (0, float(np.interp(0, e, s.y))), xytext=(8, 0),
                        textcoords="offset points", fontsize="small", va="center")

    def draw_maps(self):
        fig = self.plot_maps.figure
        fig.clear()
        d = self.maps
        if d is None:
            self.plot_maps.draw()
            return
        names = list(d["maps"])
        n = len(names)
        rows = 2 if d["scan"] is not None else 1
        gs = fig.add_gridspec(rows, n)
        for k, name in enumerate(names):
            ax = fig.add_subplot(gs[0, k])
            img = np.asarray(d["maps"][name], float)
            ny, nx = img.shape
            ext = [0, nx * d["px"], ny * d["py"], 0]
            lo, hi = np.nanpercentile(img, [1, 99.5]) if np.isfinite(img).any() else (0, 1)
            im = ax.imshow(img, cmap="viridis", extent=ext, vmin=lo, vmax=hi,
                           aspect="equal" if ny > 4 else "auto", interpolation="nearest")
            ax.set_title(name, fontsize="medium")
            ax.set_xlabel(f"x ({d['unit']})")
            if k == 0:
                ax.set_ylabel(f"y ({d['unit']})")
            fig.colorbar(im, ax=ax, shrink=0.75)
            if d.get("roi") is not None:
                x0, x1, y0, y1 = d["roi"]
                ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "--", color="c", lw=0.9)
        if d["scan"] is not None:
            sc = d["scan"]
            ax = fig.add_subplot(gs[1, :])
            for k, (sym, y) in enumerate(sc.at.items()):
                ax.plot(sc.s, y, "-", lw=1.4, color=COLOURS[k % len(COLOURS)], label=sym)
            ax.set_xlabel(f"position along {sc.angle:.0f}° ({d['unit']})")
            ax.set_ylabel("atomic % (not excluded elements)")
            if sc.at:
                ax.legend(loc="best", fontsize="small", ncol=min(len(sc.at), 4))
            note = ("uncalibrated k-factors" if d["kind"] == "EDX" else "rough model cross sections")
            ax.set_title(f"composition across the film ({note})", fontsize="medium")
        self.plot_maps.draw()

    # --------------------------------------------------------------- export
    def _out_dir(self) -> Path:
        base = self.ext_path.parent if self.ext_path is not None else self.tem.file.path.parent
        d = base / "output"
        d.mkdir(exist_ok=True)
        return d

    def _stem(self) -> str:
        if self.ext_path is not None:
            return self.ext_path.stem
        t = self.tem
        return t.file.path.stem + (f"_{t.image.index}" if len(t.file.images) > 1 else "")

    def _meta(self, content: str) -> dict:
        t = self.tem
        meta = {"Content": content, "Evaluated": now(), "Analysis": self.mode(),
                "File": self.ext_path.name if self.ext_path is not None else t.file.path.name}
        if self.spec is not None:
            meta["Spectrum"] = self.spec.name
            meta["Summed pixels"] = self.spec.pixels
        if self.mode() == "EDX":
            st = self.edx_settings()
            meta.update({"Resolution Mn Ka (eV)": st.fwhm_mn, "Background window (eV)": st.bg_width_ev,
                         "Energy offset (eV)": st.shift_ev, "k-factors": self.ed_k.text() or "all 1"})
        else:
            st = self.eels_settings()
            meta.update({"High tension (kV)": st.E0_kV, "Collection angle (mrad)": st.beta_mrad,
                         "Integration window (eV)": st.delta_ev, "Energy offset (eV)": st.shift_ev})
        return meta

    def _need(self, what):
        if self.spec is None or (self.edx is None and self.eels is None):
            raise ValueError(f"Analyse a spectrum first ({what}).")

    def on_save_spectrum(self):
        try:
            self._need("spectrum")
            if self.edx is not None:
                r = self.edx
                cols = [("Energy", "eV", "", r.spectrum.e_ev), ("Counts", "", "sum of pixels", r.spectrum.y),
                        ("Background", "", "SNIP", r.background), ("Fit", "", "background + lines", r.model)]
            else:
                r = self.eels
                s = r.spectrum
                cols = [("Energy loss", "eV", "zero loss at 0" if (r.zlp is not None and r.zlp.ok) or np.isfinite(r.low_shift) else "", s.e_ev),
                        ("Counts", "", "sum of pixels", s.y)]
                for er in r.edges:
                    bgc = np.where((s.e_ev >= er.pre[0]) & (s.e_ev <= er.post[1]),
                                   r.background_curve(er, s.e_ev + r.settings.shift_ev), np.nan)
                    cols.append((f"Background {er.edge.name}", "", "power law", bgc))
            p = self._out_dir() / f"{self._stem()}_{self.mode()}_spectrum.csv"
            write_origin(p, self._meta(f"{self.mode()} spectrum"), cols)
            save_canvas(self.plot.figure, p.with_suffix(".png"), self.tem.export.dpi(), size=(9, 6))
            self.tem.log(f"Spectrum saved: {p}")
        except Exception as exc:
            show_error(self.tem, "Save spectrum", exc)

    def on_save_results(self):
        try:
            self._need("results")
            rows = (self.edx or self.eels).rows()
            df = pd.DataFrame(rows, columns=["Quantity", "Value", "Error", "Unit", "Note"])
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
            df["Error"] = pd.to_numeric(df["Error"], errors="coerce")
            p = self._out_dir() / f"{self._stem()}_{self.mode()}_results.csv"
            write_frame(p, self._meta(f"{self.mode()} results"), df)
            self.tem.log(f"Results saved: {p}")
        except Exception as exc:
            show_error(self.tem, "Save results", exc)

    def on_save_maps(self):
        try:
            if self.maps is None:
                raise ValueError("Compute maps first.")
            d = self.maps
            stem = self._out_dir() / f"{self._stem()}_{d['kind'].replace('/', '')}"
            if d["scan"] is not None:
                sc = d["scan"]
                cols = [("Position", d["unit"], f"along {sc.angle:.1f} deg", sc.s)]
                cols += [(f"Atomic {k}", "%", "", v) for k, v in sc.at.items()]
                inten = sc.nets if hasattr(sc, "nets") else sc.intensity
                cols += [(f"Intensity {k}", "counts", "mean per pixel", v) for k, v in inten.items()]
                write_origin(stem.with_name(stem.name + "_linescan.csv"), self._meta("line scan"), cols)
            for name, img in d["maps"].items():
                safe = "".join(ch if ch.isalnum() else "_" for ch in name)
                pd.DataFrame(np.asarray(img, float)).to_csv(stem.with_name(f"{stem.name}_map_{safe}.csv"),
                                                            header=False, index=False)
            save_canvas(self.plot_maps.figure, stem.with_name(stem.name + "_maps.png"), self.tem.export.dpi(),
                        size=(9, 6))
            self.tem.log(f"Maps / line scan saved in {stem.parent}")
        except Exception as exc:
            show_error(self.tem, "Save maps", exc)
