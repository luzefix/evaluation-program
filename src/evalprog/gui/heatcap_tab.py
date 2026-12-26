"""Heat-capacity tab: Quantum Design PPMS heat-capacity files (relaxation method).

Implemented: reading (one list entry per file and magnetic field), addenda subtraction (as stored in
the file, or total minus a measured addenda file), normalisation (per mole / gram / mole of atoms),
C/T against T² (Sommerfeld γ, Debye β and θ_D, N(E_F)), phonon background (Debye, Debye + Einstein,
odd polynomial, or a non-magnetic reference file), magnetic entropy, two-level Schottky anomaly,
transition detection (peaks and steps) with the equal-entropy construction for T_c, export and
database / elabFTW / chair-drive archive (shared SaveToDB group).
All numerics live in :mod:`evalprog.core.heatcap`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QTabWidget, QWidget

from evalprog.core.export import save_canvas, write_frame, write_origin
from evalprog.core.heatcap import analysis as hca
from evalprog.core.heatcap.io import HCData, UNIT_FACTORS, read_hc_dat, split_by_field
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced, evaluated_comparison, output_dir, remember
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, open_files, scroll_panel,
                      show_error, spin)

SRC_FILE = "as stored in file (sample HC)"
SRC_REF = "total HC − addenda file"
BG_FIT = "model fit"
BG_REF = "non-magnetic reference file"


class HeatCapacityTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries: list[dict] = []     # one per file and field: key, data, idx, B, label
        self.how: dict = {}               # entry key -> analysis step (settings used) of each of them
        self.analysis: dict = {}          # entry key -> results of the analyses (low, bg, schottky, ...)
        self.rows: dict = {}              # (curve, quantity) -> table row
        self.addenda: HCData | None = None
        self.bgref: HCData | None = None
        self._norm_note = ""
        self._build()

    # ------------------------------------------------------------ layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_add, self.on_remove, self.on_clear, checkable=True, min_height=130,
                                   hint="PPMS heat-capacity .dat files (relaxation method). A file with several "
                                        "magnetic fields gives one entry per field. Ticked curves are plotted; "
                                        "the highlighted one is analysed and exported.")
        self.list = self.files.list
        self.list.itemChanged.connect(lambda *_: self.redraw())
        self.list.currentItemChanged.connect(lambda *_: (self._follow_sample(), self.redraw()))
        lay.addWidget(self.files.group)

        # ---- 2 sample, addenda, normalisation
        self.sp_mass = spin(0.0, 0, 1e6, 4, 0.1, " mg")
        self.sp_molar = spin(0.0, 0, 1e5, 3, 1, " g/mol")
        self.sp_atoms = spin(1.0, 0.01, 1000, 2, 1)
        self.cb_norm = combo(hca.NORM_MODES, "J/(mol K)")
        self.btn_hdr = QPushButton("Mass from file header")
        self.btn_hdr.clicked.connect(self.on_from_header)
        self.cb_unit = combo(["unit as in file"] + list(UNIT_FACTORS))
        self.cb_unit.setToolTip("Only needed for plain text tables or files whose unit is not in the column name")
        self.cb_src = combo([SRC_FILE, SRC_REF])
        self.btn_add = QPushButton("Load addenda file …")
        self.btn_add.clicked.connect(self.on_load_addenda)
        self.lbl_add = info_label("")
        self.sp_ascale = spin(1.0, 0, 100, 4, 0.01)
        later = debounced(self, self.redraw)
        for w in (self.sp_mass, self.sp_molar, self.sp_atoms, self.sp_ascale):
            w.valueChanged.connect(later)
        self.cb_norm.currentIndexChanged.connect(self.redraw)
        self.cb_src.currentIndexChanged.connect(self.redraw)
        lay.addWidget(group("2  Sample, addenda, normalisation", [
            ("Mass", self.sp_mass), ("Molar mass (per f.u.)", self.sp_molar), ("Atoms per f.u.", self.sp_atoms),
            self.btn_hdr, ("Normalise to", self.cb_norm), ("Heat-capacity unit", self.cb_unit),
            ("Sample HC from", self.cb_src), self.btn_add, self.lbl_add, ("Scale of addenda", self.sp_ascale),
            info_label("'As stored': the file's own sample HC (addenda already subtracted by MultiVu). "
                       "'Total − addenda file': total HC minus an empty-puck measurement, interpolated "
                       "onto the sample temperatures (same field if the addenda file has several). "
                       "Per mole needs mass and molar mass.")]))

        # ---- 3 low-T fit
        self.sp_fit_tmin = spin(0.0, 0, 1000, 2, 0.5, " K")
        self.sp_fit_tmax = spin(10.0, 0.1, 1000, 2, 0.5, " K")
        self.chk_quartic = QCheckBox("+ δT⁴ term")
        self.chk_nuc = QCheckBox("+ nuclear A/T³ term")
        self.chk_weighted = QCheckBox("weight with the measurement errors")
        self.btn_low = QPushButton("Fit C/T = γ + βT²")
        self.btn_low.clicked.connect(self.on_low_fit)
        lay.addWidget(group("3  Sommerfeld γ and Debye θ_D (low T)", [
            ("T range", hbox(self.sp_fit_tmin, self.sp_fit_tmax)), self.chk_quartic, self.chk_nuc,
            self.chk_weighted, self.btn_low,
            info_label("γ electronic, β lattice: θ_D = (12π⁴ n R / 5β)^⅓ with n = atoms per f.u. "
                       "N(E_F) = 3γ/(π²k_B²) per f.u. and eV. Needs per-mole data.")]))

        # ---- 4 phonon background / magnetic part
        self.cb_bg = combo([BG_FIT, BG_REF])
        self.cb_model = combo(hca.BACKGROUND_MODELS)
        self.sp_bg_lo = spin(2.0, 0, 2000, 1, 5, " K")
        self.sp_bg_hi = spin(300.0, 0, 2000, 1, 5, " K")
        self.sp_ex_lo = spin(0.0, 0, 2000, 1, 1, " K")
        self.sp_ex_hi = spin(0.0, 0, 2000, 1, 1, " K")
        self.btn_bgref = QPushButton("Load reference file …")
        self.btn_bgref.clicked.connect(self.on_load_bgref)
        self.lbl_bgref = info_label("")
        self.sp_rmass = spin(0.0, 0, 1e6, 4, 0.1, " mg")
        self.sp_rmolar = spin(0.0, 0, 1e5, 3, 1, " g/mol")
        self.sp_rscale = spin(1.0, 0, 100, 4, 0.01)
        self.btn_bg = QPushButton("Fit / apply background")
        self.btn_bg.clicked.connect(self.on_background)
        self.cb_bg.currentIndexChanged.connect(self.redraw)
        self.sp_rscale.valueChanged.connect(later)
        lay.addWidget(group("4  Phonon background (non-magnetic part)", [
            ("Method", self.cb_bg), ("Model", self.cb_model), ("Fit T range", hbox(self.sp_bg_lo, self.sp_bg_hi)),
            ("Exclude (transition)", hbox(self.sp_ex_lo, self.sp_ex_hi)), self.btn_bgref, self.lbl_bgref,
            ("Reference mass", self.sp_rmass), ("Reference molar mass", self.sp_rmolar),
            ("Scale of reference", self.sp_rscale), self.btn_bg,
            info_label("Fit: the model is fitted outside the excluded range and C − C_bg is the magnetic "
                       "(or other anomalous) part. The Debye part carries the full 3nR; "
                       "'Debye + Einstein' also fits the fraction in the Einstein mode. "
                       "Reference: a non-magnetic analogue compound (normalised with its own mass and molar mass).")]))

        # ---- 5 entropy / Schottky
        self.sp_s1 = spin(0.3, 0, 2000, 2, 0.5, " K")
        self.sp_s2 = spin(30.0, 0, 2000, 2, 1, " K")
        self.sp_J = spin(0.5, 0, 20, 1, 0.5)
        self.sp_nmag = spin(1.0, 0, 100, 2, 1)
        self.cb_extrap = combo(["C/T = a + bT² (lowest points)", "C/T constant", "none (S = 0 at lowest T)"])
        self.btn_entropy = QPushButton("Magnetic entropy ΔS = ∫(C − C_bg)/T dT")
        self.btn_entropy.clicked.connect(self.on_entropy)
        self.sp_sch_lo = spin(0.3, 0, 2000, 2, 0.5, " K")
        self.sp_sch_hi = spin(10.0, 0, 2000, 2, 0.5, " K")
        self.sp_ratio = spin(1.0, 0.01, 100, 2, 1)
        self.btn_sch = QPushButton("Fit Schottky anomaly")
        self.btn_sch.clicked.connect(self.on_schottky)
        for w in (self.sp_J, self.sp_nmag):
            w.valueChanged.connect(later)
        lay.addWidget(group("5  Entropy and Schottky anomaly", [
            ("Entropy range", hbox(self.sp_s1, self.sp_s2)), ("Extrapolation to 0 K", self.cb_extrap),
            ("Ion spin / J", self.sp_J), ("Magnetic ions per f.u.", self.sp_nmag), self.btn_entropy,
            ("Schottky fit range", hbox(self.sp_sch_lo, self.sp_sch_hi)),
            ("Degeneracy ratio g₁/g₀", self.sp_ratio), self.btn_sch,
            info_label("ΔS is compared with n·R·ln(2J+1). The Schottky fit uses the magnetic part "
                       "(needs the background of step 4).")]))

        # ---- 6 transitions
        self.sp_win = spin(1.0, 0.05, 100, 2, 0.5, " K")
        self.sp_rel = spin(3.0, 0.1, 100, 1, 1, " %")
        self.btn_detect = QPushButton("Detect transitions (peaks / steps in C/T)")
        self.btn_detect.clicked.connect(self.on_detect)
        self.sp_tguess = spin(0.0, 0, 2000, 3, 0.1, " K")
        self.sp_flank = spin(2.0, 0.05, 500, 2, 0.5, " K")
        self.sp_gap = spin(0.3, 0, 100, 2, 0.1, " K")
        self.sp_gamman = spin(0.0, 0, 1e4, 3, 1, " mJ/(mol K²)")
        self.btn_jump = QPushButton("T_c and jump ΔC (equal-entropy construction)")
        self.btn_jump.clicked.connect(self.on_jump)
        lay.addWidget(group("6  Transitions (T_c, T_N)", [
            ("Smoothing window", self.sp_win), ("Min. size (of median C/T)", self.sp_rel), self.btn_detect,
            ("T_c start value", self.sp_tguess), ("Fit window each side", self.sp_flank),
            ("Excluded ± around T_c", self.sp_gap), ("γ_n for ΔC/γ_nT_c", self.sp_gamman), self.btn_jump,
            info_label("Peaks (λ-type, first order, antiferromagnet): T at the maximum of C/T, "
                       "FWHM, steepest slopes. Steps (superconductor): T of steepest drop. "
                       "The equal-entropy construction fits straight lines of C/T on both sides "
                       "of T_c; γ_n empty = γ of the low-T fit.")]))

        # ---- export
        self.btn_csv = QPushButton("Save curves (.csv)")
        self.btn_csv.clicked.connect(self.on_save_curves)
        self.btn_res = QPushButton("Save results (.csv)")
        self.btn_res.clicked.connect(self.on_save_results)
        self.btn_fig = QPushButton("Save figure (.png)")
        self.btn_fig.clicked.connect(self.on_save_fig)
        self.export = ExportGroup(self._out_folder, [self.btn_csv, self.btn_res, self.btn_fig])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("Heat capacity", self.db_record, self, figure=lambda: self._current_figure(),
                           title=lambda: f"Heat capacity: {self._cur_name()}")
        lay.addWidget(self.db.group)

        # ---- display + plots
        self.chk_logT = QCheckBox("log T axis")
        self.chk_logC = QCheckBox("log C axis")
        self.chk_err = QCheckBox("error bars")
        self.chk_err.setChecked(True)
        for w in (self.chk_logT, self.chk_logC, self.chk_err):
            w.toggled.connect(self.redraw)
        self.lbl_info = info_label("")
        self.tabs = QTabWidget()
        self.pl_c = PlotWidget()
        self.pl_ct2 = PlotWidget()
        self.pl_ct = PlotWidget()
        self.pl_s = PlotWidget()
        self.pl_m = PlotWidget(figsize=(8, 8))
        self.table = ResultsTable(["Curve", "Quantity", "Value", "±", "Unit", "Note"])
        from .common import tab_page
        top = hbox(self.chk_logT, self.chk_logC, self.chk_err)
        self.tabs.addTab(tab_page([top, self.lbl_info], self.pl_c), "C(T)")
        self.tabs.addTab(self.pl_ct2, "C/T vs T²")
        self.tabs.addTab(self.pl_ct, "C/T vs T")
        self.tabs.addTab(self.pl_s, "Entropy")
        self.tabs.addTab(self.pl_m, "Magnetic part")
        self.tabs.addTab(self.table, "Results")
        self.cmp = evaluated_comparison(self.log, self.export.dpi, "heat_capacity_comparison", {"B": "field"})
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(lambda *_: self.redraw())
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda _r, k, _t: (str(k).rsplit("|", 1)[0], None) if k else None)
        remember("heatcap", {"fit_tmax": self.sp_fit_tmax, "norm": self.cb_norm, "bg_model": self.cb_model,
                             "win": self.sp_win, "rel": self.sp_rel, "flank": self.sp_flank, "gap": self.sp_gap})

    # ------------------------------------------------------------ files
    def on_add(self):
        paths = open_files(self, "Open heat-capacity files", "Heat capacity (*.dat *.csv *.txt);;All files (*)",
                           multi=True, key="hc_dir")
        for p in paths:
            self.add_file(p)

    def load(self, path):
        """Entry point used by the Database tab ('open in tab')."""
        self.add_file(path)

    def _unit_override(self):
        t = self.cb_unit.currentText()
        return t if t in UNIT_FACTORS else None

    def add_file(self, path):
        if any(str(e["data"].path) == str(path) for e in self.entries):
            return
        try:
            d = read_hc_dat(path, self._unit_override())
        except Exception as exc:
            show_error(self, f"Could not read {Path(path).name}", exc, path=path)
            return
        groups = split_by_field(d.B_T) if d.has_field else [(0.0, np.arange(d.n))]
        for b, idx in groups:
            lab = f"{d.path.name} | {b:g} T" if len(groups) > 1 or d.has_field else d.path.name
            e = {"key": f"{d.path}|{b:.4f}", "data": d, "idx": idx, "B": b, "label": lab,
                 "short": f"{b:g} T" if d.has_field else d.path.stem}
            self.entries.append(e)
            self.files.add_item(f"{lab}  [{len(idx)} points, {d.T[idx].min():.3g}–{d.T[idx].max():.3g} K]",
                                data=e["key"], tip=str(d.path))
        self.log(f"Loaded {d.path.name}: {d.n} points, {len(groups)} field(s), unit {d.unit}"
                 + (f", header mass {d.sample.mass_mg:g} mg" if d.sample.mass_mg else ""))
        if len(self.entries) == len(groups):          # first file: pre-fill sample data
            self.on_from_header(quiet=True)
        # the new file becomes the highlighted one; its sample is recognised or asked for
        self.list.setCurrentRow(self.list.count() - len(groups))
        self.db.set_source(d.path)
        self.auto_evaluate(self.entries[-len(groups):])
        self.redraw()

    def _follow_sample(self):
        """Sample field shows the sample of the highlighted file."""
        e = self._cur()
        if e is not None:
            self.db.set_source(e["data"].path)

    def auto_evaluate(self, entries):
        """Standard numbers of newly loaded curves without pressing buttons: transitions (T_peak /
        T_step) and the low-temperature fit γ, β (θ_D). Failures only go to the log; the buttons
        redo them with other settings."""
        cur = self.list.currentRow()
        keys = [e["key"] for e in entries]
        self._batch = True          # no redraw per curve (a file with many fields froze the window)
        try:
            for r in range(self.list.count()):
                if self.list.item(r).data(Qt.UserRole) not in keys:
                    continue
                self.list.blockSignals(True)
                self.list.setCurrentRow(r)
                self.list.blockSignals(False)
                for fn in (self._detect, self._low_fit):
                    try:
                        fn()
                    except Exception as exc:
                        self.log(f"  (automatic) {exc}")
        finally:
            self._batch = False
        self._refresh_table()
        self.list.blockSignals(True)
        self.list.setCurrentRow(cur)
        self.list.blockSignals(False)
        self.db.auto()

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.entries):
                self.analysis.pop(self.entries[r]["key"], None)
                self.how.pop(self.entries[r]["key"], None)
                del self.entries[r]
                self.files.take(r)
        self._rebuild_rows()
        self.redraw()

    def on_clear(self):
        self.entries.clear()
        self.analysis.clear()
        self.how.clear()
        self.rows.clear()
        self.files.clear()
        self.table.set_rows([])
        self.redraw()

    def on_from_header(self, quiet=False):
        e = self._cur()
        if e is None:
            return
        si = e["data"].sample
        if si.mass_mg:
            self.sp_mass.setValue(si.mass_mg)
        if si.molecular_weight:
            self.sp_molar.setValue(si.molecular_weight)
        elif not quiet:
            self.log("No molar mass in the file header – enter it by hand.")
        if not si.mass_mg and not quiet:
            self.log("No sample mass in the file header – enter it by hand.")

    def _cur(self):
        it = self.list.currentItem()
        if it is None:
            return None
        key = it.data(Qt.UserRole)
        return next((e for e in self.entries if e["key"] == key), None)

    def _cur_name(self):
        e = self._cur()
        return e["data"].path.name if e else "heat capacity"

    def _ticked(self):
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.Checked:
                k = it.data(Qt.UserRole)
                out += [e for e in self.entries if e["key"] == k]
        return out

    # ------------------------------------------------------------ reference files
    def _load_ref(self, title):
        paths = open_files(self, title, "Heat capacity (*.dat *.csv *.txt);;All files (*)", key="hc_ref_dir")
        if not paths:
            return None
        try:
            return read_hc_dat(paths[0], self._unit_override())
        except Exception as exc:
            show_error(self, f"Could not read {Path(paths[0]).name}", exc, path=paths[0])
            return None

    def on_load_addenda(self):
        d = self._load_ref("Open addenda (empty puck) file")
        if d is None:
            return
        self.addenda = d
        self.lbl_add.setText(f"{d.path.name}: {d.n} points, {d.T.min():.3g}–{d.T.max():.3g} K")
        self.cb_src.setCurrentText(SRC_REF)
        self.log(f"Addenda file {d.path.name}")
        self.redraw()

    def on_load_bgref(self):
        d = self._load_ref("Open non-magnetic reference file")
        if d is None:
            return
        self.bgref = d
        if d.sample.mass_mg:
            self.sp_rmass.setValue(d.sample.mass_mg)
        if d.sample.molecular_weight:
            self.sp_rmolar.setValue(d.sample.molecular_weight)
        self.lbl_bgref.setText(f"{d.path.name}: {d.n} points, {d.T.min():.3g}–{d.T.max():.3g} K")
        self.cb_bg.setCurrentText(BG_REF)
        self.log(f"Reference file {d.path.name} – check its mass and molar mass")
        self.redraw()

    # ------------------------------------------------------------ data pipeline
    def _factor(self):
        """(factor from J/K, unit text); falls back to J/K when mass / molar mass are missing."""
        try:
            f, u = hca.norm_factor(self.cb_norm.currentText(), self.sp_mass.value(), self.sp_molar.value(),
                                   self.sp_atoms.value())
            self._norm_note = ""
            return f, u
        except ValueError as exc:
            self._norm_note = f"{exc} Showing J/K."
            return 1.0, "J/K"

    def _molar(self) -> bool:
        return self.cb_norm.currentText() in ("J/(mol K)", "J/(mol-atom K)") and not self._norm_note

    def _n_atoms(self) -> float:
        """Atoms per mole of the unit that C is normalised to (1 for per atom)."""
        return 1.0 if self.cb_norm.currentText() == "J/(mol-atom K)" else self.sp_atoms.value()

    def curve(self, e):
        """Sorted ``(T, C, err, unit)`` of an entry in the chosen normalisation. Raises ValueError."""
        d, idx = e["data"], e["idx"]
        T = d.T[idx]
        err = None
        if self.cb_src.currentText() == SRC_REF and self.addenda is not None:
            if d.C_total is None:
                raise ValueError(f"{d.path.name} has no total heat capacity column.")
            a = self.addenda
            ref = a.C_total if a.C_total is not None else a.best_C()
            m = hca.nearest_field_group(a.B_T, e["B"])
            add = hca.reference_curve(a.T[m], ref[m], T, self.sp_ascale.value())
            C = d.C_total[idx] - add
            err = d.C_total_err[idx] if d.C_total_err is not None else None
        else:
            C = d.best_C()[idx]
            err = d.best_err()[idx] if d.best_err() is not None else None
        fac, unit = self._factor()
        ok = np.isfinite(T) & np.isfinite(C)
        T, C = T[ok], C[ok] * fac
        err = None if err is None else np.nan_to_num(err[ok]) * fac
        order = np.argsort(T, kind="stable")
        return T[order], C[order], (None if err is None else err[order]), unit

    def _ref_C(self, T):
        """Normalised non-magnetic reference interpolated onto T (NaN outside)."""
        r = self.bgref
        if r is None:
            raise ValueError("Load a reference file first.")
        mass, molar = self.sp_rmass.value(), self.sp_rmolar.value()
        mode = self.cb_norm.currentText()
        fac, _ = hca.norm_factor(mode, mass, molar, self.sp_atoms.value())
        c = r.best_C() if r.C_sample is not None else r.C_total      # the reference is measured as a sample
        return hca.reference_curve(r.T, c * fac, T, self.sp_rscale.value())

    def _background(self, e, T=None):
        """Background C_bg(T) of an entry (array on ``T``, default the entry's own points) or None."""
        if T is None:
            T = self.curve(e)[0]
        if self.cb_bg.currentText() == BG_REF:
            if self.bgref is None:
                return None
            try:
                return self._ref_C(T)
            except ValueError:
                return None
        bg = self.analysis.get(e["key"], {}).get("bg")
        return bg["func"](T) if bg and bg.get("ok") else None

    def _store(self, e, name, value):
        self.analysis.setdefault(e["key"], {})[name] = value
        self.how.setdefault(e["key"], {})[name] = self._how(name)

    def _how(self, name) -> dict:
        """The evaluation ``name`` with its settings, as an analysis step."""
        if name == "low":
            return step("low-temperature fit", T_min_K=self.sp_fit_tmin.value(), T_max_K=self.sp_fit_tmax.value(),
                        weighted=self.chk_weighted.isChecked(), T5_term=self.chk_quartic.isChecked(),
                        nuclear_term=self.chk_nuc.isChecked())
        if name == "bg":
            ex = sorted((self.sp_ex_lo.value(), self.sp_ex_hi.value()))
            return step("background subtracted", method="model fit", model=self.cb_model.currentText(),
                        T_min_K=self.sp_bg_lo.value(), T_max_K=self.sp_bg_hi.value(),
                        excluded_K=ex if ex[1] > ex[0] else None)
        if name == "entropy":
            return step("magnetic entropy", T_min_K=self.sp_s1.value(), T_max_K=self.sp_s2.value(),
                        J=self.sp_J.value(), ions_per_fu=self.sp_nmag.value())
        if name == "schottky":
            return step("Schottky fit", T_min_K=self.sp_sch_lo.value(), T_max_K=self.sp_sch_hi.value(),
                        degeneracy_ratio=self.sp_ratio.value())
        if name == "trans":
            return step("transition detection", smoothing_K=self.sp_win.value(), min_size_percent=self.sp_rel.value())
        return step("equal-entropy construction", T_start_K=self.sp_tguess.value(), flank_K=self.sp_flank.value(),
                    excluded_K=self.sp_gap.value())

    def _data_steps(self) -> list:
        """What :meth:`curve` does to the heat capacity of a file."""
        out = []
        if self.cb_src.currentText() == SRC_REF and self.addenda is not None:
            out.append(step("addenda subtracted", file=self.addenda.path.name, scale=self.sp_ascale.value()))
        fac, unit = self._factor()
        if unit != "J/K":
            out.append(step("normalised", to=unit, mass_mg=self.sp_mass.value(),
                            molar_mass=self.sp_molar.value() if "mol" in unit else None,
                            atoms_per_fu=self.sp_atoms.value() if "atom" in unit else None))
        return out

    def _bg_step(self, e) -> dict:
        if self.cb_bg.currentText() == BG_REF:
            return step("background subtracted", method="reference", file=self.bgref.path.name,
                        scale=self.sp_rscale.value(), mass_mg=self.sp_rmass.value(),
                        molar_mass=self.sp_rmolar.value())
        return self.how.get(e["key"], {}).get("bg") or step("background subtracted")

    def _row(self, e, key, value, err, unit, note=""):
        """Results table row (and database result) of a quantity of entry ``e``."""
        multi = len(self.entries) > 1
        label = e["short"] if multi else ""
        self.rows[(e["key"], key, note if key.startswith("T_") else "")] = {
            "curve": e["short"], "label": label, "key": key, "value": float(value),
            "err": None if err is None or not np.isfinite(err) else float(err), "unit": unit, "note": note}
        self._refresh_table()
        self.db.auto()

    def _refresh_table(self):
        if getattr(self, "_batch", False):
            return
        rows = [(r["curve"], r["key"], r["value"], r["err"] if r["err"] is not None else "", r["unit"], r["note"])
                for r in self.rows.values()]
        self.table.set_rows(rows)

    def _rebuild_rows(self):
        keys = {e["key"] for e in self.entries}
        self.rows = {k: v for k, v in self.rows.items() if k[0] in keys}
        self._refresh_table()

    # ------------------------------------------------------------ evaluations
    def _need(self):
        e = self._cur()
        if e is None:
            raise ValueError("Add a file and highlight a curve first.")
        return e

    def _guard(self, fn):
        try:
            fn()
        except ValueError as exc:
            self.log(f"  ✗ {exc}")
            show_error(self, "Heat capacity", exc)
        except Exception as exc:
            show_error(self, "Heat capacity", exc)

    def on_low_fit(self):
        self._guard(self._low_fit)

    def _low_fit(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        molar = self._molar()
        r = hca.fit_low_T(T, C, self.sp_fit_tmax.value(), self.sp_fit_tmin.value(),
                          err if self.chk_weighted.isChecked() else None, self._n_atoms(), molar,
                          self.chk_quartic.isChecked(), self.chk_nuc.isChecked())
        if not r["ok"]:
            raise ValueError(r["msg"])
        self._store(e, "low", r)
        # molar C: J/(mol K) -> γ in mJ/(mol K²)
        s = 1e3 if molar else 1.0
        gu = "mJ/(mol K²)" if molar else f"{unit}/K²"
        bu = "mJ/(mol K⁴)" if molar else f"{unit}/K⁴"
        note = f"{r['T_range'][0]:.3g}–{r['T_range'][1]:.3g} K, {r['n']} points, χ²_red = {r['chi2_red']:.2g}"
        self._row(e, "gamma", r["gamma"] * s, r["gamma_err"] * s, gu, note)
        self._row(e, "beta", r["beta"] * s, r["beta_err"] * s, bu, note)
        msg = f"γ = {r['gamma'] * s:.4g} ± {r['gamma_err'] * s:.2g} {gu}, β = {r['beta'] * s:.4g} {bu}"
        if molar:
            if np.isfinite(r["theta_D"]):
                self._row(e, "theta_D", r["theta_D"], r["theta_D_err"], "K", f"n = {self._n_atoms():g} atoms/f.u.")
                msg += f", θ_D = {r['theta_D']:.4g} K"
            self._row(e, "N_EF", r["N_EF"], r["N_EF_err"], "states/(eV f.u.)")
        for k in ("delta", "A_nuc"):
            if k in r:
                self._row(e, k, r[k], r[k + "_err"], "", "")
        self.log(f"{e['short']}: {msg}")
        self.redraw()

    def on_background(self):
        self._guard(self._background_fit)

    def _background_fit(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        if self.cb_bg.currentText() == BG_REF:
            bg = self._ref_C(T)
            if not np.isfinite(bg).any():
                raise ValueError("The reference file does not cover the temperature range.")
            self.log(f"{e['short']}: background from reference {self.bgref.path.name} × {self.sp_rscale.value():g}")
            self.redraw()
            return
        lo, hi = self.sp_bg_lo.value(), self.sp_bg_hi.value()
        ex_lo, ex_hi = sorted((self.sp_ex_lo.value(), self.sp_ex_hi.value()))
        if ex_hi > ex_lo:
            wins = [(lo, min(ex_lo, hi)), (max(ex_hi, lo), hi)]
            wins = [(a, b) for a, b in wins if b > a]
        else:
            wins = [(lo, hi)]
        low = self.analysis.get(e["key"], {}).get("low", {})
        p0 = {}
        if low.get("ok"):
            p0 = {"gamma": low["gamma"], "theta_D": low.get("theta_D", 300.0) if np.isfinite(low.get("theta_D", np.nan)) else 300.0}
        r = hca.fit_background(T, C, self.cb_model.currentText(), wins, err, self._n_atoms(), p0)
        if not r["ok"]:
            raise ValueError(r["msg"])
        self._store(e, "bg", r)
        note = f"{r['model']}, {r['n']} points, rms {r['rms_rel']:.1%}"
        molar = self._molar()
        for nm in r["names"]:
            v, ev = r[nm], r[nm + "_err"]
            if nm == "gamma":
                self._row(e, "bg_gamma", v * (1e3 if molar else 1), ev * (1e3 if molar else 1),
                          "mJ/(mol K²)" if molar else f"{unit}/K²", note)
            elif nm in ("theta_D", "theta_E"):
                self._row(e, "bg_" + nm, v, ev, "K", note)
            elif nm == "f_E":
                self._row(e, "bg_f_E", v, ev, "", note)
            else:
                self._row(e, "bg_" + nm, v, ev, "", note)
        self.log(f"{e['short']}: background {note}: " + ", ".join(f"{n} = {r[n]:.4g}" for n in r["names"]))
        self.tabs.setCurrentWidget(self.pl_m)
        self.redraw()

    def on_entropy(self):
        self._guard(self._entropy)

    def _extrap(self):
        return ["gamma", "const", "none"][self.cb_extrap.currentIndex()]

    def _entropy(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        bg = self._background(e, T)
        if bg is None:
            raise ValueError("Fit or load a background first (step 4).")
        J = self.sp_J.value()
        r = hca.magnetic_entropy(T, C, bg, self.sp_s1.value(), self.sp_s2.value(), self.sp_nmag.value(), J)
        if not r["ok"]:
            raise ValueError(r["msg"])
        self.how.setdefault(e["key"], {})["entropy"] = self._how("entropy")
        su = unit
        note = f"{r['T_range'][0]:.3g}–{r['T_range'][1]:.3g} K"
        self._row(e, "dS_mag", r["dS"], None, su, note)
        msg = f"ΔS = {r['dS']:.4g} {su}"
        if self._molar():
            self._row(e, "dS_mag / R ln2", r["dS_over_Rln2"], None, "", note)
            msg += f" = {r['dS_over_Rln2']:.3g} R ln 2"
            if "fraction" in r:
                self._row(e, "dS_mag / (n R ln(2J+1))", r["fraction"], None, "",
                          f"J = {J:g}, n = {self.sp_nmag.value():g}")
                msg += f" = {r['fraction']:.1%} of n·R·ln({2 * J + 1:g})"
        self.log(f"{e['short']}: {msg}")
        self.tabs.setCurrentWidget(self.pl_m)
        self.redraw()

    def on_schottky(self):
        self._guard(self._schottky)

    def _schottky(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        bg = self._background(e, T)
        if bg is None:
            raise ValueError("Fit or load a background first (step 4).")
        r = hca.fit_schottky(T, C - bg, self.sp_sch_lo.value(), self.sp_sch_hi.value(), self.sp_ratio.value(),
                             err)
        if not r["ok"]:
            raise ValueError(r["msg"])
        self._store(e, "schottky", r)
        note = f"g₁/g₀ = {r['ratio']:g}, {r['N']} points"
        self._row(e, "Schottky_Delta", r["delta"], r["delta_err"], "K", note)
        self._row(e, "Schottky_n", r["n"], r["n_err"], "per f.u." if self._molar() else "", note)
        self.log(f"{e['short']}: Schottky Δ = {r['delta']:.4g} ± {r['delta_err']:.2g} K, n = {r['n']:.3g}")
        self.tabs.setCurrentWidget(self.pl_m)
        self.redraw()

    def on_detect(self):
        self._guard(self._detect)

    def _detect(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        found = hca.detect_transitions(T, C, self.sp_win.value(), self.sp_rel.value() / 100.0)
        self._store(e, "trans", found)
        # forget earlier detections of this entry
        for k in [k for k in self.rows if k[0] == e["key"] and k[1] in ("T_peak", "T_step")]:
            del self.rows[k]
        if not found:
            self.log(f"{e['short']}: no transition found (smoothing {self.sp_win.value():g} K, "
                     f"min. size {self.sp_rel.value():g} %)")
        for n, f in enumerate(found, 1):
            if f["kind"] == "peak":
                note = (f"#{n}: peak of C/T, height {f['height']:.3g}, FWHM {f['fwhm']:.3g} K, "
                        f"steepest rise {f['T_rise']:.3g} K, steepest fall {f['T_fall']:.3g} K")
                self._row(e, "T_peak", f["T"], None, "K", note)
            else:
                note = f"#{n}: step of C/T by {f['jump']:.3g}"
                self._row(e, "T_step", f["T"], None, "K", note)
            self.log(f"{e['short']}: {note} at {f['T']:.4g} K")
        if found and not self.sp_tguess.value():
            self.sp_tguess.setValue(round(found[0]["T"], 3))
        self.tabs.setCurrentWidget(self.pl_ct)
        self.redraw()

    def on_jump(self):
        self._guard(self._jump)

    def _jump(self):
        e = self._need()
        T, C, err, unit = self.curve(e)
        tg = self.sp_tguess.value()
        if tg <= 0:
            raise ValueError("Enter a start value for T_c (or run the transition detection first).")
        r = hca.jump_analysis(T, C, tg, self.sp_flank.value(), self.sp_gap.value(), True)
        if not r["ok"]:
            raise ValueError(r["msg"])
        self._store(e, "jump", r)
        molar = self._molar()
        note = f"equal-entropy, flanks ±{self.sp_flank.value():g} K" + (f"; {r['note']}" if r["note"] else "")
        self._row(e, "Tc_jump", r["Tc"], None, "K", note)
        self._row(e, "dC", r["dC"], None, unit, f"C(T<Tc) − C(T>Tc) at T_c")
        msg = f"T_c = {r['Tc']:.4g} K, ΔC = {r['dC']:.4g} {unit}"
        gn = self.sp_gamman.value() * 1e-3
        if not gn:
            low = self.analysis.get(e["key"], {}).get("low", {})
            gn = low.get("gamma", 0.0) if low.get("ok") else 0.0
        if molar and gn > 0:
            ratio = r["dC_over_T"] / gn
            self._row(e, "dC/(gamma Tc)", ratio, None, "", "BCS weak coupling: 1.43")
            msg += f", ΔC/(γT_c) = {ratio:.3g}"
        self.log(f"{e['short']}: {msg}")
        self.tabs.setCurrentWidget(self.pl_ct)
        self.redraw()

    # ------------------------------------------------------------ plots
    def _current_figure(self):
        w = self.tabs.currentWidget()
        if w is self.cmp:
            return self.cmp.figure
        for p in (self.pl_c, self.pl_ct2, self.pl_ct, self.pl_s, self.pl_m):
            if p is w:
                return p.figure
        if w is not self.table and hasattr(w, "layout"):
            return self.pl_c.figure
        return self.pl_c.figure

    def _colors(self, n):
        import matplotlib as mpl
        cyc = mpl.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
        return [cyc[i % len(cyc)] for i in range(n)]

    def redraw(self, *_):
        if getattr(self, "_batch", False):
            return
        try:
            self._redraw()
        except Exception as exc:                      # never break the GUI on a plotting problem
            from evalprog import errlog
            errlog.log.warning("heat-capacity redraw failed", exc_info=True)
            self.log(f"  ✗ plot: {exc}")

    def _redraw(self):
        ticked = self._ticked()
        cur = self._cur()
        note = ""
        data = []
        for e in ticked:
            try:
                data.append((e, *self.curve(e)))
            except ValueError as exc:
                note = str(exc)
        unit = data[0][4] if data else self._factor()[1]
        self.lbl_info.setText(note or self._norm_note)
        cols = self._colors(len(data))
        w = self.tabs.currentWidget()
        pls = [self.pl_c, self.pl_ct2, self.pl_ct, self.pl_s, self.pl_m]
        idx = next((i for i, p in enumerate(pls) if p is w), None)
        if idx is None:
            w = self.pl_c
            idx = 0
        if idx == 0:
            self._plot_c(data, cols, unit, cur)
        elif idx == 1:
            self._plot_ct2(data, cols, unit, cur)
        elif idx == 2:
            self._plot_ct(data, cols, unit, cur)
        elif idx == 3:
            self._plot_s(data, cols, unit)
        else:
            self._plot_m(cur, unit)

    def _axes(self, pl, n=1):
        fig = pl.figure
        fig.clear()
        if n == 1:
            return fig, fig.add_subplot(111)
        axs = fig.subplots(n, 1, sharex=True)
        return fig, axs

    def _plot_c(self, data, cols, unit, cur):
        fig, ax = self._axes(self.pl_c)
        for (e, T, C, err, u), c in zip(data, cols):
            if self.chk_err.isChecked() and err is not None and np.any(err > 0):
                ax.errorbar(T, C, err, fmt="o", ms=3, color=c, label=e["label"], lw=0.8, capsize=1.5)
            else:
                ax.plot(T, C, "o", ms=3, color=c, label=e["label"])
            ex = self.analysis.get(e["key"], {})
            bg = self._background(e, T) if (self.cb_bg.currentText() == BG_REF or ex.get("bg")) else None
            if bg is not None and np.isfinite(bg).any():
                ax.plot(T, bg, "--", color=c, lw=1.0, alpha=0.8, label=f"{e['short']} background")
        ax.set_xlabel("T (K)")
        ax.set_ylabel(f"C ({unit})")
        if self.chk_logT.isChecked():
            ax.set_xscale("log")
        if self.chk_logC.isChecked():
            ax.set_yscale("log")
        if data:
            ax.legend(fontsize="small")
        self.pl_c.draw()

    def _plot_ct2(self, data, cols, unit, cur):
        fig, ax = self._axes(self.pl_ct2)
        tmax = self.sp_fit_tmax.value() * 1.8
        for (e, T, C, err, u), c in zip(data, cols):
            m = T <= tmax
            ax.plot(T[m] ** 2, C[m] / T[m], "o", ms=3, color=c, label=e["label"])
            low = self.analysis.get(e["key"], {}).get("low")
            if low and low.get("ok"):
                tt = np.linspace(1e-3, max(low["T_range"][1], 1e-3) * 1.15, 100)
                ax.plot(tt ** 2, low["fit_func"](tt) / tt, "-", color=c, lw=1.2,
                        label=f"γ = {low['gamma'] * (1e3 if self._molar() else 1):.4g}")
        ax.set_xlim(left=0)
        ax.set_xlabel("T² (K²)")
        ax.set_ylabel(f"C/T ({unit.replace(' K)', ' K²)') if unit != 'J/K' else 'J/K²'})")
        if data:
            ax.legend(fontsize="small")
        self.pl_ct2.draw()

    def _plot_ct(self, data, cols, unit, cur):
        fig, ax = self._axes(self.pl_ct)
        for (e, T, C, err, u), c in zip(data, cols):
            ax.plot(T, C / T, "o", ms=3, color=c, label=e["label"])
            tr = self.analysis.get(e["key"], {}).get("trans", [])
            for f in tr:
                ax.axvline(f["T"], color=c, ls=":", lw=1.0)
            jp = self.analysis.get(e["key"], {}).get("jump")
            if jp and jp.get("ok"):
                a1, b1 = jp["low_line"]
                a2, b2 = jp["high_line"]
                lo, hi = jp["T_window"]
                w = max(self.sp_flank.value(), 0.1)
                t1 = np.linspace(lo - w, jp["Tc"], 20)
                t2 = np.linspace(jp["Tc"], hi + w, 20)
                ax.plot(t1, a1 + b1 * t1, "-", color="k", lw=0.9)
                ax.plot(t2, a2 + b2 * t2, "-", color="k", lw=0.9)
                ax.axvline(jp["Tc"], color="k", ls="--", lw=1.0, label=f"T_c = {jp['Tc']:.4g} K")
        ax.set_xlabel("T (K)")
        ax.set_ylabel(f"C/T ({unit.replace(' K)', ' K²)') if unit != 'J/K' else 'J/K²'})")
        if self.chk_logT.isChecked():
            ax.set_xscale("log")
        if data:
            ax.legend(fontsize="small")
        self.pl_ct.draw()

    def _plot_s(self, data, cols, unit):
        fig, ax = self._axes(self.pl_s)
        su = unit
        n = 0
        for (e, T, C, err, u), c in zip(data, cols):
            if T.size < 3:
                continue
            Ts, S, S0 = hca.entropy(T, C, self._extrap())
            ax.plot(Ts, S, "-", color=c, label=f"{e['label']} (S₀ = {S0:.3g})")
            n += 1
        if self._molar():
            for k, (txt, v) in enumerate((("R ln 2", hca.R_GAS * np.log(2)),
                                          (f"n R ln(2J+1)", self.sp_nmag.value() * hca.R_GAS
                                           * np.log(2 * self.sp_J.value() + 1)))):
                ax.axhline(v, color="gray", ls=":" if k == 0 else "--", lw=1.0)
                ax.text(0.99, v, txt, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize="small",
                        color="gray")
        ax.set_xlabel("T (K)")
        ax.set_ylabel(f"S ({su})")
        if self.chk_logT.isChecked():
            ax.set_xscale("log")
        if n:
            ax.legend(fontsize="small")
        self.pl_s.draw()

    def _plot_m(self, cur, unit):
        fig = self.pl_m.figure
        fig.clear()
        if cur is None:
            self.pl_m.draw()
            return
        try:
            T, C, err, u = self.curve(cur)
        except ValueError:
            self.pl_m.draw()
            return
        bg = self._background(cur, T)
        ax1, ax2 = fig.subplots(2, 1, sharex=True)
        if bg is None:
            ax1.text(0.5, 0.5, "Fit or load a background (step 4)", ha="center", va="center",
                     transform=ax1.transAxes)
            self.pl_m.draw()
            return
        mag = C - bg
        ok = np.isfinite(mag)
        ax1.plot(T[ok], mag[ok], "o", ms=3, label="C − C_bg")
        sch = self.analysis.get(cur["key"], {}).get("schottky")
        if sch and sch.get("ok"):
            tt = np.linspace(max(T[ok].min(), 1e-2), T[ok].max(), 300)
            ax1.plot(tt, sch["func"](tt), "-", lw=1.2, label=f"Schottky Δ = {sch['delta']:.3g} K")
        ax1.axhline(0, color="gray", lw=0.6)
        ax1.set_ylabel(f"C_mag ({unit})")
        ax1.legend(fontsize="small")
        t2, d2 = T[ok], mag[ok]
        f = d2 / t2
        S = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t2))]) if t2.size > 1 else np.zeros(1)
        ax2.plot(t2, S, "-", label="∫ C_mag/T dT")
        if self._molar():
            ax2.axhline(hca.R_GAS * np.log(2), color="gray", ls=":", lw=1.0)
            ax2.text(0.99, hca.R_GAS * np.log(2), "R ln 2", transform=ax2.get_yaxis_transform(), ha="right",
                     va="bottom", fontsize="small", color="gray")
            full = self.sp_nmag.value() * hca.R_GAS * np.log(2 * self.sp_J.value() + 1)
            ax2.axhline(full, color="gray", ls="--", lw=1.0)
            ax2.text(0.99, full, "n R ln(2J+1)", transform=ax2.get_yaxis_transform(), ha="right", va="bottom",
                     fontsize="small", color="gray")
        ax2.axvspan(self.sp_s1.value(), self.sp_s2.value(), color="C1", alpha=0.08)
        ax2.set_xlabel("T (K)")
        ax2.set_ylabel(f"S_mag ({unit})")
        if self.chk_logT.isChecked():
            ax2.set_xscale("log")
        self.pl_m.draw()

    # ------------------------------------------------------------ export
    def _out_folder(self):
        e = self._cur()
        return output_dir(e["data"].path) if e is not None else None

    def _stem(self, e):
        return f"{e['data'].path.stem}" + (f"_{e['B']:g}T" if e["data"].has_field else "")

    def _meta(self, e):
        _f, unit = self._factor()
        return {"File": e["data"].path.name, "Field [T]": f"{e['B']:g}", "Unit": unit,
                "Sample HC from": self.cb_src.currentText(), "Mass [mg]": f"{self.sp_mass.value():g}",
                "Molar mass [g/mol]": f"{self.sp_molar.value():g}", "Atoms per f.u.": f"{self.sp_atoms.value():g}"}

    def on_save_curves(self):
        self._guard(self._save_curves)

    def _save_curves(self):
        import pandas as pd
        ents = self._ticked() or ([self._cur()] if self._cur() else [])
        if not ents:
            raise ValueError("Nothing to save.")
        saved = []
        for e in ents:
            T, C, err, unit = self.curve(e)
            cols = {"T (K)": T, f"C ({unit})": C}
            if err is not None:
                cols[f"C_err ({unit})"] = err
            cols[f"C/T ({unit}/K)"] = C / T
            bg = self._background(e, T)
            if bg is not None:
                cols[f"C_bg ({unit})"] = bg
                cols[f"C_mag ({unit})"] = C - bg
            if T.size > 2:
                Ts, S, _s0 = hca.entropy(T, C, self._extrap())
                cols[f"S ({unit})"] = S
            out = output_dir(e["data"].path)
            p = out / f"{self._stem(e)}_hc.csv"
            write_frame(p, self._meta(e), pd.DataFrame(cols))
            saved.append(p)
            self.db.attach(str(p), "curve csv")
        self.log("Saved: " + ", ".join(p.name for p in saved))

    def on_save_results(self):
        self._guard(self._save_results)

    def _save_results(self):
        e = self._cur()
        if e is None or not self.rows:
            raise ValueError("No results yet.")
        out = output_dir(e["data"].path)
        p = out / f"{e['data'].path.stem}_hc_results.csv"
        r = list(self.rows.values())
        write_origin(p, self._meta(e),
                     [("Curve", "", "", [x["curve"] for x in r]), ("Quantity", "", "", [x["key"] for x in r]),
                      ("Value", "", "", [x["value"] for x in r]),
                      ("Error", "", "", ["" if x["err"] is None else x["err"] for x in r]),
                      ("Unit", "", "", [x["unit"] for x in r]), ("Note", "", "", [x["note"] for x in r])])
        self.db.attach(str(p), "results csv")
        self.db.auto()
        self.log(f"Saved: {p.name}")

    def on_save_fig(self):
        self._guard(self._save_fig)

    def _save_fig(self):
        e = self._cur()
        if e is None:
            raise ValueError("Nothing to save.")
        out = output_dir(e["data"].path)
        names = {id(self.pl_c): "C", id(self.pl_ct2): "CoverT_T2", id(self.pl_ct): "CoverT", id(self.pl_s): "S",
                 id(self.pl_m): "mag"}
        w = self.tabs.currentWidget()
        pl = next((p for p in (self.pl_c, self.pl_ct2, self.pl_ct, self.pl_s, self.pl_m) if p is w), self.pl_c)
        p = out / f"{self._stem(e)}_hc_{names[id(pl)]}.png"
        save_canvas(pl.figure, p, self.export.dpi())
        self.db.attach(str(p), "figure")
        self.log(f"Saved: {p.name}")

    # ------------------------------------------------------------ database
    def db_record(self) -> Measurement:
        e = self._cur()
        if e is None:
            raise ValueError("Add a file and highlight a curve first.")
        d = e["data"]
        multi = len(self.entries) > 1
        res = []
        for k, r in self.rows.items():
            if str(k[0]).startswith(f"{d.path}|"):        # only results of this file
                res.append(Result(r["key"], r["value"], r["err"], r["unit"], r["label"]))
        mine = [x for x in self.entries if x["data"] is d]       # the fields of this file
        curves, steps = [], []
        for ent in [x for x in self._ticked() if x["data"] is d] or [e]:
            try:
                T, C, err, unit = self.curve(ent)
            except ValueError:
                continue
            nm = ent["short"] if multi else ""
            info = dict(part=ent["short"] if len(mine) > 1 else "", steps=self._data_steps(),
                        params={"B": (float(ent["B"]), "T")} if d.has_field else {})
            bg = self._background(ent, T)
            bg = None if bg is None or not np.isfinite(bg).any() else np.asarray(bg, float)
            curves.append(Curve(f"C {nm}".strip(), T, C, "T (K)", f"C ({unit})", kind="C", main=bg is None, **info))
            curves.append(Curve(f"C/T {nm}".strip(), T, C / T, "T (K)", f"C/T ({unit}/K)", kind="C/T", **info))
            if bg is not None:              # evaluated curve: phonon background subtracted
                info["steps"] = info["steps"] + [self._bg_step(ent)]
                curves.append(Curve(f"C - C_bg {nm}".strip(), T, C - bg, "T (K)", f"C − C_bg ({unit})",
                                    kind="C − C_bg", main=True, **info))
                curves.append(Curve(f"(C - C_bg)/T {nm}".strip(), T, (C - bg) / T, "T (K)", f"(C − C_bg)/T ({unit}/K)",
                                    kind="(C − C_bg)/T", **info))
            for name, st in self.how.get(ent["key"], {}).items():
                if name != "bg":
                    p = dict(st["params"], **({"curve": ent["short"]} if len(mine) > 1 else {}))
                    steps.append({"step": st["step"], "params": p})
        if not res and not curves:
            raise ValueError("Nothing to save.")
        _f, unit = self._factor()
        settings = {"unit": unit, "source": self.cb_src.currentText(), "mass_mg": self.sp_mass.value(),
                    "molar_mass": self.sp_molar.value(), "atoms_per_fu": self.sp_atoms.value(),
                    "field_T": e["B"], "background": self.cb_bg.currentText(),
                    "background_model": self.cb_model.currentText(),
                    "low_T_range_K": [self.sp_fit_tmin.value(), self.sp_fit_tmax.value()],
                    "addenda_file": str(self.addenda.path) if self.addenda else "",
                    "reference_file": str(self.bgref.path) if self.bgref else "",
                    "files": sorted({str(x["data"].path) for x in self.entries})}
        fields = sorted({round(x["B"], 4) for x in mine})
        lab = f"{fields[0]:g} T" if len(fields) == 1 else f"{fields[0]:g}…{fields[-1]:g} T"
        return Measurement(sample="", technique="Heat capacity", raw_path=str(d.path), label=lab,
                           measured_at=file_date(d.path), settings=settings, results=res, curves=curves,
                           steps=steps)
