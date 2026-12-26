"""Page 'XRR': X-ray reflectivity fit (Parratt + Névot–Croce, core: :mod:`evalprog.core.xrr`).

Layer model from formula + density, every parameter with a 'fit' tick and min / max,
fit range set in the program (spin boxes or drag in the plot), local or global
(differential evolution) fit, Kiessig thickness estimate, SLD profile, comparison of scans.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHeaderView, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QWidget)

from evalprog.core import export as ex
from evalprog.core import xrr
from evalprog.core.xrd import io as xio
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced, pair, remember, run_async
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin, open_files, scroll_panel,
                      show_error, spin)

class _Progress(QObject):
    """Progress text of the fit thread (delivered queued in the GUI thread)."""
    text = Signal(str)


P_COLS = ["Parameter", "Value", "Fit", "Min", "Max", "±"]


def _fmt(v):
    if v is None or not np.isfinite(v):
        return ""
    return f"{v:.5g}"


# ------------------------------------------------------------------ drawing (screen and export)
def draw_fit(fig, tt, y, model, lo, hi, xaxis="2θ", title="", fitted=True, weighting=None):
    fig.clear()
    ax, axr = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    wl = model.wavelength
    x = xrr.q_of(tt, wl) if xaxis == "q" else tt
    pos = y > 0
    ax.semilogy(x[pos], y[pos], ".", ms=2.5, color="0.35", label="data")
    m = model.intensity(tt)
    inr = (tt >= lo) & (tt <= hi)
    ax.semilogy(x, m, "-", color="C1", lw=0.8, alpha=0.45)
    ax.semilogy(x[inr], m[inr], "-", color="C1", lw=1.6, label="fit" if fitted else "model")
    xl, xh = (xrr.q_of([lo, hi], wl) if xaxis == "q" else (lo, hi))
    for a in (ax, axr):
        a.axvspan(xl, xh, color="C0", alpha=0.06, lw=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.log10(y / m)
    ok = inr & pos
    axr.plot(x[ok], res[ok], ".", ms=2, color="C0")
    axr.axhline(0, color="0.5", lw=0.8)
    if weighting and weighting.get("weight", "equal") != "equal" and ok.any():
        w = xrr.weights(tt[ok], y[ok], weighting["weight"], weighting["edge"], weighting["factor"],
                         start=weighting.get("start", 0.0))
        axw = axr.twinx()
        axw.plot(x[ok], w, "-", color="C3", lw=1.0, alpha=0.7)
        axw.set_ylabel("weight", color="C3")
        axw.set_ylim(bottom=0)
        axw.tick_params(axis="y", colors="C3")
    axr.set_ylabel("log₁₀(data/fit)")
    axr.set_xlabel("q (Å⁻¹)" if xaxis == "q" else "2θ (°)")
    ax.set_ylabel("Intensity (counts)")
    ax.legend(loc="upper right")
    ax.set_title(title)


def draw_profile(fig, model, title=""):
    fig.clear()
    ax = fig.subplots()
    z, s = model.profile()
    ax.plot(z, s, color="C0", lw=1.6)
    ax.fill_between(z, 0, s, color="C0", alpha=0.12)
    zi = 0.0
    for L in model.layers[:-1]:
        ax.annotate(L.name, (zi + L.d / 2, ax.get_ylim()[1] * 0.02), ha="center", fontsize="small")
        zi += L.d
    ax.annotate(model.layers[-1].name, (zi + 15, s.max() * 0.02), fontsize="small")
    ax.set_xlabel("depth z (Å)")
    ax.set_ylabel("SLD (10⁻⁶ Å⁻²)")
    ax.set_title(title or "SLD profile")


class XRRTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scans: list = []           # Scan1D
        self.model = xrr.Model([xrr.Layer("film", "SrRuO3", 6.49, 200.0, 3.0),
                                xrr.Layer("substrate", "SrTiO3", 5.12, 0.0, 2.0)])
        self.free = {"I0", "bkg", "film.rho", "film.d", "film.sigma", "substrate.sigma"}
        self.bounds: dict = {}
        self.errors: dict = {}
        self.boot = None                # (Boot, fitted model): errors from repeated fits
        self._fit_args = None           # (scan, free, lo, hi, weighting) of the last fit
        self.fitted = False
        self.kiessig = None
        self._undo = None
        self._span = None
        self._busy = False
        self._build()

    # ------------------------------------------------------------ UI
    def _build(self):
        panel, lay = scroll_panel(420)
        self.log_box = LogPanel()
        self.log = self.log_box.log

        self.files = FileListGroup(self.on_add, self.on_remove, self.on_clear,
                                   hint="PANalytical .xrdml or two-column 2θ / intensity. The highlighted scan is fitted.")
        self.files.list.currentRowChanged.connect(self._on_file)
        self.chk_cps = QCheckBox("counts per second (.xrdml)")
        self.files.group.layout().addRow(self.chk_cps)
        lay.addWidget(self.files.group)

        # sample model
        self.tbl_layers = QTableWidget(0, 3)
        self.tbl_layers.setHorizontalHeaderLabels(["Layer", "Material", "Formula"])
        self.tbl_layers.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_layers.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_layers.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_layers.setMinimumHeight(90)
        self.tbl_layers.setMaximumHeight(170)
        self.tbl_layers.itemChanged.connect(self._on_layer_edit)
        b_savemat = QPushButton("Save layer as material")
        b_savemat.setToolTip(f"Adds formula and density of the selected layer to your own list "
                             f"({xrr.user_materials_path()})")
        b_savemat.clicked.connect(self.on_save_material)
        b_add, b_del = QPushButton("Add film"), QPushButton("Remove")
        b_up, b_dn = QPushButton("▲"), QPushButton("▼")
        b_growth = QPushButton("Layers + start values from growth")
        b_growth.setToolTip("Builds the layer stack of the sample (name in the Database group) from its elabFTW "
                            "growth entry and predicts each thickness from the deposition volume, calibrated with "
                            "earlier samples of known thickness")
        b_growth.clicked.connect(self.on_growth)
        b_add.clicked.connect(self._add_layer)
        b_del.clicked.connect(self._del_layer)
        b_up.clicked.connect(lambda: self._move_layer(-1))
        b_dn.clicked.connect(lambda: self._move_layer(1))
        lay.addWidget(group("2  Sample (top → substrate)", [
            self.tbl_layers, hbox(b_add, b_del, b_up, b_dn), b_savemat, b_growth,
            info_label("Last row = substrate. σ is the roughness of the top interface of a layer.")]))

        # parameters
        self.tbl_par = QTableWidget(0, len(P_COLS))
        self.tbl_par.setHorizontalHeaderLabels(P_COLS)
        hdr = self.tbl_par.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        self.tbl_par.verticalHeader().setVisible(False)
        self.tbl_par.setMinimumHeight(420)
        self.tbl_par.itemChanged.connect(self._on_par_edit)
        self.sp_sample = spin(5.0, 0, 100, 2, 1, " mm")
        self.sp_beam = spin(0.1, 0, 10, 3, 0.01, " mm")
        for w in (self.sp_sample, self.sp_beam):
            w.valueChanged.connect(debounced(self, self._on_instrument))   # model curve recomputed
        self.chk_ka2 = QCheckBox("Kα2 in the beam (W/Si mirror, no hybrid monochromator)")
        self.chk_ka2.setChecked(True)
        self.chk_ka2.toggled.connect(self._on_instrument)
        self.lbl_setup = info_label("Empyrean parallel beam: beam height and resolution are taken from the "
                                    ".xrdml beam path when a scan is loaded.")
        self.sp_sample.setToolTip("Sample length along the beam (footprint correction; 0 = off)")
        self.sp_beam.setToolTip("Beam height at the sample (footprint correction; 0 = off)")
        self.chk_sigd = QCheckBox("Thickness fluctuation σ_d (Gaussian average)")
        self.chk_sigd.setToolTip(
            "Incoherent average of the reflectivity over a Gaussian distribution of the film thickness\n"
            "(standard deviation σ_d around d). Assumes lateral thickness variation within the beam footprint,\n"
            "no depth gradient. With several films all thicknesses are scaled together, σ_d = std of the total\n"
            "film thickness. It damps the Kiessig fringes at high angles.\n\n"
            "Caution: σ_d, roughness σ and the instrument resolution are partly degenerate (all damp the\n"
            "fringes). Keep the resolution fixed / set by the beam path and fit σ_d only if the fringe damping\n"
            "cannot be explained by roughness. Off by default. Slower (21 thickness points per curve).")
        self.chk_sigd.toggled.connect(self._on_sigma_d)
        lay.addWidget(group("3  Parameters", [
            self.tbl_par, ("Footprint", hbox("sample", self.sp_sample, "beam", self.sp_beam)),
            self.chk_ka2, self.chk_sigd, self.lbl_setup]))

        # fit
        self.sp_lo = spin(0.3, 0, 20, 3, 0.05, " °")
        self.sp_hi = spin(6.0, 0, 20, 3, 0.1, " °")
        for w in (self.sp_lo, self.sp_hi):
            w.valueChanged.connect(debounced(self, self.redraw))
        self.btn_pick = QPushButton("Drag range in plot")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(lambda *_: self.redraw())
        self.cb_method = combo(["Local (least squares)", "Global (differential evolution)"])
        self.cb_method.setToolTip("Local: from the current values (fast, needs good start values).\n"
                                  "Global: searches inside min … max of every free parameter, then refines.")
        self.sp_gen = ispin(80, 5, 2000)
        self.sp_gen.setToolTip("Generations of the global search")
        self.cb_weight = combo(xrr.WEIGHTS.values())
        self.cb_weight.setToolTip(
            "Equal: all points count the same on the log scale.\n"
            "Counting statistics: weight ∝ √counts (correct for raw counts; critical edge and first fringes "
            "dominate).\nEmphasise low angles: × factor below the chosen 2θ.\n"
            "If the high angles fit badly, check first for a missing surface / interface layer or the background.")
        self.sp_w_from = spin(0.0, 0, 20, 2, 0.1, " °")
        self.sp_w_edge = spin(1.5, 0.05, 20, 2, 0.1, " °")
        self.sp_w_fac = spin(5.0, 1, 100, 1, 1, " ×")
        self.row_w = hbox("2θ", self.sp_w_from, "…", self.sp_w_edge, self.sp_w_fac)
        self.row_w.setToolTip("Points in this 2θ range count 'factor' times more (0 … x = from the start)")
        self.cb_weight.currentIndexChanged.connect(lambda *_: (self.row_w.setEnabled(
            self.cb_weight.currentIndex() == 2), self.redraw()))
        for w_ in (self.sp_w_from, self.sp_w_edge, self.sp_w_fac):
            w_.valueChanged.connect(debounced(self, self.redraw))
        self.row_w.setEnabled(False)
        self.cb_x = combo(["2θ", "q"])
        self.cb_x.currentIndexChanged.connect(lambda *_: self.redraw())
        b_fit = QPushButton("▶  Fit")
        b_fit.clicked.connect(self.on_fit)
        self.b_fit = b_fit
        self.b_boot = QPushButton("Robust errors")
        self.b_boot.setToolTip("Errors from 200 repeated fits to synthetic data with the noise of this measurement "
                              "(bootstrap). Unlike the covariance errors they are right for correlated parameters and "
                              "for residuals that are correlated along the curve. Not included: a wrong model, other "
                              "minima far away, geometry and phase. Runs in the background."
                               " Also gives the error of the total thickness, in which the correlation of the "
                               "layer thicknesses counts. May take a minute.")
        self.b_boot.clicked.connect(lambda: self.on_errors())
        b_undo = QPushButton("Undo fit")
        b_undo.clicked.connect(self.on_undo)
        b_k = QPushButton("Thickness from fringes")
        b_k.setToolTip("Kiessig estimate (Fourier transform of the fringes in the fit range); "
                       "sets d of the film if there is only one")
        b_k.clicked.connect(self.on_kiessig)
        lay.addWidget(group("4  Fit", [
            ("Range 2θ", hbox(self.sp_lo, "…", self.sp_hi)), self.btn_pick,
            ("Method", self.cb_method), ("Generations", self.sp_gen), ("Weighting", self.cb_weight),
            ("", self.row_w), ("x axis", self.cb_x),
            hbox(b_fit, b_undo), self.b_boot, b_k]))

        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)
        self.export = ExportGroup(self._out_folder, [b_save])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("XRR", self.db_record, self, figure=lambda: self.plot.figure,
                           main_axes=lambda: self.plot.figure.axes[0] if self.plot.figure.axes else None)
        lay.addWidget(self.db.group)

        # right side
        self.plot = PlotWidget()
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit"])
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([800, 100])
        split.setStretchFactor(0, 10)    # the plot gets the height, tables stay small
        self.prof = PlotWidget()
        self.chk_c_norm = QCheckBox("normalise to the maximum")
        self.chk_c_norm.setChecked(True)
        self.chk_c_model = QCheckBox("with the model of the fitted scan")
        self.cb_c_x = combo(["q (Å⁻¹)", "2θ (°)"])
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi, params={},
                                   legend_fields={"file": "file"}, default_param="idx", name="xrr_comparison",
                                   legend_checked=("file",),
                                   data_page=pair([("x axis", self.cb_c_x), ("", self.chk_c_norm)],
                                                  [("", self.chk_c_model)]))
        for w in (self.chk_c_norm, self.chk_c_model):
            w.toggled.connect(self.cmp.replot)
        self.cb_c_x.currentIndexChanged.connect(self.cmp.replot)
        self.tabs = QTabWidget()
        self.tabs.addTab(split, "Fit")
        self.tabs.addTab(self.prof, "SLD profile")
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(lambda *_: self.redraw())
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.files.list, lambda r, _k, _t: (self.scans[r].path, None)
                          if r < len(self.scans) else None)
        remember("xrr", {"lo": self.sp_lo, "hi": self.sp_hi, "sample": self.sp_sample, "beam": self.sp_beam,
                         "method": self.cb_method, "gen": self.sp_gen, "weight": self.cb_weight,
                         "w_edge": self.sp_w_edge, "w_fac": self.sp_w_fac, "w_from": self.sp_w_from})
        self._fill_layers()
        self._fill_params()

    # ------------------------------------------------------------ files
    def on_add(self):
        paths = open_files(self, "Add XRR scans", "XRR (*.xrdml *.xy *.txt *.dat *.csv *.asc);;All files (*)",
                           multi=True, key="xrr_dir")
        self.add_files(paths)

    def add_files(self, paths):
        for p in paths:
            try:
                s = xio.read_xrdml(p, self.chk_cps.isChecked()) if str(p).lower().endswith(".xrdml") \
                    else xio.read_two_column(p)
                if not isinstance(s, xio.Scan1D):
                    raise ValueError("this is a map, not a single scan")
            except Exception as exc:  # noqa: BLE001
                self.log(f"Cannot read {Path(p).name}: {exc}")
                continue
            self.scans.append(s)
            self.files.add_item(Path(p).name, tip=str(p))
            self.log(f"Loaded {Path(p).name}: 2θ {s.two_theta.min():.3g} … {s.two_theta.max():.3g}°, "
                     f"λ = {s.wavelength:.5g} Å")
        if self.scans:
            # the last added scan becomes the highlighted one (fit, plot and sample follow it)
            self.files.list.setCurrentRow(len(self.scans) - 1)
            self.db.set_source(self.scans[self.files.list.currentRow()].path)
        self._cmp_items()

    def on_remove(self, rows):
        for r in rows:
            del self.scans[r]
            self.files.take(r)
        self._cmp_items()
        self.redraw()

    def on_clear(self):
        self.scans.clear()
        self.files.clear()
        self._cmp_items()
        self.redraw()

    def _scan(self):
        r = self.files.list.currentRow()
        return self.scans[r] if 0 <= r < len(self.scans) else None

    def _on_file(self, *_):
        s = self._scan()
        if s is None:
            return
        self.model.wavelength = s.wavelength
        self.model.ka2_ratio = float(getattr(s, "ka2_ratio", 0.5) or 0.5)
        self._apply_setup(s)
        y = s.intensity
        if not self.fitted:            # start values from the data
            pos = y[y > 0]
            if pos.size:
                self.model.I0 = float(np.percentile(pos, 99.5)) * 1.2
                self.model.bkg = max(float(np.percentile(pos, 1)) * 0.5, 1e-3)
        if self.sp_hi.value() > s.two_theta.max() or self.sp_hi.value() <= self.sp_lo.value():
            self.sp_hi.setValue(float(s.two_theta.max()))
        self.db.set_source(s.path)
        self._fill_params()
        self.redraw()

    def _apply_setup(self, s):
        """Beam height, resolution and Kα2 from the beam path stored in an .xrdml file."""
        if not s.path or not str(s.path).lower().endswith(".xrdml"):
            return
        try:
            st = xrr.read_setup(s.path)
        except Exception as exc:  # noqa: BLE001
            self.log(f"  beam path not readable: {exc}")
            return
        d = xrr.setup_defaults(st)
        self.chk_ka2.setChecked(d["ka2"])
        if "beam_mm" in d:
            self.sp_beam.setValue(round(d["beam_mm"], 3))
        if "res" in d and not self.fitted:
            self.model.res = round(d["res"], 4)
        parts = [st.get("mirror", "no mirror"), st.get("slit", ""),
                 f"receiving {st['receiving_mm']:.3g} mm" if "receiving_mm" in st else "",
                 f"R = {st['radius_mm']:g} mm" if "radius_mm" in st else ""]
        txt = "; ".join(p for p in parts if p)
        self.lbl_setup.setText(f"From file: {txt}. → beam {self.sp_beam.value():.3g} mm, resolution "
                               f"{self.model.res:.3g}° (mirror divergence {xrr.MIRROR_DIVERGENCE}° assumed), "
                               f"{'Kα1 + Kα2' if d['ka2'] else 'Kα1 only'}.")
        self.log(f"  beam path: {txt}")

    def _out_folder(self):
        s = self._scan()
        return ex.out_dir(Path(s.path)) if s is not None and s.path else None

    # ------------------------------------------------------------ layer table
    def _fill_layers(self):
        self.tbl_layers.blockSignals(True)
        self.tbl_layers.setRowCount(0)
        for L in self.model.layers:
            r = self.tbl_layers.rowCount()
            self.tbl_layers.insertRow(r)
            self.tbl_layers.setItem(r, 0, QTableWidgetItem(L.name))
            self.tbl_layers.setItem(r, 2, QTableWidgetItem(L.formula))
            self.tbl_layers.setCellWidget(r, 1, self._material_combo(L))
        self.tbl_layers.blockSignals(False)

    def _material_combo(self, L):
        """Drop-down with all materials (presets + own) for one layer; picking one sets formula and density."""
        cb = QComboBox()
        own = xrr.load_user_materials()
        mats = xrr.all_materials()
        cur = next((k for k, (f, rho) in mats.items() if f == L.formula and abs(rho - L.rho) < 1e-3), None)
        cb.addItem("(custom)", None)
        for k in sorted(mats, key=str.lower):
            cb.addItem(k + ("  (own)" if k in own else ""), k)
        cb.setCurrentIndex(0 if cur is None else cb.findData(cur))
        cb.setToolTip("Material of this layer: sets formula and density (still editable in the parameter table)")
        cb.activated.connect(lambda _i, c=cb, lay=L: self._on_material(lay, c))
        return cb

    def _on_material(self, L, cb):
        name = cb.currentData()
        if name is None:
            return
        formula, rho = xrr.all_materials()[name]
        L.formula, L.rho = formula, rho
        self._fill_layers()
        self._model_changed()
    def _unique(self, name, skip=None):
        names = {L.name for L in self.model.layers if L is not skip}
        base, k = (name.strip() or "layer").replace(".", "_"), 2
        out = base
        while out in names:
            out = f"{base}{k}"
            k += 1
        return out

    def _on_layer_edit(self, it):
        r, c = it.row(), it.column()
        L = self.model.layers[r]
        old = L.name
        if c == 0:
            new = self._unique(it.text(), skip=L)
            L.name = new
            # keep fit flags and bounds with the renamed layer
            self.free = {f.replace(f"{old}.", f"{new}.", 1) if f.startswith(f"{old}.") else f for f in self.free}
            self.bounds = {(k.replace(f"{old}.", f"{new}.", 1) if k.startswith(f"{old}.") else k): v
                           for k, v in self.bounds.items()}
            if new != it.text():
                self.tbl_layers.blockSignals(True)
                it.setText(new)
                self.tbl_layers.blockSignals(False)
        else:
            try:
                xrr.parse_formula(it.text())
                L.formula = it.text().strip()
                self.tbl_layers.setCellWidget(r, 1, self._material_combo(L))
            except ValueError as exc:
                self.log(f"Formula: {exc}")
                self.tbl_layers.blockSignals(True)
                it.setText(L.formula)
                self.tbl_layers.blockSignals(False)
        self._model_changed()

    def _sel_layer(self):
        r = self.tbl_layers.currentRow()
        return r if 0 <= r < len(self.model.layers) else None

    def on_growth(self):
        from evalprog.core import growth
        from .db_widgets import current_db
        name = self.db.sample().strip()
        if not name:
            show_error(self, "Growth", ValueError("Enter the sample name in the Database group first."))
            return
        try:
            db = current_db()
            sub, layers, cal = growth.predict(db, name)
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Growth", exc)
            return
        films = []
        for L in reversed(layers):                       # top layer = last deposited
            formula, rho = xrr.all_materials().get(L.formula, (L.formula or "SrTiO3", 6.0)) if L.formula else ("SrTiO3", 6.0)
            d = L.d_nm * 10 if L.d_nm else 100.0
            films.append(xrr.Layer(self._unique_in([f.name for f in films], L.material or "film"), formula, rho, d, 3.0))
        sub_formula, sub_rho = xrr.all_materials().get(sub, self.model.layers[-1] and (self.model.layers[-1].formula,
                                                                                 self.model.layers[-1].rho))
        self.model.layers = films + [xrr.Layer("substrate", sub_formula, sub_rho, 0.0, 2.0)]
        self.free = {"I0", "bkg", "substrate.sigma"} | {f"{f.name}.{p}" for f in films for p in ("d", "rho", "sigma")}
        self.bounds = {}
        for f, L in zip(films, reversed(layers)):
            if L.d_nm:
                w = max(3 * (L.d_err_nm or 0) * 10, 0.25 * f.d)     # ±25 % (at least 3σ of the calibration)
                self.bounds[f"{f.name}.d"] = (max(f.d - w, 1.0), f.d + w)
        self._fill_layers()
        self._model_changed()
        self.log(f"Growth of {name}: substrate {sub or '? (kept)'}; layers from the top:")
        for f, L in zip(films, reversed(layers)):
            pred = (f"d = {L.d_nm:.1f} ± {L.d_err_nm:.1f} nm" if L.d_nm else f"d not predicted ({L.note})")
            self.log(f"  {f.name} ({f.formula}): {L.volume_ul:g} µl at {L.conc or float('nan'):.2f} mg/ml → {pred}")
        for c in cal.values():
            if any(c.formula == L.formula for L in layers):
                self.log(f"  calibration {c.describe()}")

    @staticmethod
    def _unique_in(names, name):
        base, out, k = name.replace(".", "_").strip() or "film", None, 2
        out = base
        while out in names or out == "substrate":
            out, k = f"{base}{k}", k + 1
        return out

    def _add_layer(self):
        r = self._sel_layer()
        pos = r if r is not None and r < len(self.model.layers) - 1 else len(self.model.layers) - 1
        L = xrr.Layer(self._unique("film"), "SrRuO3", 6.49, 100.0, 3.0)
        self.model.layers.insert(pos, L)
        self.free |= {f"{L.name}.d", f"{L.name}.rho", f"{L.name}.sigma"}
        self._fill_layers()
        self.tbl_layers.selectRow(pos)
        self._model_changed()

    def _del_layer(self):
        r = self._sel_layer()
        if r is None or len(self.model.layers) <= 1:
            return
        if r == len(self.model.layers) - 1:
            self.log("The substrate cannot be removed (edit its formula instead).")
            return
        del self.model.layers[r]
        self._fill_layers()
        self._model_changed()

    def _move_layer(self, step):
        r = self._sel_layer()
        n = len(self.model.layers)
        if r is None or r == n - 1 or not 0 <= r + step < n - 1:
            return
        ls = self.model.layers
        ls[r], ls[r + step] = ls[r + step], ls[r]
        self._fill_layers()
        self.tbl_layers.selectRow(r + step)
        self._model_changed()

    def _model_changed(self):
        self.fitted = False
        self.errors = {}
        self._fill_params()
        self.redraw()

    # ------------------------------------------------------------ parameter table
    def _label(self, name):
        if "." in name:
            ln, p = name.rsplit(".", 1)
            sym, unit = xrr.PARAM_INFO[p]
            return f"{ln}: {xrr.PARAM_WORD.get(p, '')} {sym}".replace("  ", " ") + (f" ({unit})" if unit else "")
        sym, unit = xrr.GLOBAL_INFO[name]
        return f"{sym} ({unit})"

    def _fill_params(self):
        self.tbl_par.blockSignals(True)
        self.tbl_par.setRowCount(0)
        for name in self.model.names():
            r = self.tbl_par.rowCount()
            self.tbl_par.insertRow(r)
            v = self.model.get(name)
            lo, hi = self.bounds.get(name) or xrr.default_bounds(name, v)
            it = QTableWidgetItem(self._label(name))
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            it.setData(Qt.UserRole, name)
            self.tbl_par.setItem(r, 0, it)
            vi = QTableWidgetItem(_fmt(v))
            self.tbl_par.setItem(r, 1, vi)
            if name.endswith((".d", ".sigma")):      # thickness and roughness stand out
                f = it.font()
                f.setBold(True)
                f.setPointSize(f.pointSize() + 1)
                shade = QBrush(QColor(255, 244, 214) if name.endswith(".d") else QColor(226, 238, 252))
                for item in (it, vi):
                    item.setFont(f)
                    item.setBackground(shade)
                    item.setForeground(QBrush(QColor(20, 20, 20)))
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked if name in self.free else Qt.Unchecked)
            self.tbl_par.setItem(r, 2, chk)
            self.tbl_par.setItem(r, 3, QTableWidgetItem(f"{lo:.4g}"))
            self.tbl_par.setItem(r, 4, QTableWidgetItem(f"{hi:.4g}"))
            err = self.errors.get(name)
            e = QTableWidgetItem(f"{err:.2g}" if err is not None and np.isfinite(err) else "")
            e.setFlags(e.flags() & ~Qt.ItemIsEditable)
            self.tbl_par.setItem(r, 5, e)
        self.tbl_par.blockSignals(False)

    def _on_par_edit(self, it):
        name = self.tbl_par.item(it.row(), 0).data(Qt.UserRole)
        c = it.column()
        if c == 2:
            (self.free.add if it.checkState() == Qt.Checked else self.free.discard)(name)
            return
        try:
            val = float(it.text().replace(",", "."))
        except ValueError:
            self._fill_params()
            return
        if c == 1:
            self.model.set(name, val)
            self.fitted = False
            self.redraw()
        elif c in (3, 4):
            lo = float(self.tbl_par.item(it.row(), 3).text().replace(",", ".") or "nan")
            hi = float(self.tbl_par.item(it.row(), 4).text().replace(",", ".") or "nan")
            self.bounds[name] = (lo, hi)

    def _on_sigma_d(self, on):
        self.model.use_sigma_d = bool(on)
        if on and self.model.sigma_d <= 0:
            self.model.sigma_d = 5.0
        if not on:
            self.free.discard(xrr.SIGMA_D)
            self.errors.pop(xrr.SIGMA_D, None)
        self.fitted = False
        self._fill_params()
        self.redraw()

    def _on_instrument(self, *_):
        self.model.sample_mm = self.sp_sample.value()
        self.model.beam_mm = self.sp_beam.value()
        self.model.wavelength2 = xrr.CU_KA2 if self.chk_ka2.isChecked() else None
        self.redraw()

    # ------------------------------------------------------------ plot
    def _range(self):
        return tuple(sorted((self.sp_lo.value(), self.sp_hi.value())))

    def _title(self):
        s = self._scan()
        return Path(s.path).name if s is not None and s.path else ""

    def redraw(self):
        if self._busy:
            return
        self.model.sample_mm, self.model.beam_mm = self.sp_sample.value(), self.sp_beam.value()
        s = self._scan()
        try:
            if self.tabs.currentIndex() == 1:
                draw_profile(self.prof.figure, self.model, f"SLD profile  {self._title()}")
                self.prof.draw()
                return
            if s is None:
                self.plot.figure.clear()
                ax = self.plot.figure.subplots()
                tt = np.linspace(0.05, 6, 800)
                ax.semilogy(tt, self.model.intensity(tt), color="C1", label="model (no data loaded)")
                ax.set_xlabel("2θ (°)")
                ax.legend()
                self.plot.draw()
                return
            lo, hi = self._range()
            draw_fit(self.plot.figure, s.two_theta, s.intensity, self.model, lo, hi,
                     "q" if self.cb_x.currentText() == "q" else "2θ", self._title(), self.fitted, self._weighting())
        except Exception as exc:  # noqa: BLE001
            self.log(f"Model: {exc}")
            return
        self._span = None
        if self.btn_pick.isChecked():
            ax = self.plot.figure.axes[0]
            self._span = SpanSelector(ax, self._on_span, "horizontal", useblit=True, interactive=False,
                                      props=dict(alpha=0.2, facecolor="tab:blue"))
        self.plot.draw()

    def _on_span(self, a, b):
        if abs(b - a) <= 0:
            return
        if self.cb_x.currentText() == "q":          # back to 2θ
            wl = self.model.wavelength
            a, b = (2 * np.degrees(np.arcsin(np.clip(v * wl / (4 * np.pi), -1, 1))) for v in (a, b))
        for w, v in ((self.sp_lo, min(a, b)), (self.sp_hi, max(a, b))):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.btn_pick.setChecked(False)
        self.log(f"Fit range: 2θ = {min(a, b):.3f} … {max(a, b):.3f}°")
        self.redraw()

    # ------------------------------------------------------------ fit
    def _free_bounds(self):
        out = {}
        for r in range(self.tbl_par.rowCount()):
            name = self.tbl_par.item(r, 0).data(Qt.UserRole)
            if name not in self.free:
                continue
            try:
                lo = float(self.tbl_par.item(r, 3).text().replace(",", "."))
                hi = float(self.tbl_par.item(r, 4).text().replace(",", "."))
            except ValueError:
                lo, hi = xrr.default_bounds(name, self.model.get(name))
            v = self.model.get(name)
            if not lo <= v <= hi:
                raise ValueError(f"{self._label(name)}: value {v:.4g} outside min … max ({lo:.4g} … {hi:.4g}).")
            out[name] = (lo, hi)
        return out

    def on_fit(self):
        s = self._scan()
        if s is None:
            show_error(self, "XRR fit", ValueError("Load a scan first."))
            return
        try:
            free = self._free_bounds()
        except ValueError as exc:
            show_error(self, "XRR fit", exc)
            return
        glob = self.cb_method.currentIndex() == 1
        lo, hi = self._range()
        self.log(f"XRR fit ({'global' if glob else 'local'}) of {self._title()}, 2θ = {lo:.3f} … {hi:.3f}°, "
                 f"{len(free)} free parameters …")
        gen = [0]
        prog = _Progress(self)
        prog.text.connect(self.log)

        def tick(*_a, speed=None, **_k):
            gen[0] += 1
            if gen[0] % 5 == 0:
                prog.text.emit(f"  generation {gen[0]} …" + (f"  speed {speed:.0f} evaluations/s" if speed else ""))

        # the thread fits a copy: the model on screen stays usable
        start, work = copy.deepcopy(self.model), copy.deepcopy(self.model)
        maxiter, weighting = self.sp_gen.value(), self._weighting()

        def fit_model():
            return xrr.fit(work, s.two_theta, s.intensity, free, lo, hi, "global" if glob else "local",
                           maxiter=maxiter, callback=tick if glob else None, **weighting)

        def done(res):
            prog.deleteLater()
            if self._scan() is not s or self.model != start:
                self.log("XRR fit discarded: scan or layer model was changed meanwhile.")
                return
            self._undo = (start, dict(self.errors), self.fitted, self.boot, self._fit_args)
            self.model = work
            self.boot, self._fit_args = None, (s, free, lo, hi, weighting)
            self._fit_done(res)

        run_async(self, fit_model, done, buttons=[self.b_fit])

    def robust(self):
        """Errors from repeated fits if they belong to the model on screen, else None."""
        return self.boot[0] if self.boot is not None and self.fitted and self.boot[1] == self.model else None

    def on_errors(self, wait=False):
        """Errors of the last fit from repeated fits, in the background."""
        if not self.fitted or self._fit_args is None or self._fit_args[0] is not self._scan():
            show_error(self, "XRR", ValueError("Fit this scan first (the errors belong to an unchanged fit)."))
            return
        s, free, lo, hi, weighting = self._fit_args
        model, n_fits = copy.deepcopy(self.model), 100 if self.model.use_sigma_d else 200
        self.log(f"XRR {self._title()}: robust errors, up to {n_fits} repeated fits in the background …")

        def robust_errors():
            return xrr.robust_errors(model, s.two_theta, s.intensity, free, lo, hi, n_fits=n_fits, **weighting)

        def done(b):
            if self._scan() is not s or not self.fitted or self.model != model:
                self.log("Robust errors discarded: scan or layer model was changed meanwhile.")
                return
            cov, self.boot = dict(self.errors), (b, model)
            self.errors.update({n: e for n, e in zip(b.names, b.err) if n != xrr.TOTAL_D and np.isfinite(e)})
            self.log(f"XRR robust errors: {b.method()}")
            for i, n in enumerate(b.names):
                old = f" (covariance ± {cov[n]:.2g})" if n in cov else ""
                name = "total film thickness (Å)" if n == xrr.TOTAL_D else self._label(n)
                self.log(f"  {name} = {b.values[i]:.5g} ± {b.err[i]:.2g}, 68 %: {b.lo[i]:.5g} … {b.hi[i]:.5g}{old}")
            for w in b.warnings():
                self.log(f"  WARNING: {w}")
            self._fill_params()
            self._fill_results(self.last_fit.chi2)

        if wait:
            done(robust_errors())
        else:
            run_async(self, robust_errors, done, buttons=[self.b_boot], busy_cursor=False)

    def _total_error(self):
        """1σ error of the total film thickness in nm, None if unknown. Without repeated fits the
        covariance of the layer thicknesses is neglected."""
        b = self.robust()
        t = b.get(xrr.TOTAL_D) if b is not None else None
        if t is not None:
            return t[0] / 10
        errs = [self.errors.get(f"{L.name}.d") for L in self.model.layers[:-1]]
        return (float(np.sqrt(sum(e * e for e in errs))) / 10
                if errs and all(e is not None and np.isfinite(e) for e in errs) else None)

    def _fit_done(self, res):
        self.errors = dict(zip(res.names, res.errors))
        self.fitted = True
        self.last_fit = res
        for line in res.log:
            self.log(f"  {line}")
        self.log(f"  χ² (mean squared log₁₀ residual) = {res.chi2:.4g}, N = {res.n}")
        for n, v, e in zip(res.names, res.values, res.errors):
            self.log(f"  {self._label(n)} = {v:.5g} ± {e:.2g}")
        self._fill_params()
        self._fill_results(res.chi2)
        self.redraw()
        self.db.auto()

    def _weighting(self):
        return {"weight": list(xrr.WEIGHTS)[self.cb_weight.currentIndex()], "edge": self.sp_w_edge.value(),
                "factor": self.sp_w_fac.value(), "start": self.sp_w_from.value()}

    def on_save_material(self):
        from PySide6.QtWidgets import QInputDialog
        r = self._sel_layer()
        if r is None:
            self.log("Select a layer first.")
            return
        L = self.model.layers[r]
        name, ok = QInputDialog.getText(self, "Save material", "Name in the material list:", text=L.formula)
        if not ok or not name.strip():
            return
        try:
            xrr.save_user_material(name.strip(), L.formula, L.rho)
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Save material", exc)
            return
        self._fill_layers()
        self.log(f"Material '{name.strip()}' = {L.formula}, {L.rho:.4g} g/cm³ saved to {xrr.user_materials_path()}")

    def on_undo(self):
        if self._undo is None:
            return
        self.model, self.errors, self.fitted, self.boot, self._fit_args = self._undo
        self._undo = None
        self.chk_sigd.blockSignals(True)
        self.chk_sigd.setChecked(self.model.use_sigma_d)
        self.chk_sigd.blockSignals(False)
        self._fill_layers()
        self._fill_params()
        self.redraw()
        self.log("Fit undone.")

    def on_kiessig(self):
        s = self._scan()
        if s is None:
            show_error(self, "Kiessig", ValueError("Load a scan first."))
            return
        lo, hi = self._range()
        qc = 4 * np.sqrt(np.pi * max(L.sld for L in self.model.layers))
        try:
            D, dD, _spec = xrr.kiessig_thickness(s.two_theta, s.intensity, s.wavelength, lo, hi, qc)
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Kiessig", exc)
            return
        self.kiessig = (D, dD)
        self.log(f"Kiessig (fringe period, refraction-corrected): total thickness D = {D:.1f} ± {dD:.1f} Å "
                 f"= {D / 10:.2f} nm")
        films = self.model.layers[:-1]
        if len(films) == 1:
            films[0].d = D
            self.fitted = False
            self._fill_params()
            self.log(f"  → set {films[0].name}: d = {D:.1f} Å as start value")
        else:
            self.log("  several films: D is the sum of the thicknesses (or a sub-period); set d by hand.")
        self._fill_results()
        self.redraw()

    def _fill_results(self, chi2=None):
        rows = []
        tot = sum(L.d for L in self.model.layers[:-1])
        for L in self.model.layers:
            for p in xrr.PARAMS:
                if L is self.model.layers[-1] and p == "d":
                    continue
                sym, unit = xrr.PARAM_INFO[p]
                n = f"{L.name}.{p}"
                rows.append((f"{L.name}: {sym}", getattr(L, p), self.errors.get(n, float("nan")), unit))
            rows.append((f"{L.name}: SLD", L.sld * 1e6, float("nan"), "10⁻⁶ Å⁻²"))
        e = self._total_error()
        rows.append(("total film thickness", tot / 10, e if e is not None else float("nan"), "nm"))
        if self.model.use_sigma_d:
            rows.append(("thickness spread σ_d", self.model.sigma_d / 10,
                         self.errors.get(xrr.SIGMA_D, float("nan")) / 10, "nm"))
        if self.kiessig:
            rows.append(("Kiessig thickness", self.kiessig[0] / 10, self.kiessig[1] / 10, "nm"))
        if chi2 is not None:
            rows.append(("χ² (log₁₀)", chi2, float("nan"), ""))
        self.table.set_rows(rows)

    # ------------------------------------------------------------ comparison
    def _cmp_items(self):
        self.cmp.set_items([(id(s), Path(s.path).name if s.path else f"scan {i + 1}")
                            for i, s in enumerate(self.scans)])

    def _cmp_curves(self, keys, param, right_sig):
        q_axis = self.cb_c_x.currentIndex() == 0
        norm = self.chk_c_norm.isChecked()
        curves, path = [], None
        for s in self.scans:
            if id(s) not in keys:
                continue
            y = s.intensity.astype(float)
            x = xrr.q_of(s.two_theta, s.wavelength) if q_axis else s.two_theta
            sc = 1 / np.nanmax(y) if norm and np.nanmax(y) > 0 else 1.0
            fit = None
            if self.chk_c_model.isChecked() and s is self._scan():
                fit = (x, self.model.intensity(s.two_theta) * sc)
            name = Path(s.path).name if s.path else "scan"
            path = path or s.path
            pos = y > 0
            curves.append({"x": x[pos], "y": y[pos] * sc, "p": None, "err": None, "fit": fit,
                           "parts": {"file": name}, "name": name})
        if not curves:
            raise ValueError("Load scans first.")
        return {"curves": curves, "xlabel": "q (Å⁻¹)" if q_axis else "2θ (°)",
                "ylabel": "Intensity (normalised)" if norm else "Intensity (counts)", "ylog": True,
                "path": path, "columns": ("q" if q_axis else "2theta", "1/A" if q_axis else "deg", "I", "")}

    # ------------------------------------------------------------ export / database
    def on_save(self):
        s = self._scan()
        if s is None or not s.path:
            show_error(self, "XRR", ValueError("Load a scan first."))
            return
        try:
            base = f"{Path(s.path).stem}_xrr"
            lo, hi = self._range()
            meta = {"Content": "XRR fit (Parratt, Névot-Croce)", "Measurement": Path(s.path).name,
                    "Wavelength [A]": f"{self.model.wavelength:.6g}", "Fit range 2theta [deg]": f"{lo:.4g} - {hi:.4g}",
                    "Footprint sample / beam [mm]": f"{self.sp_sample.value():g} / {self.sp_beam.value():g}",
                    "Lines": "Cu Ka1 + Ka2" if self.chk_ka2.isChecked() else "Cu Ka1",
                    "Scattering factors": "Henke f1, f2 (CXRO)",
                    "Thickness fluctuation": (f"Gaussian, sigma_d = {self.model.sigma_d:.4g} A (incoherent average)"
                                              if self.model.use_sigma_d else "off"),
                    "Fitted": "yes" if self.fitted else "no (model only)",
                    "Errors from": self.robust().method() if self.robust() is not None else "covariance matrix",
                    "Weighting": self.cb_weight.currentText() + (f" (x {self.sp_w_fac.value():g} for 2theta = "
                                                                  f"{self.sp_w_from.value():g} - {self.sp_w_edge.value():g} deg)"
                                                                  if self.cb_weight.currentIndex() == 2 else "")}
            for n in self.model.names():
                e = self.errors.get(n)
                meta[self._label(n)] = f"{self.model.get(n):.6g}" + (f" ± {e:.3g}" if e is not None else "") + \
                    (" (fixed)" if n not in self.free else "")
            for L in self.model.layers:
                meta[f"{L.name} formula"] = L.formula
            meta["Total film thickness [nm]"] = f"{sum(L.d for L in self.model.layers[:-1]) / 10:.6g}"
            tt = s.two_theta
            cols = [("2theta", "deg", "", tt), ("q", "1/A", "", xrr.q_of(tt, self.model.wavelength)),
                    ("I", "counts", "data", s.intensity), ("I model", "counts", "", self.model.intensity(tt))]
            z, prof = self.model.profile()
            cols += [("z", "A", "SLD profile", z), ("SLD", "1e-6/A^2", "", prof)]
            csv = ex.out_dir(Path(s.path)) / f"{base}.csv"
            ex.write_origin(csv, meta, cols)
            png = ex.img_dir(Path(s.path), "xrr") / f"{base}.png"
            ex.save_figure(png, self.export.dpi(), draw_fit, tt, s.intensity, copy.deepcopy(self.model), lo, hi,
                           "q" if self.cb_x.currentText() == "q" else "2θ", self._title(), self.fitted, self._weighting())
            png2 = png.with_name(f"{base}_sld.png")
            ex.save_figure(png2, self.export.dpi(), draw_profile, copy.deepcopy(self.model), self._title())
        except Exception as exc:  # noqa: BLE001
            show_error(self, "XRR", exc)
            return
        self.log(f"Saved output/{csv.name}, figures {png.name}, {png2.name}")
        self.db.attach(str(csv), "results csv")
        self.db.attach(str(png), "figure")
        self.db.auto()

    def db_record(self) -> Measurement:
        s = self._scan()
        if s is None:
            raise ValueError("Load a scan first.")
        if not self.fitted:
            raise ValueError("Fit first.")
        res = []
        for L in self.model.layers:
            sub = L is self.model.layers[-1]
            for p, unit in (("d", "nm"), ("rho", "g/cm^3"), ("sigma", "nm")):
                if sub and p == "d":
                    continue
                v = getattr(L, p)
                e = self.errors.get(f"{L.name}.{p}")
                k = 0.1 if p in ("d", "sigma") else 1.0
                key = {"d": "thickness", "rho": "density", "sigma": "roughness"}[p]
                res.append(Result(key, float(v * k), float(e * k) if e is not None and np.isfinite(e) else None,
                                  unit, L.name))
        films = self.model.layers[:-1]
        tot_err, robust = self._total_error(), self.robust()
        # film thickness of the sample (sum of the film layers): also goes into the thin-film summary table
        res.append(Result("total thickness", sum(L.d for L in films) / 10, tot_err, "nm"))
        if self.model.use_sigma_d:
            e = self.errors.get(xrr.SIGMA_D)
            res.append(Result("thickness spread sigma_d", float(self.model.sigma_d) / 10,
                              float(e) / 10 if e is not None and np.isfinite(e) else None, "nm"))
        if self.kiessig:
            res.append(Result("Kiessig thickness", self.kiessig[0] / 10, self.kiessig[1] / 10, "nm"))
        if getattr(self, "last_fit", None) is not None:
            res.append(Result("chi2 (log10)", self.last_fit.chi2, None, ""))
        lo, hi = self._range()
        settings = {"fit range 2theta": [lo, hi], "wavelength_A": self.model.wavelength,
                    "footprint_mm": [self.sp_sample.value(), self.sp_beam.value()],
                    "layers": [{"name": L.name, "formula": L.formula} for L in self.model.layers],
                    "thickness_fluctuation": bool(self.model.use_sigma_d),
                    "free": sorted(self.free), "method": self.cb_method.currentText(), **self._weighting()}
        if robust is not None:
            settings["fit_errors"] = robust.state()
        if getattr(self, "last_fit", None) is not None and self.last_fit.at_bound:
            settings["at_bound"] = list(self.last_fit.at_bound)
        q = xrr.q_of(s.two_theta, self.model.wavelength)
        curves = [Curve("data", q, s.intensity.astype(float), "q (1/A)", "I (counts)", single=True,
                        kind="XRR data", main=True, axes="logy"),
                  Curve("model", q, self.model.intensity(s.two_theta), "q (1/A)", "I (counts)", single=True,
                        fit_of="data")]
        steps = [step("footprint", sample_mm=self.sp_sample.value(), beam_mm=self.sp_beam.value()),
                 step("layer model", layers=[f"{L.name} ({L.formula})" for L in self.model.layers],
                      thickness_spread=bool(self.model.use_sigma_d)),
                 step("fit", method=self.cb_method.currentText(), two_theta_min=lo, two_theta_max=hi,
                      free=sorted(self.free), errors=robust.method() if robust is not None else None,
                      **self._weighting())]
        if self.kiessig:
            steps.append(step("Kiessig fringes"))
        return Measurement(sample="", technique="XRR", raw_path=str(s.path), measured_at=file_date(s.path),
                           settings=settings, results=res, curves=curves, steps=steps)

    def _cmp_file(self, key):
        s = next((s for s in self.scans if id(s) == key), None)
        return (s.path, None) if s is not None and s.path else None
