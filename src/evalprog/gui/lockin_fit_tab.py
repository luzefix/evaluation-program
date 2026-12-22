"""Common frame of the lock-in Relaxation and f-Sweep tabs (R(H) scheme).

Left: 1 Measurement files (one entry per lock-in / segment; ticked = batch fit),
2 Signal (harmonic, V or Z = V/I, X / Y / R / θ, tab-specific options), 3 Fit (model,
range, weighting, parameter table with start values and fixed parameters), Export,
Database. Right: sub-tabs Data & fit (with residuals) | Overview | Fit results (table +
parameter against T / H / f) | Comparison, log below. Reading and fitting run in
background threads (``common.run_async``).

Subclasses set the class constants and implement ``read``, ``xy``, ``xlabel``,
``signal_rows``, ``draw_overview`` and optionally ``on_loaded``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QHeaderView, QLineEdit, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QWidget)

from evalprog.core import plotstyle as ps
from evalprog.core.export import MPL_LOCK, fit_path, now, safe_name, save_canvas, write_origin
from evalprog.core.lockin import fitting as lf
from evalprog.core.lockin import io as lio
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, output_dir, pair,
                     remember, run_async, tab_page)
from .db_widgets import SaveToDB, file_date
from .widgets import PlotWidget, ResultsTable, combo, group, hbox, info_label, open_files, scroll_panel, show_error

PARAMS = {"T": "temperature", "H": "field", "f": "frequency", "I": "current"}
PARAM_UNITS = {"T": "K", "H": "T", "f": "Hz", "I": "µA"}
NORMS = {"none": "none", "first": "÷ value at start", "last": "− value at end",
         "scaled": "(y − y_end)/(y_start − y_end)"}
FIT_X = {"T": "temperature (K)", "H": "field (T)", "f": "frequency (Hz)", "I": "current (µA)", "idx": "list order"}
FIT_COLOR = "C3"


def _num(text: str):
    try:
        v = float(str(text).replace(",", ".").strip())
        return v if np.isfinite(v) else None
    except ValueError:
        return None


def _val(v, spec, unit):
    return f"{v:{spec}} {unit}" if np.isfinite(v) else ""


class LockinFitTab(QWidget):
    KIND = "lockin"              # file name part / settings group
    TECH = "other"               # database technique
    MODELS: dict = {}
    DEFAULT_MODEL = ""
    XUNIT = ""
    XLOG = False
    FILE_HINT = ""
    TARGETS = ("shown",)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.series: list = []        # lio.Series
        self.fits: dict = {}          # sid -> FitResult
        self._pending: list = []
        self._build()

    # ================================================================ hooks
    def read_options(self) -> dict:
        """Reading options, taken from the widgets in the GUI thread."""
        return {}

    def read(self, path, opts: dict) -> list:
        """Runs in a background thread: no widget access, only ``opts``."""
        return lio.read_series(path)

    def xy(self, s: lio.Series):
        """x axis and complex signal: (x, z, z_err or None, unit)."""
        raise NotImplementedError

    def xlabel(self) -> str:
        return "x"

    def signal_rows(self) -> list:
        return []

    def draw_overview(self, fig, s, d):
        fig.clear()

    def on_loaded(self, new: list):
        pass

    def settings_extra(self) -> dict:
        return {}

    def unwrap(self) -> bool:
        return False

    # ================================================================ layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.filegrp = FileListGroup(self.on_add, self.on_remove, self.clear, checkable=True, hint=self.FILE_HINT)
        self.list = self.filegrp.list
        self.list.currentRowChanged.connect(self._on_current)
        b_all, b_none = QPushButton("Tick all"), QPushButton("Untick all")
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        self.filegrp.group.layout().addRow(hbox(b_all, b_none))
        lay.addWidget(self.filegrp.group)

        self.cb_harm = combo(["1st", "2nd", "3rd"])
        self.cb_signal = combo(list(lio.SIGNALS.values()))
        self.cb_quant = combo(list(lio.QUANTITIES.values()), lio.QUANTITIES["R"])
        self.chk_neg = QCheckBox("invert sign (−S)")
        self.chk_xlog, self.chk_ylog = QCheckBox("log x"), QCheckBox("log y")
        self.chk_xlog.setChecked(self.XLOG)
        rows = [("Harmonic", self.cb_harm), ("Signal", self.cb_signal), ("Quantity", self.cb_quant),
                self.chk_neg] + self.signal_rows() + [("Axes", hbox(self.chk_xlog, self.chk_ylog))]
        lay.addWidget(group("2  Signal", rows))
        for w in (self.cb_harm, self.cb_signal, self.cb_quant):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.chk_neg, self.chk_xlog, self.chk_ylog):
            w.toggled.connect(self.redraw)

        self.model_keys = list(self.MODELS)
        self.cb_model = combo([self.MODELS[k].name for k in self.model_keys],
                              self.MODELS[self.DEFAULT_MODEL].name if self.DEFAULT_MODEL else None)
        self.cb_model.currentIndexChanged.connect(self._on_model)
        self.lbl_formula = info_label("")
        self.ed_lo, self.ed_hi = QLineEdit(), QLineEdit()
        self.ed_lo.setPlaceholderText("min")
        self.ed_hi.setPlaceholderText("max")
        for e in (self.ed_lo, self.ed_hi):
            e.setToolTip(f"Fit range in {self.XUNIT or 'x units'} (empty = whole range)")
            e.editingFinished.connect(self.redraw)
        b_zoom, b_full = QPushButton("← zoom"), QPushButton("all")
        b_zoom.setToolTip("Take the fit range from the current zoom of the plot")
        b_zoom.clicked.connect(self._range_from_zoom)
        b_full.clicked.connect(self._range_clear)
        self.cb_weight = combo(list(lf.WEIGHTS.values()))
        self.cb_target = combo([lf.TARGETS[k] for k in self.TARGETS])
        self.ptable = QTableWidget(0, 6)
        self.ptable.setHorizontalHeaderLabels(["Parameter", "Start", "Fix", "Value", "±", "Unit"])
        self.ptable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.ptable.verticalHeader().setVisible(False)
        self.ptable.setMinimumHeight(150)
        self.ptable.setToolTip("Start: empty = automatic estimate. Fix: keep the parameter at its start "
                               "value (e.g. phase offset φ₀, drift c).")
        self.btn_fit = QPushButton("Fit current")
        self.btn_fit.clicked.connect(self.on_fit)
        self.btn_fit_all = QPushButton("Fit all ticked")
        self.btn_fit_all.clicked.connect(self.on_fit_all)
        b_auto, b_take, b_clear = QPushButton("Auto start"), QPushButton("Result → start"), QPushButton("Remove fit")
        b_auto.setToolTip("Clear the start values of free parameters (automatic estimate)")
        b_auto.clicked.connect(self._auto_start)
        b_take.clicked.connect(self._result_to_start)
        b_clear.clicked.connect(self._remove_fit)
        self.lbl_fit = info_label("")
        lay.addWidget(group("3  Fit", [
            ("Model", self.cb_model), self.lbl_formula, ("Range", hbox(self.ed_lo, "to", self.ed_hi, b_zoom, b_full)),
            ("Weighting", self.cb_weight), ("Fit to", self.cb_target), self.ptable,
            hbox(self.btn_fit, self.btn_fit_all), hbox(b_auto, b_take, b_clear), self.lbl_fit]))

        self.btn_save = QPushButton("Save results (CSV + PNG)")
        self.btn_save.clicked.connect(self.on_save)
        self.export = ExportGroup(lambda: self._out_folder(), [self.btn_save])
        lay.addWidget(self.export.group)
        self.db = SaveToDB(self.TECH, self.db_record, self, figure=lambda: self.plot.figure,
                           title=lambda: f"{self.TECH}: {self.current().label}" if self.current() else self.TECH)
        lay.addWidget(self.db.group)

        # right side
        self.tabs = QTabWidget()
        self.plot = PlotWidget(figsize=(8, 7))
        self.tabs.addTab(self.plot, "Data && fit")
        self.plot_ov = PlotWidget(figsize=(8, 7))
        self.tabs.addTab(self.plot_ov, "Overview")
        self.ftable = ResultsTable(["Series", "T (K)", "H (T)", "f (Hz)", "Model", "Fit to", "Range",
                                    "Parameters (± 1σ)", "R²", "χ²_red", "N"])
        self.ftable.itemSelectionChanged.connect(self._on_fit_row)
        self.cb_fp = combo([])
        self.cb_fx = combo(list(FIT_X.values()), FIT_X["T"])
        self.chk_fxlog, self.chk_fylog = QCheckBox("log x"), QCheckBox("log y")
        for w in (self.cb_fp, self.cb_fx):
            w.currentIndexChanged.connect(self.draw_fit_results)
        for w in (self.chk_fxlog, self.chk_fylog):
            w.toggled.connect(self.draw_fit_results)
        b_fsave = QPushButton("Save table")
        b_fsave.clicked.connect(self.on_save_fits)
        self.plot_fr = PlotWidget(figsize=(8, 4))
        fr = QSplitter(Qt.Vertical)
        fr.addWidget(self.ftable)
        fr.addWidget(tab_page([hbox("Plot", self.cb_fp, "against", self.cb_fx, self.chk_fxlog, self.chk_fylog,
                                    b_fsave)], self.plot_fr))
        fr.setSizes([260, 420])
        self.tabs.addTab(fr, "Fit results")
        self.cb_norm = combo(list(NORMS.values()))
        self.chk_c_fit = QCheckBox("fits as dashed lines")
        self.chk_c_fit.setChecked(True)
        self.chk_c_xlog, self.chk_c_ylog = QCheckBox("log x"), QCheckBox("log y")
        self.chk_c_xlog.setChecked(self.XLOG)
        self.cmp = ComparisonPanel(self._cmp_build, self.log, self.export.dpi, params=PARAMS,
                                   legend_fields={"file": "file", "T": "T", "H": "H", "f": "f"},
                                   default_param="T", name=f"{self.KIND}_comparison", legend_checked=("file",),
                                   data_page=pair([("Normalise", self.cb_norm), ("", self.chk_c_fit)],
                                                  [("", self.chk_c_xlog), ("", self.chk_c_ylog)]))
        self.cmp.controls.cb_marker.setCurrentText("points")
        self.cb_norm.currentIndexChanged.connect(self.cmp.replot)
        for w in (self.chk_c_fit, self.chk_c_xlog, self.chk_c_ylog):
            w.toggled.connect(self.cmp.replot)
        self.tabs.addTab(self.cmp, "Comparison")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda _r, k, _t: self._cmp_file(k) if k is not None else None)
        remember(self.KIND, {"harm": self.cb_harm, "signal": self.cb_signal, "quant": self.cb_quant,
                             "neg": self.chk_neg, "xlog": self.chk_xlog, "ylog": self.chk_ylog,
                             "model": self.cb_model, "weight": self.cb_weight, "target": self.cb_target,
                             "norm": self.cb_norm, **self._remember_extra()})
        self._on_model()

    def _remember_extra(self) -> dict:
        return {}

    def log(self, text):
        self.log_box.log(text)

    # ================================================================ files
    @property
    def files(self) -> list:
        return list(dict.fromkeys(str(s.path) for s in self.series))

    def on_add(self):
        paths = open_files(self, "Add lock-in files", "Lock-in data (*.h5 *.hdf5 *.csv *.dat *.txt);;All files (*)",
                           multi=True, key=f"{self.KIND}_dir")
        self.add_files(paths)

    def add_file(self, path):
        self.add_files([path])

    def add_files(self, paths):
        known = set(self.files)
        self._pending += [str(p) for p in paths if str(p) not in known and str(p) not in self._pending]
        self._next_load()

    def _next_load(self):
        if not self._pending or "_load_job" in self.__dict__.get("_async_jobs", {}):
            return
        paths, self._pending = list(self._pending), []
        read, opts = self.read, self.read_options()

        def _load_job():
            out = []
            for p in paths:
                try:
                    out.append((p, read(p, opts), None))
                except Exception as exc:      # report per file, keep the others
                    out.append((p, [], exc))
            return out

        def done(res):
            new = []
            for p, ss, exc in res:
                if exc is not None:
                    self.log(f"✗ {Path(p).name}: {exc}")
                    continue
                for s in ss:
                    self.series.append(s)
                    new.append(s)
                    self.log(f"Loaded {s.describe()}")
            if new:
                for s in dict.fromkeys(str(s.path) for s in new):
                    self.db.set_source(s)         # each file its own sample (asked if unknown)
                self._refresh_list(select=new[-1])     # the last added series becomes the highlighted one
                self.on_loaded(new)
                self.db.set_source(new[-1].path)
            self._next_load()

        run_async(self, _load_job, done, buttons=(self.filegrp.b_add,))

    def reload(self):
        """Read all files again (after an option that changes the reading)."""
        if "_load_job" in self.__dict__.get("_async_jobs", {}) or self._pending:
            self.log("  files are still being read – change the option again afterwards")
            return
        paths = self.files
        self.series.clear()
        self.fits.clear()
        self._refresh_list()
        self.add_files(paths)

    def on_remove(self, rows):
        for r in rows:
            it = self.list.item(r)
            if it is None:
                continue
            sid = it.data(Qt.UserRole)
            s = self._by_sid(sid)
            if s is not None:
                self.series.remove(s)
                self.fits.pop(sid, None)
                self.log(f"Removed {s.label}")
        self._refresh_list()

    def clear(self):
        self.series.clear()
        self.fits.clear()
        self._refresh_list()

    def _by_sid(self, sid):
        return next((s for s in self.series if s.sid == sid), None)

    def _refresh_list(self, select=None):
        cur = select.sid if select is not None else (self.current().sid if self.current() else None)
        ticked = {self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                  if self.list.item(i).checkState() == Qt.Checked}
        old = {self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())}
        self.filegrp.clear()
        row = -1
        for i, s in enumerate(self.series):
            mark = "  ✓fit" if s.sid in self.fits else ""
            self.filegrp.add_item(s.describe() + mark, s.sid, checked=s.sid in ticked or s.sid not in old,
                                  tip=str(s.path))
            if s.sid == cur:
                row = i
        self.list.blockSignals(True)
        self.list.setCurrentRow(row if row >= 0 else (0 if self.series else -1))
        self.list.blockSignals(False)
        self.cmp.set_items([(s.sid, s.label) for s in self.series])
        self._fill_fit_table()
        self._on_current()

    def _tick_all(self, on: bool):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def ticked(self) -> list:
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.Checked:
                s = self._by_sid(it.data(Qt.UserRole))
                if s is not None:
                    out.append(s)
        return out

    def current(self):
        it = self.list.currentItem()
        return self._by_sid(it.data(Qt.UserRole)) if it is not None else None

    def _on_current(self, *_):
        s = self.current()
        if s is not None:
            self.db.set_source(s.path)        # sample field follows the highlighted series
        if s is not None and s.sid in self.fits:
            self._show_fit(self.fits[s.sid])
        self.redraw()

    # ================================================================ data
    def harmonic(self) -> int:
        return self.cb_harm.currentIndex() + 1

    def signal(self) -> str:
        return list(lio.SIGNALS)[self.cb_signal.currentIndex()]

    def quantity(self) -> str:
        return list(lio.QUANTITIES)[self.cb_quant.currentIndex()]

    def target(self) -> str:
        return self.TARGETS[self.cb_target.currentIndex()]

    def data(self, s) -> dict:
        x, z, ze, unit = self.xy(s)
        sign = -1.0 if self.chk_neg.isChecked() else 1.0
        z = sign * z
        q = self.quantity()
        y = lio.project(z, q, unwrap=self.unwrap())
        e = lio.project_err(z, ze, q)
        ylabel, yunit = lio.quantity_label(q, self.harmonic(), unit, self.signal())
        return {"x": np.asarray(x, float), "z": z, "ze": ze, "y": y, "e": e, "ylabel": ylabel, "yunit": yunit,
                "unit": unit}

    def _key(self) -> dict:
        """What a fit belongs to (its curve is only drawn when these match)."""
        return {"signal": self.signal(), "harmonic": self.harmonic(), "neg": self.chk_neg.isChecked(),
                **self.settings_extra()}

    def fit_curve_ok(self, ft) -> bool:
        k = self._key()
        if any(ft.meta.get(a) != b for a, b in k.items()):
            return False
        m = self.MODELS.get(ft.model)
        if m is None:
            return False
        if m.complex and ft.quantity != "theta":
            return True
        return ft.quantity == self.quantity()

    def fit_eval(self, ft, x):
        m = self.MODELS[ft.model]
        q = self.quantity()
        y = lf.evaluate(m, ft.values, x, q)
        return np.asarray(y, float)

    # ================================================================ fit range / model / parameter table
    def xlim(self):
        lo, hi = _num(self.ed_lo.text()), _num(self.ed_hi.text())
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        return lo, hi

    def _range_from_zoom(self):
        axes = self.plot.figure.axes
        if not axes:
            return
        lo, hi = axes[0].get_xlim()
        self.ed_lo.setText(f"{lo:.6g}")
        self.ed_hi.setText(f"{hi:.6g}")
        self.redraw()

    def _range_clear(self):
        self.ed_lo.clear()
        self.ed_hi.clear()
        self.redraw()

    def model(self) -> lf.Model:
        return self.MODELS[self.model_keys[self.cb_model.currentIndex()]]

    def _on_model(self, *_):
        m = self.model()
        self.lbl_formula.setText(m.formula + ("   (complex response)" if m.complex else ""))
        self.ptable.setRowCount(0)
        for p in m.params:
            r = self.ptable.rowCount()
            self.ptable.insertRow(r)
            it = QTableWidgetItem(p.label)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            it.setToolTip(p.name)
            self.ptable.setItem(r, 0, it)
            self.ptable.setItem(r, 1, QTableWidgetItem(f"{p.value:g}" if p.fixed else ""))
            fx = QTableWidgetItem("")
            fx.setFlags((fx.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            fx.setCheckState(Qt.Checked if p.fixed else Qt.Unchecked)
            self.ptable.setItem(r, 2, fx)
            for c in (3, 4, 5):
                it = QTableWidgetItem("")
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.ptable.setItem(r, c, it)
        s = self.current()
        if s is not None and s.sid in self.fits and self.fits[s.sid].model == m.key:
            self._show_fit(self.fits[s.sid])

    def starts_fixed(self):
        m = self.model()
        start, fixed = {}, {}
        for r, p in enumerate(m.params):
            v = _num(self.ptable.item(r, 1).text()) if self.ptable.item(r, 1) else None
            if self.ptable.item(r, 2).checkState() == Qt.Checked:
                fixed[p.name] = v if v is not None else p.value
            elif v is not None:
                start[p.name] = v
        return start, fixed

    def _auto_start(self):
        for r in range(self.ptable.rowCount()):
            if self.ptable.item(r, 2).checkState() != Qt.Checked:
                self.ptable.item(r, 1).setText("")

    def _result_to_start(self):
        for r in range(self.ptable.rowCount()):
            v = self.ptable.item(r, 3).text()
            if v:
                self.ptable.item(r, 1).setText(v)

    def _show_fit(self, ft):
        if ft.model != self.model().key:
            i = self.model_keys.index(ft.model) if ft.model in self.model_keys else -1
            if i >= 0:
                self.cb_model.blockSignals(True)
                self.cb_model.setCurrentIndex(i)
                self.cb_model.blockSignals(False)
                self._on_model()
        vals = {n: (v, e, u, fx) for n, v, e, u, fx in zip(ft.names, ft.values, ft.errors, ft.units, ft.fixed)}
        for r, p in enumerate(self.model().params):
            if p.name in vals:
                v, e, u, fx = vals[p.name]
                self.ptable.item(r, 3).setText(f"{v:.6g}")
                self.ptable.item(r, 4).setText("fixed" if fx else (f"{e:.2g}" if np.isfinite(e) else "–"))
                self.ptable.item(r, 5).setText(u)
        extra = [f"{lab} = {v:.5g}" + (f" ± {e:.2g}" if np.isfinite(e) and e > 0 else "") + (f" {u}" if u else "")
                 for _n, lab, v, e, u in ft.derived]
        self.lbl_fit.setText("\n".join(extra + [
            f"R² = {ft.r2:.5g}, χ²_red = {ft.chi2_red:.3g}, rms = {ft.rms:.3g}, N = {ft.n_points}",
            f"AIC = {ft.aic:.1f}, BIC = {ft.bic:.1f}" + ("" if ft.ok else f"  – {ft.message}")]))

    # ================================================================ fitting
    def _fit_job_args(self, s):
        d = self.data(s)
        target = self.target()
        if target == "XY":
            y, err, q = d["z"], d["ze"], "XY"
        else:
            y, err, q = d["y"], d["e"], self.quantity()
        start, fixed = self.starts_fixed()
        weight = list(lf.WEIGHTS)[self.cb_weight.currentIndex()]
        meta = {"series": s.label, "path": str(s.path), "T_K": s.mean("T"), "H_T": s.mean("H"),
                "f_Hz": s.mean("f"), "I_uA": s.mean("I"), "sid": s.sid, "ylabel": d["ylabel"], **self._key()}
        return dict(x=d["x"], y=y, err=err, quantity=q, weight=weight, xlim=self.xlim(), start=start, fixed=fixed,
                    xunit=self.XUNIT, yunit=d["yunit"]), meta

    def on_fit(self):
        s = self.current()
        if s is None:
            return
        try:
            kw, meta = self._fit_job_args(s)
        except ValueError as exc:
            show_error(self, "Fit", exc)
            return
        model = self.model()

        def fit_one():
            ft = lf.fit(model, **kw)
            ft.meta.update(meta)
            return ft

        run_async(self, fit_one, lambda ft: self._fits_done([ft]), buttons=(self.btn_fit, self.btn_fit_all))

    def on_fit_all(self):
        jobs, skipped = [], []
        for s in self.ticked():
            try:
                jobs.append(self._fit_job_args(s))
            except ValueError as exc:
                skipped.append(f"{s.label}: {exc}")
        for m in skipped:
            self.log(f"  skipped – {m}")
        if not jobs:
            return
        model = self.model()

        def fit_many():
            out = []
            for kw, meta in jobs:
                try:
                    ft = lf.fit(model, **kw)
                    ft.meta.update(meta)
                    out.append(ft)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    out.append(f"{meta['series']}: {exc}")
            return out

        run_async(self, fit_many, self._fits_done, buttons=(self.btn_fit, self.btn_fit_all))

    def _fits_done(self, results):
        cur = self.current()
        for ft in results:
            if isinstance(ft, str):
                self.log(f"  ✗ fit failed – {ft}")
                continue
            self.fits[ft.meta["sid"]] = ft
            self.log(f"Fit {ft.meta['series']} ({ft.model_name}, {ft.quantity}, "
                     f"{ft.xlim[0]:.4g}–{ft.xlim[1]:.4g} {self.XUNIT}): {ft.summary()}; R² = {ft.r2:.5g}"
                     + ("" if ft.ok else f"  WARNING: {ft.message}"))
        if cur is not None and cur.sid in self.fits:
            self._show_fit(self.fits[cur.sid])
        self._refresh_list()
        self.db.auto()

    def _remove_fit(self):
        s = self.current()
        if s is not None and self.fits.pop(s.sid, None) is not None:
            self.log(f"Fit of {s.label} removed")
            self.lbl_fit.setText("")
            self._on_model()
            self._refresh_list()

    # ================================================================ drawing
    def redraw(self, *_):
        s = self.current()
        fig = self.plot.figure
        with MPL_LOCK:
            fig.clear()
            if s is None:
                self.plot.draw()
                self.plot_ov.figure.clear()
                self.plot_ov.draw()
                return
            try:
                d = self.data(s)
            except ValueError as exc:
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, str(exc), ha="center", va="center", color="0.4", transform=ax.transAxes, wrap=True)
                self.plot.draw()
                return
            self.draw_main(fig, s, d)
        self.plot.draw()
        with MPL_LOCK:
            self.draw_overview(self.plot_ov.figure, s, d)
        self.plot_ov.draw()

    def draw_main(self, fig, s, d, title=None):
        ft = self.fits.get(s.sid)
        show_fit = ft is not None and self.fit_curve_ok(ft)
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1]) if show_fit else fig.add_gridspec(1, 1)
        ax = fig.add_subplot(gs[0])
        x, y, e = d["x"], d["y"], d["e"]
        lo, hi = self.xlim()
        inr = np.ones(x.size, bool)
        if lo is not None:
            inr &= x >= lo
        if hi is not None:
            inr &= x <= hi
        if show_fit:
            inr = (x >= ft.xlim[0]) & (x <= ft.xlim[1])
        mk = "o" if x.size < 400 else "."
        if e is not None and np.isfinite(e).any():
            ax.errorbar(x[inr], y[inr], yerr=e[inr], fmt=mk, ms=3, color="C0", elinewidth=0.6, capsize=0,
                        label="data")
            if (~inr).any():
                ax.errorbar(x[~inr], y[~inr], yerr=e[~inr], fmt=mk, ms=3, color="0.7", elinewidth=0.6, capsize=0)
        else:
            ax.plot(x[inr], y[inr], mk, ms=3, color="C0", label="data")
            if (~inr).any():
                ax.plot(x[~inr], y[~inr], mk, ms=3, color="0.7", label="outside fit range")
        if lo is not None:
            ax.axvline(lo, color="0.5", ls=":", lw=0.8)
        if hi is not None:
            ax.axvline(hi, color="0.5", ls=":", lw=0.8)
        if show_fit:
            xs = self._dense(x, ft.xlim)
            ax.plot(xs, self.fit_eval(ft, xs), "-", color=FIT_COLOR, lw=1.4, label=f"fit: {ft.model_name}")
            axr = fig.add_subplot(gs[1], sharex=ax)
            res = y[inr] - self.fit_eval(ft, x[inr])
            if self.quantity() == "theta":
                res = (res + 180) % 360 - 180
            axr.plot(x[inr], res, mk, ms=2.5, color="C0")
            axr.axhline(0, color=FIT_COLOR, lw=0.8)
            axr.set_ylabel("residual")
            axr.set_xlabel(self.xlabel())
            axr.grid(True, alpha=ps.GRID_ALPHA)
            ax.tick_params(labelbottom=False)
            txt = "\n".join([f"{lab} = {v:.4g}" + (f" ± {er:.2g}" if np.isfinite(er) and er > 0 else "")
                             + (f" {u}" if u else "") for _n, lab, v, er, u in ft.rows()])
            ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=7, va="bottom", ha="left",
                    bbox=dict(fc="white", ec="0.8", alpha=0.85))
            if self.chk_xlog.isChecked():
                axr.set_xscale("log")
        else:
            ax.set_xlabel(self.xlabel())
        if self.chk_xlog.isChecked():
            ax.set_xscale("log")
        if self.chk_ylog.isChecked():
            ax.set_yscale("log")
        ax.set_ylabel(d["ylabel"])
        ax.set_title(title or s.label, fontsize=9)
        ax.grid(True, which="both" if self.chk_xlog.isChecked() else "major", alpha=ps.GRID_ALPHA)
        ax.legend(fontsize=7, loc="best")

    def _dense(self, x, lim):
        lo, hi = lim
        if self.chk_xlog.isChecked() and lo > 0:
            return np.geomspace(lo, hi, 600)
        return np.linspace(lo, hi, 600)

    # ================================================================ fit results sub-tab
    def _fit_list(self) -> list:
        return [self.fits[s.sid] for s in self.series if s.sid in self.fits]

    def _fill_fit_table(self):
        fits = self._fit_list()
        rows = []
        for ft in fits:
            m = ft.meta
            rows.append((m.get("series", ""), m.get("T_K", np.nan), m.get("H_T", np.nan), m.get("f_Hz", np.nan),
                         ft.model_name, ft.quantity, f"{ft.xlim[0]:.4g}–{ft.xlim[1]:.4g}", ft.summary(), ft.r2,
                         ft.chi2_red, ft.n_points))
        self.ftable.set_rows(rows)
        names = []
        for ft in fits:
            for n, lab, _v, _e, u in ft.rows():
                t = f"{lab} [{u}]" if u else lab
                if t not in names:
                    names.append(t)
        cur = self.cb_fp.currentText()
        self.cb_fp.blockSignals(True)
        self.cb_fp.clear()
        self.cb_fp.addItems(names)
        if cur in names:
            self.cb_fp.setCurrentText(cur)
        self.cb_fp.blockSignals(False)
        self.draw_fit_results()

    def _on_fit_row(self):
        r = self.ftable.selected_row()
        fits = self._fit_list()
        if r is None or r >= len(fits):
            return
        sid = fits[r].meta.get("sid")
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == sid:
                self.list.setCurrentRow(i)
                break

    def fit_points(self):
        """(x, y, err, xlabel, ylabel, names) of the parameter chosen in 'Fit results'."""
        sel = self.cb_fp.currentText()
        xkey = list(FIT_X)[self.cb_fx.currentIndex()]
        xs, ys, es, names = [], [], [], []
        for i, ft in enumerate(self._fit_list()):
            for _n, lab, v, e, u in ft.rows():
                if (f"{lab} [{u}]" if u else lab) == sel:
                    xv = i + 1 if xkey == "idx" else ft.meta.get({"T": "T_K", "H": "H_T", "f": "f_Hz",
                                                                  "I": "I_uA"}[xkey], np.nan)
                    xs.append(xv)
                    ys.append(v)
                    es.append(e)
                    names.append(ft.meta.get("series", ""))
        return (np.array(xs, float), np.array(ys, float), np.array(es, float), FIT_X[xkey], sel, names)

    def draw_fit_results(self, *_):
        fig = self.plot_fr.figure
        with MPL_LOCK:
            fig.clear()
            x, y, e, xl, yl, _names = self.fit_points()
            if x.size:
                ax = fig.add_subplot(111)
                o = np.argsort(x)
                ax.errorbar(x[o], y[o], yerr=np.where(np.isfinite(e[o]), e[o], 0), fmt="o-", ms=4, lw=0.8, capsize=2)
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
                if self.chk_fxlog.isChecked():
                    ax.set_xscale("log")
                if self.chk_fylog.isChecked():
                    ax.set_yscale("log")
                ax.grid(True, alpha=ps.GRID_ALPHA)
        self.plot_fr.draw()

    # ================================================================ comparison
    def _norm(self, x, y):
        key = list(NORMS)[self.cb_norm.currentIndex()]
        ok = np.isfinite(y)
        if key == "none" or ok.sum() < 2:
            return 1.0, 0.0
        o = np.argsort(x[ok])
        yy = y[ok][o]
        n = max(3, yy.size // 100)
        y0, y1 = float(np.mean(yy[:n])), float(np.mean(yy[-n:]))
        if key == "first":
            return (y0 or 1.0), 0.0
        if key == "last":
            return 1.0, y1
        return ((y0 - y1) or 1.0), y1

    def _cmp_file(self, sid):
        s = self._by_sid(sid)
        return (s.path, s.label) if s is not None else None

    def _data_steps(self) -> list:
        """How x and y were made from the lock-in data (settings of group 2)."""
        out = [step("lock-in signal", signal=self.signal(), harmonic=self.harmonic(), quantity=self.quantity())]
        if self.chk_neg.isChecked():
            out.append(step("sign inverted"))
        ex = self.settings_extra()
        if "t0" in ex:
            out.append(step("start time t0", **ex))
        elif ex.get("average"):
            out.append(step("equal frequencies averaged"))
        if self.unwrap():
            out.append(step("phase unwrapped"))
        return out

    def _cmp_build(self, keys, param, right_sig):
        curves = []
        d = None
        for sid in keys:
            s = self._by_sid(sid)
            if s is None:
                continue
            try:
                d = self.data(s)
            except ValueError as exc:
                self.log(f"  {s.label}: {exc}")
                continue
            a, b = self._norm(d["x"], d["y"])
            c = {"x": d["x"], "y": (d["y"] - b) / a, "name": s.label, "steps": self._data_steps(),
                 "p": s.mean(param) if param != "idx" and np.isfinite(s.mean(param)) else None,
                 "parts": {k: v for k, v in (("file", s.label), ("T", _val(s.mean("T"), ".3g", "K")),
                                                     ("H", _val(s.mean("H"), ".4g", "T")),
                                                     ("f", _val(s.mean("f"), ".4g", "Hz"))) if v}}
            ft = self.fits.get(sid)
            if self.chk_c_fit.isChecked() and ft is not None and self.fit_curve_ok(ft):
                xs = np.linspace(*ft.xlim, 400) if not self.chk_c_xlog.isChecked() or ft.xlim[0] <= 0 \
                    else np.geomspace(*ft.xlim, 400)
                c["fit"] = (xs, (self.fit_eval(ft, xs) - b) / a)
            curves.append(c)
        if not curves or d is None:
            raise ValueError("No curves marked.")
        key = list(NORMS)[self.cb_norm.currentIndex()]
        ylabel = d["ylabel"] if key == "none" else f"{d['ylabel'].split(' [')[0]} ({NORMS[key]})"
        first = self._by_sid(keys[0])
        return {"curves": curves, "xlabel": self.xlabel(), "ylabel": ylabel, "xlog": self.chk_c_xlog.isChecked(),
                "ylog": self.chk_c_ylog.isChecked(), "param_units": PARAM_UNITS,
                "path": str(first.path) if first is not None else None,
                "columns": (self.xlabel().split(" (")[0], self.XUNIT, ylabel.split(" [")[0],
                            d["yunit"] if key in ("none", "last") else "")}

    # ================================================================ export
    def _out_folder(self):
        s = self.current() or (self.series[0] if self.series else None)
        return Path(s.path).parent / "output" if s is not None else None

    def _data_columns(self, s, d):
        cols = [(self.xlabel().split(" (")[0], self.XUNIT, s.label, d["x"]),
                (d["ylabel"].split(" [")[0], d["yunit"], s.label, d["y"])]
        if d["e"] is not None:
            cols.append((f"d{d['ylabel'].split(' [')[0]}", d["yunit"], "standard error", d["e"]))
        ft = self.fits.get(s.sid)
        if ft is not None and self.fit_curve_ok(ft):
            yf = self.fit_eval(ft, d["x"])
            inr = (d["x"] >= ft.xlim[0]) & (d["x"] <= ft.xlim[1])
            cols.append(("fit", d["yunit"], ft.model_name, np.where(inr, yf, np.nan)))
            cols.append(("residual", d["yunit"], "", np.where(inr, d["y"] - yf, np.nan)))
        return cols

    def on_save(self):
        if not self.series:
            return
        try:
            saved = self.save()
        except Exception as exc:
            show_error(self, "Save results", exc)
            return
        for p in saved:
            if p.suffix == ".png" and p.stem.endswith(self.KIND):
                self.db.attach(str(p), "figure")
            elif p.name.endswith("_fits.csv"):
                self.db.attach(str(p), "results csv")
        self.db.auto()
        self.log("Saved to output/: " + ", ".join(p.name for p in saved))

    def save(self) -> list:
        cur = self.current() or self.series[0]
        out = output_dir(cur.path)
        q = self.quantity()
        meta0 = {"Evaluated": now(), "Signal": f"{lio.HARM_NAMES[self.harmonic()]} harmonic, "
                                               f"{lio.SIGNALS[self.signal()]}, {lio.QUANTITIES[q]}",
                 **{k: str(v) for k, v in self.settings_extra().items()}}
        saved = []
        todo = [s for s in self.series if s.sid in self.fits]
        if cur not in todo:
            todo.insert(0, cur)
        for s in todo:
            d = self.data(s)
            p = out / f"{safe_name(s.label)}_{self.KIND}_{q}_data.csv"
            meta = {"File": str(s.path), "Series": s.label, **meta0}
            ft = self.fits.get(s.sid)
            if ft is not None:
                meta.update({"Model": f"{ft.model_name}: {ft.formula}", "Fit to": ft.quantity,
                             "Fit range": f"{ft.xlim[0]:.6g} - {ft.xlim[1]:.6g} {self.XUNIT}",
                             "Weighting": ft.weight, "Result": ft.summary(), "R2": f"{ft.r2:.6g}"})
            write_origin(p, meta, self._data_columns(s, d))
            saved.append(fit_path(p))
        fits = self._fit_list()
        base = f"{safe_name(cur.path.stem)}_{self.KIND}"
        if fits:
            p = out / f"{base}_fits.csv"
            write_origin(p, {"Content": f"{self.TECH} fits", **meta0}, lf.fit_table_columns(fits))
            saved.append(fit_path(p))
        dpi = self.export.dpi()
        for fig, name in ((self.plot.figure, base), (self.plot_ov.figure, f"{base}_overview"),
                          (self.plot_fr.figure, f"{base}_fitparams")):
            if not fig.axes:
                continue
            p = fit_path(out / f"{name}.png")
            with MPL_LOCK:
                save_canvas(fig, p, dpi)
            saved.append(p)
        return saved

    def on_save_fits(self):
        fits = self._fit_list()
        if not fits:
            return
        try:
            out = output_dir(fits[0].meta["path"])
            p = out / f"{safe_name(Path(fits[0].meta['path']).stem)}_{self.KIND}_fits.csv"
            write_origin(p, {"Content": f"{self.TECH} fits", "Evaluated": now()}, lf.fit_table_columns(fits))
        except Exception as exc:
            show_error(self, "Save table", exc)
            return
        self.db.attach(str(fit_path(p)), "results csv")
        self.log(f"Fit table saved: output/{fit_path(p).name}")

    # ================================================================ database
    def db_record(self) -> list:
        if not self.series:
            raise ValueError("Load a measurement first.")
        todo = [s for s in self.series if s.sid in self.fits] or [self.current() or self.series[0]]
        out = []
        for s in todo:
            d = self.data(s)
            ft = self.fits.get(s.sid)
            res = []
            for key, unit in (("T", "K"), ("H", "T"), ("f", "Hz"), ("I", "µA")):
                v = s.mean(key)
                if np.isfinite(v):
                    res.append(Result(key, float(v), None, unit))
            par = {k: (float(s.mean(k)), u) for k, u in PARAM_UNITS.items() if np.isfinite(s.mean(k))}
            curves = [Curve(f"data {s.label}", d["x"], d["y"], self.xlabel(), d["ylabel"], single=True, main=True,
                            kind=d["ylabel"], axes="logx" if self.XLOG else "", params=par, steps=self._data_steps())]
            steps = []
            settings = {"signal": self.signal(), "harmonic": self.harmonic(), "quantity": self.quantity(),
                        "inverted": self.chk_neg.isChecked(), "series": s.label, **self.settings_extra()}
            if ft is not None:
                for n, _lab, v, e, u in ft.rows():
                    if np.isfinite(v):
                        res.append(Result(n, float(v), float(e) if np.isfinite(e) else None, u))
                res += [Result("R2", float(ft.r2)), Result("chi2_red", float(ft.chi2_red))]
                if self.fit_curve_ok(ft):
                    xs = self._dense(d["x"], ft.xlim)
                    curves.append(Curve(f"fit {ft.model_name}", xs, self.fit_eval(ft, xs), self.xlabel(), d["ylabel"],
                                        fit_of=curves[0].name))
                steps.append(step("fit", model=ft.model_name, fit_to=ft.quantity, x_min=ft.xlim[0], x_max=ft.xlim[1],
                                  weight=ft.weight, fixed=[n for n, fx in zip(ft.names, ft.fixed) if fx]))
                settings.update({"model": ft.model, "model_name": ft.model_name, "formula": ft.formula,
                                 "fit_to": ft.quantity, "range": list(ft.xlim), "weight": ft.weight,
                                 "fixed": [n for n, fx in zip(ft.names, ft.fixed) if fx]})
            out.append(Measurement(sample="", technique=self.TECH, raw_path=str(s.path), label=s.label,
                                   measured_at=file_date(s.path), settings=settings, results=res, curves=curves,
                                   steps=steps))
        return out
