"""Fit window of the R(T) tab: zoomable preview, interpolation and series of fits.

Fits the curve highlighted in the R(T) tab (quantity / branch as shown there) in many
temperature windows – e.g. T^n with free n from the lowest temperature upwards in
steps of a few K – and plots how a fit parameter (usually the exponent n) develops
with temperature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout, QWidget

from evalprog.core.rt import fits as rf

from .common import run_async
from .widgets import PlotWidget, ResultsTable, combo, group, hbox, info_label, save_file, show_error, spin

MODEL_KEYS = list(rf.MODELS)


class RTFitStudio(QDialog):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.setWindowTitle("R(T) fit window: zoom, interpolation, fit series")
        self.resize(1250, 850)
        self.setWindowFlag(Qt.Window)
        self.series: list[rf.FitResult] = []
        self.T = self.y = None
        self.key = None
        self.Ti = self.yi = None
        self.unit = ""
        self.label = ""
        self.q = 0
        self.scale = None           # geometry factor of the loaded curve (outdated fits)

        # --- view
        self.sp_vx0 = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_vx1 = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_vx0.setSpecialValueText("auto")
        self.sp_vx1.setSpecialValueText("auto")
        self.sp_vy0 = spin(0.0, -1e12, 1e12, 5, 1)
        self.sp_vy1 = spin(0.0, -1e12, 1e12, 5, 1)
        self.chk_ylim = QCheckBox("fixed y range")
        self.chk_ylim.toggled.connect(self.redraw)
        for w in (self.sp_vx0, self.sp_vx1, self.sp_vy0, self.sp_vy1):
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self.redraw)
        self.b_fitview = QPushButton("Zoom to data in T range")
        self.b_fitview.setToolTip("Sets T and y range to the part of the data inside the shown T range")
        self.b_fitview.clicked.connect(self.autoscale_y)
        self.cb_raw = combo(["points", "line", "hidden"])
        self.cb_raw.currentIndexChanged.connect(self.redraw)
        # --- interpolation
        self.chk_interp = QCheckBox("use interpolated curve")
        self.chk_interp.toggled.connect(self._on_changed)
        self.cb_method = combo(list(rf.INTERP_METHODS.values()), rf.INTERP_METHODS["pchip"])
        self.cb_method.currentIndexChanged.connect(self._on_changed)
        self.sp_istep = spin(0.1, 0.001, 100, 3, 0.05, " K")
        self.sp_istep.setKeyboardTracking(False)      # no re-interpolation per typed digit
        self.sp_istep.valueChanged.connect(self._on_changed)
        self.cb_idraw = combo(["pins (points)", "line", "both"])
        self.cb_idraw.currentIndexChanged.connect(self.redraw)
        self.chk_ifit = QCheckBox("fit the interpolated points (otherwise the raw data)")
        self.chk_ifit.setChecked(True)
        # --- fit
        self.cb_model = combo([rf.MODELS[k][0] for k in MODEL_KEYS])
        self.cb_model.setCurrentIndex(MODEL_KEYS.index("power_free"))
        self.cb_model.currentIndexChanged.connect(self._on_model)
        self.sp_n = spin(2.0, 0.05, 15, 2, 0.5)
        self.sp_order = QSpinBox()
        self.sp_order.setRange(0, 10)
        self.sp_order.setValue(2)
        self.sp_t0 = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_t0.setSpecialValueText("lowest T")
        self.sp_t1 = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_t1.setSpecialValueText("highest T")
        self.sp_width = spin(10.0, 0.01, 1000, 2, 1, " K")
        self.sp_step = spin(5.0, 0.01, 1000, 2, 1, " K")
        self.sp_sfac = spin(1.0, 0.5, 3.0, 3, 0.05)
        self.sp_sfac.setToolTip("Step of the next window = step of the previous one × this factor "
                                "(1 = constant steps, 1.2 = steps grow 20 % per window)")
        self.sp_wfac = spin(1.0, 0.5, 3.0, 3, 0.05)
        self.sp_wfac.setToolTip("Sliding mode: width of the next window = previous width × this factor "
                                "(1 = constant width)")
        self.sp_wadd = spin(0.0, -100, 1000, 3, 0.5, " K")
        self.sp_wadd.setToolTip("Sliding mode: the window moves up by the step AND becomes this much wider "
                                "with every window (0 = constant width)")
        self.cb_mode = combo(["sliding window (fixed width)", "growing (T_min fixed, T_max rises)"])
        self.b_single = QPushButton("Single fit (T range = start … start + width)")
        self.b_single.clicked.connect(self.on_single)
        self.b_series = QPushButton("Fit series")
        self.b_series.clicked.connect(self.on_series)
        self.b_clear = QPushButton("Clear")
        self.b_clear.clicked.connect(self.on_clear)
        self.cb_param = combo(["n"])
        self.cb_param.currentIndexChanged.connect(self.redraw_param)
        self.cb_param2 = combo(["(none)"])
        self.cb_param2.setToolTip("Second parameter (e.g. the amplitude A) on the right axis of the parameter plot")
        self.cb_param2.currentIndexChanged.connect(self.redraw_param)
        self.cb_x = combo(["window centre", "T_max of window", "T_min of window"])
        self.cb_x.currentIndexChanged.connect(self.redraw_param)
        self.sp_nref = spin(2.0, 0.05, 15, 2, 0.5)
        self.sp_ntol = spin(0.2, 0.001, 15, 3, 0.05)
        tip = ("Phase diagram: the database gets T_n = highest T up to which the fitted exponent n stays "
               "within n_ref ± tolerance in all windows from the lowest T upwards (e.g. Fermi-liquid range "
               "n = 2). It is plotted at the field of this measurement in the Phase diagram tab.")
        self.sp_nref.setToolTip(tip)
        self.sp_ntol.setToolTip(tip)
        self.chk_lab = QCheckBox("use this figure + series for database / lab book export")
        self.chk_lab.setChecked(True)
        self.chk_lab.setToolTip("When fits exist, 'Save to database' / elabFTW of the R(T) tab export this "
                                "window's figure and add the series (n, A, … vs T) to the results and curves")
        self.chk_fits = QCheckBox("draw fit curves in the preview")
        self.chk_fits.setChecked(True)
        self.chk_fits.toggled.connect(self.redraw)
        self.b_export = QPushButton("Export series (.csv)")
        self.b_export.clicked.connect(self.on_export)
        self.b_reload = QPushButton("Reload curve from tab")
        self.b_reload.clicked.connect(self.reload)
        self.lbl = info_label("Fits the curve highlighted in the R(T) tab (quantity and branch as set "
                              "there). Sliding: windows of fixed width moved up by the step; growing: "
                              "T_min stays at the start, T_max rises by the step.")

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addWidget(group("View (zoom with the toolbar or here)", [
            ("T range", hbox(self.sp_vx0, self.sp_vx1)), ("y range", hbox(self.sp_vy0, self.sp_vy1)),
            self.chk_ylim, self.b_fitview, ("Raw data", self.cb_raw), self.b_reload]))
        sl.addWidget(group("Interpolation", [
            self.chk_interp, ("Method", self.cb_method), ("Spacing", self.sp_istep),
            ("Display", self.cb_idraw), self.chk_ifit]))
        sl.addWidget(group("Fit", [
            ("Model", self.cb_model), ("n / order", hbox("n", self.sp_n, "order", self.sp_order)),
            ("Start T", self.sp_t0), ("Stop T", self.sp_t1), ("Window width", self.sp_width),
            ("Step", self.sp_step), ("Step growth ×", self.sp_sfac),
            ("Width growth × (sliding)", self.sp_wfac),
            ("Width growth + (sliding)", self.sp_wadd), ("Mode", self.cb_mode), self.b_single, self.b_series, self.b_clear,
            self.chk_fits]))
        sl.addWidget(group("Parameter plot", [("Left axis", self.cb_param),
                                              ("Right axis", self.cb_param2), ("x axis", self.cb_x),
                                              ("n_ref / ± (phase diagram)", hbox(self.sp_nref, self.sp_ntol)),
                                              self.chk_lab, self.b_export]))
        sl.addWidget(self.lbl)
        sl.addStretch(1)
        side.setFixedWidth(360)

        self.plot = PlotWidget(self, figsize=(8, 8))
        self.table = ResultsTable(["#", "T_min", "T_max", "N", "Parameters (± 1σ)", "R²"])
        self.table.setMaximumHeight(190)
        self.table.itemSelectionChanged.connect(self.redraw)
        mid = QVBoxLayout()
        mid.addWidget(self.plot, 1)
        mid.addWidget(self.table)
        lay = QHBoxLayout(self)
        lay.addWidget(side)
        lay.addLayout(mid, 1)
        self._on_model()
        self.reload()

    # ------------------------------------------------------------ data
    def model(self):
        return MODEL_KEYS[self.cb_model.currentIndex()]

    def _n(self):
        m = self.model()
        if m in rf.ORDER_MODELS:
            return self.sp_order.value()
        return self.sp_n.value() if m in rf.EXPONENT_MODELS else None

    def _on_model(self):
        m = self.model()
        self.sp_n.setEnabled(m in rf.EXPONENT_MODELS)
        self.sp_order.setEnabled(m in rf.ORDER_MODELS)
        if m in rf.EXPONENT_MODELS:
            self.sp_n.setValue(rf.EXPONENT_MODELS[m])
        names = rf._spec(m, self._n()).names
        self.cb_param.blockSignals(True)
        self.cb_param.clear()
        self.cb_param.addItems(names)
        if "n" in names:
            self.cb_param.setCurrentText("n")
        elif len(names) > 1:
            self.cb_param.setCurrentIndex(1)
        self.cb_param.blockSignals(False)
        self.cb_param2.blockSignals(True)
        self.cb_param2.clear()
        self.cb_param2.addItems(["(none)"] + list(names))
        self.cb_param2.setCurrentText("A" if "A" in names else "(none)")
        self.cb_param2.blockSignals(False)

    def reload(self):
        it = self.tab.list.currentItem()
        c = self.tab.curve(it) if it is not None else None
        if c is None:
            self.T = self.y = None
            self.lbl.setText("No curve / branch with data selected in the R(T) tab.")
            self.redraw()
            return
        self.T, self.y, self.label, self.unit = c
        self.key = tuple(it.data(Qt.UserRole))
        self.q = self.tab.cb_qty.currentIndex()
        self.scale = self.tab.y_scale(self.key, self.q)
        o = np.argsort(self.T)
        self.T, self.y = self.T[o], self.y[o]
        self._on_changed()

    def _on_changed(self, *_):
        self.Ti = self.yi = None
        if self.T is not None and self.chk_interp.isChecked():
            try:
                self.Ti, self.yi = rf.interpolate(self.T, self.y, self.sp_istep.value(),
                                                  self._method(), None, None)
            except Exception as exc:
                self.lbl.setText(f"Interpolation failed: {exc}")
        self.redraw()

    def _method(self):
        keys = list(rf.INTERP_METHODS)
        return keys[self.cb_method.currentIndex()]

    def fit_data(self):
        if self.T is None:
            raise ValueError("no curve")
        if self.chk_interp.isChecked() and self.chk_ifit.isChecked() and self.Ti is not None:
            return self.Ti, self.yi
        return self.T, self.y

    # ------------------------------------------------------------ fitting
    def _start(self):
        T, _ = self.fit_data()
        return self.sp_t0.value() or float(np.nanmin(T))

    def _stop(self):
        T, _ = self.fit_data()
        return self.sp_t1.value() or float(np.nanmax(T))

    def _meta_of(self, name) -> dict:
        return {"curve": self.label, "quantity": self.tab.cb_qty.currentText(), "q": self.q, "scale": self.scale,
                "branch": self.tab.cb_branch.currentText(), "source": name, "key": getattr(self, "key", None)}

    def _meta(self, r, meta):
        meta = self._meta_of(meta) if isinstance(meta, str) else meta
        r.meta = {"label": f"{rf.MODELS[r.model][1]} {r.t_min:.4g}–{r.t_max:.4g} K",
                  **{k: v for k, v in meta.items() if k != "key"}}

    def on_single(self):
        try:
            T, y = self.fit_data()
            a = self._start()
            r = rf.fit_rt(T, y, self.model(), a, a + self.sp_width.value(), n=self._n(), y_unit=self.unit)
        except Exception as exc:
            show_error(self, "Fit", exc)
            return
        self._meta(r, "single")
        self.series.append(r)
        self._refresh(select=len(self.series) - 1)

    def on_series(self):
        """Fits all windows in the background (a series can take a minute)."""
        try:
            T, y = self.fit_data()
            wins = rf.series_windows(self._start(), self._stop(), self.sp_width.value(), self.sp_step.value(),
                                     "growing" if self.cb_mode.currentIndex() == 1 else "sliding",
                                     self.sp_sfac.value(), self.sp_wfac.value(), self.sp_wadd.value())
            if not wins:
                raise ValueError("no window fits between start and stop – reduce width or step")
        except Exception as exc:
            show_error(self, "Fit series", exc)
            return
        T, y, model, n, unit = np.array(T), np.array(y), self.model(), self._n(), self.unit
        meta = self._meta_of("series")            # curve and settings of this moment

        def fit_series():
            return rf.fit_series(T, y, model, wins, n, unit)

        if run_async(self, fit_series, lambda out: self._series_done(*out, meta), buttons=[self.b_series]):
            self.lbl.setText(f"Fitting {len(wins)} windows …")

    def _series_done(self, res, bad, meta):
        if meta["curve"] != self.label or meta["key"] != getattr(self, "key", None):
            self.lbl.setText("Fit series discarded: another curve was chosen meanwhile.")
            return
        for r in res:
            self._meta(r, meta)
        self.series = [r for r in self.series if r.meta.get("source") != "series"] + res
        self._refresh()
        self.tab.db.auto()
        msg = f"{len(res)} fits"
        if bad:
            msg += f", {len(bad)} windows skipped (e.g. {bad[0][0][0]:.4g}–{bad[0][0][1]:.4g} K: {bad[0][1]})"
        self.lbl.setText(msg)

    def on_clear(self):
        self.series.clear()
        self._refresh()

    def _refresh(self, select=None):
        rows = []
        for i, f in enumerate(self.series):
            ps = "; ".join(f"{k} = {v:.5g}" + (f" ± {e:.2g}" if np.isfinite(e) and e else "")
                           for k, v, e in zip(f.names, f.values, f.errors))
            rows.append([i + 1, f.t_min, f.t_max, f.n_points, ps, f.r2])
        self.table.blockSignals(True)
        self.table.set_rows(rows)
        self.table.blockSignals(False)
        if select is not None:
            self.table.selectRow(select)
        self.redraw()

    # ------------------------------------------------------------ drawing
    def autoscale_y(self):
        if self.T is None:
            return
        lo, hi = self.sp_vx0.value() or self.T.min(), self.sp_vx1.value() or self.T.max()
        m = (self.T >= lo) & (self.T <= hi)
        if m.any():
            a, b = float(self.y[m].min()), float(self.y[m].max())
            pad = 0.05 * (b - a or abs(a) or 1)
            for w, v in ((self.sp_vy0, a - pad), (self.sp_vy1, b + pad)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self.chk_ylim.setChecked(True)
        self.redraw()

    def redraw(self, *_):
        fig = self.plot.figure
        fig.clear()
        self.ax = fig.add_subplot(211)
        self.axp = fig.add_subplot(212)
        ax = self.ax
        if self.T is not None:
            raw = self.cb_raw.currentText()
            if raw == "points":
                ax.plot(self.T, self.y, ".", ms=3, color="0.55", label="data")
            elif raw == "line":
                ax.plot(self.T, self.y, "-", lw=1, color="0.4", label="data")
            if self.Ti is not None:
                d = self.cb_idraw.currentText()
                if d in ("pins (points)", "both"):
                    ax.plot(self.Ti, self.yi, "o", ms=3.5, mfc="none", color="tab:blue", label="interpolated")
                if d in ("line", "both"):
                    ax.plot(self.Ti, self.yi, "-", lw=1.2, color="tab:blue",
                            label="interpolated" if d == "line" else None)
            if self.chk_fits.isChecked():
                sel = self.table.selected_row()
                cm = __import__("matplotlib").cm.viridis
                few = len(self.series) <= 150          # thousands of curves would freeze the GUI
                for i, f in enumerate(self.series):
                    if not few and i != sel:
                        continue
                    Tf = np.linspace(f.t_min, f.t_max, 100)
                    col = cm(i / max(len(self.series) - 1, 1))
                    ax.plot(Tf, f.evaluate(Tf), color="tab:red" if i == sel else col,
                            lw=2.6 if i == sel else 1.3, zorder=5)
            ax.set_ylabel(f"{self.tab.cb_qty.currentText()}")
            ax.set_title(self.label, fontsize=8)
            if ax.lines:
                ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
        x0, x1 = self.sp_vx0.value(), self.sp_vx1.value()
        if x1 > x0 >= 0 and (x0 or x1):
            ax.set_xlim(x0 if x0 else None, x1)
        elif x0 and not x1:
            ax.set_xlim(left=x0)
        elif x1 and not x0:
            ax.set_xlim(right=x1)
        if self.chk_ylim.isChecked() and self.sp_vy1.value() > self.sp_vy0.value():
            ax.set_ylim(self.sp_vy0.value(), self.sp_vy1.value())
        ax.set_xlabel("T (K)")
        self.redraw_param(draw=False)
        self.plot.draw()

    def _xval(self, f):
        k = self.cb_x.currentIndex()
        return (f.t_min + f.t_max) / 2 if k == 0 else (f.t_max if k == 1 else f.t_min)

    def param_series(self, name):
        """(x, value, error) arrays of one parameter over all fits, sorted by x."""
        rows = [(self._xval(f), f.param(name), f.errors[f.names.index(name)]) for f in self.series
                if name in f.names]
        if not rows:
            return np.array([]), np.array([]), np.array([])
        x, v, e = (np.array(c, float) for c in zip(*rows))
        e = np.where(np.isfinite(e), e, 0.0)
        o = np.argsort(x)
        return x[o], v[o], e[o]

    def redraw_param(self, *_, draw=True):
        if not hasattr(self, "axp"):
            return
        ax = self.axp
        ax.clear()
        for extra in list(ax.figure.axes):
            if extra not in (self.ax, ax):
                extra.remove()
        name = self.cb_param.currentText()
        x, v, e = self.param_series(name)
        sel = self.table.selected_row()
        selx = self._xval(self.series[sel]) if sel is not None and sel < len(self.series) else None
        if x.size:
            ax.errorbar(x, v, yerr=e, fmt="o-", ms=4, lw=1, capsize=2, color="tab:blue")
            if selx is not None and name in self.series[sel].names:
                ax.plot([selx], [self.series[sel].param(name)], "o", ms=9, mfc="none", color="tab:red")
        ax.set_xlabel("T (K) – " + self.cb_x.currentText())
        ax.set_ylabel(name, color="tab:blue")
        ax.tick_params(axis="y", colors="tab:blue")
        ax.grid(alpha=0.25)
        n2 = self.cb_param2.currentText()
        if n2 and n2 != "(none)":
            x2, v2, e2 = self.param_series(n2)
            if x2.size:
                ax2 = ax.twinx()
                ax2.errorbar(x2, v2, yerr=e2, fmt="s--", ms=4, lw=1, capsize=2, color="tab:orange")
                ax2.set_ylabel(n2, color="tab:orange")
                ax2.tick_params(axis="y", colors="tab:orange")
        if draw:
            self.plot.draw()

    # ------------------------------------------------------------ database / lab book
    def active(self, key=None) -> bool:
        return bool(self.series) and self.chk_lab.isChecked() and (key is None or tuple(key) == self.key)

    def db_results(self, key):
        from evalprog.db.store import Result
        if not self.active(key):
            return []
        f0 = self.series[0]
        out = [Result("fitseries:model", f"{f0.formula} [{self.tab.cb_qty.currentText()}], "
                      f"{len(self.series)} windows, width {self.sp_width.value():g} K, step "
                      f"{self.sp_step.value():g} K, {self.cb_mode.currentText()}", None, "", "fit series"),
               Result("fitseries:T_range", f"{min(f.t_min for f in self.series):.4g}–"
                      f"{max(f.t_max for f in self.series):.4g} K", None, "", "fit series")]
        if "n" in f0.names:
            tn = self.t_n_limit()
            if tn is not None:
                out.append(Result("T_n", tn, None, "K",
                                  f"n = {self.sp_nref.value():g} ± {self.sp_ntol.value():g}, fit series"))
        for nm in f0.names:
            x, v, e = self.param_series(nm)
            if v.size:
                out.append(Result(f"fitseries:{nm}_first", float(v[0]), None, f0.units[f0.names.index(nm)],
                                  "fit series"))
                out.append(Result(f"fitseries:{nm}_last", float(v[-1]), None, f0.units[f0.names.index(nm)],
                                  "fit series"))
        return out

    def t_n_limit(self):
        """Highest T_max such that n is within tolerance in all windows from the lowest T up to it;
        None when already the lowest window deviates."""
        ref, tol = self.sp_nref.value(), self.sp_ntol.value()
        last = None
        for f in sorted((f for f in self.series if "n" in f.names), key=self._xval):
            if not abs(f.param("n") - ref) <= tol:
                break
            last = f.t_max
        return last

    def db_curves(self, key):
        from evalprog.db.store import Curve
        if not self.active(key):
            return []
        out = []
        for nm in self.series[0].names:
            x, v, e = self.param_series(nm)
            if x.size:
                out.append(Curve(f"fit series {nm}", x, v, "T (K)", nm))
        return out

    def db_figure(self):
        return self.plot.figure

    # ------------------------------------------------------------ export
    def on_export(self):
        if not self.series:
            return
        p = save_file(self, "Export fit series", f"{self.tab._base()}_fit_series.csv", "CSV (*.csv)")
        if not p:
            return
        try:
            rf.write_fits_csv(Path(p), self.series)
        except Exception as exc:
            show_error(self, "Export", exc)
            return
        self.lbl.setText(f"Exported {Path(p).name}")
