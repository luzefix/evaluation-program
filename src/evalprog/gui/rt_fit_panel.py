"""Fit panel of the R(T) tab: model fits of R / ρ over selectable temperature ranges.

Self-contained: the tab creates :class:`RTFitPanel`, puts ``panel.group`` into its
control column and ``panel.table`` next to the plot, calls :meth:`RTFitPanel.draw`
in its redraw and asks :meth:`RTFitPanel.db_results` / :meth:`db_curves` when it
builds the database record (→ database, chair-drive archive, elabFTW).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QDialog, QLineEdit, QPushButton, QSpinBox, QVBoxLayout)

from evalprog.core.rt import fits as rf
from evalprog.db.quality import OUTDATED
from evalprog.db.store import Curve, Result

from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, save_file, show_error,
                      spin)

COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf",
          "#bcbd22", "#7f7f7f"]
MODEL_KEYS = list(rf.MODELS)


def fmt_pm(v, e):
    if e is None or not np.isfinite(e) or e == 0:
        return f"{v:.5g}"
    return f"{v:.5g} ± {e:.2g}"


class RTFitPanel:
    def __init__(self, tab):
        self.tab = tab
        self.fits: list[rf.FitResult] = []
        self.keys: list[tuple] = []       # (dataset index, channel index) per fit
        self.colors: list[str] = []
        self._ncol = 0
        self._drag = None
        self._patch = None
        self.diag = None

        self.cb_model = combo([rf.MODELS[k][0] for k in MODEL_KEYS])
        self.cb_model.setCurrentIndex(MODEL_KEYS.index("T2"))
        self.sp_n = spin(2.0, 0.05, 15, 2, 0.5)
        self.sp_order = QSpinBox()
        self.sp_order.setRange(0, 10)
        self.sp_order.setValue(2)
        self.cb_model.currentIndexChanged.connect(self._on_model)
        self.sp_tmin = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_tmax = spin(0.0, 0, 1000, 2, 1, " K")
        self.sp_tmin.setSpecialValueText("min")
        self.sp_tmax.setSpecialValueText("max")
        for w in (self.sp_tmin, self.sp_tmax):
            w.valueChanged.connect(lambda *_: self.tab.redraw())
        self.btn_pick = QPushButton("Select fit range in plot (drag)")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("Drag in the plot to set T_min–T_max; drag an edge of the grey band to "
                                 "move it. While active, clicks do not set the manual marker.")
        self.btn_pick.toggled.connect(lambda *_: self.tab.redraw())
        self.ed_label = QLineEdit()
        self.ed_label.setPlaceholderText("optional fit name (default: model + range)")
        self.btn_fit = QPushButton("Fit")
        self.btn_fit.clicked.connect(self.on_fit)
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.setToolTip("Remove the fit selected in the fit table")
        self.btn_remove.clicked.connect(self.on_remove)
        self.btn_clear = QPushButton("Clear fits")
        self.btn_clear.clicked.connect(self.clear)
        self.chk_extra = QCheckBox("show extrapolation (dashed)")
        self.chk_extra.setChecked(True)
        self.chk_extra.toggled.connect(lambda *_: self.tab.redraw())
        self.btn_diag = QPushButton("Residuals / exponent plot …")
        self.btn_diag.setToolTip("Residuals of the fits, log-log of ρ − ρ0 vs T and the local exponent "
                                 "d ln(ρ − ρ0)/d ln T to find the T range of a Tⁿ law")
        self.btn_diag.clicked.connect(self.on_diag)
        self.btn_studio = QPushButton("Fit window (zoom, interpolation, series) …")
        self.btn_studio.setToolTip("Own window: zoomable preview, interpolation and a series of fits, "
                                   "e.g. T^n with free n from the lowest T upwards in K steps")
        self.btn_studio.clicked.connect(self.on_studio)
        self.studio = None
        self.btn_export = QPushButton("Export fits (.csv + .json + curves .txt)")
        self.btn_export.clicked.connect(self.on_export)
        self.lbl = info_label("Fits the selected curve in the quantity shown (R, ρ, …) and branch. "
                              "Several fits (e.g. T² at low T, T at high T) can be overlaid.")
        self.group = group("Fits", [
            ("Model", self.cb_model), ("n / order", hbox("n", self.sp_n, "order", self.sp_order)),
            ("Fit range", hbox(self.sp_tmin, self.sp_tmax)), self.btn_pick, ("Name", self.ed_label),
            hbox(self.btn_fit, self.btn_remove, self.btn_clear), self.chk_extra, self.btn_diag,
            self.btn_studio, self.btn_export, self.lbl])
        self.table = ResultsTable(["#", "Fit", "Curve", "Branch", "Quantity", "T range (K)",
                                   "Parameters (± 1σ)", "R²", "χ²_red", "N"])
        self.table.itemSelectionChanged.connect(lambda: self.tab.redraw())
        canvas = self.tab.plot.canvas
        canvas.mpl_connect("button_press_event", self._press)
        canvas.mpl_connect("motion_notify_event", self._motion)
        canvas.mpl_connect("button_release_event", self._release)
        self._on_model()

    # ------------------------------------------------------------ helpers
    def model(self) -> str:
        return MODEL_KEYS[self.cb_model.currentIndex()]

    def _on_model(self):
        m = self.model()
        self.sp_n.setEnabled(m in rf.EXPONENT_MODELS)
        self.sp_order.setEnabled(m in rf.ORDER_MODELS)
        if m in rf.EXPONENT_MODELS:
            self.sp_n.setValue(rf.EXPONENT_MODELS[m])

    def picking(self) -> bool:
        return self.btn_pick.isChecked()

    def range(self):
        lo, hi = self.sp_tmin.value(), self.sp_tmax.value()
        return lo, hi

    def selected(self) -> int | None:
        r = self.table.selected_row()
        return r if r is not None and r < len(self.fits) else None

    def _visible_keys(self):
        out = set()
        lst = self.tab.list
        for i in range(lst.count()):
            it = lst.item(i)
            if it.checkState() == Qt.Checked or it is lst.currentItem():
                out.add(tuple(it.data(Qt.UserRole)))
        return out

    def _current_key(self):
        it = self.tab.list.currentItem()
        return tuple(it.data(Qt.UserRole)) if it is not None else None

    # ------------------------------------------------------------ fitting
    def on_fit(self):
        tab = self.tab
        it = tab.list.currentItem()
        if it is None:
            return
        c = tab.curve(it)
        if c is None:
            show_error(tab, "Fit", ValueError("This branch has no data."))
            return
        T, y, label, unit = c
        m = self.model()
        n = self.sp_order.value() if m in rf.ORDER_MODELS else (self.sp_n.value() if m in rf.EXPONENT_MODELS
                                                                else None)
        lo, hi = self.range()
        try:
            r = rf.fit_rt(T, y, m, lo or None, hi or None, n=n, y_unit=unit)
        except Exception as exc:
            show_error(tab, "Fit failed", exc)
            return
        r.meta = {"label": self.ed_label.text().strip(), "curve": label,
                  "branch": tab.cb_branch.currentText(), "quantity": tab.cb_qty.currentText(),
                  "sample": tab.ed_name.text().strip(),
                  "q": tab.cb_qty.currentIndex(),
                  "scale": tab.y_scale(tuple(it.data(Qt.UserRole)), tab.cb_qty.currentIndex())}
        if not r.meta["label"]:
            nn = f" (n={r.n:g})" if m in rf.EXPONENT_MODELS else (f" (k={r.n})" if m in rf.ORDER_MODELS else "")
            r.meta["label"] = f"{rf.MODELS[m][1]}{nn} {r.t_min:.4g}–{r.t_max:.4g} K"
        self.ed_label.clear()
        self.fits.append(r)
        self.keys.append(tuple(it.data(Qt.UserRole)))
        self.colors.append(COLORS[self._ncol % len(COLORS)])
        self._ncol += 1
        self.lbl.setText(f"<b>{r.label}</b>: {r.formula}<br>" + "<br>".join(
            f"{k} = {fmt_pm(v, e)} {u}" for k, v, e, u in zip(r.names, r.values, r.errors, r.units))
            + f"<br>R² = {r.r2:.6f}, χ²_red = {r.chi2_red:.4g}, N = {r.n_points}")
        self._refresh()
        self.table.selectRow(len(self.fits) - 1)
        tab.db.auto()

    def on_remove(self):
        i = self.selected()
        if i is None:
            return
        for lst in (self.fits, self.keys, self.colors):
            del lst[i]
        self._refresh()

    def clear(self):
        self.fits.clear()
        self.keys.clear()
        self.colors.clear()
        self._ncol = 0
        self._refresh()

    def _refresh(self):
        rows = []
        for i, f in enumerate(self.fits):
            ps = "; ".join(f"{k} = {fmt_pm(v, e)} {u}".rstrip()
                           for k, v, e, u in zip(f.names, f.values, f.errors, f.units))
            rows.append([i + 1, ("⚠ " if self.is_outdated(f, self.keys[i]) else "") + f.label, f.meta.get("curve", ""), f.meta.get("branch", ""),
                         f.meta.get("quantity", ""), f"{f.t_min:.4g}–{f.t_max:.4g}", ps, f.r2, f.chi2_red,
                         f.n_points])
        self.table.blockSignals(True)
        self.table.set_rows(rows)
        for i, col in enumerate(self.colors):
            it = self.table.item(i, 0)
            if it is not None:
                it.setBackground(QColor(col))
                it.setForeground(QColor("white"))
        self.table.blockSignals(False)
        self.tab.redraw()
        if self.diag is not None and self.diag.isVisible():
            self.diag.refresh()

    # ------------------------------------------------------------ drawing
    def draw(self, ax1, ax2):
        """Overlay the fits (solid inside, dashed outside the fit range) and the selected range."""
        ylim = ax1.get_ylim() if ax1.lines else None
        vis = self._visible_keys()
        sel = self.selected()
        qty = self.tab.cb_qty.currentText()
        for i, (f, key, col) in enumerate(zip(self.fits, self.keys, self.colors)):
            if key not in vis or f.meta.get("quantity") != qty:
                continue
            lw = 2.4 if i == sel else 1.6
            Tin = np.linspace(f.t_min, f.t_max, 300)
            ax1.plot(Tin, f.evaluate(Tin), color=col, lw=lw,
                     label=f"fit {i + 1}: {f.label}" + (" (outdated!)" if self.is_outdated(f, key) else ""))
            if self.chk_extra.isChecked():
                for a, b in ((f.data_t_min, f.t_min), (f.t_max, f.data_t_max)):
                    if b > a:
                        Te = np.linspace(a, b, 200)
                        ax1.plot(Te, f.evaluate(Te), color=col, lw=0.9, ls="--")
            if i == sel:
                for ax in (ax1, ax2):
                    ax.axvspan(f.t_min, f.t_max, color=col, alpha=0.08, lw=0)
        lo, hi = self.range()
        if self.picking() or lo > 0 or hi > 0:
            x0, x1 = ax1.get_xlim()
            a, b = (lo if lo > 0 else x0), (hi if hi > 0 else x1)
            if b > a:
                for ax in (ax1, ax2):
                    ax.axvspan(a, b, color="0.5", alpha=0.12, lw=0)
            ax1.set_xlim(x0, x1)
        if ylim is not None:
            ax1.set_ylim(ylim)

    # ------------------------------------------------------------ mouse range selection
    def _axes(self):
        return (self.tab.ax1, self.tab.ax2)

    def _press(self, ev):
        if not self.picking() or ev.inaxes not in self._axes() or ev.xdata is None or ev.button != 1 \
                or self.tab.plot.toolbar.mode != "":
            return
        x = float(ev.xdata)
        lo, hi = self.range()
        x0, x1 = self.tab.ax1.get_xlim()
        tol = 0.015 * abs(x1 - x0)
        if hi > lo and abs(x - lo) < tol:
            self._drag = ["edge", hi, x]
        elif hi > lo and abs(x - hi) < tol:
            self._drag = ["edge", lo, x]
        else:
            self._drag = ["new", x, x]
        self._show_patch()

    def _motion(self, ev):
        if self._drag is None or ev.xdata is None or ev.inaxes not in self._axes():
            return
        self._drag[2] = float(ev.xdata)
        self._show_patch()

    def _show_patch(self):
        if self._patch is not None:
            try:
                self._patch.remove()
            except (ValueError, NotImplementedError):
                pass
        a, b = sorted(self._drag[1:])
        self._patch = self.tab.ax1.axvspan(a, b, color="tab:orange", alpha=0.25, lw=0)
        self.tab.plot.draw()

    def _release(self, ev):
        if self._drag is None:
            return
        a, b = sorted(self._drag[1:])
        self._drag = None
        self._patch = None
        if b - a > 0:
            for w, v in ((self.sp_tmin, max(a, 0.0)), (self.sp_tmax, max(b, 0.0))):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        self.tab.redraw()

    # ------------------------------------------------------------ database / elabFTW
    def fits_for(self, key):
        return [f for f, k in zip(self.fits, self.keys) if k == tuple(key)]

    def is_outdated(self, f, key) -> bool:
        """Fit to ρ or R_sheet made with another geometry than the present one."""
        return self.tab.is_outdated(key, f.meta.get("q"), f.meta.get("scale"))

    def outdated_of(self, key) -> list:
        fits = self.fits_for(key)
        if self.studio is not None and self.studio.active(key):
            fits = fits + self.studio.series[:1]
        return [f"fit {f.label}" for f in fits if self.is_outdated(f, key)]

    def db_results(self, key) -> list[Result]:
        out = []
        for f in self.fits_for(key):
            first = len(out)
            for k, v, e, u in zip(f.names, f.values, f.errors, f.units):
                out.append(Result(f"fit:{k}", v, e if np.isfinite(e) else None, u, f.label))
            out += [Result("fit:T_min", f.t_min, None, "K", f.label),
                    Result("fit:T_max", f.t_max, None, "K", f.label),
                    Result("fit:R2", f.r2, None, "", f.label),
                    Result("fit:model", f"{f.formula} [{f.meta.get('quantity', '')}, "
                                        f"{f.meta.get('branch', '')}]", None, "", f.label)]
            if self.is_outdated(f, key):
                for r in out[first:]:
                    r.key = OUTDATED + r.key
        if self.studio is not None:
            series = self.studio.db_results(key)
            if series and self.is_outdated(self.studio.series[0], key):
                for r in series:
                    r.key = OUTDATED + r.key
            out += series
        return out

    def db_curves(self, key) -> list[Curve]:
        extra = self.studio.db_curves(key) if self.studio is not None else []
        fs = self.fits_for(key)
        if not fs:
            return extra
        T = rf.fit_grid(fs, 400)
        return [Curve((OUTDATED if self.is_outdated(f, key) else "") + f"fit {f.label}", T, f.evaluate(T), "T (K)", f"fit {f.label} ({f.y_unit})")
                for f in fs] + extra

    def labbook_figure(self):
        """Figure for the lab book export: the fit window's, if it holds a fit series."""
        if self.studio is not None and self.studio.active():
            return self.studio.db_figure()
        return None

    def settings(self, key) -> str:
        return "; ".join(f"{f.label}: {f.formula}" for f in self.fits_for(key))

    # ------------------------------------------------------------ export / diagnostics
    def on_export(self):
        if not self.fits:
            return
        p = save_file(self.tab, "Export fits", f"{self.tab._base()}_fits.csv", "CSV (*.csv)")
        if not p:
            return
        p = Path(p)
        stem = p.with_suffix("")
        try:
            rf.write_fits_csv(p, self.fits)
            rf.write_fits_json(stem.with_suffix(".json"), self.fits)
            cp = Path(f"{stem}_curves.txt")
            rf.write_fit_curves(cp, self.fits)
        except Exception as exc:
            show_error(self.tab, "Export fits", exc)
            return
        self.lbl.setText(f"Exported {p.name}, {stem.with_suffix('.json').name}, {cp.name}")
        self.tab.db.attach(p, "fit results csv")
        self.tab.db.attach(cp, "fit curves txt")

    def on_studio(self):
        from .rt_fit_studio import RTFitStudio
        if self.studio is None:
            self.studio = RTFitStudio(self.tab)
        else:
            self.studio.reload()
        self.studio.show()
        self.studio.raise_()

    def on_diag(self):
        if self.diag is None:
            self.diag = FitDiagnostics(self)
        self.diag.show()
        self.diag.raise_()
        self.diag.refresh()


class FitDiagnostics(QDialog):
    """Residuals, log-log of ρ − ρ0 and the local exponent of the selected curve."""

    def __init__(self, panel: RTFitPanel):
        super().__init__(panel.tab)
        self.panel = panel
        self.setWindowTitle("R(T) fits: residuals and exponent")
        self.resize(760, 820)
        self.ed_rho0 = QLineEdit("0")
        self.ed_rho0.setToolTip("ρ0 (same unit as the plotted quantity) subtracted before log-log / exponent")
        self.ed_rho0.editingFinished.connect(self.refresh)
        b_fit = QPushButton("ρ0 from selected fit")
        b_fit.clicked.connect(self.rho0_from_fit)
        self.sp_win = QSpinBox()
        self.sp_win.setRange(5, 101)
        self.sp_win.setSingleStep(2)
        self.sp_win.setValue(15)
        self.sp_win.valueChanged.connect(self.refresh)
        self.chk_range = QCheckBox("only fit range (T_min–T_max of the panel)")
        self.chk_range.toggled.connect(self.refresh)
        self.plot = PlotWidget(self, figsize=(7, 8))
        self.lbl = info_label("Local exponent n(T) = d ln(ρ − ρ0)/d ln T: a plateau at n means ρ0 + A·Tⁿ "
                              "in that T range. ρ0 must be right (take it from a fit) or n bends at low T.")
        lay = QVBoxLayout(self)
        lay.addWidget(hbox("ρ0", self.ed_rho0, b_fit, "smoothing (points)", self.sp_win))
        lay.addWidget(self.chk_range)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.lbl)

    def rho0_from_fit(self):
        p = self.panel
        i = p.selected()
        fs = [p.fits[i]] if i is not None else p.fits_for(p._current_key() or ())
        for f in fs:
            r0 = f.param("rho0", f.param("c0"))
            if r0 is not None:
                self.ed_rho0.setText(f"{r0:.8g}")
                break
        self.refresh()

    def refresh(self):
        p = self.panel
        tab = p.tab
        fig = self.plot.figure
        fig.clear()
        ax_r = fig.add_subplot(311)
        ax_l = fig.add_subplot(312)
        ax_n = fig.add_subplot(313, sharex=ax_l)
        it = tab.list.currentItem()
        c = tab.curve(it) if it is not None else None
        if c is None:
            self.plot.draw()
            return
        T, y, label, unit = c
        key = tuple(it.data(Qt.UserRole))
        qty = tab.cb_qty.currentText()
        for i, (f, k, col) in enumerate(zip(p.fits, p.keys, p.colors)):
            if k != key or f.meta.get("quantity") != qty:
                continue
            m = (T >= f.t_min) & (T <= f.t_max)
            o = np.argsort(T[m])
            ax_r.plot(T[m][o], (y[m] - f.evaluate(T[m]))[o], ".", ms=2.5, color=col, label=f"fit {i + 1}: {f.label}")
        ax_r.axhline(0, color="k", lw=0.7)
        ax_r.set_ylabel(f"data − fit ({unit})")
        ax_r.set_xlabel("T (K)")
        ax_r.grid(alpha=0.25)
        if ax_r.lines[:-1]:
            ax_r.legend(fontsize=7)
        try:
            r0 = float(self.ed_rho0.text().replace(",", "."))
        except ValueError:
            r0 = 0.0
        lo, hi = p.range()
        m = np.isfinite(T) & np.isfinite(y)
        if self.chk_range.isChecked():
            m &= (T >= lo) & ((T <= hi) if hi > 0 else True)
        Tm, ym = T[m], y[m]
        pos = (ym - r0 > 0) & (Tm > 0)
        ax_l.loglog(Tm[pos], ym[pos] - r0, ".", ms=2, color="0.3", label=label)
        for i, (f, k, col) in enumerate(zip(p.fits, p.keys, p.colors)):
            if k != key or f.meta.get("quantity") != qty:
                continue
            Tg = np.geomspace(max(f.t_min, 1e-3), f.t_max, 200)
            z = f.evaluate(Tg) - r0
            ok = z > 0
            ax_l.loglog(Tg[ok], z[ok], color=col, lw=1.4)
        ax_l.set_ylabel(f"{qty.split(' (')[0]} − ρ0 ({unit})")
        ax_l.grid(alpha=0.25, which="both")
        try:
            Tg, n = rf.local_exponent(Tm, ym, r0, self.sp_win.value())
            ax_n.semilogx(Tg, n, color="tab:blue", lw=1.2)
            for k in (1, 2, 3, 5):
                ax_n.axhline(k, color="0.6", ls=":", lw=0.8)
            fin = n[np.isfinite(n)]
            if fin.size:
                ax_n.set_ylim(max(-1.0, np.percentile(fin, 2) - 0.5), min(8.0, np.percentile(fin, 98) + 0.5))
        except ValueError as exc:
            ax_n.text(0.5, 0.5, str(exc), transform=ax_n.transAxes, ha="center")
        ax_n.set_ylabel("d ln(ρ − ρ0) / d ln T")
        ax_n.set_xlabel("T (K)")
        ax_n.grid(alpha=0.25, which="both")
        self.plot.draw()
