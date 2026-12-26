"""Rocking curve sub-tab of the XRD tab: omega scans, profile fits, FWHM in arcsec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QPushButton, QSplitter, QTabWidget, QWidget

from evalprog.core.xrd import rocking as rk
from evalprog.db.naming import guess_sample
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from evalprog.core.export import now, save_canvas, write_frame, write_origin

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced,
                     flush_debounced, output_dir,
                     pair, remember, tab_page)
from .db_widgets import SaveToDB, current_db, file_date
from .widgets import (PlotWidget, nothing_left, ResultsTable, combo, group, hbox, info_label, open_files,
                      scroll_panel, settings, show_error, spin)

TECHNIQUE = "XRC"
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:pink",
          "tab:olive", "tab:cyan", "tab:gray"]
PROFILE_KEYS = list(rk.PROFILES)                     # gauss, lorentz, pvoigt, split_pvoigt
PROFILE_LABELS = [rk.PROFILES[k] for k in PROFILE_KEYS]


def _f(v):
    """float or None (for database results: NaN / missing -> None)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


class RockingTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # one entry per rocking curve: {"scan", "fit", "range", "sample"}
        self.entries: list[dict] = []
        self.span = None
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.files = FileListGroup(self.on_load, self.on_remove, self.on_clear, checkable=True, min_height=110,
                                   hint="Ticked scans are overlaid in the Preview; the highlighted scan is "
                                        "fitted and saved.")
        self.list = self.files.list
        self.list.currentRowChanged.connect(self._on_current)
        self.list.itemChanged.connect(lambda _it: self._refresh())
        self.lbl_file = info_label("No file loaded.")
        self.files.group.layout().addRow(self.lbl_file)
        lay.addWidget(self.files.group)

        self.cb_profile = combo(PROFILE_LABELS, rk.PROFILES["pvoigt"])
        self.chk_two = QCheckBox("two components (sharp + diffuse)")
        self.chk_two.setToolTip("Narrow coherent peak on a broad diffuse component (epitaxial films)")
        self.cb_diffuse = combo(PROFILE_LABELS, rk.PROFILES["gauss"])
        self.chk_shared = QCheckBox("common centre")
        self.chk_shared.setChecked(True)
        self.chk_two.toggled.connect(self._update_enabled)
        self.cb_bg = combo(["linear", "constant", "none"], "linear")
        self.cb_weights = combo(["Poisson (σ = √I)", "none"])
        self.cb_weights.setToolTip("Poisson weights give the tails and the diffuse component more weight")
        self.sp_lo = spin(0.0, -360, 360, 4, 0.01, " °")
        self.sp_hi = spin(0.0, -360, 360, 4, 0.01, " °")
        self.sp_lo.valueChanged.connect(debounced(self, self._on_range_spin))
        self.sp_hi.valueChanged.connect(debounced(self, self._on_range_spin))
        self.btn_full = QPushButton("Full range")
        self.btn_full.clicked.connect(self.on_full_range)
        self.btn_fit = QPushButton("▶  Fit highlighted scan")
        self.btn_fit.clicked.connect(self.on_fit)
        self.btn_fit_all = QPushButton("▶  Fit all scans")
        self.btn_fit_all.setToolTip("Same model for every scan; each scan keeps its own fit range")
        self.btn_fit_all.clicked.connect(self.on_fit_all)
        self.lbl_res = info_label("")
        lay.addWidget(group("2  Fit (drag a range in the Preview)", [
            ("Profile", self.cb_profile), self.chk_two, ("Diffuse profile", self.cb_diffuse), self.chk_shared,
            ("Background", self.cb_bg), ("Weights", self.cb_weights),
            ("ω from", self.sp_lo), ("ω to", self.sp_hi), self.btn_full,
            hbox(self.btn_fit, self.btn_fit_all), self.lbl_res]))
        self._update_enabled()

        self.btn_save_tab = QPushButton("Save results of all scans (.csv)")
        self.btn_save_tab.clicked.connect(self.on_save_results)
        self.btn_save_curve = QPushButton("Save fitted curve of highlighted scan (.csv)")
        self.btn_save_curve.clicked.connect(self.on_save_curve)
        self.btn_save_curves = QPushButton("Save fitted curves of all scans (.csv)")
        self.btn_save_curves.clicked.connect(self.on_save_curves_all)
        self.btn_save_fig = QPushButton("Save figure (.png)")
        self.btn_save_fig.clicked.connect(self.on_save_fig)
        self.export = ExportGroup(self._out_folder, [self.btn_save_tab, self.btn_save_curve,
                                                     self.btn_save_curves, self.btn_save_fig])
        lay.addWidget(self.export.group)

        self.db = SaveToDB(TECHNIQUE, self.db_record, self, title=self._elab_title, figure=self._current_figure)
        self.db.ed_sample.editingFinished.connect(self._on_sample_edited)
        self.btn_db_all = QPushButton("Save all fitted scans (each to its own sample)")
        self.btn_db_all.setToolTip("Uses the sample name stored per scan (guessed from the file name "
                                   "or typed while the scan was selected)")
        self.btn_db_all.clicked.connect(lambda: self.save_all_samples(silent=False))
        self.db.group.layout().addRow(self.btn_db_all)
        lay.addWidget(self.db.group)

        # ---- right: Preview | Comparison, log below
        self.chk_log = QCheckBox("log. intensity")
        self.chk_log.setChecked(True)
        self.chk_rel = QCheckBox("x relative to ω0 (Δω)")
        self.chk_norm = QCheckBox("normalise overlay")
        self.chk_comp = QCheckBox("components && background")
        self.chk_comp.setChecked(True)
        self.cb_unit = combo(["arcsec", "deg"], "arcsec")
        for w in (self.chk_log, self.chk_rel, self.chk_norm, self.chk_comp):
            w.toggled.connect(lambda _v: self._refresh())
        self.cb_unit.currentIndexChanged.connect(lambda _i: self._refresh())
        self.plot = PlotWidget(figsize=(9, 7))
        gs = self.plot.figure.add_gridspec(2, 1, height_ratios=[3, 0.8])
        self.ax = self.plot.figure.add_subplot(gs[0])
        self.ax_res = self.plot.figure.add_subplot(gs[1], sharex=self.ax)
        self.table = ResultsTable(["File", "ω0 (°)", "± (°)", "FWHM (°)", "FWHM (\")", "± (\")", "Amplitude",
                                   "Int. intensity", "η", "FWHM diffuse (\")", "I_sharp / I_total", "R²"],
                                  formats=[None, ".4f", ".4f", ".4f", ".1f", ".1f", ".4g", ".4g", ".3f", ".1f",
                                           ".3f", ".4f"])
        self.table.itemSelectionChanged.connect(self._on_table_select)
        prev = QSplitter(Qt.Vertical)
        prev.addWidget(tab_page([hbox(self.chk_log, self.chk_rel, "Δω unit", self.cb_unit, self.chk_norm,
                                      self.chk_comp)], self.plot))
        prev.addWidget(self.table)
        prev.setSizes([800, 110])
        prev.setStretchFactor(0, 10)    # the plot gets the height, tables stay small

        self.chk_c_rel = QCheckBox("x relative to ω0 (Δω)")
        self.chk_c_rel.setChecked(True)
        self.cb_c_unit = combo(["arcsec", "deg"], "arcsec")
        self.chk_c_norm = QCheckBox("normalise to maximum")
        self.chk_c_norm.setChecked(True)
        self.chk_c_log = QCheckBox("log. intensity")
        self.chk_c_log.setChecked(True)
        self.chk_c_fit = QCheckBox("fitted curve instead of data")
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi,
                                   params={"tt": "2θ", "fwhm": "FWHM (fit)"},
                                   legend_fields={"file": "file name", "sample": "sample", "fwhm": "FWHM (fit)"},
                                   default_param="idx", name="rocking_comparison", legend_checked=("file",),
                                   data_page=pair([("", self.chk_c_rel), ("Δω unit", self.cb_c_unit)],
                                                  [("", self.chk_c_norm), ("", self.chk_c_log),
                                                   ("", self.chk_c_fit)]))
        for w in (self.chk_c_rel, self.chk_c_norm, self.chk_c_log, self.chk_c_fit):
            w.toggled.connect(self.cmp.replot)
        self.cb_c_unit.currentIndexChanged.connect(self.cmp.replot)
        self.tabs = QTabWidget()
        self.tabs.addTab(prev, "Preview")
        self.tabs.addTab(self.cmp, "Comparison")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: self._cmp_file(id(self.entries[r]))
                          if r < len(self.entries) else None)
        remember("rocking", {"profile": self.cb_profile, "two": self.chk_two, "diffuse": self.cb_diffuse,
                             "bg": self.cb_bg, "weights": self.cb_weights, "unit": self.cb_unit})
        self._refresh()

    def _current_figure(self):
        return self.cmp.figure if self.tabs.currentWidget() is self.cmp else self.plot.figure

    def _out_folder(self):
        e = self.current()
        return output_dir(e["scan"].path) if e is not None and e["scan"].path else None

    def _refresh_cmp(self):
        self.cmp.set_items([(id(e), e["scan"].name) for e in self.entries])

    def _cmp_curves(self, keys, param, right_sig):
        by_id = {id(e): e for e in self.entries}
        rel, norm, log = self.chk_c_rel.isChecked(), self.chk_c_norm.isChecked(), self.chk_c_log.isChecked()
        sc = rk.ARCSEC if (rel and self.cb_c_unit.currentText() == "arcsec") else 1.0
        curves, skipped, first = [], [], None
        for k in keys:
            e = by_id.get(k)
            if e is None:
                continue
            s, f = e["scan"], e["fit"]
            if self.chk_c_fit.isChecked() and f is None:
                skipped.append(f"{s.name}: not fitted")
                continue
            if self.chk_c_fit.isChecked():
                x = np.linspace(f.x[0], f.x[-1], max(400, f.x.size * 3))
                y = f.evaluate(x)[0]
            else:
                x, y = s.omega, s.intensity.astype(float)
            off = (f.main.center if f is not None else float(s.omega[int(np.argmax(s.intensity))])) if rel else 0.0
            if norm and np.nanmax(y) > 0:
                y = y / np.nanmax(y)
            if log:
                y = np.where(y > 0, y, np.nan)
            parts = {"file": s.name}
            if e["sample"]:
                parts["sample"] = e["sample"]
            if f is not None:
                parts["fwhm"] = f"FWHM {f.main.fwhm_arcsec:.0f}\""
            p = {"tt": s.two_theta, "fwhm": f.main.fwhm_arcsec if f is not None else None}.get(param)
            if p is not None:
                parts["param"] = f"{p:.4g}" + ("°" if param == "tt" else "\"")
            curves.append({"x": (x - off) * sc, "y": y, "p": p, "parts": parts, "name": s.name,
                           "steps": [self._centre_step(e)] if rel else []})
            first = first or s.path
        if not curves:
            raise nothing_left("None of the marked scans can be shown", skipped)
        xl = ("Δω (\")" if sc != 1.0 else "Δω (°)") if rel else "ω (°)"
        yl = "Intensity" + (" (normalised)" if norm else " (counts)")
        return {"curves": curves, "xlabel": xl, "ylabel": yl, "ylog": log, "skipped": skipped, "path": first,
                "param_units": {"tt": "°", "fwhm": "arcsec"},
                "columns": (xl.split(" (")[0], xl.split("(")[-1].rstrip(")"), "Intensity", "norm." if norm else "counts")}

    def _update_enabled(self):
        two = self.chk_two.isChecked()
        self.cb_diffuse.setEnabled(two)
        self.chk_shared.setEnabled(two)

    # -------------------------------------------------------------- state
    def current(self) -> dict | None:
        i = self.list.currentRow()
        return self.entries[i] if 0 <= i < len(self.entries) else None

    def _checked(self) -> list[int]:
        return [i for i in range(len(self.entries))
                if self.list.item(i) is not None and self.list.item(i).checkState() == Qt.Checked]

    def _model_kwargs(self) -> dict:
        return dict(model=PROFILE_KEYS[self.cb_profile.currentIndex()],
                    background=self.cb_bg.currentText(),
                    diffuse=PROFILE_KEYS[self.cb_diffuse.currentIndex()] if self.chk_two.isChecked() else None,
                    shared_center=self.chk_shared.isChecked(),
                    weights="poisson" if self.cb_weights.currentIndex() == 0 else "none")

    def _offset(self, e) -> float:
        """x offset for the Δω display: fitted ω0, else the position of the maximum."""
        if not self.chk_rel.isChecked():
            return 0.0
        if e.get("fit") is not None:
            return e["fit"].main.center
        s = e["scan"]
        return float(s.omega[int(np.argmax(s.intensity))])

    def _xscale(self) -> float:
        return rk.ARCSEC if (self.chk_rel.isChecked() and self.cb_unit.currentText() == "arcsec") else 1.0

    # ------------------------------------------------------------- loading
    def on_load(self):
        paths = open_files(self, "Open rocking curves",
                           "Rocking curves (*.xrdml *.xy *.txt *.csv *.dat);;All files (*)",
                           multi=True, key="xrd_dir")
        if paths:
            self.add_files(paths)

    def add_files(self, paths):
        errors = []
        try:
            known = current_db().sample_names()
        except Exception:
            known = []
        loaded = {(str(e["scan"].path), e["scan"].label) for e in self.entries}
        first_new = None
        for p in paths:
            try:
                scans = rk.load_rocking(p)
            except Exception as exc:
                errors.append(f"{Path(p).name}: {exc}")
                continue
            for s in scans:
                if (str(s.path), s.label) in loaded:
                    continue
                e = {"scan": s, "fit": None, "range": None, "sample": guess_sample(p, known) or ""}
                self.entries.append(e)
                self.files.add_item(s.name)
                self.log(f"Loaded {s.name}: {s.omega.size} points, ω {s.omega.min():.4f}–{s.omega.max():.4f}°"
                         + (f", sample {e['sample']}" if e["sample"] else ""))
                first_new = len(self.entries) - 1     # the last added curve becomes the highlighted one
        if first_new is not None:
            self.list.setCurrentRow(first_new)
        for err in errors:
            self.log(f"  ✗ {err}")
        if errors:
            show_error(self, "Could not read file(s)", ValueError("\n".join(errors)))
        self._refresh_cmp()
        self._refresh()

    def load(self, path):
        """Single-file entry point (used by the Database tab)."""
        self.add_files([path])

    def on_remove(self, rows):
        for i in rows:
            if 0 <= i < len(self.entries):
                del self.entries[i]
                self.files.take(i)
        self._refresh_cmp()
        self._on_current(self.list.currentRow())

    def on_clear(self):
        self.entries.clear()
        self.files.clear()
        self._refresh_cmp()
        self._on_current(-1)

    def _on_current(self, _row):
        e = self.current()
        if e is None:
            self.lbl_file.setText("No file loaded.")
            self._refresh()
            return
        s = e["scan"]
        txt = (f"{s.name}: {s.omega.size} points, ω {s.omega.min():.4f}–{s.omega.max():.4f}°, "
               f"scan axis {s.axis}")
        if s.two_theta is not None:
            txt += f", 2θ = {s.two_theta:.4f}°"
        if "two_theta_range" in s.meta:
            txt += " (2θ scanned together with ω)"
        self.lbl_file.setText(txt)
        lo, hi = e["range"] or (float(s.omega.min()), float(s.omega.max()))
        self._set_range_spins(lo, hi)
        # sample name of this scan into the database box
        if e["sample"]:
            self.db.ed_sample.setText(e["sample"])
            self.db._on_name()
        elif s.path:
            self.db.set_source(s.path)
            e["sample"] = self.db.sample()
        self._refresh()

    def _on_sample_edited(self):
        e = self.current()
        if e is not None:
            e["sample"] = self.db.sample()

    def _on_table_select(self):
        r = self.table.selected_row()
        fitted = [i for i, e in enumerate(self.entries) if e["fit"] is not None]
        if r is not None and r < len(fitted) and fitted[r] != self.list.currentRow():
            self.list.setCurrentRow(fitted[r])

    # --------------------------------------------------------------- range
    def _set_range_spins(self, lo, hi):
        for sp, v in ((self.sp_lo, lo), (self.sp_hi, hi)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)

    def _on_range_spin(self):
        e = self.current()
        if e is None:
            return
        lo, hi = sorted((self.sp_lo.value(), self.sp_hi.value()))
        if hi > lo:
            e["range"] = (lo, hi)
            self._refresh()

    def on_full_range(self):
        e = self.current()
        if e is None:
            return
        e["range"] = None
        s = e["scan"]
        self._set_range_spins(float(s.omega.min()), float(s.omega.max()))
        self._refresh()

    def _on_span(self, lo, hi):
        e = self.current()
        if e is None or hi - lo <= 0:
            return
        off, sc = self._offset(e), self._xscale()
        lo, hi = lo / sc + off, hi / sc + off
        e["range"] = (lo, hi)
        self._set_range_spins(lo, hi)
        self._refresh()

    # ----------------------------------------------------------------- fit
    def _fit_entry(self, e, kw):
        s = e["scan"]
        e["fit"] = rk.fit_rocking(s.omega, s.intensity, x_range=e["range"], **kw)

    def on_fit(self):
        flush_debounced(self)               # range typed just before 'Fit'
        e = self.current()
        if e is None:
            show_error(self, "No scan", ValueError("Add a rocking curve first."))
            return
        try:
            self._fit_entry(e, self._model_kwargs())
        except Exception as exc:
            self.log(f"  ✗ fit {e['scan'].name}: {exc}")
            show_error(self, "Fit failed", exc)
            return
        self.log(f"Fit ({e['fit'].describe()}) – {self._fit_title(e)}")
        self._refresh()
        self._refresh_cmp()
        self.db.auto()

    def on_fit_all(self):
        if not self.entries:
            return
        kw, errors = self._model_kwargs(), []
        for e in self.entries:
            try:
                self._fit_entry(e, kw)
                self.log(f"Fit – {self._fit_title(e)}")
            except Exception as exc:
                e["fit"] = None
                errors.append(f"{e['scan'].name}: {exc}")
                self.log(f"  ✗ fit {e['scan'].name}: {exc}")
        self._refresh()
        self._refresh_cmp()
        if errors:
            show_error(self, "Some fits failed", ValueError("\n".join(errors)))
        if self.db.chk_auto.isChecked():
            self.save_all_samples(silent=True)

    # --------------------------------------------------------------- plots
    def _refresh(self):
        ax, axr = self.ax, self.ax_res
        ax.clear()
        axr.clear()
        cur = self.current()
        shown = self._checked()
        if cur is not None and self.list.currentRow() not in shown:
            shown.append(self.list.currentRow())
        if not shown:
            ax.set_title("Add rocking curves (ω scans)")
            self._update_table()
            self.lbl_res.setText("")
            self.plot.draw()
            return
        log, sc = self.chk_log.isChecked(), self._xscale()
        floor = 0.5
        for i in shown:
            e = self.entries[i]
            s = e["scan"]
            col = COLORS[i % len(COLORS)]
            off = self._offset(e)
            norm = float(np.max(s.intensity)) if self.chk_norm.isChecked() and np.max(s.intensity) > 0 else 1.0
            if norm != 1.0:
                floor = min(floor, 0.5 / norm)
            x = (s.omega - off) * sc
            y = s.intensity / norm
            if e is cur:
                ax.plot(x, y, ".", ms=3, color=col, label=s.name, zorder=3)
            else:
                ax.plot(x, y, "-", lw=0.9, color=col, alpha=0.8, label=s.name)
            f = e["fit"]
            if f is None:
                continue
            xf = np.linspace(f.x[0], f.x[-1], max(400, f.x.size * 3))
            tot, bg, comps = f.evaluate(xf)
            xx = (xf - off) * sc
            ax.plot(xx, tot / norm, "-", color="k" if e is cur else col, lw=1.3 if e is cur else 0.9, zorder=4)
            if e is cur and self.chk_comp.isChecked():
                names = ["sharp", "diffuse"] if f.diffuse is not None else ["peak"]
                for c, n, ls in zip(comps, names, ["--", ":"]):
                    ax.plot(xx, (c + bg) / norm, ls, color="0.35", lw=0.9, label=n)
                if f.background != "none":
                    ax.plot(xx, bg / norm, "-.", color="0.6", lw=0.8, label="background")
            if e is cur:
                sig = np.sqrt(np.maximum(f.y, 1.0)) if f.weights == "poisson" else np.full(f.y.size, 1.0)
                axr.plot((f.x - off) * sc, (f.y - f.y_fit) / sig, "-", color=col, lw=0.7)
        if cur is not None:
            lo, hi = cur["range"] or (float(cur["scan"].omega.min()), float(cur["scan"].omega.max()))
            off = self._offset(cur)
            if cur["range"] is not None:
                ax.axvspan((lo - off) * sc, (hi - off) * sc, color="tab:orange", alpha=0.08, zorder=0)
            if cur["fit"] is not None:
                ax.axvline((cur["fit"].main.center - off) * sc, color="k", lw=0.6, ls=":")
        if log:
            ax.set_yscale("log")
            ylim = ax.get_ylim()
            ax.set_ylim(max(ylim[0], floor), ylim[1])
        if self.chk_rel.isChecked():
            xl = "Δω (\")" if sc != 1.0 else "Δω (°)"
        else:
            xl = "ω (°)"
        ax.set_ylabel("Intensity" + (" (normalised)" if self.chk_norm.isChecked() else ""))
        ax.grid(alpha=0.25)
        ax.tick_params(labelbottom=False)
        if len(shown) <= 10:
            ax.legend(fontsize=7, loc="upper right")
        f = cur["fit"] if cur is not None else None
        ax.set_title(self._fit_title(cur) if f is not None else (cur["scan"].name if cur else ""), fontsize=9)
        axr.axhline(0, color="k", lw=0.5)
        axr.set_ylabel("res./σ" if (f is not None and f.weights == "poisson") else "res.")
        axr.yaxis.set_major_locator(MaxNLocator(3))
        axr.set_xlabel(xl)
        self.span = SpanSelector(ax, self._on_span, "horizontal", useblit=True, interactive=False,
                                 props=dict(alpha=0.2, facecolor="tab:orange"))
        self._update_table()
        self._update_label()
        self.plot.draw()

    def _fit_title(self, e) -> str:
        f = e["fit"]
        m = f.main
        t = (f"{e['scan'].name}: ω0 = {m.center:.4f}°, FWHM = {m.fwhm:.4f}° ({m.fwhm_arcsec:.1f}\"), "
             f"R² = {f.r2:.4f}")
        if f.diffuse is not None:
            t += f", diffuse {f.diffuse.fwhm_arcsec:.0f}\", I_sharp/I_tot = {f.ratio_sharp_total:.3f}"
        return t

    def _update_label(self):
        e = self.current()
        if e is None or e["fit"] is None:
            self.lbl_res.setText("")
            return
        f = e["fit"]

        def pm(v, err, fmt):
            return f"{v:{fmt}} ± {err:{fmt}}" if err is not None and np.isfinite(err) else f"{v:{fmt}}"

        m = f.main
        lines = [f"<b>{f.describe()}</b>",
                 f"ω0 = {pm(m.center, m.center_err, '.5f')}°",
                 f"FWHM = {pm(m.fwhm, m.fwhm_err, '.5f')}° = {pm(m.fwhm_arcsec, m.fwhm_arcsec_err, '.1f')}\"",
                 f"amplitude = {pm(m.height, m.height_err, '.4g')}",
                 f"integrated intensity = {pm(m.area, m.area_err, '.4g')}"]
        if m.eta is not None and f.model in ("pvoigt", "split_pvoigt"):
            lines.append(f"η = {pm(m.eta, m.eta_err, '.3f')}")
        if m.fwhm_left is not None:
            lines.append(f"FWHM left / right = {m.fwhm_left:.5f}° / {m.fwhm_right:.5f}°")
        d = f.diffuse
        if d is not None:
            lines += [f"<b>diffuse</b>: ω0 = {pm(d.center, d.center_err, '.5f')}°, "
                      f"FWHM = {pm(d.fwhm, d.fwhm_err, '.4f')}° = {d.fwhm_arcsec:.0f}\"",
                      f"I_sharp / I_total = {pm(f.ratio_sharp_total, f.ratio_sharp_total_err, '.4f')}",
                      f"I_sharp / I_diffuse = {pm(f.ratio_sharp_diffuse, f.ratio_sharp_diffuse_err, '.4g')}"]
        lines.append(f"R² = {f.r2:.5f}, χ²_red = {f.chi2_red:.3g}, range {f.x_range[0]:.4f}–{f.x_range[1]:.4f}°")
        self.lbl_res.setText("<br>".join(lines))

    def _update_table(self):
        rows = []
        for e in self.entries:
            f = e["fit"]
            if f is None:
                continue
            m, d = f.main, f.diffuse
            rows.append([e["scan"].name, m.center, m.center_err, m.fwhm, m.fwhm_arcsec, m.fwhm_arcsec_err,
                         m.height, m.area, m.eta if f.model in ("pvoigt", "split_pvoigt") else float("nan"),
                         d.fwhm_arcsec if d is not None else float("nan"),
                         f.ratio_sharp_total if d is not None else float("nan"), f.r2])
        self.table.blockSignals(True)
        self.table.set_rows(rows)
        self.table.blockSignals(False)

    # ------------------------------------------------------------ database
    def _measurement(self, e) -> Measurement:
        s, f = e["scan"], e["fit"]
        m, d = f.main, f.diffuse
        res = [Result("omega0", m.center, _f(m.center_err), "deg"),
               Result("FWHM", m.fwhm, _f(m.fwhm_err), "deg"),
               Result("FWHM_arcsec", m.fwhm_arcsec, _f(m.fwhm_arcsec_err), "arcsec"),
               Result("amplitude", m.height, _f(m.height_err), ""),
               Result("integrated intensity", m.area, _f(m.area_err), "deg")]
        if f.model in ("pvoigt", "split_pvoigt"):
            res.append(Result("eta", m.eta, _f(m.eta_err), ""))
        if m.fwhm_left is not None:
            res.append(Result("FWHM left", m.fwhm_left, None, "deg"))
            res.append(Result("FWHM right", m.fwhm_right, None, "deg"))
        if d is not None:
            res += [Result("omega0 diffuse", d.center, _f(d.center_err), "deg"),
                    Result("FWHM diffuse", d.fwhm, _f(d.fwhm_err), "deg"),
                    Result("FWHM_arcsec diffuse", d.fwhm_arcsec, _f(d.fwhm_arcsec_err), "arcsec"),
                    Result("integrated intensity diffuse", d.area, _f(d.area_err), "deg"),
                    Result("ratio sharp/total", f.ratio_sharp_total, _f(f.ratio_sharp_total_err), ""),
                    Result("ratio sharp/diffuse", _f(f.ratio_sharp_diffuse), _f(f.ratio_sharp_diffuse_err), "")]
        if s.two_theta is not None:
            res.append(Result("2theta", s.two_theta, None, "deg"))
        res.append(Result("R2", f.r2, None, ""))
        res.append(Result("profile", f.describe()))
        sets = {"profile": f.describe(), "weights": f.weights, "fit range (deg)": f"{f.x_range[0]:.5f} – "
                f"{f.x_range[1]:.5f}", "scan axis": s.axis, "chi2_red": f.chi2_red}
        if "kalpha1" in s.meta:
            sets["wavelength"] = s.meta["kalpha1"]
        info = dict(axes="logy", params={k: v for k, v in (("tt", (s.two_theta, "°")),
                                                          ("fwhm", (m.fwhm_arcsec, "arcsec"))) if v[0] is not None})
        curves = [Curve("rocking curve", s.omega, s.intensity, "ω (°)", "Intensity", kind="rocking curve (ω)", **info),
                  Curve("fit", f.x, f.y_fit, "ω (°)", "Intensity (fit)", fit_of="rocking curve"),
                  Curve("centred curve", s.omega - m.center, s.intensity, "Δω (°)", "Intensity (counts)",
                        kind="rocking curve (Δω)", main=True, steps=[self._centre_step(e)], **info),
                  Curve("centred fit", f.x - m.center, f.y_fit, "Δω (°)", "Intensity (counts)", fit_of="centred curve")]
        steps = [step("rocking curve fit", profile=f.describe(), weights=f.weights, omega_min_deg=f.x_range[0],
                      omega_max_deg=f.x_range[1])]
        return Measurement(sample="", technique=TECHNIQUE, raw_path=str(s.path) if s.path else None,
                           label=s.label, measured_at=file_date(s.path), settings=sets, results=res,
                           curves=curves, steps=steps)

    @staticmethod
    def _centre_step(e) -> dict:
        """Where Δω = 0 is: at the fitted ω0, without a fit at the maximum of the scan."""
        if e["fit"] is not None:
            return step("centred at the fitted ω0", omega0_deg=e["fit"].main.center)
        return step("centred at the maximum")

    def _cmp_file(self, key):
        e = next((e for e in self.entries if id(e) == key), None)
        return (e["scan"].path, e["scan"].label or "") if e is not None and e["scan"].path else None

    def db_record(self):
        """Fitted scans of the sample in the name box (the selected scan always counts)."""
        name = self.db.sample().lower()
        cur = self.current()
        if cur is not None:
            cur["sample"] = self.db.sample()
        sel = [e for e in self.entries if e["fit"] is not None and
               (e is cur or (name and e["sample"].lower() == name))]
        if not sel:
            raise ValueError("Fit a rocking curve first.")
        return [self._measurement(e) for e in sel]

    def save_all_samples(self, silent=True):
        """Save every fitted scan under its own sample name."""
        fitted = [e for e in self.entries if e["fit"] is not None]
        if not fitted:
            if not silent:
                show_error(self, "Save to database", ValueError("Fit a rocking curve first."))
            return
        cur = self.current()
        if cur is not None and self.db.sample():
            cur["sample"] = self.db.sample()
        missing = [e["scan"].name for e in fitted if not e["sample"]]
        orig = self.db.sample()
        try:
            for name in dict.fromkeys(e["sample"] for e in fitted if e["sample"]):
                self.db.ed_sample.setText(name)
                self.db._timer.stop()
                self._save_group(name)
        finally:
            self.db.ed_sample.setText(orig)
            self.db._on_name()
        if missing:
            self.db.lbl.setText(self.db.lbl.text() + "<br>No sample name for: " + ", ".join(missing))

    def _save_group(self, name):
        build = self.db.build
        try:
            self.db.build = lambda: [self._measurement(e) for e in self.entries
                                     if e["fit"] is not None and e["sample"].lower() == name.lower()]
            self.db._save(silent=True)
        finally:
            self.db.build = build

    def _elab_title(self) -> str:
        try:
            ms = self.db_record()
        except ValueError:
            return ""
        names = ", ".join(dict.fromkeys(Path(m.raw_path).name for m in ms if m.raw_path))
        return f"Rocking curve: {names}" if names else "Rocking curve"

    # --------------------------------------------------------------- export
    def _base(self):
        """<data folder>/output/<scan file> – exports go to the output folder (as R(H))."""
        e = self.current()
        if e and e["scan"].path:
            return output_dir(e["scan"].path) / Path(e["scan"].path).stem
        return Path(settings().value("xrd_dir", str(Path.home()))) / "rocking"

    def results_frame(self) -> pd.DataFrame:
        rows = []
        for e in self.entries:
            if e["fit"] is not None:
                row = {"sample": e["sample"]}
                row.update(rk.result_row(e["scan"], e["fit"]))
                rows.append(row)
        return pd.DataFrame(rows)

    def on_save_results(self):
        df = self.results_frame()
        if df.empty:
            show_error(self, "Nothing to save", ValueError("Fit at least one rocking curve first."))
            return
        p = f"{self._base()}_rocking_results.csv"
        write_frame(p, {"Content": "rocking curve fits", "Evaluated": now()}, df)
        self.log(f"Results saved: {p}")
        self.db.attach(p, "results csv")

    def _write_curve(self, path, e):
        f = e["fit"]
        cols, data = rk.curve_columns(f)
        meta = {"Content": "fitted rocking curve", "Evaluated": now(), "File": e["scan"].path,
                "Profile": f.describe(), "omega0": f"{f.main.center:.6f} deg",
                "FWHM": f"{f.main.fwhm:.6f} deg ({f.main.fwhm_arcsec:.2f} arcsec)"}
        write_origin(path, meta, [(c, "deg" if c.lower().startswith(("omega", "ω")) else "", "", data[:, i])
                                  for i, c in enumerate(cols)])

    @staticmethod
    def _curve_name(e) -> str:
        s = e["scan"]
        stem = Path(s.path).stem if s.path else "rocking"
        if s.label:
            stem += "_" + s.label.replace(" ", "")
        return f"{stem}_rocking_fit.csv"

    def on_save_curve(self):
        e = self.current()
        if e is None or e["fit"] is None:
            show_error(self, "Nothing to save", ValueError("Fit the highlighted scan first."))
            return
        p = (output_dir(e["scan"].path) if e["scan"].path else self._base().parent) / self._curve_name(e)
        self._write_curve(p, e)
        self.log(f"Fitted curve saved: {p}")
        self.db.attach(str(p), "fit curve")

    def on_save_curves_all(self):
        fitted = [e for e in self.entries if e["fit"] is not None]
        if not fitted:
            show_error(self, "Nothing to save", ValueError("Fit at least one rocking curve first."))
            return
        for e in fitted:
            p = (output_dir(e["scan"].path) if e["scan"].path else self._base().parent) / self._curve_name(e)
            self._write_curve(p, e)
        self.log(f"{len(fitted)} fitted curve(s) saved to the output folder(s).")

    def on_save_fig(self):
        if not self.entries:
            return
        fig = self._current_figure()
        p = f"{self._base()}_rocking{'_comparison' if fig is not self.plot.figure else ''}.png"
        save_canvas(fig, p, self.export.dpi())
        self.log(f"Figure saved: {p}")
        self.db.attach(p, "figure")
