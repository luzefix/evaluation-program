"""IV tab: current-voltage curves of the IV program (Keithley 2611A + PPMS).

Views: curves (V(I), log-log, dV/dI), Ic(T, H), diode effect (dIc, eta) with the checks for artefacts,
symmetry in I and H (V_oe, V_oo, V_ee, V_eo, gamma) and R(T) / rectification. All numbers come from
``evalprog.core.iv.analysis``; this file only collects the settings and draws.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QPlainTextEdit, QPushButton, QSplitter, QTabWidget,
                               QWidget)

from evalprog.core.export import save_canvas, write_origin
from evalprog.core.iv import analysis as an
from evalprog.core.iv import io as ivio
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import (FileListGroup, ExportGroup, LogPanel, analysis_layout, debounced, evaluated_comparison, flush_debounced, output_dir,
                     remember)
from .db_widgets import SaveToDB
from .widgets import PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin, open_files, scroll_panel, \
    show_error, spin

VCOL = {"V_V (analysis voltage)": "V_V", "V_smu_V (2611A)": "V_smu_V", "V_vm_V (voltmeter)": "V_vm_V"}
MODES = {"switching (outward)": an.SWITCHING, "retrapping (inward)": an.RETRAPPING, "both averaged": an.BOTH}
SCAN_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
COMPONENTS = {"V_oe  (odd I, even H: R·I)": "oe", "V_oo  (odd I, odd H: Hall-like)": "oo",
              "V_ee  (even I, even H: heating, offset)": "ee", "V_eo  (even I, odd H: non-reciprocal)": "eo",
              "γ  (V_eo / (V_oe·I·|H|))": "gamma"}


def si(maxabs: float, base: str):
    """(factor, unit): plotted value = value * factor, unit with prefix (A -> mA, V -> µV ...)."""
    m = abs(maxabs) if np.isfinite(maxabs) and maxabs else 1.0
    for f, p in ((1.0, ""), (1e3, "m"), (1e6, "µ"), (1e9, "n"), (1e12, "p")):
        if m * f >= 1.0:
            return f, p + base
    return 1e12, "p" + base


def _finite_max(*arrays) -> float:
    v = [np.nanmax(np.abs(a)) for a in arrays if len(a) and np.isfinite(a).any()]
    return max(v) if v else 1.0


class IVTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.runs: list = []
        self.points: list = []
        self.table: dict = {}
        self.scans: list = []
        self.dec: dict = {}
        self._last_warn = ""
        self.rows: list = []
        self.scan_v: list = []
        self._draw_later = debounced(self, self.draw, 120)      # redraw after the last change
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.filegrp = FileListGroup(
            self.on_add, self.on_remove, self.clear, min_height=110, checkable=True,
            title="1  Measurement files (ticked = evaluated)",
            hint="HDF5 files (.h5) of the IV program, single files and collection files; a folder is searched "
                 "recursively. Always load the .h5: a CSV copy has no set points and settings.")
        self.list = self.filegrp.list
        self.btn_folder = QPushButton("Add folder …")
        self.btn_folder.clicked.connect(self.on_add_folder)
        self.filegrp.group.layout().addRow(self.btn_folder)
        self.list.itemChanged.connect(lambda *_: self._later())
        self.list.currentRowChanged.connect(self._on_current)
        lay.addWidget(self.filegrp.group)

        self.cb_volt = combo(list(VCOL))
        self.cb_mode = combo(list(MODES))
        self.sp_vcrit = spin(1.0, 1e-4, 1e9, 4, 1, " µV")
        self.sp_tol = spin(0.05, 0.0, 100.0, 3, 0.01, " K")
        self.sp_smooth = ispin(3, 1, 99)
        self.sp_rlo = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.sp_rhi = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.sp_nlo = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.sp_nhi = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.sp_gmax = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.chk_scan = QCheckBox("test several V_crit (0.25 … 4 ×)")
        self.chk_scan.setChecked(True)
        self.chk_odd = QCheckBox("R from V_odd (offset free)")
        self.chk_odd.setChecked(True)
        for w in (self.sp_rhi, self.sp_nhi, self.sp_gmax):
            w.setSpecialValueText("no limit")
        later = debounced(self, self.update_all)
        self._later = later
        for w in (self.sp_vcrit, self.sp_tol, self.sp_rlo, self.sp_rhi, self.sp_nlo, self.sp_nhi, self.sp_gmax):
            w.valueChanged.connect(later)
        self.sp_smooth.valueChanged.connect(later)
        for w in (self.cb_volt, self.cb_mode):
            w.currentIndexChanged.connect(later)
        for w in (self.chk_scan, self.chk_odd):
            w.toggled.connect(later)
        lay.addWidget(group("2  Analysis", [
            ("Voltage", self.cb_volt), ("Branches for pairs / R", self.cb_mode),
            ("V_crit (|V| ≥)", self.sp_vcrit), ("Same T within", self.sp_tol),
            self.chk_scan, self.chk_odd,
            ("R fit window |I|", hbox(self.sp_rlo, self.sp_rhi)),
            ("n fit window |I|", hbox(self.sp_nlo, self.sp_nhi)),
            ("γ range |I| ≤", self.sp_gmax), ("dV/dI smoothing", self.sp_smooth),
            info_label("Ic: first point on the outward branch with |V| ≥ V_crit, linearly interpolated; the "
                       "uncertainty is half the local current step. n from V ∝ Iⁿ in the n window (n+ and n− "
                       "separately). γ only in the roughly linear range: set an upper |I| limit below Ic.")]))

        self.cb_x = combo(["vs µ0H at fixed T", "vs T at fixed µ0H"])
        self.cb_T = combo([])
        self.cb_H = combo([])
        for w in (self.cb_x, self.cb_T, self.cb_H):
            w.currentIndexChanged.connect(self._draw_later)
        lay.addWidget(group("3  Selection for Ic, diode, symmetry", [
            ("x axis", self.cb_x), ("Temperature", self.cb_T), ("Field", self.cb_H)]))

        self.btn_save = QPushButton("Save results (CSV + PNG)")
        self.btn_save.clicked.connect(self.on_save)
        self.btn_rt = QPushButton("Send R(T) runs to the R(T) tab")
        self.btn_rt.clicked.connect(self.on_send_rt)
        self.export = ExportGroup(lambda: output_dir(self.runs[0].path) if self.runs else None,
                                  [self.btn_save, self.btn_rt])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("IV", self.db_record, self, figure=lambda: (self.cmp if self.tabs.currentWidget() is self.cmp
                                                                else self.pl_curves).figure,
                           title=lambda: f"IV: {self.current_run().name}" if self.current_run() else "IV")
        lay.addWidget(self.db.group)
        self.lbl_info = info_label("")
        lay.addWidget(self.lbl_info)

        # ---- views
        self.tabs = QTabWidget()
        self.pl_curves = PlotWidget(figsize=(8, 6))
        self.cb_view = combo(["V(I)", "V(I) log-log", "dV/dI (I)"])
        self.cb_color = combo(["T", "µ0H"])
        self.cb_br = combo(["all branches", "outward only", "inward only"])
        for w in (self.cb_view, self.cb_color, self.cb_br):
            w.currentIndexChanged.connect(self._draw_later)
        self.tabs.addTab(self._page([hbox(self.cb_view, self.cb_color, self.cb_br)], self.pl_curves), "Curves")
        self.pl_ic = PlotWidget(figsize=(8, 6))
        self.chk_ret = QCheckBox("show retrapping currents Ir")
        self.chk_ret.toggled.connect(self._draw_later)
        self.tabs.addTab(self._page([self.chk_ret], self.pl_ic), "Ic(T, H)")
        self.pl_diode = PlotWidget(figsize=(8, 7))
        self.warn = QPlainTextEdit()
        self.warn.setReadOnly(True)
        self.warn.setPlaceholderText("Checks (Joule heating, offsets, remanent field, compliance) appear here.")
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.pl_diode)
        sp.addWidget(self.warn)
        sp.setSizes([700, 140])
        self.tabs.addTab(sp, "Diode")
        self.pl_sym = PlotWidget(figsize=(8, 7))
        self.cb_comp = combo(list(COMPONENTS))
        self.sp_isel = spin(0.0, 0.0, 1e6, 4, 0.1, " mA")
        self.sp_isel.setSpecialValueText("largest common")
        self.cb_comp.currentIndexChanged.connect(self._draw_later)
        self.sp_isel.valueChanged.connect(self._draw_later)
        self.tabs.addTab(self._page([hbox(self.cb_comp, self.sp_isel)], self.pl_sym), "Symmetry")
        self.pl_other = PlotWidget(figsize=(8, 6))
        self.tabs.addTab(self.pl_other, "R(T) / rectify")
        self.table_w = ResultsTable(["File", "kind", "T (K)", "µ0H (T)", "R (Ω)", "Ic+ (mA)", "Ic− (mA)",
                                     "ΔIc (mA)", "η (%)", "n+", "n−", "Note"])
        self.tabs.addTab(self.table_w, "Results")
        self.cmp = evaluated_comparison(self.log, self.export.dpi, "iv_comparison", {"T": "temperature", "H": "field"})
        self.tabs.addTab(self.cmp, "Comparison")
        self.tabs.currentChanged.connect(lambda *_: self._draw_later())
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.runs[r].key, self._db_label(self.runs[r]))
                          if r < len(self.runs) else None)
        remember("iv", {"vcrit": self.sp_vcrit, "tol": self.sp_tol, "smooth": self.sp_smooth, "scan": self.chk_scan,
                        "odd": self.chk_odd, "rlo": self.sp_rlo, "rhi": self.sp_rhi, "nlo": self.sp_nlo,
                        "nhi": self.sp_nhi, "gmax": self.sp_gmax})
        self.draw()

    @staticmethod
    def _page(controls, plot):
        from .common import tab_page
        return tab_page(controls, plot)

    # ------------------------------------------------------------------ files
    def loaded_paths(self) -> list:
        return list(dict.fromkeys(str(r.path) for r in self.runs))

    def on_add(self):
        paths = open_files(self, "Add IV files", "IV files (*.h5 *.hdf5 *.csv);;All files (*)", multi=True,
                           key="iv_dir")
        if paths:
            self.add_files(paths)

    def on_add_folder(self):
        from .widgets import settings
        d = QFileDialog.getExistingDirectory(self, "Add folder with IV files", str(settings().value("iv_dir", "")))
        if d:
            settings().setValue("iv_dir", d)
            self.add_files([d])

    def add_file(self, path):
        self.add_files([path])

    def add_files(self, paths):
        try:
            runs, msgs = ivio.load_paths([str(p) for p in paths])
        except Exception as exc:
            show_error(self, "Open IV files", exc)
            return
        known = {r.key for r in self.runs}
        new = [r for r in runs if r.key not in known]
        for m in msgs:
            self.log(f"  ✗ {m}")
        if not new:
            if not msgs:
                self.log("Already loaded.")
            return
        self.runs.extend(new)
        for r in new:
            self.filegrp.add_item(f"{r.name}  –  {r.describe()}", data=r.key, checked=True, tip=str(r.path))
        self.log(f"Loaded {len(new)} measurement(s) from {len({r.path for r in new})} file(s): "
                 + ", ".join(sorted({r.kind or '?' for r in new})))
        self.list.setCurrentRow(self.list.count() - 1)
        self._refresh_selectors()
        self.update_all()

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.runs):
                del self.runs[r]
                self.filegrp.take(r)
        self._refresh_selectors()
        self.update_all()

    def clear(self):
        self.runs.clear()
        self.filegrp.clear()
        self._refresh_selectors()
        self.update_all()

    def current_run(self):
        i = self.list.currentRow()
        return self.runs[i] if 0 <= i < len(self.runs) else None

    def ticked(self) -> list:
        out = []
        for i, r in enumerate(self.runs):
            it = self.list.item(i)
            if it is not None and it.checkState() == Qt.Checked:
                out.append(r)
        return out

    def _on_current(self, row):
        r = self.current_run()
        if r is None:
            return
        self.db.set_source(str(r.path))
        if r.sample and not self.db.ed_sample.text().strip():
            self.db.ed_sample.setText(r.sample)
            self.db._on_name()

    def _refresh_selectors(self):
        runs = self.ticked() or self.runs
        Ts = an.temperatures([r for r in runs if r.kind in ("iv", "dc_nr", "ic")], self.sp_tol.value())
        Hs = sorted({round(r.H_set, 9) for r in runs if r.kind in ("iv", "dc_nr") and math.isfinite(r.H_set)})
        for cb, vals, fmt in ((self.cb_T, Ts, "{:g} K"), (self.cb_H, Hs, "{:+g} T")):
            cur = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            for v in vals:
                cb.addItem(fmt.format(v), v)
            k = next((i for i in range(cb.count()) if cur is not None and abs(cb.itemData(i) - cur) < 1e-6), 0)
            cb.setCurrentIndex(k if cb.count() else -1)
            cb.blockSignals(False)

    # ------------------------------------------------------------------ evaluation
    def _settings(self):
        return {"vcol": VCOL[self.cb_volt.currentText()], "mode": MODES[self.cb_mode.currentText()],
                "vcrit": self.sp_vcrit.value() * 1e-6, "tol": self.sp_tol.value(),
                "rwin": (self.sp_rlo.value() * 1e-3, self.sp_rhi.value() * 1e-3),
                "nwin": (self.sp_nlo.value() * 1e-3, self.sp_nhi.value() * 1e-3)}

    def update_all(self):
        s = self._settings()
        runs = self.ticked()
        self._refresh_selectors()
        ivs = [r for r in runs if r.kind in ("iv", "ic")]
        try:
            self.points = an.ic_points(ivs, s["vcrit"], s["vcol"], n_window=s["nwin"])
            self.table = an.diode_table(self.points, s["tol"])
            vcs = [f * s["vcrit"] for f in SCAN_FACTORS] if self.chk_scan.isChecked() else [s["vcrit"]]
            self.scans = an.vcrit_scan([r for r in ivs if r.kind == "iv"], vcs, s["vcol"], s["tol"]) \
                if len(vcs) > 1 else []
            self.scan_v = vcs
            warns = an.warn_points(runs)
            if len(self.scans) > 1 and any(r.kind == "iv" for r in ivs):
                warns += an.warn_vcrit(self.scans, vcs)
            warns += an.warn_remanence(self.table) + an.warn_hysteresis(self.points)
            txt = "\n".join(dict.fromkeys(warns))
            self.warn.setPlainText(txt or ("No warnings." if runs else ""))
            if txt != self._last_warn:
                self._last_warn = txt
                for w in dict.fromkeys(warns):
                    self.log("  ⚠ " + w)
        except Exception as exc:
            self.log(f"  ✗ evaluation: {type(exc).__name__}: {exc}")
            self.points, self.table, self.scans = [], {}, []
        self.fill_results()
        self.draw()

    def run_numbers(self, r) -> dict:
        s = self._settings()
        out = {"R": math.nan, "Ic_plus": math.nan, "Ic_minus": math.nan, "n_plus": math.nan, "n_minus": math.nan,
               "dIc": math.nan, "eta": math.nan, "note": ""}
        notes = []
        if r.kind in ("iv", "dc_nr"):
            out["R"] = an.resistance(r, s["rwin"], s["vcol"], s["mode"], self.chk_odd.isChecked())["R_Ohm"]
        if r.kind == "iv":
            q = an.ic_run(r, s["vcrit"], s["vcol"])
            n = an.n_run(r, s["nwin"], s["vcol"])
            out.update({"Ic_plus": q["Ic_plus_A"], "Ic_minus": q["Ic_minus_A"], "n_plus": n["n_plus"],
                        "n_minus": n["n_minus"]})
            notes += q["flags"]
        elif r.kind == "ic":
            icp, icm = r.col("Ic_plus_A"), r.col("Ic_minus_A")
            out["Ic_plus"], out["Ic_minus"] = (np.nanmean(icp) if np.isfinite(icp).any() else math.nan,
                                              np.nanmean(icm) if np.isfinite(icm).any() else math.nan)
            notes.append(f"mean of {len(icp)} repeats")
        if np.isfinite(out["Ic_plus"]) and np.isfinite(out["Ic_minus"]):
            out["dIc"], _, out["eta"], _ = an.eta_of(out["Ic_plus"], abs(out["Ic_minus"]))
        if r.n_compliance:
            notes.append(f"compliance ×{r.n_compliance}")
        notes += r.problems
        out["note"] = "; ".join(notes)
        return out

    def fill_results(self):
        rows = []
        for r in self.ticked():
            n = self.run_numbers(r)
            mA = lambda x: x * 1e3 if np.isfinite(x) else math.nan
            rows.append([r.name, r.kind, r.T_set, r.H_set, n["R"], mA(n["Ic_plus"]), mA(n["Ic_minus"]), mA(n["dIc"]),
                         100 * n["eta"] if np.isfinite(n["eta"]) else math.nan, n["n_plus"], n["n_minus"], n["note"]])
        self.rows = rows
        self.table_w.set_rows(rows)

    # ------------------------------------------------------------------ drawing
    def draw(self, *_):
        for fn in (self.draw_curves, self.draw_ic, self.draw_diode, self.draw_sym, self.draw_other):
            try:
                fn()
            except Exception as exc:
                from evalprog import errlog
                errlog.log.warning("IV view failed", exc_info=True)
                self.log(f"  ✗ {fn.__name__}: {type(exc).__name__}: {exc}")

    def _hint(self, pl: PlotWidget, text):
        pl.hint(text)

    def _colors(self, runs, by):
        vals = np.array([r.T_set if by == "T" else r.H_set for r in runs], float)
        ok = np.isfinite(vals)
        if ok.sum() > 1 and np.ptp(vals[ok]) > 0:
            norm = Normalize(np.nanmin(vals), np.nanmax(vals))
            sm = cm.ScalarMappable(norm=norm, cmap="viridis")
            return [sm.to_rgba(v) if np.isfinite(v) else (0.4, 0.4, 0.4, 1) for v in vals], sm
        return [cm.viridis(0.3)] * len(runs), None

    def draw_curves(self):
        pl = self.pl_curves
        runs = [r for r in self.ticked() if r.kind in ("iv", "dc_nr")]
        if not runs:
            return self._hint(pl, "Load IV files (kind iv or dc_nr) to see the curves.")
        s = self._settings()
        fig = pl.figure
        fig.clear()
        ax = fig.add_subplot(111)
        by = "T" if self.cb_color.currentText() == "T" else "H"
        cols, sm = self._colors(runs, by)
        view, brsel = self.cb_view.currentText(), self.cb_br.currentText()
        data = []
        for r, c in zip(runs, cols):
            if r.kind == "iv":
                roles = {v: k for k, v in an.branch_roles(r).items()}
                for b in an.branches_present(r):
                    role = roles.get(b, "")
                    if (brsel == "outward only" and not role.startswith("sw")) or \
                            (brsel == "inward only" and not role.startswith("ret")):
                        continue
                    I, V, C = an.branch_xy(r, b, s["vcol"])
                    data.append((r, c, I, V, C, "--" if role.startswith("ret") else "-"))
            else:
                cv = an.symmetric_curve(r)
                data.append((r, c, np.r_[-cv["I"][::-1], cv["I"]], np.r_[-cv["odd"][::-1], cv["odd"]],
                             np.zeros(2 * len(cv["I"])), "-"))
        fI, uI = si(_finite_max(*[d[2] for d in data]), "A")
        fV, uV = si(_finite_max(*[d[3] for d in data]), "V")
        for r, c, I, V, C, ls in data:
            if len(I) == 0:
                continue
            if view == "dV/dI (I)":
                x, y = an.didv(I, V, self.sp_smooth.value())
                ax.plot(x * fI, y, ls, color=c, lw=1.2, marker=".", ms=3)
            elif view == "V(I) log-log":
                ok = (I != 0) & (V != 0)
                ax.plot(np.abs(I[ok]) * fI, np.abs(V[ok]) * fV, ls, color=c, lw=1.2, marker=".", ms=3)
            else:
                ax.plot(I * fI, V * fV, ls, color=c, lw=1.2, marker=".", ms=3)
                m = C > 0.5
                if m.any():
                    ax.plot(I[m] * fI, V[m] * fV, "x", color="tab:red", ms=7, zorder=5)
        if view == "V(I)":
            for sg in (1, -1):
                ax.axhline(sg * s["vcrit"] * fV, color="0.6", ls=":", lw=0.8)
            ax.set_ylabel(f"V ({uV})")
            ax.set_xlabel(f"I ({uI})")
        elif view == "V(I) log-log":
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.axhline(s["vcrit"] * fV, color="0.6", ls=":", lw=0.8)
            ax.set_xlabel(f"|I| ({uI})"); ax.set_ylabel(f"|V| ({uV})")
        else:
            ax.set_xlabel(f"I ({uI})"); ax.set_ylabel("dV/dI (Ω)")
        if sm is not None:
            fig.colorbar(sm, ax=ax, label="T (K)" if by == "T" else "µ0H (T)")
        elif len(runs) <= 8:
            ax.plot([], [], color=cols[0], label=f"{runs[0].T_set:g} K, {runs[0].H_set:+g} T")
            ax.legend()
        ax.grid(alpha=0.3)
        pl.draw()

    def _sel_rows(self):
        """Rows of the diode table belonging to the chosen x axis, sorted by x. -> (rows mask, x, xlabel)."""
        t = self.table
        if not t or not len(t.get("T", [])):
            return None, None, ""
        tol = self.sp_tol.value()
        if self.cb_x.currentIndex() == 0:
            T = self.cb_T.currentData()
            m = np.abs(t["T"] - (T if T is not None else t["T"][0])) <= max(tol, 1e-6)
            return m, t["H"], "µ0H (T)"
        H = self.cb_H.currentData()
        m = np.abs(t["H"] - (H if H is not None else t["H"][0])) <= 1e-9
        return m, t["T"], "T (K)"

    def draw_ic(self):
        pl = self.pl_ic
        m, x, xl = self._sel_rows()
        if m is None or not m.any():
            return self._hint(pl, "No critical currents: load IV or ic files and check V_crit.")
        t = self.table
        fig = pl.figure
        fig.clear()
        ax = fig.add_subplot(111)
        o = np.argsort(x[m])
        X = x[m][o]
        fA, uA = si(_finite_max(t["Ic_plus"][m], t["Ic_minus"][m]), "A")
        for key, lab, mk in (("Ic_plus", "Ic+", "o"), ("Ic_minus", "|Ic−|", "s")):
            y = np.abs(t[key][m][o]) * fA
            e = t["s_" + key][m][o] * fA
            ax.errorbar(X, y, yerr=np.where(np.isfinite(e), e, 0), marker=mk, ms=5, lw=1, capsize=2, label=lab)
        if self.chk_ret.isChecked():
            for key, lab in (("Ir_plus", "Ir+"), ("Ir_minus", "|Ir−|")):
                y = np.abs(t[key][m][o]) * fA
                if np.isfinite(y).any():
                    ax.plot(X, y, "--", marker=".", label=lab)
        ax.set_xlabel(xl)
        ax.set_ylabel(f"Ic ({uA})")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_title(f"V_crit = {self.sp_vcrit.value():g} µV", fontsize=9)
        pl.draw()

    def draw_diode(self):
        pl = self.pl_diode
        m, x, xl = self._sel_rows()
        if m is None or not m.any():
            return self._hint(pl, "No diode data: load IV or ic files (Ic+ and Ic− needed).")
        t = self.table
        fig = pl.figure
        fig.clear()
        a1, a2 = fig.subplots(2, 1, sharex=True)
        o = np.argsort(x[m])
        X = x[m][o]
        fA, uA = si(_finite_max(t["dIc"][m]), "A")
        a1.errorbar(X, t["dIc"][m][o] * fA, yerr=np.where(np.isfinite(t["s_dIc"][m][o]), t["s_dIc"][m][o] * fA, 0),
                    marker="o", ms=5, lw=1, capsize=2, label="ΔIc = Ic+ − |Ic−|")
        a1.plot(X, t["dIc_anti"][m][o] * fA, "s--", ms=4, label="ΔIc,anti (H)")
        a1.axhline(0, color="0.5", lw=0.8)
        a1.set_ylabel(f"ΔIc ({uA})")
        a1.legend()
        a1.grid(alpha=0.3)
        a2.errorbar(X, 100 * t["eta"][m][o], yerr=np.where(np.isfinite(t["s_eta"][m][o]), 100 * t["s_eta"][m][o], 0),
                    marker="o", ms=5, lw=1.4, capsize=2, color="C0", label=f"η (V_crit = {self.sp_vcrit.value():g} µV)")
        a2.plot(X, 100 * t["eta_anti"][m][o], "s--", ms=4, color="C1", label="η_anti")
        a2.plot(X, 100 * t["eta_sym"][m][o], "^:", ms=4, color="C3", label="η_sym (should be 0)")
        if len(self.scans) > 1:
            for tb, v in zip(self.scans, self.scan_v):
                if abs(v - self.sp_vcrit.value() * 1e-6) < 1e-15 * max(1, abs(v)) or len(tb["T"]) != len(t["T"]):
                    continue
                a2.plot(X, 100 * tb["eta"][m][o], "-", lw=0.7, alpha=0.6, color="0.5")
            a2.plot([], [], color="0.5", lw=0.7, label="other V_crit")
        a2.axhline(0, color="0.5", lw=0.8)
        a2.set_xlabel(xl)
        a2.set_ylabel("η (%)")
        a2.legend(fontsize=8)
        a2.grid(alpha=0.3)
        pl.draw()

    def draw_sym(self):
        pl = self.pl_sym
        runs = [r for r in self.ticked() if r.kind in ("iv", "dc_nr")]
        T = self.cb_T.currentData()
        if not runs or T is None:
            return self._hint(pl, "Load IV or dc_nr files at several fields (+H and −H) for the symmetry analysis.")
        s = self._settings()
        dec = an.decompose(runs, T, s["tol"], s["mode"], s["vcol"])
        self.dec = dec
        fig = pl.figure
        fig.clear()
        if not len(dec.get("H", [])):
            un = ", ".join(f"{h:+g} T" for h in dec.get("unpaired", []))
            return self._hint(pl, "No field with a −H partner at this temperature."
                                  + (f"\nWithout partner: {un}" if un else ""))
        key = COMPONENTS[self.cb_comp.currentText()]
        Y = dec[key]
        a1, a2 = fig.subplots(2, 1)
        fI, uI = si(_finite_max(dec["I"]), "A")
        if key == "gamma":
            fY, uY = 1.0, "1/(A·T)"
            yl = "γ (1/(A·T))"
        else:
            fY, uY = si(_finite_max(Y), "V")
            yl = f"V_{key} ({uY})"
        H = dec["H"]
        norm = Normalize(H.min(), H.max()) if len(H) > 1 and H.max() > H.min() else Normalize(0, 1)
        for h, y in zip(H, Y):
            a1.plot(dec["I"] * fI, y * fY, "-", marker=".", ms=3, color=cm.viridis(norm(h)) if len(H) > 1 else "C0",
                    label=f"{h:g} T")
        if len(H) > 1:
            fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=a1, label="|µ0H| (T)")
        else:
            a1.legend()
        a1.set_xlabel(f"|I| ({uI})")
        a1.set_ylabel(yl)
        a1.grid(alpha=0.3)
        if key == "gamma":
            a1.axvline(self.sp_gmax.value() * 1e-3 * fI, color="0.5", ls=":") if self.sp_gmax.value() else None
        # at one current
        isel = self.sp_isel.value() * 1e-3
        k = int(np.nanargmin(np.abs(dec["I"] - isel))) if isel > 0 else \
            int(np.max(np.flatnonzero(np.isfinite(Y).all(0)), initial=len(dec["I"]) - 1))
        a2.errorbar(H, Y[:, k] * fY, yerr=(dec["sem"][:, k] * fY if key != "gamma" else None),
                    marker="o", capsize=2, lw=1)
        a2.set_xlabel("|µ0H| (T)")
        a2.set_ylabel(yl)
        a2.set_title(f"at |I| = {dec['I'][k] * fI:.4g} {uI}", fontsize=9)
        a2.grid(alpha=0.3)
        if dec["unpaired"]:
            fig.text(0.01, 0.005, "no −H partner (not shown): " + ", ".join(f"{h:+g} T" for h in dec["unpaired"]),
                     fontsize=8, color="tab:red")
        pl.draw()

    def draw_other(self):
        pl = self.pl_other
        runs = self.ticked()
        rts = [r for r in runs if r.kind == "rt"]
        rects = [r for r in runs if r.kind == "rectify"]
        if not rts and not rects:
            return self._hint(pl, "R(T) (kind rt) and rectification (kind rectify) runs are shown here.")
        fig = pl.figure
        fig.clear()
        axes = fig.subplots(1, 2) if rts and rects else [fig.add_subplot(111)]
        k = 0
        if rts:
            ax = axes[k]; k += 1
            for r in rts:
                c = an.rt_curve(r)
                ax.plot(c["T_K"], c["R_Ohm"], ".-", ms=3, label=r.name)
            ax.set_xlabel("T (K)"); ax.set_ylabel("R (Ω)"); ax.grid(alpha=0.3)
            if len(rts) <= 6:
                ax.legend(fontsize=7)
        if rects:
            ax = axes[k]
            fI = fV = 1.0
            vals = [an.rectify_dc(r) for r in rects]
            fI, uI = si(_finite_max(*[v["amplitude_A"] for v in vals]), "A")
            fV, uV = si(_finite_max(*[v["V_dc_V"] for v in vals]), "V")
            for r, v in zip(rects, vals):
                ax.errorbar(v["amplitude_A"] * fI, v["V_dc_V"] * fV, yerr=np.where(np.isfinite(v["sem_V"]), v["sem_V"] * fV, 0),
                            marker="o", ms=4, capsize=2, label=r.name)
            ax.set_xlabel(f"I ({uI})"); ax.set_ylabel(f"V_dc ({uV})"); ax.grid(alpha=0.3)
            if len(rects) <= 6:
                ax.legend(fontsize=7)
        pl.draw()

    # ------------------------------------------------------------------ export
    def _pages(self):
        return {"curves": self.pl_curves, "ic": self.pl_ic, "diode": self.pl_diode, "symmetry": self.pl_sym,
                "rt_rectify": self.pl_other}

    def on_save(self):
        if not self.runs:
            return
        try:
            paths = self.save()
        except Exception as exc:
            show_error(self, "Save IV results", exc)
            return
        self.lbl_info.setText("Saved:\n" + "\n".join(p.name for p in paths))
        for q in paths:
            if q.name.endswith("_curves.png"):
                self.db.attach(str(q), "figure")
            elif q.name.endswith("_results.csv"):
                self.db.attach(str(q), "results csv")
        self.db.auto()
        self.log("Saved to output/: " + ", ".join(p.name for p in paths))

    def save(self) -> list:
        flush_debounced(self)
        self.update_all()
        r0 = self.current_run() or self.runs[0]
        out = output_dir(r0.path)
        base = r0.path.stem + (f"_{r0.group}" if r0.group else "")
        s = self._settings()
        meta = {"Files": "; ".join(sorted({r.name for r in self.ticked()})), "V_crit [uV]": f"{s['vcrit'] * 1e6:g}",
                "Voltage": s["vcol"], "Branches": self.cb_mode.currentText(),
                "Software": "evalprog IV tab"}
        saved = []
        cols = list(zip(*self.rows)) if self.rows else [[]] * 12
        heads = [("File", ""), ("kind", ""), ("T", "K"), ("mu0H", "T"), ("R", "Ohm"), ("Ic+", "mA"), ("Ic-", "mA"),
                 ("dIc", "mA"), ("eta", "%"), ("n+", ""), ("n-", ""), ("Note", "")]
        write_origin(out / f"{base}_iv_results.csv", meta, [(n, u, "", list(c)) for (n, u), c in zip(heads, cols)])
        saved.append(out / f"{base}_iv_results.csv")
        t = self.table
        if t and len(t.get("T", [])):
            units = {"T": "K", "H": "T", "Ic_plus": "A", "Ic_minus": "A", "s_Ic_plus": "A", "s_Ic_minus": "A",
                     "Ir_plus": "A", "Ir_minus": "A", "dIc": "A", "s_dIc": "A", "dIc_anti": "A"}
            write_origin(out / f"{base}_iv_diode.csv", meta,
                         [(k, units.get(k, ""), "", list(t[k])) for k in an.COLS])
            saved.append(out / f"{base}_iv_diode.csv")
        dec = self.dec
        if len(dec.get("H", [])):
            c = [("I", "A", "|I|", list(np.tile(dec["I"], len(dec["H"])))),
                 ("mu0H", "T", "|H|", list(np.repeat(dec["H"], len(dec["I"]))))]
            for k in ("oe", "oo", "ee", "eo", "sem", "gamma"):
                c.append((f"V_{k}" if k != "gamma" else "gamma", "V" if k != "gamma" else "1/(A T)", "",
                          list(dec[k].ravel())))
            write_origin(out / f"{base}_iv_symmetry.csv", meta, c)
            saved.append(out / f"{base}_iv_symmetry.csv")
        for name, pl in self._pages().items():
            if pl.figure.axes:
                p = out / f"{base}_{name}.png"
                save_canvas(pl.figure, p, self.export.dpi())
                saved.append(p)
        return saved

    def on_send_rt(self):
        rts = [r for r in self.ticked() if r.kind == "rt"]
        if not rts:
            show_error(self, "R(T)", ValueError("Tick at least one file of kind rt."))
            return
        import pandas as pd
        from .loading import import_files
        paths = []
        for r in rts:
            c = an.rt_curve(r)
            p = output_dir(r.path) / f"{r.path.stem}{('_' + r.group) if r.group else ''}_RT.csv"
            pd.DataFrame({"Temperature (K)": c["T_K"], "R (Ohm)": c["R_Ohm"], "Field (T)": c["H_T"]}).to_csv(
                p, index=False, float_format="%.10g")
            paths.append(str(p))
        w = self.window()
        try:
            import_files(w, "rt", paths)
            self.log("Sent to the R(T) tab: " + ", ".join(Path(p).name for p in paths))
        except Exception as exc:
            show_error(self, "R(T)", exc)

    # ------------------------------------------------------------------ database
    @staticmethod
    def _db_label(r) -> str:
        return f"{r.T_set:g} K {r.H_set:+g} T"

    def db_record(self) -> Measurement:
        r = self.current_run()
        if r is None:
            raise ValueError("Load an IV file first.")
        s = self._settings()
        n = self.run_numbers(r)
        label = self._db_label(r)
        res = []
        for key, unit in (("R", "Ohm"), ("Ic_plus", "A"), ("Ic_minus", "A"), ("dIc", "A"), ("eta", ""),
                          ("n_plus", ""), ("n_minus", "")):
            v = n[key]
            if isinstance(v, float) and math.isfinite(v):
                res.append(Result(key, float(v), None, unit))
        res += [Result("T", float(r.T_set), None, "K"), Result("H", float(r.H_set), None, "T"),
                Result("V_crit", s["vcrit"] * 1e6, None, "µV")]
        curves = []
        I, V = r.col(an.pick_current(r)), r.col(an.pick_voltage(r, s["vcol"]))
        k = min(len(I), len(V))
        if k:
            par = {k_: (float(v), u) for k_, v, u in (("T", r.T_set, "K"), ("H", r.H_set, "T")) if np.isfinite(v)}
            curves.append(Curve("V(I)", I[:k], V[:k], "I (A)", "V (V)", kind="V(I)", main=True, params=par,
                                steps=[step("voltage", column=s["vcol"])]))
        t = self.table
        if t and len(t.get("T", [])):
            m = np.abs(t["T"] - r.T_set) <= s["tol"]
            if m.sum() > 1:
                curves.append(Curve("eta(H)", t["H"][m], t["eta"][m] * 100, "µ0H (T)", "η (%)",
                                    kind="diode efficiency η(H)", main=not curves,
                                    params={"T": (float(r.T_set), "K")} if np.isfinite(r.T_set) else {},
                                    steps=[step("critical current", V_crit_uV=s["vcrit"] * 1e6, column=s["vcol"]),
                                           step("grouped by temperature", tolerance_K=s["tol"])]))
        mA = lambda w: [round(x * 1e3, 9) for x in w]
        steps = [step("resistance", branches=self.cb_mode.currentText(), window_mA=mA(s["rwin"]),
                      odd_part=self.chk_odd.isChecked())] if r.kind in ("iv", "dc_nr") else []
        if r.kind == "iv":
            steps += [step("critical current", V_crit_uV=s["vcrit"] * 1e6, column=s["vcol"]),
                      step("n value", window_mA=mA(s["nwin"]))]
        settings = {"kind": r.kind, "T": r.T_set, "H": r.H_set, "V_crit_uV": s["vcrit"] * 1e6,
                    "voltage_column": s["vcol"], "branches": self.cb_mode.currentText(),
                    "voltmeter": r.voltmeter, "file": str(r.path), "group": r.group, "sample": r.sample}
        return Measurement(sample="", technique="IV", raw_path=r.key, label=label,
                           measured_at=str(r.attrs.get("started") or "") or None, settings=settings, results=res,
                           curves=curves, steps=steps)
