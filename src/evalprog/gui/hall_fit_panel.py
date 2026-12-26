"""Method 'Hall fit (AHE/THE)' of the page 'Hall, MR & Inductance': multi-channel tanh fit of
one branch of the antisymmetrised Hall loop, excluded window, sequential stages, residual
ρxy^unc (core: :mod:`evalprog.core.hall_fit`).

Sweep, signal and the phase φ come from the shared :class:`~evalprog.gui.phase_bar.PhaseBar`
of the page; this panel shows Re'/Im' of the rotated signal and fits the chosen one.
Data come from the evaluated sweeps of the tab (``tab.sweeps``), i.e. evalprog's own
reading, up/down separation, field grid and antisymmetrisation.
"""

from __future__ import annotations

import numpy as np
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLineEdit, QMessageBox, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget

from evalprog.core import hall_fit as hf
from evalprog.core import harmonics as hh
from evalprog.db.evaluated import step
from evalprog.db.quality import OUTDATED
from evalprog.db.store import Curve, Result

from .common import run_async
from .reim_plot import BRANCH_COLORS, plot_branches, reim_axes, reim_finish
from .widgets import PlotWidget, ResultsTable, combo, hbox, info_label, ispin, show_error, spin

TABLE_COLS = ["stage", "n ch", "excluded [T]", "N", "RMS", "AIC", "BIC", "AICc", "cond", "warnings"]


def the_tuple(branches: dict):
    """{branch: (H in T, residual, unit)} -> comparison curve (B in Oe, branch, y, unit) or None."""
    if not branches:
        return None
    names = [b for b in ("down", "up") if b in branches]
    B = np.concatenate([np.asarray(branches[b][0], float) for b in names]) * hh.OE_PER_T
    y = np.concatenate([np.asarray(branches[b][1], float) for b in names])
    br = np.concatenate([np.full(len(branches[b][0]), b) for b in names])
    return B, br, y, branches[names[0]][2]


class HallFitPanel(QWidget):
    NHE_MODES = ["with normal Hall (R0·H fitted)", "normal Hall subtracted (Hall tab)"]

    def __init__(self, tab, bar, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.bar = bar
        self.runs: dict[tuple, dict] = {}     # (path, col, branch, quantity) -> {H, y, unit, stages}
        self._span = None
        self._build()

    # ------------------------------------------------------------ UI
    def _build(self):
        self.cb_sweep, self.cb_sig = self.bar.cb_sweep, self.bar.cb_sig      # shared selection
        self.cb_branch = combo(["up", "down"])
        self.chk_dn, self.chk_up = QCheckBox("down"), QCheckBox("up")
        for c in (self.chk_dn, self.chk_up):
            c.setChecked(True)
            c.setToolTip("Show this sweep in the plots (the fit uses the branch chosen under 'Branch')")
            c.toggled.connect(self._show_toggled)
        self.cb_q = combo(hh.HALL_QUANT.values(), hh.HALL_QUANT["rho"])
        self.cb_nhe = combo(self.NHE_MODES, self.NHE_MODES[0])
        self.cb_nhe.setToolTip("Antisymmetrised signal as it is (R0·H is fitted), or with the normal Hall "
                               "effect of the 'Hall' sub-tab already subtracted (R0 then stays ≈ 0).")
        for w in (self.cb_branch, self.cb_q, self.cb_nhe):
            w.currentIndexChanged.connect(self._on_data)
        self.prev = PlotWidget()

        self.sp_n = ispin(1, 1, 5)
        self.ed_win = QLineEdit()
        self.ed_win.setPlaceholderText("lo, hi; lo, hi   (T, on the fitted branch)")
        self.ed_win.editingFinished.connect(self.redraw)
        self.btn_pick = QPushButton("Pick window (drag)")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(lambda *_: self.redraw())
        b_clrwin = QPushButton("Clear windows")
        b_clrwin.clicked.connect(lambda: (self.ed_win.clear(), self.redraw()))

        self.sp_tight = spin(0.2, 0, 10, 2, 0.05)
        self.sp_tight.setToolTip("Later stages: previous channels bounded to A ± tight·|A|, w within a factor "
                                 "1 + tight, Hc ± tight·max(w, 0.02·Hmax). 0 = off.")
        self.ed_bounds = QLineEdit()
        self.ed_bounds.setPlaceholderText("e.g. 1:Hc=0.1,0.5; 2:w=0.01,0.3; R0=-1,1")
        self.ed_bounds.setToolTip("Absolute bounds for all stages, channel 1-based. A in the shown unit, "
                                  "Hc and w in T, R0 in unit/T. Separate with ';'.")
        self.sp_starts = ispin(40, 1, 1000)
        self.sp_seed = ispin(1, 0, 10 ** 6)

        b_stage = QPushButton("Fit next stage")
        b_stage.setToolTip("Fit with n channels and the excluded windows above, warm-started from the "
                           "previous stage (same n again = refine).")
        b_stage.clicked.connect(self.on_stage)
        b_seq = QPushButton("Fit 1, 2, 3 channels")
        b_seq.setToolTip("Three stages in sequence with the same window (warm start).")
        b_seq.clicked.connect(self.on_sequence)
        self._fit_buttons = [b_stage, b_seq]
        self.b_boot = QPushButton("Robust errors")
        self.b_boot.setToolTip("Errors from 200 repeated fits to synthetic data with the noise of this measurement "
                              "(bootstrap). Unlike the covariance errors they are right for correlated parameters and "
                              "for residuals that are correlated along the curve. Not included: a wrong model, other "
                              "minima far away, geometry and phase. Runs in the background.")
        self.b_boot.clicked.connect(lambda: self.on_errors())
        b_reset = QPushButton("Reset stages")
        b_reset.clicked.connect(self.on_reset)
        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)

        self.plot = PlotWidget()
        self.table = ResultsTable(TABLE_COLS)
        self.table.itemSelectionChanged.connect(self.redraw)
        plots = QSplitter(Qt.Horizontal)          # Re'/Im' preview next to the fit: both get the page height
        plots.addWidget(self.prev)
        plots.addWidget(self.plot)
        split = QSplitter(Qt.Vertical)
        split.addWidget(plots)
        split.addWidget(self.table)
        split.setSizes([520, 110])
        info = QToolButton()
        info.setText("?")
        tip = ("y = R₀·H + Σ Aᵢ·tanh((H − Hcᵢ)/wᵢ) on one branch of the antisymmetrised signal "
               "(evalprog: anti_up(B) = [S_up(B) − S_down(−B)]/2). Residual ρxy^unc = data − fit over the whole "
               "range (inside excluded windows: deviation from the extrapolated tanh model). "
               "2-3 channels are strongly correlated; without a window, sign-reversed or extra channels can "
               "reproduce a THE hump. AIC/BIC: lower = better, only comparable at equal N.")
        info.setToolTip(tip)
        info.clicked.connect(lambda: QMessageBox.information(self, "Hall fit", tip))

        v = QVBoxLayout(self)
        v.addWidget(hbox("Show", self.chk_dn, self.chk_up, "Branch (fit)", self.cb_branch, "Quantity", self.cb_q, "Data", self.cb_nhe))
        v.addWidget(hbox("Channels", self.sp_n, "Excluded", self.ed_win, self.btn_pick, b_clrwin))
        v.addWidget(hbox("tight", self.sp_tight, "Bounds", self.ed_bounds, "Starts", self.sp_starts,
                         "Seed", self.sp_seed))
        v.addWidget(hbox(b_stage, b_seq, self.b_boot, b_reset, b_save, info))
        self.lb_old = info_label("")
        self.lb_old.setStyleSheet("color: #b35c00; font-weight: bold;")
        self.lb_old.setVisible(False)
        v.addWidget(self.lb_old)
        v.addWidget(split, 1)

    # ------------------------------------------------------------ fits of older data
    @staticmethod
    def _outdated(res, key, run) -> bool:
        """Was the measurement evaluated differently since these stages were fitted (thickness, geometry,
        field grid, normal Hall fit)? The stages are kept, but marked everywhere."""
        if not run or not run["stages"]:
            return False
        try:
            H, y, unit = hf.branch_data(res, *key[1:])
        except ValueError:                      # e.g. no normal Hall fit yet for the new evaluation
            return True
        return unit != run["unit"] or not (hh.same_data(H, run["H"]) and hh.same_data(y, run["y"]))

    @staticmethod
    def _name(key) -> str:
        _path, col, branch, _q, nhe, phi = key
        return f"Hall fit {hh.short_name(col)} {branch}" + (" noNHE" if nhe else "") + (f" phi{phi:g}" if phi else "")

    def outdated_of(self, res) -> list:
        """Names of the outdated Hall fits of a sweep."""
        return [self._name(k) for k, run in self.runs.items()
                if k[0] == str(res.path) and self._outdated(res, k, run)]

    # ------------------------------------------------------------ state
    def refresh(self):
        """Sweep list is kept by the page; drop fits of sweeps that are gone."""
        keys = {str(r.path) for r in self.tab.sweeps.values()}
        for k in [k for k in self.runs if k[0] not in keys]:
            del self.runs[k]
        self._on_data()

    def _res(self):
        return self.tab._sweep_by_label(self.cb_sweep.currentText())

    def _key(self, res):
        return (str(res.path), self.cb_sig.currentText(), self.cb_branch.currentText(),
                next(k for k, v in hh.HALL_QUANT.items() if v == self.cb_q.currentText()),
                self.cb_nhe.currentIndex() == 1, self._phi())

    def _current(self, create=True):
        """Run dict of the selected sweep / signal / branch / quantity (data loaded on demand)."""
        res = self._res()
        if res is None:
            return None, None
        if f"{self.cb_sig.currentText()}_antisym" not in res.vloop.columns:   # e.g. no in-phase signal in this file
            self.cb_sig.blockSignals(True)
            self.cb_sig.setCurrentText(hh.RE1)
            self.cb_sig.blockSignals(False)
        key = self._key(res)
        run = self.runs.get(key)
        if create and (run is None or not run["stages"]):     # no fit to keep: always the present evaluation
            H, y, unit = hf.branch_data(res, key[1], key[2], key[3], key[4], key[5])
            if res.geometry != "xy":
                self.tab.log(f"Hall fit: note: {res.path.name} was evaluated with longitudinal geometry "
                             f"(evaluate as Hall for ρxy).")
            run = self.runs[key] = {"H": H, "y": y, "unit": unit, "stages": []}
        return res, run

    def on_phi(self, live: bool):
        """φ of the phase bar changed: while dragging only the Re'/Im' preview follows."""
        if live:
            self._update_phi_info()
            self.redraw_preview()
        else:
            self._on_data()

    def redraw_preview(self):
        """Re' and Im' of the antisymmetrised signal at the current φ (Re' on top, Im' below)
        with the saturation lines: Im' step → 0 is the criterion for φ."""
        fig = self.prev.figure
        res = self._res()
        sig = self.cb_sig.currentText()
        pr = hf.signal_pair(res, sig) if res is not None else None
        if pr is None:
            with hh.MPL_LOCK:
                fig.clear()
            self.prev.draw()
            return
        q = next(k for k, v in hh.HALL_QUANT.items() if v == self.cb_q.currentText())
        phi, br = self._phi(), self.cb_branch.currentText()
        show = {n for n, c in (("down", self.chk_dn), ("up", self.chk_up)) if c.isChecked()}
        with hh.MPL_LOCK:
            ax, ax2 = reim_axes(fig)
            txt, unit = plot_branches(res, pr, q, False, phi, show, br, (ax, ax2))
            ax2.set_xlabel("µ0H (T)")
            ax.set_ylabel(f"Re' antisym ({unit})")
            ax2.set_ylabel(f"Im' antisym ({unit})")
            ax.set_title(f"φ = {phi:g}°   " + ",  ".join(txt) + f" {unit}", fontsize=9)
            reim_finish(ax, ax2)
        self.prev.draw()

    def _on_data(self, *_):
        self._update_phi_info()
        self.redraw_preview()
        self._fill_table()
        self.redraw()

    def _phi(self):
        return self.bar.value()

    def _update_phi_info(self):
        """Quadrature check of the chosen φ: high-field slopes of Re' and Im' (V/T)."""
        res = self._res()
        if res is None:
            self.bar.set_info("")
            return
        phi = self._phi()
        if phi and hf.signal_pair(res, self.cb_sig.currentText()) is None:
            self.bar.set_info("⚠ this signal has no Re/Im partner: φ is ignored")
            return
        try:
            sl = hf.pair_slopes(res, self.cb_sig.currentText(), self.cb_branch.currentText(), phi)
        except ValueError:
            sl = None
        if sl is None:
            self.bar.set_info("")
            return
        txt = (f"high-field slope: Re' = {sl[0]:.3e}, Im' = {sl[1]:.3e} V/T "
               f"(Im'/Re' = {100 * sl[1] / sl[0]:+.1f} %)" if sl[0] else "")
        self.bar.set_info(txt)

    def on_auto_phase(self):
        res = self._res()
        if res is None:
            return
        try:
            phi = hf.auto_phase(res, self.cb_sig.currentText(), self.cb_branch.currentText())
        except ValueError as e:
            show_error(self, "Hall fit", e)
            return
        self.tab.log(f"Hall fit {res.path.name}: automatic φ = {phi:.2f}° (high-field slope real; "
                     f"φ + 180° = {phi + 180 if phi <= 0 else phi - 180:.2f}° flips the AHE sign)")
        self.bar.set_value(round(phi, 1))

    def _selected_stage(self, run):
        if not run or not run["stages"]:
            return None
        r = self.table.selected_row()
        return run["stages"][r] if r is not None and r < len(run["stages"]) else run["stages"][-1]

    def _fill_table(self):
        try:
            _, run = self._current(create=False)
        except ValueError:
            run = None
        rows = []
        for i, f in enumerate(run["stages"] if run else [], 1):
            rows.append([i, f.n, hf.format_windows(f.exclude) or "none", f.N, f.rms, f.AIC, f.BIC, f.AICc,
                         f.cond, "; ".join(hf.warnings_for(f))])
        self.table.blockSignals(True)
        self.table.set_rows(rows)
        self.table.blockSignals(False)

    # ------------------------------------------------------------ plot
    def redraw(self):
        fig = self.plot.figure
        try:
            res, run = self._current()
        except ValueError as e:
            res, run = None, None
            self.tab.log(f"Hall fit: {e}")
        old = run is not None and self._outdated(res, self._key(res), run)
        self.lb_old.setText("⚠ Outdated: the measurement was evaluated differently after this fit (thickness, geometry, "
                            "field grid or normal Hall fit). The plot shows the old data; 'Fit next stage' starts "
                            "again with the new ones." if old else "")
        self.lb_old.setVisible(old)
        if run is None:
            with hh.MPL_LOCK:
                fig.clear()
            self.plot.draw()
            return
        try:
            windows = hf.parse_windows(self.ed_win.text())
        except ValueError:
            windows = []
        f = self._selected_stage(run)
        title = f"{res.path.stem}  {hh.short_name(self.cb_sig.currentText())}  {self.cb_branch.currentText()}"
        if self._phi():
            title += f"  (φ = {self._phi():g}°)"
        if f is not None:
            title += f"   stage {run['stages'].index(f) + 1}: {f.n} ch, RMS {f.rms:.3g} {run['unit']}"
        if old:
            title = f"! OUTDATED !  {title}"
        with hh.MPL_LOCK:
            ax = hf.plot_fit(fig, run["H"], run["y"], f, run["unit"], title, run["stages"],
                             windows=windows)
            if not old:
                self._add_other_branch(ax, res)
        self._span = None
        if self.btn_pick.isChecked():
            self._span = SpanSelector(ax, self._on_span, "horizontal", useblit=True, interactive=False,
                                      props=dict(alpha=0.2, facecolor="tab:orange"))
        self.plot.draw()

    def _show_toggled(self, *_):
        self.redraw_preview()
        self.redraw()

    def _add_other_branch(self, ax, res):
        """The sweep that is not being fitted, for comparison (same signal, quantity and φ)."""
        br = self.cb_branch.currentText()
        other = "down" if br == "up" else "up"
        if not (self.chk_dn if other == "down" else self.chk_up).isChecked():
            return
        key = self._key(res)
        try:
            H, y, _u = hf.branch_data(res, key[1], other, key[3], key[4], key[5])
        except ValueError:
            return
        ax.plot(H, y, ".", ms=2, color=BRANCH_COLORS[other], alpha=0.5, label=f"{other} sweep (not fitted)", zorder=1)
        ax.legend(fontsize=8)

    def _on_span(self, lo, hi):
        if abs(hi - lo) <= 0:
            return
        txt = self.ed_win.text().strip()
        new = hf.format_windows([(lo, hi)])
        self.ed_win.setText(f"{txt}; {new}" if txt else new)
        self.redraw()

    # ------------------------------------------------------------ fitting
    def _fit(self, n_list, wait=False):
        """Fit stages with ``n_list`` channels, in the background unless ``wait``."""
        try:
            res, run = self._current()
            if run is None:
                raise ValueError("Run the evaluation first and choose a sweep.")
            windows = hf.parse_windows(self.ed_win.text())
            bounds = hf.parse_bounds(self.ed_bounds.text())
            if self._outdated(res, self._key(res), run):       # never continue stages of the old data
                H, y, unit = hf.branch_data(res, *self._key(res)[1:])
                run = self.runs[self._key(res)] = {"H": H, "y": y, "unit": unit, "stages": []}
                self.tab.log(f"Hall fit {res.path.name}: outdated stages removed, fit starts with the new evaluation.")
        except ValueError as e:
            show_error(self, "Hall fit", e)
            return
        H, y = run["H"], run["y"]
        starts, seed, tight = self.sp_starts.value(), self.sp_seed.value(), self.sp_tight.value()
        key, before = self._key(res), list(run["stages"])

        def fit_stages():
            out, prev = [], before[-1].p if before else None
            for n in n_list:
                try:
                    f = hf.fit_branch(H, y, hf.make_mask(H, windows), n, starts, seed, p_init=prev,
                                      tight=tight if prev is not None else 0.0, bounds=bounds)
                except ValueError as e:
                    return out, e
                f.exclude = list(windows)
                out.append(f)
                prev = f.p
            return out, None

        def done(result):
            # data or φ changed, stages reset: the fit belongs to something that is gone
            cur_res, cur = self._current(create=False)
            if cur is None or cur_res is not res or self._key(res) != key or not np.array_equal(cur["y"], y, equal_nan=True) \
                    or [id(s) for s in cur["stages"]] != [id(s) for s in before]:
                self.tab.log("Hall fit discarded: sweep, signal or φ was changed meanwhile.")
                return
            self._stages_done(res, cur, *result)

        if wait:
            done(fit_stages())
        else:
            run_async(self, fit_stages, done, buttons=self._fit_buttons)

    def _stages_done(self, res, run, stages, error):
        for f in stages:
            run["stages"].append(f)
            self._log_stage(res, run, f)
        if error is not None:
            show_error(self, "Hall fit", error)
        if not hf.comparable(run["stages"]):
            self.tab.log("  NOTE: stages use different fit ranges → AIC/BIC/RMS not comparable between them.")
        self._fill_table()
        self.table.clearSelection()
        self.redraw()
        self.tab.refresh_marks()

    def on_errors(self, wait=False):
        """Errors of the selected stage (default: the last one) from repeated fits, in the background."""
        try:
            res, run = self._current(create=False)
            f = self._selected_stage(run)
            if f is None:
                raise ValueError("Fit at least one stage first.")
        except ValueError as e:
            show_error(self, "Hall fit", e)
            return
        H, y = run["H"], run["y"]
        self.tab.log(f"Hall fit {res.path.name}: robust errors of the {f.n}-channel stage …")

        def robust_errors():
            return hf.robust_errors(H, y, f)

        def done(result):
            if not any(f is s for r in self.runs.values() for s in r["stages"]):
                self.tab.log("Robust errors discarded: the fit was reset meanwhile.")
                return
            f.boot, f.band = result
            self._log_errors(res, run, f)
            self._fill_table()
            self.redraw()

        if wait:
            done(robust_errors())
        else:
            run_async(self, robust_errors, done, buttons=[self.b_boot], busy_cursor=False)

    def _log_errors(self, res, run, f):
        u, b = run["unit"], f.boot
        self.tab.log(f"Hall fit {res.path.name}, {f.n} ch, robust errors: {b.method()}")
        units = [f"{u}/T"] + [x for _ in range(f.n) for x in (u, "T", "T")] + \
            [u if k == "THE_max" else "T" for k in b.names[f.k:]]
        for i, (nm, un) in enumerate(zip(b.names, units)):
            cov = f" (covariance ± {f.err[i]:.1e})" if i < f.k else ""
            self.tab.log(f"  {nm} = {b.values[i]:.4e} ± {b.err[i]:.1e} {un}, 68 %: {b.lo[i]:.4e} … {b.hi[i]:.4e}{cov}")
        if not f.exclude:
            self.tab.log("  No THE errors: they need an excluded window (else the hump is part of the fitted data).")
        for w in b.warnings():
            self.tab.log(f"  WARNING: {w}")

    def _log_stage(self, res, run, f):
        u = run["unit"]
        i = len(run["stages"])
        phi = f", φ = {self._phi():g}°" if self._phi() else ""
        self.tab.log(f"Hall fit {res.path.name} ({hh.short_name(self.cb_sig.currentText())}{phi}, "
                     f"{self.cb_branch.currentText()}) stage {i}: {f.n} ch, excluded "
                     f"{hf.format_windows(f.exclude) or 'none'}, N = {f.N}: RMS = {f.rms:.3e} {u}, "
                     f"AIC = {f.AIC:.1f}, BIC = {f.BIC:.1f}")
        self.tab.log(f"  R0 = {f.p[0]:.4e} ± {f.err[0]:.1e} {u}/T")
        for c in range(f.n):
            q, e = f.p[1 + 3 * c: 4 + 3 * c], f.err[1 + 3 * c: 4 + 3 * c]
            self.tab.log(f"  ch{c + 1}: A = {q[0]:.4e} ± {e[0]:.1e} {u}, Hc = {q[1]:.4f} ± {e[1]:.1e} T, "
                         f"w = {q[2]:.4f} ± {e[2]:.1e} T")
        for w in hf.warnings_for(f):
            self.tab.log(f"  WARNING: {w}")

    def on_stage(self):
        self._fit([self.sp_n.value()])

    def on_sequence(self):
        self._fit([1, 2, 3])

    def on_reset(self):
        try:
            _, run = self._current(create=False)
        except ValueError:
            run = None
        if run:
            run["stages"].clear()
        self._fill_table()
        self.redraw()
        self.tab.refresh_marks()

    def on_save(self):
        try:
            res, run = self._current()
            if run is None or not run["stages"]:
                raise ValueError("Fit at least one stage first.")
            sel = self.table.selected_row()
            paths = hf.export_fits(res, self.cb_sig.currentText(), self.cb_branch.currentText(), run["H"],
                                   run["y"], run["unit"], run["stages"], sel, self.tab.sp_dpi.value(),
                                   nhe=self.cb_nhe.currentIndex() == 1, phi_deg=self._phi(),
                                   outdated=self._outdated(res, self._key(res), run))
        except (ValueError, OSError) as e:
            show_error(self, "Hall fit", e)
            return
        for p in paths:
            self.tab.log(f"  ✓ saved: {p.parent.name}/{p.name}")

    # ------------------------------------------------------------ database
    def db_results(self, res) -> list:
        """Parameters of the last stage of every Hall fit of this sweep."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path != str(res.path) or not run["stages"]:
                continue
            f = run["stages"][-1]
            u = run["unit"]
            first = len(out)
            label = self._name((path, col, branch, q, nhe, phi))
            units = [f"{u}/T"] + [x for _ in range(f.n) for x in (u, "T", "T")]
            for nm, v, e, un in zip(hf.param_names(f.n), f.p, f.best_err, units):
                out.append(Result(nm, float(v), float(e) if np.isfinite(e) else None, un, label))
            out.append(Result("excluded", hf.format_windows(f.exclude) or "none", None, "T", label))
            if phi:
                out.append(Result("phase rotation phi", float(phi), None, "deg", label))
            out.append(Result("RMS", f.rms, None, u, label))
            out.append(Result("BIC", f.BIC, None, "", label))
            # topological Hall hump of the residual: amplitude and its field range (phase diagram)
            units = {"THE_max": u, "H_THE_peak": "T", "H_THE_onset": "T", "H_THE_end": "T"}
            for k, v in hf.the_features(run["H"], run["y"], f).items():
                e = f.boot.get(k) if f.boot is not None else None
                out.append(Result(k, v, e[0] if e else None, units[k], label))
            if self._outdated(res, (path, col, branch, q, nhe, phi), run):
                for r in out[first:]:          # own keys: no table, plot or lab book takes them for valid values
                    r.key = OUTDATED + r.key
        return out

    def db_curves(self, res) -> list:
        """Data, fit and residual ρxy^unc (THE) of the last stage of every Hall fit of this sweep:
        the curves can be shown again in the Database tab / comparison without refitting."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path != str(res.path) or not run["stages"]:
                continue
            f, u, H, y = run["stages"][-1], run["unit"], run["H"], run["y"]
            nm = self._name((path, col, branch, q, nhe, phi))
            fit = hf.model(f.p, H, f.n)
            if self._outdated(res, (path, col, branch, q, nhe, phi), run):      # shown, but never as THE or main curve
                nm = OUTDATED + nm
                old = [step("outdated", note="evaluated differently after this fit")]
                out += [Curve(f"{nm} data", H, y, "µ0H (T)", f"ρxy antisym ({u})", single=True, steps=old),
                        Curve(f"{nm} fit ({f.n} ch)", H, fit, "µ0H (T)", f"fit ({u})", single=True, fit_of=f"{nm} data"),
                        Curve(f"{nm} residual", H, y - fit, "µ0H (T)", f"ρxy^unc ({u})", single=True, steps=old)]
                continue
            how = self.tab._sweep_steps(res, "antisym")
            if u == "µΩ cm" and res.unit != u:          # the fit converts itself, the loop is in volt
                how.insert(-1, step("resistivity", geometry=res.geometry, factor=res.rho_factor))
            if phi:
                how.append(step("phase rotation", phi_deg=float(phi)))
            if nhe and col in res.hall:
                how.append(self.tab._hall_step(res, col, phi))
            data = f"{nm} data"
            out.append(Curve(data, H, y, "µ0H (T)", f"ρxy antisym ({u})", single=True, kind="Hall signal",
                             part=f"{hh.short_name(col)} {branch}", main=not any(c.main for c in out), steps=how))
            out.append(Curve(f"{nm} fit ({f.n} ch)", H, fit, "µ0H (T)", f"fit ({u})", single=True, fit_of=data))
            out.append(Curve(f"{nm} THE residual", H, y - fit, "µ0H (T)", f"ρxy^unc ({u})", single=True,
                             kind="THE residual", part=f"{hh.short_name(col)} {branch}",
                             steps=how + [step("Hall fit subtracted", channels=f.n,
                                               excluded_T=hf.format_windows(f.exclude) or None)]))
        return out

    def the_curve(self, res):
        """(B in Oe, branch, residual, unit) of the latest Hall fit of each branch made with the φ the
        measurement has now; None if there is none."""
        last = {}
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path != str(res.path) or not run["stages"]:
                continue
            if abs(phi - float((res.hall_phi or {}).get(hh.pair_key(col), 0.0))) > 1e-6 or \
                    self._outdated(res, (path, col, branch, q, nhe, phi), run):
                continue
            f, H, y = run["stages"][-1], run["H"], run["y"]
            last[branch] = (H, y - hf.model(f.p, H, f.n), run["unit"])
        return the_tuple(last)

    def db_steps(self, res) -> list:
        """The Hall fits of this sweep as evaluation steps (last stage of each)."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path == str(res.path) and run["stages"]:
                f = run["stages"][-1]
                out.append(step("Hall fit", signal=hh.short_name(col), branch=branch, channels=f.n,
                                stages=len(run["stages"]), excluded_T=hf.format_windows(f.exclude) or None,
                                errors=f.boot.method() if f.boot is not None else None,
                                outdated=self._outdated(res, (path, col, branch, q, nhe, phi), run) or None))
        return out

    def state(self, res) -> list:
        """Fit stages of this sweep for the database (reopened with :meth:`restore`)."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path == str(res.path) and run["stages"]:
                out.append({"signal": col, "branch": branch, "quantity": q, "nhe": nhe, "phi": phi,
                            "bounds": self.ed_bounds.text(),
                            "stages": [hf.stage_state(f) for f in run["stages"]],
                            **({"outdated": True} if self._outdated(res, (path, col, branch, q, nhe, phi), run)
                               else {})})
        return out

    def restore(self, res, states: list) -> int:
        """Rebuild the stored fit stages of one evaluated sweep (after 'Open' from the database).
        Returns the number of rebuilt stages."""
        n = 0
        for st in states or []:
            if st.get("outdated"):
                self.tab.log(f"Hall fit: a fit of {res.path.name} was outdated when it was saved: not restored, "
                             "fit again.")
                continue
            try:
                H, y, unit = hf.branch_data(res, st["signal"], st["branch"], st["quantity"], bool(st.get("nhe")),
                                            float(st.get("phi") or 0.0))
                bounds = hf.parse_bounds(st.get("bounds") or "")
                stages = [hf.rebuild_stage(H, y, x, bounds) for x in st.get("stages") or []]
            except (ValueError, KeyError, TypeError) as e:
                self.tab.log(f"Hall fit: stored fit of {res.path.name} could not be rebuilt: {e}")
                continue
            self.runs[(str(res.path), st["signal"], st["branch"], st["quantity"], bool(st.get("nhe")),
                       round(float(st.get("phi") or 0.0), 3))] = {
                "H": H, "y": y, "unit": unit, "stages": stages}
            n += len(stages)
            if stages:
                self.ed_win.setText(hf.format_windows(stages[-1].exclude))
                self.ed_bounds.setText(st.get("bounds") or "")
                self.sp_n.setValue(stages[-1].n)
                self.cb_sweep.setCurrentText(res.label)
                self.cb_sig.setCurrentText(st["signal"])
                self.cb_branch.setCurrentText(st["branch"])
                self.cb_nhe.setCurrentIndex(1 if st.get("nhe") else 0)
                self.bar.set_value(float(st.get("phi") or 0.0))
                self.cb_q.setCurrentText(hh.HALL_QUANT.get(st["quantity"], self.cb_q.currentText()))
        if n:
            self._on_data()
        return n
