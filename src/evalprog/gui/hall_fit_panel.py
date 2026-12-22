"""Sub-tab 'Hall fit (AHE/THE)' of the R(H) / Harmonics tab: multi-channel tanh fit of one
branch of the antisymmetrised Hall loop, excluded window, sequential stages, residual
ρxy^unc (core: :mod:`evalprog.core.hall_fit`).

Self-contained: the tab creates ``HallFitPanel(tab)``, adds it as a sub-tab, calls
:meth:`refresh` from ``refresh_lists`` and asks :meth:`db_results` in ``db_record``.
Data come from the evaluated sweeps of the tab (``tab.sweeps``), i.e. evalprog's own
reading, up/down separation, field grid and antisymmetrisation.
"""

from __future__ import annotations

import numpy as np
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QLabel, QLineEdit, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget)

from evalprog.core import hall_fit as hf
from evalprog.core import harmonics as hh
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Result

from .widgets import PlotWidget, ResultsTable, combo, hbox, info_label, ispin, show_error, spin

TABLE_COLS = ["stage", "n ch", "excluded [T]", "N", "RMS", "AIC", "BIC", "AICc", "cond", "warnings"]


class HallFitPanel(QWidget):
    NHE_MODES = ["with normal Hall (R0·H fitted)", "normal Hall subtracted (Hall tab)"]

    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.runs: dict[tuple, dict] = {}     # (path, col, branch, quantity) -> {H, y, unit, stages}
        self._span = None
        self._build()

    # ------------------------------------------------------------ UI
    def _build(self):
        self.cb_sweep = combo([])
        self.cb_sig = combo([c for c in hh.VOLTAGE_COLS if c not in hh.MAG_COLS], hh.ROT_R)
        self.cb_sig.setToolTip("'In-phase (R)': lock-in program files, voltage in the phase of the current (R = Re(V/I)); "
                               "Re/Im are the raw lock-in components.")
        self.cb_branch = combo(["up", "down"])
        self.cb_q = combo(hh.HALL_QUANT.values(), hh.HALL_QUANT["rho"])
        self.cb_nhe = combo(self.NHE_MODES, self.NHE_MODES[0])
        self.cb_nhe.setToolTip("Antisymmetrised signal as it is (R0·H is fitted), or with the normal Hall "
                               "effect of the 'Hall' sub-tab already subtracted (R0 then stays ≈ 0).")
        for w in (self.cb_branch, self.cb_q, self.cb_nhe):
            w.currentIndexChanged.connect(self._on_data)
        self.cb_sig.currentIndexChanged.connect(self._on_signal)
        self.cb_sweep.currentIndexChanged.connect(self._on_sweep)

        self.sp_phi = spin(0.0, -180, 180, 1, 1.0, " °")
        self.sp_phi.setKeyboardTracking(False)
        self.sp_phi.setToolTip("Rotate the complex signal before fitting: Z' = Z·e^(−iφ), i.e. Re' = Re·cosφ + Im·sinφ, "
                               "Im' = Im·cosφ − Re·sinφ (the signal chosen above is Re' or Im'). Needs a Re/Im or "
                               "in-phase/quadrature signal. 0 = no rotation. φ and φ+180° differ by the sign of the AHE.")
        self.sp_phi.valueChanged.connect(self._phi_changed)
        self.sl_phi = QSlider(Qt.Horizontal)
        self.sl_phi.setRange(-1800, 1800)       # 0.1° steps
        self.sl_phi.setMinimumWidth(320)
        self.sl_phi.setToolTip("Drag: only the Re'/Im' preview is redrawn live; the fit plot follows on release.")
        self.sl_phi.valueChanged.connect(self._slider_moved)
        self.sl_phi.sliderReleased.connect(self._on_data)
        self.prev = PlotWidget()
        b_auto = QPushButton("Auto φ")
        b_auto.setToolTip("φ at which the linear high-field slope (|µ0H| ≥ 60 % of max, free offset) of the "
                          "up/down branch is purely real. An assumption: an inductive part of the slope is "
                          "then counted as phase. Check the quadrature slope shown on the right.")
        b_auto.clicked.connect(self.on_auto_phase)
        b_flip = QPushButton("+180°")
        b_flip.setToolTip("Turn φ by 180° (flips the sign of the whole signal, incl. the AHE).")
        b_flip.clicked.connect(self.on_flip_phase)
        b_zero = QPushButton("φ = 0")
        b_zero.clicked.connect(lambda: self.sp_phi.setValue(0.0))
        self.lb_phi = QLabel("")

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
        b_reset = QPushButton("Reset stages")
        b_reset.clicked.connect(self.on_reset)
        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)

        self.plot = PlotWidget()
        self.table = ResultsTable(TABLE_COLS)
        self.table.itemSelectionChanged.connect(self.redraw)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.prev)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([260, 400, 120])

        v = QVBoxLayout(self)
        v.addWidget(hbox("Sweep", self.cb_sweep, "Signal", self.cb_sig, "Branch", self.cb_branch,
                         "Quantity", self.cb_q, "Data", self.cb_nhe))
        v.addWidget(hbox("Phase φ", self.sp_phi, self.sl_phi, b_auto, b_flip, b_zero, self.lb_phi))
        v.addWidget(hbox("Channels", self.sp_n, "Excluded", self.ed_win, self.btn_pick, b_clrwin))
        v.addWidget(hbox("tight", self.sp_tight, "Bounds", self.ed_bounds, "Starts", self.sp_starts,
                         "Seed", self.sp_seed))
        v.addWidget(hbox(b_stage, b_seq, b_reset, b_save))
        v.addWidget(info_label(
            "y = R₀·H + Σ Aᵢ·tanh((H − Hcᵢ)/wᵢ) on one branch of the antisymmetrised signal "
            "(evalprog: anti_up(B) = [S_up(B) − S_down(−B)]/2). Residual ρxy^unc = data − fit over the whole "
            "range (inside excluded windows: deviation from the extrapolated tanh model). "
            "2-3 channels are strongly correlated; without a window, sign-reversed or extra channels can "
            "reproduce a THE hump. AIC/BIC: lower = better, only comparable at equal N."))
        v.addWidget(split, 1)

    # ------------------------------------------------------------ state
    def refresh(self):
        sw = self.tab._sorted_sweeps()
        # Hall (xy) evaluations first: after 'Run' the fit starts on the Hall data, not on a
        # longitudinal (MR) lock-in of the same file
        sw = [r for r in sw if str(r.geometry).lower() == "xy"] + [r for r in sw if str(r.geometry).lower() != "xy"]
        labels = [r.label for r in sw]
        t = self.cb_sweep.currentText()
        self.cb_sweep.blockSignals(True)
        self.cb_sweep.clear()
        self.cb_sweep.addItems(labels)
        if t in labels:
            self.cb_sweep.setCurrentText(t)
        self.cb_sweep.blockSignals(False)
        self._load_sweep_phi()
        keys = {str(r.path) for r in self.tab.sweeps.values()}
        for k in [k for k in self.runs if k[0] not in keys]:
            del self.runs[k]
        self._on_data()

    def _res(self):
        return self.tab._sweep_by_label(self.cb_sweep.currentText())

    def _key(self, res):
        return (str(res.path), self.cb_sig.currentText(), self.cb_branch.currentText(),
                next(k for k, v in hh.HALL_QUANT.items() if v == self.cb_q.currentText()),
                self.cb_nhe.currentIndex() == 1, round(self.sp_phi.value(), 3))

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
        if run is None and create:
            H, y, unit = hf.branch_data(res, key[1], key[2], key[3], key[4], key[5])
            if res.geometry != "xy":
                self.tab.log(f"Hall fit: note: {res.path.name} was evaluated with longitudinal geometry "
                             f"(evaluate as Hall for ρxy).")
            run = self.runs[key] = {"H": H, "y": y, "unit": unit, "stages": []}
        return res, run

    def _load_sweep_phi(self):
        """Show the φ stored for the selected sweep (every sweep keeps its own; used by the comparison)."""
        res = self._res()
        phi = float((res.hall_phi or {}).get(hh.pair_key(self.cb_sig.currentText()), 0.0)) if res is not None else 0.0
        self.sp_phi.blockSignals(True)
        self.sp_phi.setValue(phi)
        self.sp_phi.blockSignals(False)
        self.sl_phi.blockSignals(True)
        self.sl_phi.setValue(int(round(phi * 10)))
        self.sl_phi.blockSignals(False)

    def _on_sweep(self, *_):
        self._load_sweep_phi()
        self._on_data()

    def _on_signal(self, *_):
        self._load_sweep_phi()       # φ is stored per harmonic
        self._on_data()

    def _store_phi(self):
        res = self._res()
        k = hh.pair_key(self.cb_sig.currentText())
        if res is not None and k:
            res.hall_phi[k] = float(self.sp_phi.value())

    def _phi_changed(self, *_):
        self._store_phi()
        self.sl_phi.blockSignals(True)
        self.sl_phi.setValue(int(round(self.sp_phi.value() * 10)))
        self.sl_phi.blockSignals(False)
        self._on_data()

    def _slider_moved(self, v):
        self.sp_phi.blockSignals(True)
        self.sp_phi.setValue(v / 10.0)
        self.sp_phi.blockSignals(False)
        self._store_phi()
        if self.sl_phi.isSliderDown():
            self._update_phi_info()
            self.redraw_preview()            # live: no fit-plot redraw, no fit
        else:
            self._on_data()                  # keyboard / wheel step

    def redraw_preview(self):
        """Re' and Im' of the antisymmetrised signal at the current φ (both on one axis) with the
        saturation lines: Im' step → 0 is the criterion for φ."""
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
        try:
            d = [hf.branch_data(res, c, br, q, False, phi) for c in pr]
        except ValueError:
            return
        txt = []
        with hh.MPL_LOCK:
            fig.clear()
            ax = fig.subplots(1, 1)
            for (H, y, unit), c, col, nm in zip(d, pr, ("C0", "C3"), ("Re'", "Im'")):
                ax.plot(H, y, ".", ms=2.5, color=col, label=nm)
                st = hf.sat_step(H, y)
                if st is not None:
                    A, (ap, bp, am, bm) = st
                    lim = 0.6 * np.nanmax(np.abs(H))
                    hp, hm = np.linspace(lim, np.nanmax(H), 2), np.linspace(np.nanmin(H), -lim, 2)
                    ax.plot(hp, ap * hp + bp, "-", color=col, lw=0.8)
                    ax.plot(hm, am * hm + bm, "-", color=col, lw=0.8)
                    txt.append(f"{nm} step {A:.4g}")
            ax.axhline(0, color="0.7", lw=0.6)
            ax.set_xlabel("µ0H (T)")
            ax.set_ylabel(f"antisym ({d[0][2]})")
            ax.set_title(f"φ = {phi:g}°   " + ",  ".join(txt) + f" {d[0][2]}", fontsize=9)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
        self.prev.draw()

    def _on_data(self, *_):
        self._update_phi_info()
        self.redraw_preview()
        self._fill_table()
        self.redraw()

    def _phi(self):
        return round(self.sp_phi.value(), 3)

    def _update_phi_info(self):
        """Quadrature check of the chosen φ: high-field slopes of Re' and Im' (V/T)."""
        res = self._res()
        if res is None:
            self.lb_phi.setText("")
            return
        phi = self._phi()
        if phi and hf.signal_pair(res, self.cb_sig.currentText()) is None:
            self.lb_phi.setText("⚠ this signal has no Re/Im partner: φ is ignored")
            return
        try:
            sl = hf.pair_slopes(res, self.cb_sig.currentText(), self.cb_branch.currentText(), phi)
        except ValueError:
            sl = None
        if sl is None:
            self.lb_phi.setText("")
            return
        txt = (f"high-field slope: Re' = {sl[0]:.3e}, Im' = {sl[1]:.3e} V/T "
               f"(Im'/Re' = {100 * sl[1] / sl[0]:+.1f} %)" if sl[0] else "")
        ind = (getattr(res, "induction", None) or {}).get("phi")
        if ind is not None:      # same sign convention (Z·e^(−iφ)): show, do not adopt silently
            txt += f"   |   Inductance tab: φ = {ind:g}° (Δ = {phi - ind:+.1f}°)"
        self.lb_phi.setText(txt)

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
        self.sp_phi.setValue(round(phi, 1))

    def on_flip_phase(self):
        p = self.sp_phi.value() + 180.0
        self.sp_phi.setValue(p - 360.0 if p > 180 else p)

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
        with hh.MPL_LOCK:
            ax = hf.plot_fit(fig, run["H"], run["y"], f, run["unit"], title, run["stages"],
                             windows=windows)
        self._span = None
        if self.btn_pick.isChecked():
            self._span = SpanSelector(ax, self._on_span, "horizontal", useblit=True, interactive=False,
                                      props=dict(alpha=0.2, facecolor="tab:orange"))
        self.plot.draw()

    def _on_span(self, lo, hi):
        if abs(hi - lo) <= 0:
            return
        txt = self.ed_win.text().strip()
        new = hf.format_windows([(lo, hi)])
        self.ed_win.setText(f"{txt}; {new}" if txt else new)
        self.redraw()

    # ------------------------------------------------------------ fitting
    def _fit(self, n_list):
        try:
            res, run = self._current()
            if run is None:
                raise ValueError("Run the evaluation first and choose a sweep.")
            windows = hf.parse_windows(self.ed_win.text())
            bounds = hf.parse_bounds(self.ed_bounds.text())
        except ValueError as e:
            show_error(self, "Hall fit", e)
            return
        H, y = run["H"], run["y"]
        for n in n_list:
            prev = run["stages"][-1].p if run["stages"] else None
            try:
                f = hf.fit_branch(H, y, hf.make_mask(H, windows), n, self.sp_starts.value(),
                                  self.sp_seed.value(), p_init=prev,
                                  tight=self.sp_tight.value() if prev is not None else 0.0, bounds=bounds)
            except ValueError as e:
                show_error(self, "Hall fit", e)
                break
            f.exclude = list(windows)
            run["stages"].append(f)
            self._log_stage(res, run, f)
        if not hf.comparable(run["stages"]):
            self.tab.log("  NOTE: stages use different fit ranges → AIC/BIC/RMS not comparable between them.")
        self._fill_table()
        self.table.clearSelection()
        self.redraw()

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

    def on_save(self):
        try:
            res, run = self._current()
            if run is None or not run["stages"]:
                raise ValueError("Fit at least one stage first.")
            sel = self.table.selected_row()
            paths = hf.export_fits(res, self.cb_sig.currentText(), self.cb_branch.currentText(), run["H"],
                                   run["y"], run["unit"], run["stages"], sel, self.tab.sp_dpi.value(),
                                   nhe=self.cb_nhe.currentIndex() == 1, phi_deg=self._phi())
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
            label = f"Hall fit {hh.short_name(col)} {branch}" + (" noNHE" if nhe else "") + (f" phi{phi:g}" if phi else "")
            units = [f"{u}/T"] + [x for _ in range(f.n) for x in (u, "T", "T")]
            for nm, v, e, un in zip(hf.param_names(f.n), f.p, f.err, units):
                out.append(Result(nm, float(v), float(e) if np.isfinite(e) else None, un, label))
            out.append(Result("excluded", hf.format_windows(f.exclude) or "none", None, "T", label))
            if phi:
                out.append(Result("phase rotation phi", float(phi), None, "deg", label))
            out.append(Result("RMS", f.rms, None, u, label))
            out.append(Result("BIC", f.BIC, None, "", label))
            # topological Hall hump of the residual: amplitude and its field range (phase diagram)
            units = {"THE_max": u, "H_THE_peak": "T", "H_THE_onset": "T", "H_THE_end": "T"}
            for k, v in hf.the_features(run["H"], run["y"], f).items():
                out.append(Result(k, v, None, units[k], label))
        return out

    def db_curves(self, res) -> list:
        """Data, fit and residual ρxy^unc (THE) of the last stage of every Hall fit of this sweep:
        the curves can be shown again in the Database tab / comparison without refitting."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path != str(res.path) or not run["stages"]:
                continue
            f, u, H, y = run["stages"][-1], run["unit"], run["H"], run["y"]
            nm = f"Hall fit {hh.short_name(col)} {branch}" + (" noNHE" if nhe else "") + (f" phi{phi:g}" if phi else "")
            fit = hf.model(f.p, H, f.n)
            how = self.tab._sweep_steps(res, "antisym")
            if u == "µΩ cm" and res.unit != u:          # the fit converts itself, the loop is in volt
                how.insert(-1, step("resistivity", geometry=res.geometry, factor=res.rho_factor))
            if nhe:
                how.append(self.tab._hall_step(res, col))
            if phi:
                how.append(step("phase rotation", phi_deg=float(phi)))
            data = f"{nm} data"
            out.append(Curve(data, H, y, "µ0H (T)", f"ρxy antisym ({u})", single=True, kind="Hall signal",
                             part=f"{hh.short_name(col)} {branch}", main=not out, steps=how))
            out.append(Curve(f"{nm} fit ({f.n} ch)", H, fit, "µ0H (T)", f"fit ({u})", single=True, fit_of=data))
            out.append(Curve(f"{nm} THE residual", H, y - fit, "µ0H (T)", f"ρxy^unc ({u})", single=True,
                             kind="THE residual", part=f"{hh.short_name(col)} {branch}",
                             steps=how + [step("Hall fit subtracted", channels=f.n,
                                               excluded_T=hf.format_windows(f.exclude) or None)]))
        return out

    def db_steps(self, res) -> list:
        """The Hall fits of this sweep as evaluation steps (last stage of each)."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path == str(res.path) and run["stages"]:
                f = run["stages"][-1]
                out.append(step("Hall fit", signal=hh.short_name(col), branch=branch, channels=f.n,
                                stages=len(run["stages"]), excluded_T=hf.format_windows(f.exclude) or None))
        return out

    def state(self, res) -> list:
        """Fit stages of this sweep for the database (reopened with :meth:`restore`)."""
        out = []
        for (path, col, branch, q, nhe, phi), run in self.runs.items():
            if path == str(res.path) and run["stages"]:
                out.append({"signal": col, "branch": branch, "quantity": q, "nhe": nhe, "phi": phi,
                            "bounds": self.ed_bounds.text(),
                            "stages": [hf.stage_state(f) for f in run["stages"]]})
        return out

    def restore(self, res, states: list) -> int:
        """Rebuild the stored fit stages of one evaluated sweep (after 'Open' from the database).
        Returns the number of rebuilt stages."""
        n = 0
        for st in states or []:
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
                self.sp_phi.setValue(float(st.get("phi") or 0.0))
                self.cb_q.setCurrentText(hh.HALL_QUANT.get(st["quantity"], self.cb_q.currentText()))
        if n:
            self._on_data()
        return n
