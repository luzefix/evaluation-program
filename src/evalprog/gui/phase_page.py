"""Step 'Phase' (R(H) and Induction): rotate the complex lock-in signal, Z' = Z·e^(−iφ).

One φ per measurement and harmonic (``FileResult.hall_phi``), so the longitudinal and the Hall
measurement of a sample each get their own.  Two criteria for choosing φ:

* **Hall** (``xy`` sweeps): the linear high-field slope of the antisymmetrised signal is purely
  real, i.e. Im' has no ordinary-Hall slope.
* **MR / inductance** (longitudinal sweeps): capacitive coupling is strong, so Im Z of the
  symmetrised signal is made zero only in a window |µ0H| < H₀ around zero field (where the
  butterfly pattern of the MR sits).  The inductance is then ΔL relative to zero field.

The slider moves φ live (Re' and Im' are redrawn); ``Apply`` stores the step in the analysed
file of the measurement.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QSlider, QCheckBox, QLabel, QPushButton, QVBoxLayout, QWidget

from evalprog.core import hall_fit as hf
from evalprog.core import harmonics as hh

from .phase_bar import PhaseBar
from .reim_plot import plot_branches, reim_axes, reim_finish
from .widgets import PlotWidget, combo, hbox, show_error, spin

CRITERIA = ["Hall: high-field slope real", "MR: Im Z = 0 around zero field"]


class PhasePage(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.auto_hook = None
        self.bar = PhaseBar(self)
        self.cb_sweep, self.cb_sig = self.bar.cb_sweep, self.bar.cb_sig
        self.cb_crit = combo(CRITERIA)
        self.cb_crit.setToolTip("How 'Auto φ' chooses φ and what is shown. Hall: the ordinary-Hall slope at high field "
                                "is real. MR: Im Z of the symmetrised signal is zero around zero field.")
        self.sp_h0 = spin(0.5, 0.01, 100, 2, 0.1, " T")
        self.sp_h0.setToolTip("Window |µ0H| < H₀ around zero field in which Im Z should vanish (MR criterion)")
        self.sp_cut = spin(100.0, 0.5, 100, 2, 0.05, " T")
        self.sl_cut = QSlider(Qt.Horizontal)
        for w in (self.sp_cut, self.sl_cut):
            w.setToolTip("Field range used: points with a larger |µ0H| are left out (e.g. outliers or a drift of the "
                         "lock-in at high field). Symmetric in ±H; applies to all later steps of this measurement. "
                         "All the way to the right = all points.")
        self.cb_branch = combo(["up", "down"])
        self.chk_dn, self.chk_up = QCheckBox("down"), QCheckBox("up")
        for c in (self.chk_dn, self.chk_up):
            c.setChecked(True)
            c.setToolTip("Show this sweep in the Hall plot")
        self.cb_branch.setToolTip("Branch used for the Hall criterion")
        self.btn_apply = QPushButton("Apply phase")
        self.btn_apply.setToolTip("Store this φ in the analysed file of the measurement. Only then it is "
                                  "listed under 'Analyzed files' and used by the next steps.")
        self.btn_apply.clicked.connect(self.on_apply)
        self.lb_state = QLabel("")
        self.plot = PlotWidget()
        v = QVBoxLayout(self)
        v.addWidget(self.bar)
        v.addWidget(hbox("Criterion", self.cb_crit, "H₀", self.sp_h0, "Show", self.chk_dn, self.chk_up, "Branch for Auto φ / step", self.cb_branch,
                         self.btn_apply, self.lb_state))
        cut = QHBoxLayout()
        cut.addWidget(QLabel("Field range used  |µ0H| ≤"))
        cut.addWidget(self.sl_cut, 1)
        cut.addWidget(self.sp_cut)
        v.addLayout(cut)
        v.addWidget(self.plot, 1)
        self.bar.btn_auto.clicked.connect(self.on_auto)
        self.bar.changed.connect(self._on_phi)
        self.cb_sweep.currentIndexChanged.connect(lambda *_: self._on_target(True))
        self.cb_sig.currentIndexChanged.connect(lambda *_: self._on_target(False))
        for w in (self.cb_crit, self.cb_branch):
            w.currentIndexChanged.connect(self.redraw)
        self.sp_h0.valueChanged.connect(self.redraw)
        self.sp_cut.valueChanged.connect(self._on_cut)
        self.sl_cut.valueChanged.connect(lambda i: self.sp_cut.setValue(i / 100))
        for c in (self.chk_dn, self.chk_up):
            c.toggled.connect(self.redraw)

    # ------------------------------------------------------------ selection
    def res(self):
        return self.tab._sweep_by_label(self.cb_sweep.currentText())

    def _key(self):
        return hh.pair_key(self.cb_sig.currentText())

    def _is_mr(self) -> bool:
        return self.cb_crit.currentIndex() == 1

    def _show_phi(self):
        res, key = self.res(), self._key()
        self.bar.set_value(float((res.hall_phi or {}).get(key, 0.0)) if res is not None and key else 0.0, emit=False)
        hmax = self._field_max(res)
        for w in (self.sp_cut, self.sl_cut):
            w.blockSignals(True)
        value = float((res.h_max_T if res is not None else None) or hmax)
        self.sp_cut.setRange(min(0.5, hmax), hmax)
        self.sp_cut.setValue(value)
        self.sl_cut.setRange(round(min(0.5, hmax) * 100), round(hmax * 100))
        self.sl_cut.setValue(round(value * 100))
        for w in (self.sp_cut, self.sl_cut):
            w.blockSignals(False)

    def _on_target(self, sweep_changed: bool):
        res = self.res()
        if sweep_changed and res is not None:
            self.cb_crit.blockSignals(True)
            self.cb_crit.setCurrentIndex(0 if str(res.geometry).lower() == "xy" else 1)
            self.cb_crit.blockSignals(False)
            if f"{self.cb_sig.currentText()}_sym" not in res.vloop.columns and hh.RE1 in res.vloop.columns.str.replace("_sym", "").str.replace("_antisym", ""):
                self.cb_sig.blockSignals(True)         # no in-phase signal in this file (not from the lock-in program)
                self.cb_sig.setCurrentText(hh.RE1)
                self.cb_sig.blockSignals(False)
        self._show_phi()
        self.redraw()

    def _on_phi(self, phi: float, live: bool):
        res, key = self.res(), self._key()
        if res is not None and key:
            res.hall_phi[key] = float(phi)
        self.redraw()

    @staticmethod
    def _field_max(res) -> float:
        """Largest |µ0H| of the measurement (all points), rounded up to 0.01 T."""
        if res is None:
            return 100.0
        d = res.vloop_full if res.vloop_full is not None else res.vloop
        return float(np.ceil(d[hh.FIELD_COL].abs().max() / hh.OE_PER_T * 100) / 100)

    def _on_cut(self, h):
        res = self.res()
        if res is None:
            return
        self.sl_cut.blockSignals(True)
        self.sl_cut.setValue(round(h * 100))
        self.sl_cut.blockSignals(False)
        try:
            self.tab.apply_cut(res, None if h >= self._field_max(res) - 1e-9 else h)
        except ValueError as e:
            show_error(self, "Cut high field", e)
            self._show_phi()
        self.redraw()

    def refresh(self):
        self._show_phi()
        self.redraw()

    # ------------------------------------------------------------ applied state
    def _applied(self, res):
        rec = self.tab.records.get(self.tab.key_of(res), "phase") if res is not None else None
        return rec["hall_phi"] if rec else None

    def _applied_cut(self, res):
        rec = self.tab.records.get(self.tab.key_of(res), "phase") if res is not None else None
        return rec.get("h_max_T") if rec else None

    def _update_state(self):
        res = self.res()
        if res is None:
            self.lb_state.setText("")
            return
        ap = self._applied(res)
        if ap is None:
            self.lb_state.setText("not applied")
        elif {k: v for k, v in ap.items() if v} == {k: v for k, v in res.hall_phi.items() if v} \
                and self._applied_cut(res) == res.h_max_T:
            self.lb_state.setText("applied ✓")
        else:
            self.lb_state.setText("changed – not applied")

    def revert_if_dirty(self):
        """Leaving the step: a φ that was moved but not applied goes back to the applied one
        (φ = 0 if the phase was never applied)."""
        res = self.res()
        if res is None:
            return
        ap = self._applied(res) or {}
        if self._applied_cut(res) != res.h_max_T:
            self.tab.apply_cut(res, self._applied_cut(res))
            self.tab.log(f"{res.path.name}: the high-field cut was not applied – back to the applied state.")
            self._show_phi()
            self.redraw()
        if {k: v for k, v in ap.items() if v} != {k: v for k, v in res.hall_phi.items() if v}:
            res.hall_phi.clear()
            res.hall_phi.update(ap)
            self.tab.log(f"Phase of {res.path.name}: the change was not applied – back to the applied φ.")
            self._show_phi()
            self.redraw()

    def on_apply(self):
        res = self.res()
        if res is None:
            show_error(self, "Phase", ValueError("Choose a measurement in the list first."))
            return
        self.tab.apply_step("phase", [res], {"hall_phi": {k: float(v) for k, v in res.hall_phi.items()},
                                             "h_max_T": res.h_max_T})
        self._update_state()

    # ------------------------------------------------------------ auto φ
    def _window(self, res, col, comp):
        """(B in T, y) of the unrotated pair of ``col``, both branches, comp 'sym'."""
        pr = hh.pair_cols(col)
        out = []
        for c in pr:
            B, _br, y, _u = hh.get_curve(res, c, comp, "V", rotate=False)
            out.append((B / hh.OE_PER_T, y))
        return out

    def auto_mr(self, res, col) -> float:
        (B, a), (_B, b) = self._window(res, col, "sym")
        m = (np.abs(B) < self.sp_h0.value()) & np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            raise ValueError("Too few points in the window |µ0H| < H₀ – increase H₀.")
        return float(np.degrees(np.arctan2(np.mean(b[m]), np.mean(a[m]))))

    def on_auto(self):
        if self.auto_hook is not None and self.auto_hook():
            return
        res, col = self.res(), self.cb_sig.currentText()
        if res is None:
            return
        try:
            if self._is_mr():
                phi = self.auto_mr(res, col)
                how = f"Im Z = 0 for |µ0H| < {self.sp_h0.value():g} T"
            else:
                phi = hf.auto_phase(res, col, self.cb_branch.currentText())
                how = "high-field slope real"
        except (ValueError, KeyError) as e:
            show_error(self, "Phase", e)
            return
        self.tab.log(f"Phase {res.path.name}: automatic φ = {phi:.2f}° ({how})")
        self.bar.set_value(round(phi, 2))

    # ------------------------------------------------------------ plot
    def redraw(self, *_):
        fig = self.plot.figure
        res, col = self.res(), self.cb_sig.currentText()
        self._update_state()
        pr = hh.pair_cols(col) if res is not None else None
        if res is None or pr is None or f"{pr[0]}_sym" not in res.vloop.columns:
            with hh.MPL_LOCK:
                fig.clear()
                fig.text(0.5, 0.5, "Choose a measurement in the list (a signal with Re/Im partner)",
                         ha="center", va="center")
            self.plot.draw()
            self.bar.set_info("")
            return
        phi = self.bar.value()
        try:
            if self._is_mr():
                self._draw_mr(fig, res, pr, phi)
            else:
                self._draw_hall(fig, res, col, phi)
        except ValueError as e:
            with hh.MPL_LOCK:
                fig.clear()
                fig.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
        self.plot.draw()

    def _draw_mr(self, fig, res, pr, phi):
        h0 = self.sp_h0.value()
        data = []
        for c in pr:
            B, br, y, _u = hh.get_curve(res, c, "sym", "V")
            data.append((B / hh.OE_PER_T, br, y))
        B, br, a = data[0]
        b = data[1][2]
        w = (np.abs(B) < h0) & np.isfinite(b)
        im, re = (float(np.mean(b[w])) if w.any() else float("nan")), (float(np.mean(a[w])) if w.any() else float("nan"))
        with hh.MPL_LOCK:
            unit = "Ω" if res.resistive else "V"
            ax, ax2 = reim_axes(fig)
            for brn, ls in (("down", "-"), ("up", "--")):
                m = br == brn
                ax.plot(B[m], a[m], ls, color="C0", lw=1.1)
                ax2.plot(B[m], b[m], ls, color="C3", lw=1.1)
            for axx in (ax, ax2):
                axx.axvspan(-h0, h0, color="tab:orange", alpha=0.15, label=f"|µ0H| < {h0:g} T")
            ax2.set_xlabel("µ0H (T)")
            ax.set_ylabel(f"Re' sym ({unit})", color="C0")
            ax2.set_ylabel(f"Im' sym ({unit})", color="C3")
            ax.set_title(f"{res.path.stem}   φ = {phi:g}°   mean Im' in window = {im:.3g} {unit} "
                         f"(Re' = {re:.3g} {unit})", fontsize=9)
            ax.legend(loc="best", fontsize=8)
            reim_finish(ax, ax2)
        self.bar.set_info(f"Im'/Re' in the window: {100 * im / re:+.2f} %  (0 = Im Z vanishes around zero field)"
                          if re else "")

    def _draw_hall(self, fig, res, col, phi):
        pr = hf.signal_pair(res, col)
        if pr is None:
            raise ValueError("Hall criterion needs a signal with antisymmetrised Re/Im partner.")
        br = self.cb_branch.currentText()
        show = {n for n, c in (("down", self.chk_dn), ("up", self.chk_up)) if c.isChecked()}
        with hh.MPL_LOCK:
            ax, ax2 = reim_axes(fig)
            txt, unit = plot_branches(res, pr, "rho", False, phi, show, br, (ax, ax2))
            ax2.set_xlabel("µ0H (T)")
            ax.set_ylabel(f"Re' antisym ({unit})")
            ax2.set_ylabel(f"Im' antisym ({unit})")
            ax.set_title(f"{res.path.stem}  φ = {phi:g}°   " + ",  ".join(txt), fontsize=9)
            reim_finish(ax, ax2)
        try:
            sl = hf.pair_slopes(res, col, br, phi)
        except ValueError:
            sl = None
        steps = "   |   ".join(txt)          # saturation step (b₊ − b₋)/2 of Re' and Im': Im' → 0 at the right φ
        self.bar.set_info((f"saturation step: {steps}   |   " if steps else "")
                          + (f"high-field slope: Re' = {sl[0]:.3e}, Im' = {sl[1]:.3e} V/T "
                             f"(Im'/Re' = {100 * sl[1] / sl[0]:+.1f} %)" if sl and sl[0] else ""))
