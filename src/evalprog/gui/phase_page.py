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
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from evalprog.core import hall_fit as hf
from evalprog.core import harmonics as hh

from .phase_bar import PhaseBar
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
        self.cb_branch = combo(["up", "down"])
        self.cb_branch.setToolTip("Branch used for the Hall criterion")
        self.btn_apply = QPushButton("Apply phase")
        self.btn_apply.setToolTip("Store this φ in the analysed file of the measurement. Only then it is "
                                  "listed under 'Analyzed files' and used by the next steps.")
        self.btn_apply.clicked.connect(self.on_apply)
        self.lb_state = QLabel("")
        self.plot = PlotWidget()
        v = QVBoxLayout(self)
        v.addWidget(self.bar)
        v.addWidget(hbox("Criterion", self.cb_crit, "H₀", self.sp_h0, "Branch (Hall)", self.cb_branch,
                         self.btn_apply, self.lb_state))
        v.addWidget(self.plot, 1)
        self.bar.btn_auto.clicked.connect(self.on_auto)
        self.bar.changed.connect(self._on_phi)
        self.cb_sweep.currentIndexChanged.connect(lambda *_: self._on_target(True))
        self.cb_sig.currentIndexChanged.connect(lambda *_: self._on_target(False))
        for w in (self.cb_crit, self.cb_branch):
            w.currentIndexChanged.connect(self.redraw)
        self.sp_h0.valueChanged.connect(self.redraw)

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

    def refresh(self):
        self._show_phi()
        self.redraw()

    # ------------------------------------------------------------ applied state
    def _applied(self, res):
        rec = self.tab.records.get(self.tab.key_of(res), "phase") if res is not None else None
        return rec["hall_phi"] if rec else None

    def _update_state(self):
        res = self.res()
        if res is None:
            self.lb_state.setText("")
            return
        ap = self._applied(res)
        if ap is None:
            self.lb_state.setText("not applied")
        elif {k: v for k, v in ap.items() if v} == {k: v for k, v in res.hall_phi.items() if v}:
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
        self.tab.apply_step("phase", [res], {"hall_phi": {k: float(v) for k, v in res.hall_phi.items()}})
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
            fig.clear()
            ax = fig.subplots(1, 1)
            ax2 = ax.twinx()                      # Re' on the left axis, Im' on the right one
            for brn, ls in (("down", "-"), ("up", "--")):
                m = br == brn
                ax.plot(B[m], a[m], ls, color="C0", lw=1.1, label="Re' (left)" if brn == "down" else None)
                ax2.plot(B[m], b[m], ls, color="C3", lw=1.1, label="Im' (right)" if brn == "down" else None)
            ax.axvspan(-h0, h0, color="tab:orange", alpha=0.15, label=f"|µ0H| < {h0:g} T")
            ax2.axhline(0, color="C3", lw=0.5, alpha=0.5)
            ax.set_xlabel("µ0H (T)")
            ax.set_ylabel("Re' sym (V)", color="C0")
            ax2.set_ylabel("Im' sym (V)", color="C3")
            ax.set_title(f"{res.path.stem}   φ = {phi:g}°   mean Im' in window = {im:.3g} V "
                         f"(Re' = {re:.3g} V)", fontsize=9)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
            fig.tight_layout()
        self.bar.set_info(f"Im'/Re' in the window: {100 * im / re:+.2f} %  (0 = Im Z vanishes around zero field)"
                          if re else "")

    def _draw_hall(self, fig, res, col, phi):
        pr = hf.signal_pair(res, col)
        if pr is None:
            raise ValueError("Hall criterion needs a signal with antisymmetrised Re/Im partner.")
        br = self.cb_branch.currentText()
        d = [hf.branch_data(res, c, br, "rho", False, phi) for c in pr]
        txt = []
        with hh.MPL_LOCK:
            fig.clear()
            ax = fig.subplots(1, 1)
            ax2 = ax.twinx()                      # Re' on the left axis, Im' on the right one
            for (H, y, unit), col_, nm, axx in zip(d, ("C0", "C3"), ("Re'", "Im'"), (ax, ax2)):
                axx.plot(H, y, ".", ms=2.5, color=col_, label=nm + (" (left)" if axx is ax else " (right)"))
                st = hf.sat_step(H, y)
                if st is not None:
                    A, (ap, bp, am, bm) = st
                    lim = 0.6 * np.nanmax(np.abs(H))
                    hp, hm = np.linspace(lim, np.nanmax(H), 2), np.linspace(np.nanmin(H), -lim, 2)
                    axx.plot(hp, ap * hp + bp, "-", color=col_, lw=0.8)
                    axx.plot(hm, am * hm + bm, "-", color=col_, lw=0.8)
                    txt.append(f"{nm} step {A:.4g}")
            ax.set_xlabel("µ0H (T)")
            ax.set_ylabel(f"Re' antisym ({d[0][2]})", color="C0")
            ax2.set_ylabel(f"Im' antisym ({d[1][2]})", color="C3")
            ax.set_title(f"{res.path.stem}  φ = {phi:g}°   " + ",  ".join(txt), fontsize=9)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
            fig.tight_layout()
        try:
            sl = hf.pair_slopes(res, col, br, phi)
        except ValueError:
            sl = None
        steps = "   |   ".join(txt)          # saturation step (b₊ − b₋)/2 of Re' and Im': Im' → 0 at the right φ
        self.bar.set_info((f"saturation step: {steps}   |   " if steps else "")
                          + (f"high-field slope: Re' = {sl[0]:.3e}, Im' = {sl[1]:.3e} V/T "
                             f"(Im'/Re' = {100 * sl[1] / sl[0]:+.1f} %)" if sl and sl[0] else ""))
