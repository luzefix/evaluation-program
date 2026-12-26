"""Method 'Inductance' of the page 'Hall, MR & Inductance': parallel capacitance C (and the shared
phase φ of the 1st harmonic) for the lock-in impedance Z = V_1f / I, giving R = Re Z_c and the
(emergent) inductance L = Im Z_c / ω (core: :mod:`evalprog.core.induction`).

Sweep and φ come from the shared :class:`~evalprog.gui.phase_bar.PhaseBar` of the page
(φ of the 1st harmonic = ``FileResult.hall_phi["1st"]``, the same φ the Hall fit uses).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QToolButton,
                               QWidget)

from evalprog.core import harmonics as hh
from evalprog.core import induction as ind
from evalprog.db.evaluated import step
from evalprog.db.store import Result

from .widgets import PlotWidget, combo, fold_group, hbox, scroll_panel, show_error, spin

C_STEPS = 1000         # slider steps over 0 … C_max


class InductionPanel(QWidget):
    def __init__(self, tab, bar, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.bar = bar
        self.applied: set = set()              # sweeps whose correction was set by hand / applied to all
        self._start = None                     # (sweep, settings) when the sweep was selected
        self.params: dict[str, tuple] = {}     # sweep path -> (phi_deg, C_F, f_Hz) of the last save
        self._df = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.redraw)
        self._build()

    def _build(self):
        self.cb_sweep = self.bar.cb_sweep          # shared selection
        self.cb_comp = combo(ind.COMPONENTS.values())
        self.cb_comp.currentIndexChanged.connect(self._later)
        self.sp_f = spin(0, 0, 1e8, 3, 1, " Hz")
        self.sp_f.setSpecialValueText("from file")
        self.sp_f.valueChanged.connect(self._later)

        self.lb_phi = QLabel("")
        self.lb_phi.setWordWrap(True)

        self.sp_cmax = spin(10, 0.001, 1e6, 3, 1, " nF")
        self.sp_cmax.valueChanged.connect(self._on_cmax)
        self.sl_C = QSlider(Qt.Horizontal)
        self.sl_C.setRange(0, C_STEPS)
        self.sp_C = spin(0, 0, 10, 4, 0.01, " nF")
        self.sl_C.valueChanged.connect(lambda v: self._sync(self.sp_C, v / C_STEPS * self.sp_cmax.value()))
        self.sp_C.valueChanged.connect(
            lambda v: self._sync(self.sl_C, int(round(v / self.sp_cmax.value() * C_STEPS))))

        self.sp_ref_lo = spin(0, -100, 100, 3, 0.1, " T")
        self.sp_ref_hi = spin(0, -100, 100, 3, 0.1, " T")
        for w in (self.sp_ref_lo, self.sp_ref_hi):
            w.valueChanged.connect(self._later)
        b_ref = QPushButton("Set φ from reference")
        b_ref.setToolTip("φ such that the mean Im Z_c is 0 in the reference field range (assumed purely "
                         "resistive), with the current C.")
        b_ref.clicked.connect(self.on_ref)
        b_zero = QPushButton("Reset C")
        b_zero.clicked.connect(lambda: self.sp_C.setValue(0))
        self.chk_nhe = QCheckBox("Subtract normal Hall effect (NHE)")
        self.chk_nhe.setToolTip("Linear slope R0·B of the antisymmetric part for |B| ≥ B_min, subtracted from "
                                "raw and antisym of R, Im Z and L (sym unchanged).")
        self.sp_nhe = spin(3.0, 0.1, 100, 2, 0.5, " T")
        self.cb_nhe_model = combo(["R0·B", "R0·B + A·sgn(B)"], "R0·B + A·sgn(B)")
        for w in (self.chk_nhe,):
            w.toggled.connect(self._later)
        self.sp_nhe.valueChanged.connect(self._later)
        self.cb_nhe_model.currentIndexChanged.connect(self._later)
        b_all = QPushButton("Apply to all sweeps")
        b_all.setToolTip("Use the current φ, C and NHE settings for all evaluated sweeps "
                         "(they then show up in the Comparison).")
        b_all.clicked.connect(self.on_all)
        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)

        self.plot = PlotWidget()
        info = QToolButton()
        info.setText("?")
        tip = ("Z = (ReZ + i·ImZ 1st harmonic) / I;  Z_c = [1/Z − iωC]⁻¹·exp(−iφ);  R = Re Z_c,  "
               "L = Im Z_c / ω (inductive = positive Im). The correction is applied to the raw up/down "
               "sweeps, then symmetrised. One parallel C only: at a single frequency φ and C are not "
               "independent (both rotate Z) – fix them with a frequency series.")
        info.setToolTip(tip)
        info.clicked.connect(lambda: QMessageBox.information(self, "Inductance", tip))
        panel, lay = scroll_panel(330)
        lay.addWidget(fold_group("Selection", [("Component", self.cb_comp), ("f", self.sp_f)]))
        lay.addWidget(fold_group("Correction", [
            self.lb_phi, ("C parallel", hbox(self.sl_C, self.sp_C)),
            ("C max", self.sp_cmax), ("Reference range", hbox(self.sp_ref_lo, "…", self.sp_ref_hi)),
            hbox(b_ref, b_zero)]))
        lay.addWidget(fold_group("Normal Hall effect (NHE)", [
            self.chk_nhe, ("Fit for |B| ≥", self.sp_nhe), ("Model", self.cb_nhe_model)], open_=False))
        lay.addWidget(fold_group("Actions", [hbox(b_all, b_save), hbox(info, "Formula / help")]))
        h = QHBoxLayout(self)
        h.addWidget(panel)
        h.addWidget(self.plot, 1)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.refresh()          # re-read the evaluated sweeps and redraw (never an empty sheet)

    def _sync(self, w, value):
        """Set the partner widget (slider <-> spin box) silently and redraw."""
        w.blockSignals(True)
        w.setValue(value)
        w.blockSignals(False)
        self._later()

    def _on_cmax(self, cmax):
        self.sp_C.setMaximum(cmax)      # clamps C (emits valueChanged if it changes)
        self._sync(self.sl_C, int(round(min(self.sp_C.value(), cmax) / cmax * C_STEPS)))

    def _later(self, *_):
        self._timer.start()

    def phi(self) -> float:
        """φ of the 1st harmonic of the selected sweep (set with the phase bar)."""
        res = self._res()
        return float(res.hall_phi.get("1st", 0.0)) if res is not None else 0.0

    def on_phi(self, *_):
        """The phase bar moved (also called when the sweep or signal changed)."""
        res = self._res()
        key = hh.pair_key(self.bar.cb_sig.currentText())
        self.lb_phi.setText(f"φ (1st harmonic) = {self.phi():g}° – set with the phase bar above"
                            + ("" if key == "1st" else f"   ⚠ the bar shows the {key or 'selected'} signal: "
                               "choose a 1st-harmonic ReZ/ImZ signal to change this φ")
                            if res is not None else "")
        self._later()

    def C_F(self) -> float:
        return self.sp_C.value() * 1e-9

    def nhe(self):
        """(B_min in T or None, model key)."""
        return (self.sp_nhe.value() if self.chk_nhe.isChecked() else None,
                "sat" if self.cb_nhe_model.currentIndex() else "lin")

    def _settings(self, f=None) -> dict:
        b, m = self.nhe()
        return {"phi": self.phi(), "C_F": self.C_F(), "f": f or (self.sp_f.value() or None),
                "nhe_bmin": b, "nhe_model": m}

    def _ref(self):
        lo, hi = self.sp_ref_lo.value(), self.sp_ref_hi.value()
        return (lo, hi) if hi != lo else None

    # ------------------------------------------------------------ state
    def refresh(self):
        keys = {str(r.path) for r in self.tab.sweeps.values()}
        for k in [k for k in self.params if k not in keys]:
            del self.params[k]
        self._on_sweep()

    def _res(self):
        return self.tab._sweep_by_label(self.cb_sweep.currentText())

    def _on_sweep(self, *_):
        res = self._res()
        if res is not None and str(res.path) in self.params:
            _phi, C, _f = self.params[str(res.path)]
            if C * 1e9 > self.sp_cmax.value():
                self.sp_cmax.setValue(C * 1e9)
            self.sp_C.setValue(C * 1e9)
        # settings left over from another sweep are no evaluation of this one until they are changed
        path = str(res.path) if res is not None else None
        if self._start is None or self._start[0] != path:
            self._start = (path, self._settings())
        self.on_phi()

    def _comp(self) -> str:
        return next(k for k, v in ind.COMPONENTS.items() if v == self.cb_comp.currentText())

    def _compute(self):
        res = self._res()
        if res is None:
            raise ValueError("Run the evaluation first and choose a sweep.")
        b, m = self.nhe()
        return res, ind.corrected(res, self.phi(), self.C_F(), self.sp_f.value() or None, b, m)

    def redraw(self):
        fig = self.plot.figure
        try:
            res, df = self._compute()
        except Exception as e:        # show every error in the plot, never keep a stale sheet
            self._df = None
            with hh.MPL_LOCK:
                fig.clear()
                fig.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
            self.plot.draw()
            return
        self._df = df
        res.induction = self._settings()        # the Comparison uses the last shown settings
        if self._start and self._start[0] == str(res.path) and self._start[1] != res.induction:
            self.applied.add(str(res.path))
        with hh.MPL_LOCK:
            ind.plot_induction(fig, df, self._comp(),
                               f"{res.path.stem}: f = {df.attrs['f_Hz']:.6g} Hz, φ = {self.phi():.2f}°, "
                               f"C = {self.sp_C.value():.4g} nF" + (f", NHE |B| ≥ {self.nhe()[0]:g} T"
                                                                    if self.nhe()[0] else ""),
                               self._ref(), self.nhe()[0])
        self.plot.draw()

    # ------------------------------------------------------------ actions
    def on_ref(self):
        try:
            res = self._res()
            ref = self._ref()
            if res is None:
                raise ValueError("No sweep is chosen: evaluate the files first (Run) and pick one under 'Sweep'.")
            if ref is None:
                raise ValueError("The reference field range is empty: both limits are "
                                 f"{self.sp_ref_lo.value():g} T. Enter two different fields.")
            z = ind.raw_impedance(res, self.sp_f.value() or None)
            B = z["B"] / hh.OE_PER_T
            m = (B >= min(ref)) & (B <= max(ref)) & np.isfinite(z["X"]) & np.isfinite(z["Y"])
            phi = ind.phase_from_reference(z["X"], z["Y"], z["f"], self.C_F(), m)
        except ValueError as e:
            show_error(self, "Inductance", e)
            return
        self.bar.set_value(phi)
        self.tab.log(f"Inductance {res.path.name}: φ from reference {ref[0]:g} … {ref[1]:g} T "
                     f"(C = {self.sp_C.value():.4g} nF): {phi:.3f}°")

    def on_all(self):
        n = 0
        phi = self.phi()
        other = [r for r in self.tab.sweeps.values() if abs(float(r.hall_phi.get("1st") or 0.0) - phi) > 1e-6
                 and r.hall_phi.get("1st")]
        if other and QMessageBox.question(
                self, "Inductance", f"{len(other)} sweep(s) have another phase already, also used by the Hall fit:\n\n"
                + "\n".join(f"{r.path.name}: φ = {r.hall_phi['1st']:.2f}°" for r in other[:8])
                + ("\n…" if len(other) > 8 else "") + f"\n\nReplace it by φ = {phi:.2f}°?") != QMessageBox.Yes:
            return
        for r in self.tab.sweeps.values():
            r.hall_phi["1st"] = phi              # one φ per sweep and harmonic: Hall fit and Inductance share it
            r.induction = self._settings()
            self.applied.add(str(r.path))
            n += 1
        self.tab.log(f"Inductance: φ = {self.phi():.3f}°, C = {self.sp_C.value():.4g} nF"
                     + (f", NHE |B| ≥ {self.nhe()[0]:g} T" if self.nhe()[0] else "")
                     + f" set for {n} sweep(s) – signals 'Ind …' in the Comparison.")

    def on_save(self):
        try:
            res, df = self._compute()
            paths = ind.export_induction(res, df, self.phi(), self.C_F(), self._comp(), self.tab.sp_dpi.value())
        except (ValueError, OSError) as e:
            show_error(self, "Inductance", e)
            return
        self.params[str(res.path)] = (self.phi(), self.C_F(), df.attrs["f_Hz"])
        for p in paths:
            self.tab.log(f"  ✓ saved: {p.parent.name}/{p.name}")

    # ------------------------------------------------------------ database
    def evaluated(self, res) -> bool:
        """Was a correction (φ, C or normal Hall subtraction) made for this sweep?"""
        p, key = getattr(res, "induction", None) or {}, str(res.path)
        return bool(p) and (key in self.applied or key in self.params) \
            and bool(p.get("phi") or p.get("C_F") or p.get("nhe_bmin"))

    def db_steps(self, res, part: str) -> list:
        p = res.induction
        out = self.tab._sweep_steps(res)
        out.append(step("impedance correction", phi_deg=p["phi"], C_nF=p["C_F"] * 1e9, f_Hz=p.get("f")))
        if p.get("nhe_bmin") and part == "antisym":
            out.append(step("normal Hall subtracted", B_min_T=p["nhe_bmin"], model=hh.HALL_MODELS.get(p.get("nhe_model"))))
        out.append(step({"sym": "symmetrised", "antisym": "antisymmetrised"}[part]))
        return out

    def state(self, res) -> dict | None:
        """φ, C, f and NHE settings of this sweep for the database (reopened by :meth:`restore`)."""
        st = getattr(res, "induction", None)
        # φ is the shared one of the sweep: it may have been turned since the sheet was last drawn
        return dict(st, phi=float(res.hall_phi.get("1st") or 0.0)) if st else None

    def restore(self, res, st: dict) -> int:
        """Set the stored correction of a sweep again (after 'Open' from the database)."""
        try:
            res.induction = {"phi": float(st["phi"]), "C_F": float(st["C_F"]), "f": st.get("f"),
                             "nhe_bmin": st.get("nhe_bmin"), "nhe_model": st.get("nhe_model", "lin")}
        except (KeyError, TypeError, ValueError):
            return 0
        self.params[str(res.path)] = (res.induction["phi"], res.induction["C_F"], res.induction["f"] or 0.0)
        old = float(res.hall_phi.get("1st") or 0.0)
        if not old:
            res.hall_phi["1st"] = res.induction["phi"]        # one shared φ now
        elif abs(old - res.induction["phi"]) > 1e-6:
            self.tab.log(f"Inductance {res.path.name}: this entry was saved with a separate φ = "
                         f"{res.induction['phi']:g}° (Hall fit φ = {old:g}°); φ is now shared – the Inductance "
                         f"curves use φ = {old:g}° once you open them here.")
        if self.cb_sweep.currentText() == res.label:
            self._on_sweep()
        return 1

    def db_results(self, res) -> list:
        """φ, C and f of the last saved correction of this sweep."""
        p = self.params.get(str(res.path))
        if not p:
            return []
        lab = "inductance correction"
        return [Result("phi", float(res.hall_phi.get("1st") or 0.0), None, "deg", lab), Result("C parallel", p[1] * 1e9, None, "nF", lab),
                Result("f", p[2], None, "Hz", lab)]
