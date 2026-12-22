"""Page 'Hall, MR & Inductance' of the R(H) / Harmonics tab: Hall fit (AHE/THE), MR / two-band /
HLN / Kohler and Inductance in one place.

The three methods work on the same evaluated sweeps and need the same first step, the phase
rotation φ of the lock-in signal (Z' = Z·e^(−iφ)).  So the page is a workflow:

1. choose sweep and signal and turn φ with the big slider of the :class:`PhaseBar`
   (φ is stored per sweep and harmonic in ``FileResult.hall_phi``);
2. fit with one of the methods below (they all use that φ);
3. 'Continue with ▾' → Comparison puts all evaluations side by side.
"""

from __future__ import annotations

from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from evalprog.core import harmonics as hh

from .hall_fit_panel import HallFitPanel
from .induction_panel import InductionPanel
from .mr_fit_panel import MRFitPanel
from .phase_bar import PhaseBar

TITLE = "Hall, MR & Inductance"


class HallMRPage(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.bar = PhaseBar(self)
        self.cb_sweep, self.cb_sig = self.bar.cb_sweep, self.bar.cb_sig
        self.hall_fit = HallFitPanel(tab, self.bar)
        self.mr_fit = MRFitPanel(tab)
        self.induction = InductionPanel(tab, self.bar)
        self.methods = QTabWidget()
        self.methods.addTab(self.hall_fit, "2  Hall fit (AHE/THE)")
        self.methods.addTab(self.mr_fit, "2  MR / two-band")
        self.methods.addTab(self.induction, "2  Inductance (L, C)")
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(self.bar)
        v.addWidget(self.methods, 1)
        self.bar.btn_auto.clicked.connect(self.on_auto)
        self.bar.btn_auto.setToolTip(
            "Hall fit / MR: φ at which the linear high-field slope (|µ0H| ≥ 60 % of max, free offset) of the "
            "chosen branch is purely real. An assumption: an inductive part of the slope is then counted as "
            "phase – check the quadrature slope shown below. Inductance: φ from the reference field range.")
        self.bar.changed.connect(self._on_phi)
        self.cb_sweep.currentIndexChanged.connect(self._on_target)
        self.cb_sig.currentIndexChanged.connect(self._on_target)
        self.methods.currentChanged.connect(self._on_method)

    # ------------------------------------------------------------ selection and φ
    def refresh(self):
        sw = self.tab._sorted_sweeps()
        # Hall (xy) evaluations first: after 'Run' the work starts on the Hall data, not on a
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
        self._show_phi()
        self.hall_fit.refresh()
        self.mr_fit.refresh()
        self.induction.refresh()

    def res(self):
        return self.tab._sweep_by_label(self.cb_sweep.currentText())

    def _key(self):
        return hh.pair_key(self.cb_sig.currentText())

    def _show_phi(self):
        """Show the φ stored for the selected sweep and signal (no signal emitted)."""
        res, key = self.res(), self._key()
        self.bar.set_value(float((res.hall_phi or {}).get(key, 0.0)) if res is not None and key else 0.0,
                           emit=False)

    def _on_target(self, *_):
        self._show_phi()
        self.hall_fit.on_phi(False)
        self.mr_fit.show_phi()
        self.induction._on_sweep()

    def _on_phi(self, phi: float, live: bool):
        res, key = self.res(), self._key()
        if res is not None and key:
            res.hall_phi[key] = float(phi)
        self.hall_fit.on_phi(live)
        if not live:
            self.mr_fit.show_phi()
        self.induction.on_phi()

    def _on_method(self, i):
        if self.methods.widget(i) is self.induction and self._key() != "1st":
            # Inductance works on the 1st harmonic: show its φ in the bar
            first = next((c for c in (self.cb_sig.itemText(k) for k in range(self.cb_sig.count()))
                          if hh.pair_key(c) == "1st"), None)
            if first:
                self.cb_sig.setCurrentText(first)

    def on_auto(self):
        if self.methods.currentWidget() is self.induction:
            self.induction.on_ref()
        else:
            self.hall_fit.on_auto_phase()

    # ------------------------------------------------------------ for the tab
    def current_sweep_label(self) -> str | None:
        return self.cb_sweep.currentText() or None

    def show_method(self, panel):
        self.methods.setCurrentWidget(panel)
