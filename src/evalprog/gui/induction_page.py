"""Page 'Induction' (own evaluation workflow of the group): the steps

    Preview (separate tab) → 1 Phase → 2 MR inductance → 3 Hall − NHE → 4 Hall AHE + THE → Comparison

The measurement is chosen in the two lists on the left.  Every step has its own *Apply* button
(corner of the step tabs): only then it is written to the analysed file of the measurement
(folder ``analyzed`` next to the raw data) and the measurement shows up under *Analyzed files*.
Steps 2–4 work on analysed measurements only (phase applied); if the phase is applied again
with another value, the later steps of that measurement are marked outdated (⚠).
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget

from .hall_fit_panel import HallFitPanel
from .induction_panel import InductionPanel
from .nhe_panel import NHEPanel
from .phase_page import PhasePage
from .sweep_lists import SweepLists

TITLE = "Induction"


class InductionPage(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.lists = SweepLists(tab, with_analyzed=True)
        self.phase = PhasePage(tab)
        self.bar = self.phase.bar
        self.cb_sweep, self.cb_sig = self.bar.cb_sweep, self.bar.cb_sig
        self.induction = InductionPanel(tab, self.bar)
        self.nhe = NHEPanel(tab, self.bar)
        self.hall_fit = HallFitPanel(tab, self.bar)
        self.steps = [("phase", self.phase), ("inductance", self.induction), ("nhe", self.nhe),
                      ("hallfit", self.hall_fit)]
        self.methods = QTabWidget()
        self.methods.addTab(self.phase, "1  Phase")
        self.methods.addTab(self.induction, "2  MR inductance")
        self.methods.addTab(self.nhe, "3  Hall − NHE")
        self.methods.addTab(self.hall_fit, "4  Hall AHE + THE")
        self.btn_apply = QPushButton("Apply this step")
        self.btn_apply.setToolTip("Write this step of the selected measurement to its analysed file "
                                  "(folder 'analyzed' next to the raw data).")
        self.btn_apply.clicked.connect(self.on_apply)
        self.methods.setCornerWidget(self.btn_apply, Qt.TopRightCorner)
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(self.lists)
        sp.addWidget(self.methods)
        sp.setStretchFactor(1, 1)
        sp.setSizes([260, 900])
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(sp, 1)
        self.lists.chosen.connect(self._on_chosen)
        self.methods.currentChanged.connect(self._on_method)
        self._last = 0
        self.bar.changed.connect(self._on_phi)
        self.cb_sig.currentIndexChanged.connect(lambda *_: (self.hall_fit.on_phi(False), self.induction.on_phi()))
        self.phase.auto_hook = self._auto_hook
        self.bar.btn_auto.setToolTip("Phase step: Auto φ by the criterion chosen there. Inductance step: φ from the "
                                     "reference field range of that step.")

    def _on_phi(self, phi: float, live: bool):
        self.hall_fit.on_phi(live)
        self.induction.on_phi()

    def _auto_hook(self) -> bool:
        if self._step() == "inductance":
            self.induction.on_ref()
            return True
        return False

    # ------------------------------------------------------------ selection
    def _step(self) -> str:
        return self.steps[self.methods.currentIndex()][0]

    def refresh(self):
        self.tab.sync_records()
        sw = self.tab._sorted_sweeps()
        sw = [r for r in sw if str(r.geometry).lower() == "xy"] + [r for r in sw if str(r.geometry).lower() != "xy"]
        labels = [r.label for r in sw]
        t = self.cb_sweep.currentText()
        self.cb_sweep.blockSignals(True)
        self.cb_sweep.clear()
        self.cb_sweep.addItems(labels)
        if t in labels:
            self.cb_sweep.setCurrentText(t)
        self.cb_sweep.blockSignals(False)
        self.lists.refresh()
        self.phase.refresh()
        self.hall_fit.refresh()
        self.induction.refresh()

    def _on_chosen(self, label: str):
        res = self.tab._sweep_by_label(label)
        if res is None:
            return
        if self._step() != "phase" and not self.tab.records.has_phase(self.tab.key_of(res)):
            self.tab.log(f"{res.path.name}: apply the phase (step 1) first – steps 2–4 use analysed files only.")
            self.lists.set_current(self.cb_sweep.currentText())
            return
        self.phase.revert_if_dirty()
        self.cb_sweep.setCurrentText(label)         # panels follow the hidden combo of the bar
        self.phase._on_target(True)
        self.hall_fit.on_phi(False)
        self.induction._on_sweep()

    def _on_method(self, i):
        prev = self.steps[self._last][1]
        if prev is self.phase:
            self.phase.revert_if_dirty()
        self._last = i
        panel = self.steps[i][1]
        if i > 0:
            res = self.phase.res()
            if res is not None and not self.tab.records.has_phase(self.tab.key_of(res)):
                self.tab.log("Steps 2–4 use analysed files only: select a measurement under 'Analyzed files'.")
            if panel is self.induction and self.bar.cb_sig.currentText() and \
                    self.phase._key() != "1st":
                from evalprog.core import harmonics as hh
                first = next((c for c in (self.cb_sig.itemText(k) for k in range(self.cb_sig.count()))
                              if hh.pair_key(c) == "1st"), None)
                if first:
                    self.cb_sig.setCurrentText(first)
        self.lists.refresh()

    # ------------------------------------------------------------ apply
    def on_apply(self):
        step = self._step()
        res = self.phase.res()
        if res is None:
            return
        key = self.tab.key_of(res)
        if step != "phase" and not self.tab.records.has_phase(key):
            self.tab.log("Apply the phase first.")
            return
        self.tab.apply_step(step, [res], self.state_of(step, res))
        self.lists.refresh()
        self.phase._update_state()

    def state_of(self, step: str, res) -> dict:
        if step == "phase":
            return {"hall_phi": {k: float(v) for k, v in res.hall_phi.items()}}
        if step == "inductance":
            return {"induction": self.induction.state(res)}
        if step == "nhe":
            return self.nhe.state(res)
        return {"hall_fit": self.hall_fit.state(res)}

    # ------------------------------------------------------------ for the tab
    def current_sweep_label(self) -> str | None:
        return self.cb_sweep.currentText() or None

    def show_method(self, panel):
        for i, (_k, w) in enumerate(self.steps):
            if w is panel:
                self.methods.setCurrentIndex(i)
