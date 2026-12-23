"""Page 'Induction' (own evaluation workflow of the group): the steps

    Preview (separate tab) → 1 Phase → 2 MR inductance → 3 Hall − NHE → 4 Hall AHE + THE → Comparison

The measurement is chosen in the left column (*Measurement files* and *Analyzed files*).  Every step has its own *Apply* button
(corner of the step tabs): only then it is written to the analysed file of the measurement
(folder ``analyzed`` next to the raw data) and the measurement shows up under *Analyzed files*.
Steps 2–4 work on analysed measurements only (phase applied); if the phase is applied again
with another value, the later steps of that measurement are marked outdated (⚠).
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .hall_fit_panel import HallFitPanel
from .induction_panel import InductionPanel
from .nhe_panel import NHEPanel
from .phase_page import PhasePage

TITLE = "Induction"


class InductionPage:
    """The steps are tabs of the R(H) tab bar (next to Preview and Comparison); this object holds their state."""

    def __init__(self, tab):
        self.tab = tab
        self.lb_sels = []
        self.phase = PhasePage(tab)
        self.bar = self.phase.bar
        self.cb_sweep, self.cb_sig = self.bar.cb_sweep, self.bar.cb_sig
        self.induction = InductionPanel(tab, self.bar)
        self.nhe = NHEPanel(tab, self.bar)
        self.hall_fit = HallFitPanel(tab, self.bar)
        self.steps = [("phase", self.phase), ("inductance", self.induction), ("nhe", self.nhe),
                      ("hallfit", self.hall_fit)]
        self.wrappers = []          # (tab title, widget) of every step, in order
        for (key, panel), title in zip(self.steps, ("Phase", "MR inductance", "Hall − NHE", "Hall AHE + THE")):
            self.wrappers.append((title, self._wrap(panel)))
        self._last = "phase"
        self._sig_before = None     # signal chosen before the inductance step switched to the 1st harmonic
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

    def _wrap(self, panel):
        """Step widget: the chosen measurement and the Apply button above the panel."""
        w = QWidget()
        lb = QLabel("–")
        lb.setWordWrap(True)
        self.lb_sels.append(lb)
        btn = QPushButton("Apply this step")
        btn.setToolTip("Write this step of the selected measurement to its analysed file "
                       "(folder 'analyzed' next to the raw data).")
        btn.clicked.connect(self.on_apply)
        top = QHBoxLayout()
        top.addWidget(lb, 1)
        top.addWidget(btn)
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        v.addLayout(top)
        v.addWidget(panel, 1)
        w.panel = panel
        return w

    def widgets(self) -> list:
        return [w for _t, w in self.wrappers]

    def on_tab_changed(self):
        """Called when the current tab of the page changed: leaving the phase step applies a changed φ."""
        cur = self.tab.tabs.currentWidget()
        self._signal_back(cur)
        key = next((k for (k, _p), (_t, w) in zip(self.steps, self.wrappers) if w is cur), None)
        if key is None:
            if self._last == "phase":
                self.phase.apply_if_changed()
            self._last = None
            return
        if self._last == "phase" and key != "phase":
            self.phase.apply_if_changed()
        self._last = key
        if key == "inductance" and self.phase._key() != "1st":
            from evalprog.core import harmonics as hh
            first = next((c for c in (self.cb_sig.itemText(k) for k in range(self.cb_sig.count()))
                          if hh.pair_key(c) == "1st"), None)
            if first:
                res, before = self.phase.res(), self.cb_sig.currentText()
                phi = res.hall_phi if res is not None else {}
                if phi.get(hh.pair_key(before)) and not phi.get("1st"):
                    self.tab.log(f"Inductance uses ReZ/ImZ of the 1st harmonic: its φ is still 0 "
                                 f"(φ was turned for '{hh.short_name(before)}').")
                self._sig_before = before
                self.cb_sig.setCurrentText(first)
        self._show_sel()

    def _signal_back(self, cur):
        """Leaving the inductance step: back to the signal (and its φ) the Hall steps work with."""
        if self._sig_before is None or cur is self.wrappers[1][1]:
            return
        sig, self._sig_before = self._sig_before, None
        res = self.phase.res()
        if res is not None and f"{sig}_antisym" in res.vloop.columns:
            self.cb_sig.setCurrentText(sig)

    # ------------------------------------------------------------ selection
    def _step(self) -> str:
        cur = self.tab.tabs.currentWidget()
        for (key, _p), (_t, w) in zip(self.steps, self.wrappers):
            if w is cur:
                return key
        return self._last or "phase"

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
        self.phase.refresh()
        self.hall_fit.refresh()
        self.induction.refresh()
        self._show_sel()

    def _show_sel(self):
        res = self.phase.res()
        if res is None:
            txt = "Choose a measurement in the left column (Measurement files / Analyzed files)."
        else:
            warn = ""
            if self._step() != "phase" and not self.tab.records.has_phase(self.tab.key_of(res)):
                warn = "   ⚠ no phase rotation applied (φ = 0, see Phase step)"
            txt = f"<b>{res.label}</b>{warn}"
        for lb in self.lb_sels:
            lb.setText(txt)
        if self._step() == "nhe":
            self.nhe.redraw()           # always the chosen measurement in its present phase

    def select(self, label: str):
        """The measurement was chosen in the left column."""
        res = self.tab._sweep_by_label(label)
        if res is None:
            return
        self.phase.apply_if_changed()
        self.cb_sweep.setCurrentText(label)         # panels follow the hidden combo of the bar
        self.phase._on_target(True)
        self.hall_fit.on_phi(False)
        self.induction._on_sweep()
        self._show_sel()

    def restore_steps(self, res):
        """Later steps of an analysed file (as applied, also in an earlier session): settings and fits."""
        key = self.tab.key_of(res)
        rec = self.tab.records
        nhe, ind, fit = (rec.get(key, s) for s in ("nhe", "inductance", "hallfit"))
        if nhe:
            self.nhe.restore(res, nhe)
        if ind and ind.get("induction") and str(res.path) not in self.induction.params:
            phi = float(res.hall_phi.get("1st") or 0.0)             # the phase step decides φ
            self.induction.restore(res, {**ind["induction"], "phi": phi})
        if fit and rec.status(key)["hallfit"] == "done" and not any(k[0] == str(res.path) for k in self.hall_fit.runs):
            self.hall_fit.restore(res, fit.get("hall_fit"))
        self._show_sel()

    def open_next(self, res):
        """Go to the first step of the measurement that is still open (all done: the last one)."""
        st = self.tab.records.status(self.tab.key_of(res))
        order = ("nhe", "hallfit") if str(res.geometry).lower() == "xy" else ("inductance",)
        step = next((s for s in order if st[s] != "done"), order[-1])
        w = next(w for (k, _p), (_t, w) in zip(self.steps, self.wrappers) if k == step)
        if self.tab.tabs.isTabVisible(self.tab.tabs.indexOf(w)):
            self.tab.tabs.setCurrentWidget(w)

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
        self.phase._update_state()
        self._show_sel()

    def state_of(self, step: str, res) -> dict:
        if step == "phase":
            return {"hall_phi": {k: float(v) for k, v in res.hall_phi.items()}, "h_max_T": res.h_max_T}
        if step == "inductance":
            return {"induction": self.induction.state(res)}
        if step == "nhe":
            return self.nhe.state(res)
        return {"hall_fit": self.hall_fit.state(res)}

    # ------------------------------------------------------------ for the tab
    def current_sweep_label(self) -> str | None:
        return self.cb_sweep.currentText() or None

    def show_method(self, panel):
        for (_k, p), (_t, w) in zip(self.steps, self.wrappers):
            if p is panel:
                self.tab.tabs.setCurrentWidget(w)
