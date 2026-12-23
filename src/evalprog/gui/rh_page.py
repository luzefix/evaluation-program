"""Page 'MR & Phase' of the R(H) view (basic evaluation methods for everybody): choose the
measurement in the list, optionally rotate the phase (default φ = 0, a step that can simply be
skipped at low frequency), then magnetoresistance models (two-band, HLN, Kohler)."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .mr_fit_panel import MRFitPanel
from .phase_page import PhasePage



class RHPage:
    """MR and the optional phase are tabs of the R(H) tab bar; this object holds their state."""

    def __init__(self, tab):
        self.tab = tab
        self.lb_sels = []
        self.phase = PhasePage(tab)
        self.mr_fit = MRFitPanel(tab)
        self.cb_sweep = self.phase.cb_sweep
        self.wrappers = [("MR", self._wrap(self.mr_fit)), ("Phase (optional)", self._wrap(self.phase))]

    def _wrap(self, panel):
        w = QWidget()
        lb = QLabel("–")
        lb.setWordWrap(True)
        self.lb_sels.append(lb)
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(lb)
        v.addWidget(panel, 1)
        return w

    def on_tab_changed(self):
        self.mr_fit.show_phi()

    def widgets(self) -> list:
        return [w for _t, w in self.wrappers]

    def refresh(self):
        self.tab.sync_records()
        labels = [r.label for r in self.tab._sorted_sweeps()]
        t = self.cb_sweep.currentText()
        self.cb_sweep.blockSignals(True)
        self.cb_sweep.clear()
        self.cb_sweep.addItems(labels)
        if t in labels:
            self.cb_sweep.setCurrentText(t)
        self.cb_sweep.blockSignals(False)
        self.phase.refresh()
        self.mr_fit.refresh()

    def select(self, ress):
        """Measurement(s) chosen in the left column: the first one is the current sweep; for MR / two-band the
        first longitudinal one is ρxx and the first Hall one (if also selected) ρxy."""
        if not ress:
            return
        label = ress[0].label
        self.cb_sweep.setCurrentText(label)
        self.phase._on_target(True)
        xx = next((r for r in ress if str(r.geometry).lower() != "xy"), None)
        xy = next((r for r in ress if str(r.geometry).lower() == "xy"), None)
        if xx is not None:
            for cb in (self.mr_fit.cb_xx, self.mr_fit.cb_hln):
                if cb.findText(xx.label) >= 0:
                    cb.setCurrentText(xx.label)
        if xy is not None and self.mr_fit.cb_xy.findText(xy.label) >= 0:
            self.mr_fit.cb_xy.setCurrentText(xy.label)
        txt = f"<b>{label}</b>" + ("" if xy is None or xx is None else f"   (ρxy: {xy.label})")
        for lb in self.lb_sels:
            lb.setText(txt)

    def current_sweep_label(self) -> str | None:
        return self.cb_sweep.currentText() or None
