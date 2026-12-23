"""Page 'MR & Phase' of the R(H) view (basic evaluation methods for everybody): choose the
measurement in the list, optionally rotate the phase (default φ = 0, a step that can simply be
skipped at low frequency), then magnetoresistance models (two-band, HLN, Kohler)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSplitter, QTabWidget, QVBoxLayout, QWidget

from .mr_fit_panel import MRFitPanel
from .phase_page import PhasePage
from .sweep_lists import SweepLists

TITLE = "MR & Phase"


class RHPage(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.lists = SweepLists(tab, with_analyzed=False)
        self.phase = PhasePage(tab)
        self.mr_fit = MRFitPanel(tab)
        self.cb_sweep = self.phase.cb_sweep
        self.methods = QTabWidget()
        self.methods.addTab(self.mr_fit, "MR / two-band / HLN / Kohler")
        self.methods.addTab(self.phase, "Phase (optional)")
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(self.lists)
        sp.addWidget(self.methods)
        sp.setSizes([260, 900])
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(sp, 1)
        self.lists.chosen.connect(self._on_chosen)
        self.methods.currentChanged.connect(lambda *_: self.mr_fit.show_phi())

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
        self.lists.refresh()
        self.phase.refresh()
        self.mr_fit.refresh()

    def _on_chosen(self, label: str):
        self.cb_sweep.setCurrentText(label)
        self.phase._on_target(True)
        for cb in (self.mr_fit.cb_xx, self.mr_fit.cb_hln):
            if cb.findText(label) >= 0:
                cb.setCurrentText(label)

    def current_sweep_label(self) -> str | None:
        return self.lists.current_label() or self.cb_sweep.currentText() or None
