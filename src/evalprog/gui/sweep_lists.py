"""Lists that choose the measurement of a page (instead of drop-down menus).

* **Measurement files** – every evaluated sweep (Hall sweeps first).
* **Analyzed files** (optional) – only the measurements whose phase was applied; a ⚠ shows that
  a later step was made with another phase (outdated).  Rows show which steps are done.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from . import analyzed as an


class SweepLists(QWidget):
    chosen = Signal(str)            # label of the sweep the user clicked

    def __init__(self, tab, with_analyzed: bool, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.with_analyzed = with_analyzed
        self.lw_meas = QListWidget()
        self.lw_ana = QListWidget() if with_analyzed else None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(QLabel("<b>Measurement files</b>"))
        v.addWidget(self.lw_meas, 3)
        if with_analyzed:
            lb = QLabel("<b>Analyzed files</b>")
            lb.setToolTip("Measurements whose phase was applied (analysed file in the folder 'analyzed' next to "
                          "the raw data). ⚠ = a later step was made with an older phase.")
            v.addWidget(lb)
            v.addWidget(self.lw_ana, 2)
        self.setMinimumWidth(230)
        self._block = False
        self.lw_meas.currentItemChanged.connect(lambda it, _p: self._clicked(it, self.lw_ana))
        if with_analyzed:
            self.lw_ana.currentItemChanged.connect(lambda it, _p: self._clicked(it, self.lw_meas))

    # ------------------------------------------------------------ filling
    def _clicked(self, item, other):
        if self._block or item is None:
            return
        if other is not None:
            self._block = True
            other.setCurrentItem(None)
            self._block = False
        self.chosen.emit(item.data(Qt.UserRole + 1))

    def refresh(self):
        tab = self.tab
        sw = tab._sorted_sweeps()
        sw = [r for r in sw if str(r.geometry).lower() == "xy"] + [r for r in sw if str(r.geometry).lower() != "xy"]
        cur = self.current_label()
        self._block = True
        for lw, only_done in ((self.lw_meas, False), (self.lw_ana, True)):
            if lw is None:
                continue
            lw.clear()
            for r in sw:
                key = tab.key_of(r)
                st = tab.records.status(key)
                if only_done and st["phase"] is None:
                    continue
                kind = "Hall" if str(r.geometry).lower() == "xy" else "long."
                txt = f"{r.label}   [{kind}]"
                if st["phase"] is not None or any(st.values()):
                    txt += "\n    " + an.summary(st)
                it = QListWidgetItem(txt)
                it.setData(Qt.UserRole + 1, r.label)
                if "stale" in st.values():
                    it.setForeground(QBrush(QColor("#b36b00")))
                    it.setToolTip("A later step was made with a different phase – apply it again.")
                elif st["phase"] == "done":
                    it.setForeground(QBrush(QColor("#1f7a1f")))
                lw.addItem(it)
        self._block = False
        if cur:
            self.set_current(cur)

    def current_label(self) -> str | None:
        for lw in (self.lw_meas, self.lw_ana):
            if lw is not None and lw.currentItem() is not None:
                return lw.currentItem().data(Qt.UserRole + 1)
        return None

    def set_current(self, label: str, emit: bool = False):
        self._block = not emit
        for lw in (self.lw_meas, self.lw_ana):
            if lw is None:
                continue
            for i in range(lw.count()):
                if lw.item(i).data(Qt.UserRole + 1) == label:
                    lw.setCurrentRow(i)
                    break
        self._block = False
