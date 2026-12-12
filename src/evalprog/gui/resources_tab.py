"""Resources tab: substrates and precursors from the elabFTW inventory (read only), with storage place,
eLab quantity and an estimate of what is left after the growths in the sample database."""

from __future__ import annotations

import os

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from evalprog.db import elab
from evalprog.db import resources as R

from .widgets import combo, info_label

SCOPES = ["Substrates + precursors", "Substrates", "Precursors (chemicals)", "All inventory"]
COLS = ["Name", "Category", "Location", "eLab qty", "Unit", "eLab since", "Used since then", "Growths",
        "Est. left", "CAS", "Status"]
LEVEL_COLOR = {"empty": QColor(245, 190, 190), "low": QColor(255, 225, 160)}
USE_COLS = ["Sample", "Date", "Amount", "Slot", "counted"]


def _n(v, unit=""):
    if v is None:
        return ""
    if unit == R.PIECES or float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"


class _Item(QTableWidgetItem):
    """Sorts by the number in UserRole when both cells have one."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        if (a is None) != (b is None):
            return a is not None
        return self.text().lower() < other.text().lower()


class _Done(QObject):
    done = Signal(object, object)


class ResourcesTab(QWidget):
    def __init__(self, db=None, parent=None):
        super().__init__(parent)
        self._db = db                      # callable -> Database (None: current_db)
        self.stock: list[R.StockItem] = []
        self.uses: dict[int, list[R.Use]] = {}
        self.rows: list[R.Row] = []
        self._shown: list[R.Row] = []
        self._sig = _Done()
        self._sig.done.connect(self._fetched)
        self._busy = False

        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.scope = combo(SCOPES)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, place, CAS …")
        self.search.setClearButtonEnabled(True)
        self.low_only = QCheckBox("Only low / empty")
        self.b_reload = QPushButton("Reload from elabFTW")
        self.b_open = QPushButton("Open in elabFTW")
        for w in (QLabel("Show:"), self.scope, self.search, self.low_only, self.b_reload, self.b_open):
            bar.addWidget(w)
        bar.setStretchFactor(self.search, 1)
        lay.addLayout(bar)
        self.status = info_label("")
        lay.addWidget(self.status)

        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.AscendingOrder)     # by category, rows come sorted by name
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        split.addWidget(self.table)
        low = QWidget()
        ll = QVBoxLayout(low)
        ll.setContentsMargins(0, 0, 0, 0)
        self.use_label = QLabel("Growths that used the selected resource")
        ll.addWidget(self.use_label)
        self.use_table = QTableWidget(0, len(USE_COLS))
        self.use_table.setHorizontalHeaderLabels(USE_COLS)
        self.use_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.use_table.verticalHeader().setVisible(False)
        self.use_table.horizontalHeader().setStretchLastSection(True)
        ll.addWidget(self.use_table)
        split.addWidget(low)
        split.setSizes([600, 220])
        lay.addWidget(split, 1)
        lay.addWidget(info_label(
            "Read only: elabFTW stays the source. 'eLab qty' is what the containers say; 'Est. left' subtracts "
            "the weighed precursor masses and one substrate per growth entry dated on or after the last change "
            "of the quantity in elabFTW ('eLab since'). Correct the quantity in elabFTW when you take a new "
            "bottle or count the substrates."))

        self.scope.currentIndexChanged.connect(self.fill)
        self.search.textChanged.connect(self.fill)
        self.low_only.toggled.connect(self.fill)
        self.b_reload.clicked.connect(self.reload)
        self.b_open.clicked.connect(self.open_in_elab)
        self.table.itemSelectionChanged.connect(self.show_uses)
        self.table.itemDoubleClicked.connect(lambda *_: self.open_in_elab())

        self.stock, fetched = R.load_cache()
        self._fetched_at = fetched
        self.recompute()
        self._started = False

    # ------------------------------------------------------------ data
    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._started:              # first time shown: refresh from eLab in the background
            self._started = True
            if not os.environ.get("EVALPROG_SMOKE") and not os.environ.get("EVALPROG_NO_SYNC"):
                QTimer.singleShot(200, self.reload)

    def _database(self):
        if self._db is not None:
            return self._db()
        from .db_widgets import current_db
        return current_db()

    def recompute(self):
        try:
            self.uses = R.usage(self._database(), self.stock) if self.stock else {}
        except Exception as exc:          # database not reachable: show eLab numbers only
            self.uses = {}
            self.status.setText(f"Sample database not readable ({exc}); usage not subtracted.")
        self.rows = R.rows(self.stock, self.uses)
        self.fill()

    def reload(self):
        if self._busy:
            return
        try:
            if not elab.is_configured(elab.load_config()):
                self.status.setText("elabFTW is not set up (Database tab → Connection …). Showing the cache.")
                return
        except Exception:
            return
        self._busy = True
        self.b_reload.setEnabled(False)
        self.status.setText("Reading the inventory from elabFTW …")
        R.refresh_in_background(lambda st, err: self._sig.done.emit(st, err))

    def _fetched(self, stock, err):
        self._busy = False
        self.b_reload.setEnabled(True)
        if err is not None:
            self.status.setText(f"elabFTW not reachable ({err}). Showing the cache"
                                + (f" from {self._fetched_at}." if self._fetched_at else "."))
            return
        from datetime import datetime
        self.stock = stock
        self._fetched_at = datetime.now().isoformat(timespec="seconds")
        self.recompute()

    # ------------------------------------------------------------ view
    def _visible(self, r: R.Row) -> bool:
        i = self.scope.currentIndex()
        k = r.item.kind
        if (i == 0 and k == "other") or (i == 1 and k != "substrate") or (i == 2 and k != "chemical"):
            return False
        if self.low_only.isChecked() and r.level not in ("low", "empty"):
            return False
        q = self.search.text().strip().lower()
        if q:
            hay = " ".join([r.item.title, r.item.category, r.item.cas, *r.item.locations]).lower()
            return all(w in hay for w in q.split())
        return True

    def fill(self, *_):
        self._shown = [r for r in self.rows if self._visible(r)]
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(self._shown))
        for i, r in enumerate(self._shown):
            it, u = r.item, r.item.unit
            vals = [it.title, it.category, "; ".join(it.locations) or "—", _n(it.quantity, u), u, it.since,
                    _n(r.used, u) if r.n_used else "", str(r.n_used) if r.n_used else "",
                    _n(r.remaining, u), it.cas, it.status]
            for j, v in enumerate(vals):
                cell = _Item(v)
                if j in (3, 6, 7, 8):
                    num = {3: it.quantity, 6: r.used, 7: r.n_used, 8: r.remaining}[j]
                    if num is not None:
                        cell.setData(Qt.UserRole, float(num))
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                cell.setData(Qt.UserRole + 1, i)
                if r.level in LEVEL_COLOR:
                    cell.setBackground(LEVEL_COLOR[r.level])
                    cell.setForeground(QColor(0, 0, 0))
                if j == 8 and r.level == "empty":
                    cell.setToolTip("Below zero: the quantity in elabFTW is probably out of date.")
                elif j == 2 and not it.containers:
                    cell.setToolTip("No container in elabFTW: neither place nor quantity is known.")
                t.setItem(i, j, cell)
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        for j in (0, 2):
            t.setColumnWidth(j, min(t.columnWidth(j), 340))
        n_low = sum(r.level in ("low", "empty") for r in self._shown)
        src = f"elabFTW, read {self._fetched_at.replace('T', ' ')}" if self._fetched_at else "no data yet"
        if not self._busy:
            self.status.setText(f"{len(self._shown)} resources shown, {n_low} low or empty  ·  {src}")
        self.show_uses()

    def _current(self) -> R.Row | None:
        items = self.table.selectedItems()
        if not items:
            return None
        k = items[0].data(Qt.UserRole + 1)
        return self._shown[k] if k is not None and 0 <= k < len(self._shown) else None

    def show_uses(self):
        r = self._current()
        uses = self.uses.get(r.item.id, []) if r else []
        since = r.item.since if r else ""
        self.use_label.setText(f"Growths that used “{r.item.title}”" if r else
                               "Growths that used the selected resource")
        self.use_table.setRowCount(len(uses))
        for i, u in enumerate(uses):
            amount = "1 piece" if u.what == "substrate" else (f"{u.amount:g} mg" if u.amount else "mass missing")
            counted = "yes" if (not since or (u.date and u.date >= since)) else "before eLab qty"
            for j, v in enumerate([u.sample, u.date, amount, u.what, counted]):
                self.use_table.setItem(i, j, QTableWidgetItem(v))
        self.use_table.resizeColumnsToContents()

    def open_in_elab(self):
        r = self._current()
        if r is None:
            return
        try:
            QDesktopServices.openUrl(QUrl(elab.entry_link(elab.load_config(), "items", r.item.id)))
        except Exception:
            pass
