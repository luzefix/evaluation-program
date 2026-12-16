"""Resources tab: substrates and precursors from the elabFTW inventory, with storage place and quantity.

Growths from :data:`evalprog.db.resources.BOOKING_START` on are subtracted in elabFTW automatically
(precursor masses once weighed, one substrate per growth); transfers (terminating substrates), uses and
deliveries are booked by hand. See :mod:`evalprog.db.bookings`."""

from __future__ import annotations

import os
import threading
from datetime import datetime

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from evalprog.db import bookings as B
from evalprog.db import elab
from evalprog.db import resources as R

from .widgets import PlotWidget, combo, group, hbox, info_label, scroll_panel, settings, show_error

SCOPES = ["Substrates + precursors + consumables", "Substrates", "Precursors (chemicals)", "Consumables",
          "All inventory", "Precursors + consumables (crystal growth)"]
SCOPE_KINDS = [("substrate", "chemical", "consumable"), ("substrate",), ("chemical",), ("consumable",), None,
               ("chemical", "consumable")]
COLS = ["Name", "Category", "Location", "eLab qty", "Unit", "Not booked yet", "Growths", "Est. left",
        "CAS", "Status", "Min"]
LEVEL_COLOR = {"empty": QColor(245, 190, 190), "low": QColor(255, 225, 160)}
USE_COLS = ["Sample", "Date", "Amount", "Slot", "Booking"]
AUTO_KEY = "resources/auto_book"


def _n(v, unit=""):
    if v is None:
        return ""
    if unit == R.PIECES or float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"


def _de(d: str) -> str:
    try:
        return datetime.strptime(d, "%Y-%m-%d").strftime("%d.%m.%Y")
    except ValueError:
        return d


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
    fetched = Signal(object, object)
    booked = Signal(object, object, object)       # done texts, [(booking, error)], booked keys


# ---------------------------------------------------------------- dialogs
class ChangeDialog(QDialog):
    """One dialog for the three manual changes: transfer, use, delivery."""

    def __init__(self, mode: str, stock: list[R.StockItem], item: R.StockItem | None, places, parent=None):
        super().__init__(parent)
        self.mode, self.stock = mode, stock
        self.setWindowTitle({"transfer": "Transfer substrates (e.g. terminate)", "use": "Book a use",
                             "delivery": "New delivery"}[mode])
        form = QFormLayout(self)
        subs = [s for s in stock if s.kind == "substrate"]
        pool = subs if mode == "transfer" else [s for s in stock if s.kind != "other"]
        self.cb_item = QComboBox()
        for s in pool:
            self.cb_item.addItem(f"{s.title}  ({_n(s.quantity, s.unit)} {s.unit})", s.id)
        if item is not None and self.cb_item.findData(item.id) >= 0:
            self.cb_item.setCurrentIndex(self.cb_item.findData(item.id))
        elif mode == "transfer":
            for i, s in enumerate(pool):
                if s.title.strip().lower() == "sto (001)":
                    self.cb_item.setCurrentIndex(i)
        form.addRow("From" if mode == "transfer" else "Resource", self.cb_item)
        self.cb_dst = QComboBox()
        if mode == "transfer":
            for s in subs:
                self.cb_dst.addItem(s.title, s.id)
            src = self.item()
            guess = next((s for s in subs if src and s.id != src.id and s.title.lower().startswith(
                src.title.lower()) and "boe" in s.title.lower()), None)
            if guess is not None:
                self.cb_dst.setCurrentIndex(self.cb_dst.findData(guess.id))
            form.addRow("To", self.cb_dst)
        self.amount = QDoubleSpinBox()
        self.amount.setRange(0, 1e6)
        self.amount.setDecimals(0 if mode == "transfer" else 3)
        self.amount.setValue(1)
        self.unit = QComboBox()
        self.unit.addItems([R.PIECES] if mode == "transfer" else [R.PIECES, "mg", "g", "kg", "mL", "L"])
        self.cb_item.currentIndexChanged.connect(self._default_unit)
        self._default_unit()
        row = QHBoxLayout()
        row.addWidget(self.amount, 1)
        row.addWidget(self.unit)
        form.addRow("Amount", row)
        self.cb_place = QComboBox()
        if mode == "delivery":
            for sid, path in places:
                self.cb_place.addItem(path, sid)
            form.addRow("Storage place", self.cb_place)
        self.note = QLineEdit()
        self.note.setPlaceholderText("e.g. batch OD071, BOE 30 s" if mode == "transfer" else "optional")
        form.addRow("Note", self.note)
        form.addRow(info_label("This changes the quantity in elabFTW and leaves a comment on the resource."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Write to elabFTW")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def item(self) -> R.StockItem | None:
        iid = self.cb_item.currentData()
        return next((s for s in self.stock if s.id == iid), None)

    def dst(self) -> R.StockItem | None:
        iid = self.cb_dst.currentData()
        return next((s for s in self.stock if s.id == iid), None)

    def _default_unit(self):
        it = self.item()
        if it is not None and it.unit and self.unit.findText(it.unit) >= 0:
            self.unit.setCurrentText(it.unit)

    def summary(self) -> str:
        it, a, u, note = self.item(), self.amount.value(), self.unit.currentText(), self.note.text().strip()
        if self.mode == "transfer":
            return f"{a:g} pieces from {it.title} to {self.dst().title}" + (f" ({note})" if note else "")
        if self.mode == "use":
            return f"−{a:g} {u} from {it.title}" + (f" ({note})" if note else "")
        return f"+{a:g} {u} of {it.title} into {self.cb_place.currentText()}" + (f" ({note})" if note else "")

    def run(self, client: elab.Client) -> str:
        it, a, u, note = self.item(), self.amount.value(), self.unit.currentText(), self.note.text().strip()
        if it is None or a <= 0:
            raise ValueError("Pick a resource and an amount above zero.")
        if self.mode == "transfer":
            dst = self.dst()
            if dst is None or dst.id == it.id:
                raise ValueError("Pick two different substrates.")
            return "; ".join(B.transfer(client, it, dst, a, note))
        if self.mode == "use":
            if u not in (R.PIECES, *R.MASS_MG):
                raise ValueError("Uses can be booked in pieces or in mg / g / kg.")
            return "; ".join(B.use(client, it, a, u, note))
        return B.deliver(client, it, a, u, int(self.cb_place.currentData()), note)


class CantileverStockDialog(QDialog):
    """New resource for a cantilever type, or a first container counted in pieces for an existing one."""

    def __init__(self, kind: str, places, title: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{kind} cantilevers in elabFTW")
        form = QFormLayout(self)
        self.name = QLineEdit(title or f"Cantilever {kind}")
        self.name.setEnabled(title is None)
        form.addRow("Resource", self.name)
        self.cb_place = QComboBox()
        afm = [p for p in places if "afm" in p[1].lower()]
        for sid, path in afm + [p for p in places if p not in afm]:
            self.cb_place.addItem(path, sid)
        form.addRow("Storage place", self.cb_place)
        self.count = QDoubleSpinBox()
        self.count.setRange(1, 10000)
        self.count.setDecimals(0)
        self.count.setValue(10)
        form.addRow("Pieces before this change", self.count)
        form.addRow(info_label("Count the box including the cantilever you just mounted: that one is "
                               "subtracted right after."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Write to elabFTW")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)


# ---------------------------------------------------------------- the tab
class ResourcesTab(QWidget):
    def __init__(self, db=None, parent=None):
        super().__init__(parent)
        self._db = db                      # callable -> Database (None: current_db)
        self.stock: list[R.StockItem] = []
        self.uses: dict[int, list[R.Use]] = {}
        self.rows: list[R.Row] = []
        self.settings_data: dict = {"min": {}, "alias": {}, "substrate": {}}
        self.unmatched: list[R.Unmatched] = []
        self._shown: list[R.Row] = []
        self._sig = _Done()
        self._sig.fetched.connect(self._fetched)
        self._sig.booked.connect(self._booked)
        self._busy = False
        self._booking = False
        self._failed: set[str] = set()       # bookings that failed in this session: not retried
        self._ask_later: set[str] = set()    # substrate question put off ('Ask later') in this session
        self.client_factory = B.writer        # tests replace it
        # automatic booking: not in tests / smoke runs (they set these variables)
        self.auto_allowed = not (os.environ.get("EVALPROG_SMOKE") or os.environ.get("EVALPROG_NO_SYNC"))

        # left control panel, table on the right: same layout as the Database tab
        panel, lay = scroll_panel(400)
        self.lbl_src = info_label("")
        self.b_reload = QPushButton("Reload from elabFTW")
        self.b_open = QPushButton("Open in elabFTW")
        self.b_open.setToolTip("The selected resource in elabFTW (double-click a row does the same)")
        lay.addWidget(group("Inventory (elabFTW)", [self.lbl_src, hbox(self.b_reload, self.b_open)]))

        self.scope = combo(SCOPES)
        from evalprog import profile
        self.scope.setCurrentIndex(profile.resource_scope())      # default filter of the workspace
        self.search = QLineEdit()
        self.search.setPlaceholderText("name, place, CAS …")
        self.search.setClearButtonEnabled(True)
        self.low_only = QCheckBox("only low / empty")
        lay.addWidget(group("Filter", [("Show", self.scope), ("Search", self.search), self.low_only]))

        self.chk_auto = QCheckBox(f"book new growths automatically (from {_de(R.BOOKING_START)})")
        self.chk_auto.setChecked(str(settings().value(AUTO_KEY, "true")).lower() == "true")
        self.chk_auto.setToolTip("Precursor masses (once weighed) and one substrate per growth entry dated on or "
                                 "after the start are subtracted in elabFTW, each only once (marked by a "
                                 "comment on the resource). Older growths are ignored. The substrate only "
                                 "after a Yes for the sample (asked when it is created, or here).")
        self.b_book = QPushButton("Book growths now …")
        self.status = info_label("")
        lay.addWidget(group("Booking of growths", [self.chk_auto, self.b_book, self.status]))

        self.b_transfer = QPushButton("Terminate / transfer substrates …")
        self.b_use = QPushButton("Book a use …")
        self.b_delivery = QPushButton("New delivery …")
        lay.addWidget(group("Change stock in elabFTW", [self.b_transfer, hbox(self.b_use, self.b_delivery)]))
        self.b_cant = {}
        for kind in R.CANTILEVERS:
            b = QPushButton(f"{kind} changed (−1)")
            b.setToolTip(f"Press after mounting a new {kind} cantilever at the AFM: 1 piece is subtracted from "
                         f"the {kind} resource in elabFTW (with a comment). Undo with 'Cancel a booking …'.")
            b.clicked.connect(lambda _=False, k=kind: self.cantilever_changed(k))
            self.b_cant[kind] = b
        self.lbl_cant = info_label("")
        lay.addWidget(group("AFM cantilever changed", [hbox(*self.b_cant.values()), self.lbl_cant]))
        self.b_min = QPushButton("Set reorder limit …")
        self.b_min.setToolTip("Own minimum for the selected resource (in its unit): at or below it the row turns "
                              "'low'. Kept in the sample database, shared like the inventory.")
        self.b_count = QPushButton("Count stock …")
        self.b_count.setToolTip("Stocktaking: set a container of the selected resource to the counted quantity "
                                "(the difference is written as a comment in elabFTW).")
        self.b_cancel = QPushButton("Cancel a booking …")
        self.b_cancel.setToolTip("Give a growth booking of the selected resource back (growth deleted or wrong).")
        self.b_unmatched = QPushButton("Unassigned names …")
        self.b_unmatched.setToolTip("Precursor / substrate names of growths that match no resource: they are "
                                    "not booked. Assign them by hand here.")
        lay.addWidget(group("Manage stock", [hbox(self.b_min, self.b_count),
                                             hbox(self.b_cancel, self.b_unmatched)]))
        lay.addWidget(group("How it works", [info_label(
            f"elabFTW stays the source. 'eLab qty' is what its containers say. Growths from "
            f"{_de(R.BOOKING_START)} on are subtracted there automatically (precursors once weighed, one "
            "substrate per growth, only if you said Yes to the question for that sample: No for old growths "
            "entered later); 'Not booked yet' and 'Est. left' show what is still waiting. Older growths "
            "are not counted. Every change leaves a comment on the resource in elabFTW. The inventory is kept "
            "in the sample database (on the chair drive when it is shared).")]))

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.AscendingOrder)     # by category, rows come sorted by name
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setSectionsMovable(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.lbl_count = QLabel("")
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.lbl_count)
        tl.addWidget(self.table)
        low = QWidget()
        ll = QVBoxLayout(low)
        ll.setContentsMargins(0, 0, 0, 0)
        self.use_label = QLabel("Growths that used the selected resource")
        ll.addWidget(self.use_label)
        self.use_table = QTableWidget(0, len(USE_COLS))
        self.use_table.setHorizontalHeaderLabels(USE_COLS)
        self.use_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.use_table.setAlternatingRowColors(True)
        self.use_table.verticalHeader().setVisible(False)
        self.use_table.horizontalHeader().setStretchLastSection(True)
        ll.addWidget(self.use_table)
        self.plot_mode = combo(["Selected resource: stock + consumption", "All shown resources: stock (relative)",
                                "All shown resources: consumption by growths"])
        self.plot_mode.setToolTip("Stock = quantity in the eLab containers, logged at every change since the "
                                  "log exists. Consumption = running sum of the growths that used the resource.")
        self.plot = PlotWidget(figsize=(8, 4))
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.plot_mode)
        pl.addWidget(self.plot)
        self.lower = QTabWidget()
        self.lower.addTab(low, "Growths")
        self.lower.addTab(pw, "Stock and consumption over time")
        right = QSplitter(Qt.Vertical)
        right.addWidget(top)
        right.addWidget(self.lower)
        right.setSizes([600, 250])
        main = QHBoxLayout(self)
        main.addWidget(panel)
        main.addWidget(right, 1)

        self.scope.currentIndexChanged.connect(self.fill)
        self.search.textChanged.connect(self.fill)
        self.low_only.toggled.connect(self.fill)
        self.plot_mode.currentIndexChanged.connect(self.draw_plot)
        self.lower.currentChanged.connect(self.draw_plot)
        self.b_reload.clicked.connect(self.reload)
        self.b_open.clicked.connect(self.open_in_elab)
        self.b_transfer.clicked.connect(lambda: self.change("transfer"))
        self.b_use.clicked.connect(lambda: self.change("use"))
        self.b_delivery.clicked.connect(lambda: self.change("delivery"))
        self.b_book.clicked.connect(lambda: self.book_now(ask=True))
        self.b_min.clicked.connect(self.set_minimum)
        self.b_count.clicked.connect(self.count_stock)
        self.b_cancel.clicked.connect(self.cancel_booking)
        self.b_unmatched.clicked.connect(self.assign_unmatched)
        self.chk_auto.toggled.connect(lambda on: settings().setValue(AUTO_KEY, "true" if on else "false"))
        self.table.itemSelectionChanged.connect(self.show_uses)
        self.table.itemDoubleClicked.connect(lambda *_: self.open_in_elab())

        # database changed (elabFTW sync, new sample): recompute and book new growths
        self._db_timer = QTimer(self, singleShot=True, interval=3000)
        self._db_timer.timeout.connect(self._db_changed)
        try:
            from .db_widgets import BUS
            BUS.changed.connect(self._db_timer.start)
        except Exception:
            pass

        self._load_stored()
        self.recompute()
        if not os.environ.get("EVALPROG_SMOKE") and not os.environ.get("EVALPROG_NO_SYNC"):
            QTimer.singleShot(10000, self.reload)         # program start: inventory + automatic booking

    # ------------------------------------------------------------ data
    def _database(self):
        if self._db is not None:
            return self._db()
        from .db_widgets import current_db
        return current_db()

    def _load_stored(self):
        """Inventory from the sample database (shared on the chair drive), else this PC's cache."""
        stock, fetched = [], ""
        try:
            stock, fetched = R.load_from_db(self._database())
        except Exception:
            pass
        local, lf = R.load_cache()
        if local and lf > fetched:
            stock, fetched = local, lf
        self.stock, self._fetched_at = stock, fetched
        self._stored_in = ""

    def _store(self):
        """Keep the inventory in the sample database (not possible read-only / offline: cache only)."""
        try:
            db = self._database()
            if db.readonly:
                return
            R.save_to_db(db, self.stock)
            R.log_snapshot(db, self.stock)
            self._stored_in = str(getattr(db, "shared_path", None) or db.path)
        except Exception:
            pass

    def recompute(self):
        self.unmatched = []
        try:
            db = self._database()
            self.settings_data = R.load_settings(db)
            self.uses = (R.usage(db, self.stock, self.settings_data["alias"], self.unmatched)
                         if self.stock else {})
        except Exception as exc:          # database not reachable: show eLab numbers only
            self.uses = {}
            self.status.setText(f"Sample database not readable ({exc}); usage not subtracted.")
        self.rows = R.rows(self.stock, self.uses, self.settings_data["min"], R.substrate_skip(self.settings_data))
        self.b_unmatched.setText(f"Unassigned names ({len(self.unmatched)}) …" if self.unmatched
                                 else "Unassigned names …")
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
        R.refresh_in_background(lambda st, err: self._sig.fetched.emit(st, err))

    def _fetched(self, stock, err, auto=True):
        self._busy = False
        self.b_reload.setEnabled(True)
        if err is not None:
            self.status.setText(f"elabFTW not reachable ({err}). Showing the cache"
                                + (f" from {self._fetched_at}." if self._fetched_at else "."))
            return
        self.stock = stock
        self._fetched_at = datetime.now().isoformat(timespec="seconds")
        self._store()
        self.recompute()
        if auto:
            self.book_now(ask=False)

    def _db_changed(self):
        self.recompute()
        self.book_now(ask=False)

    # ------------------------------------------------------------ booking
    def pending(self) -> list[B.Booking]:
        try:
            todo = B.pending(self._database(), self.stock)
        except Exception:
            return []
        return [b for b in todo if b.key not in self._failed]

    def book_now(self, ask: bool = True):
        """Subtract the pending growths in elabFTW (automatic: only if switched on)."""
        if self._booking or self._busy or not self.stock:
            return
        if not ask and not (self.auto_allowed and self.chk_auto.isChecked()):
            return
        try:
            if self._database().readonly:
                return
        except Exception:
            return
        todo = self.pending()
        todo = self._decide_substrates(todo)
        if not todo:
            if ask:
                QMessageBox.information(self, "Book growths", "Nothing to book: every growth from "
                                        f"{_de(R.BOOKING_START)} on is booked in elabFTW.")
            return
        if ask:
            lst = "\n".join("• " + b.text() for b in todo[:30]) + ("\n…" if len(todo) > 30 else "")
            if QMessageBox.question(self, "Book growths", f"Subtract in elabFTW:\n\n{lst}") != QMessageBox.Yes:
                return
        try:
            client = self.client_factory()
        except Exception as exc:
            self.status.setText(f"Booking not possible: {exc}")
            return
        self._booking = True
        self.status.setText(f"Booking {len(todo)} growth(s) in elabFTW …")

        def run():
            try:
                self._sig.booked.emit(*B.book_all(client, todo))
            except Exception as exc:
                self._sig.booked.emit([], [(None, str(exc))], [])

        threading.Thread(target=run, name="elab-booking", daemon=True).start()

    def _decide_substrates(self, todo: list[B.Booking]) -> list[B.Booking]:
        """Substrates of samples nobody was asked about (e.g. entries made directly in elabFTW): ask
        before booking them (default: not ticked = no substrate, as for old growths entered later)."""
        try:
            db = self._database()
            open_ = [b for b in B.undecided(db, todo) if b.key not in self._ask_later]
        except Exception:
            return [b for b in todo if b.slot != "substrate"]
        if not open_:
            return [b for b in todo if not (b.slot == "substrate" and b.key in self._ask_later)]
        from .substrate_prompt import SubstrateDecisionDialog
        dlg = SubstrateDecisionDialog(open_, self)
        self._booking = True                 # no second question while this one is open
        try:
            ok = dlg.exec() == QDialog.Accepted
        finally:
            self._booking = False
        if not ok:
            self._ask_later.update(b.key for b in open_)
            return [b for b in todo if not (b.slot == "substrate" and b.key in self._ask_later)]
        ans = dlg.answers()
        try:
            st = R.load_settings(db)
            for sample, yes in ans.items():
                st["substrate"][sample] = R.SUB_YES if yes else R.SUB_NO
            R.save_settings(db, st)
            self.settings_data = st
        except Exception as exc:
            show_error(self, "Resources", exc)
            self._ask_later.update(b.key for b in open_)
            return [b for b in todo if not (b.slot == "substrate" and b.key in self._ask_later)]
        self.recompute()
        return [b for b in todo if not (b.slot == "substrate" and not ans.get(b.sample, True))]

    def _booked(self, done, errors, keys):
        self._booking = False
        for b, _err in errors:              # not retried in this session
            if b is not None:
                self._failed.add(b.key)
        B.mark_booked(self.stock, keys)      # right away; the reload confirms it
        msg = f"Booked {len(done)} growth(s) in elabFTW."
        if errors:
            msg += f" {len(errors)} failed: " + " | ".join(
                (f"{b.text()}: {e}" if b is not None else e) for b, e in errors[:3])
        self._after_booking_msg = msg
        self.recompute()
        if done:                           # show the new quantities (pending is empty, no booking loop)
            self._busy = True
            R.refresh_in_background(lambda st, err: self._sig.fetched.emit(st, err))

    def change(self, mode: str):
        if not self.stock:
            QMessageBox.information(self, "Resources", "Load the inventory from elabFTW first.")
            return
        r = self._current()
        dlg = ChangeDialog(mode, self.stock, r.item if r else None, self._places(), self)
        if dlg.exec() != QDialog.Accepted:
            return
        if QMessageBox.question(self, dlg.windowTitle(), f"Write to elabFTW?\n\n{dlg.summary()}") != QMessageBox.Yes:
            return
        try:
            txt = dlg.run(self.client_factory())
        except Exception as exc:
            show_error(self, dlg.windowTitle(), exc)
            return
        self.status.setText(f"Written to elabFTW: {dlg.summary()}. {txt}")
        self.reload()

    def _places(self):
        return sorted({(c.storage_id, c.location) for s in self.stock for c in s.containers if c.storage_id},
                      key=lambda t: t[1].lower())

    # ------------------------------------------------------------ AFM cantilevers
    def _cantilever_item(self, kind: str, ask: bool = True) -> R.StockItem | None:
        """The resource holding ``kind`` cantilevers: assigned before, the only match, or picked (remembered)."""
        by_id = {s.id: s for s in self.stock}
        key = R.cantilever_alias(kind)
        iid = self.settings_data.get("alias", {}).get(key)
        if iid in by_id:
            return by_id[iid]
        cands = R.cantilever_candidates(self.stock, kind)
        if len(cands) <= 1 or not ask:
            return cands[0] if cands else None
        names = [f"{s.title}  ({_n(s.quantity, s.unit) or '?'} {s.unit})" for s in cands]
        name, ok = QInputDialog.getItem(self, f"{kind} cantilever", f"Which resource holds the {kind} cantilevers?",
                                        names, 0, False)
        if not ok:
            return None
        item = cands[names.index(name)]
        try:
            if not self._database().readonly:
                self.settings_data["alias"][key] = item.id
                self._save_settings()
        except Exception:
            pass
        return item

    def cantilever_changed(self, kind: str):
        """Button 'SSS / PPP changed': subtract one cantilever in elabFTW (resource or container created if missing)."""
        if not self.stock:
            QMessageBox.information(self, "Resources", "Load the inventory from elabFTW first.")
            return
        title = f"{kind} cantilever changed"
        item = self._cantilever_item(kind)
        new_item = new_box = None
        if item is None:
            if R.cantilever_candidates(self.stock, kind):
                return                                     # picking was cancelled
            if QMessageBox.question(self, title, f"There is no resource for {kind} cantilevers in elabFTW yet "
                                    "(no name containing '" + kind + "').\n\nCreate one now?") != QMessageBox.Yes:
                return
            dlg = CantileverStockDialog(kind, self._places(), None, self)
            if dlg.exec() != QDialog.Accepted or not dlg.name.text().strip():
                return
            new_item = dlg
        elif not any(c.unit == R.PIECES and c.qty is not None for c in item.containers):
            if QMessageBox.question(self, title, f"{item.title} has no container counted in pieces in elabFTW.\n\n"
                                    "Add one with the current count now?") != QMessageBox.Yes:
                return
            dlg = CantileverStockDialog(kind, self._places(), item.title, self)
            if dlg.exec() != QDialog.Accepted:
                return
            new_box = dlg
        else:
            q = item.quantity
            left = f"{_n(q, R.PIECES)} → {_n(q - 1, R.PIECES)} pieces" if q is not None else "−1 piece"
            if QMessageBox.question(self, title, f"New {kind} cantilever mounted at the AFM?\n\nSubtract 1 piece "
                                    f"of {item.title} in elabFTW ({left}).") != QMessageBox.Yes:
                return
        dlg = new_item or new_box
        if dlg is not None and dlg.cb_place.currentData() is None:
            QMessageBox.information(self, title, "No storage place is known from the inventory; add the resource "
                                    "in elabFTW by hand.")
            return
        try:
            client = self.client_factory()
            if new_item is not None:
                name = new_item.name.text().strip()
                iid = B.create_item(client, name)
                item = R.StockItem(iid, name, "Consumables")
            if dlg is not None:
                B.deliver(client, item, dlg.count.value(), R.PIECES, int(dlg.cb_place.currentData()),
                          f"{kind} cantilevers counted")
            txt = B.cantilever_change(client, item.id, item.title, kind)
        except Exception as exc:
            show_error(self, title, exc)
            self.reload()
            return
        if new_item is not None:
            try:
                if not self._database().readonly:
                    self.settings_data["alias"][R.cantilever_alias(kind)] = item.id
                    self._save_settings()
            except Exception:
                pass
        self.status.setText(f"Written to elabFTW: {txt}<br>Undo: select {item.title} → 'Cancel a booking …'.")
        self.reload()

    def _cantilever_text(self) -> str:
        out = []
        for kind in R.CANTILEVERS:
            it = self._cantilever_item(kind, ask=False)
            if it is None:
                out.append(f"{kind}: no resource yet")
            else:
                out.append(f"{kind}: {_n(it.quantity, R.PIECES) or '?'} left ({it.title})")
        return "<br>".join(out)

    # ------------------------------------------------------------ view
    def _visible(self, r: R.Row) -> bool:
        kinds = SCOPE_KINDS[max(self.scope.currentIndex(), 0)]
        if kinds is not None and r.item.kind not in kinds and not (
                "consumable" in kinds and R.is_cantilever(r.item.title)):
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
            vals = [it.title, it.category, "; ".join(it.locations) or "—", _n(it.quantity, u), u,
                    _n(r.used, u) if r.n_used else "", str(r.n_used) if r.n_used else "",
                    _n(r.remaining, u), it.cas, it.status, _n(r.minimum, u)]
            for j, v in enumerate(vals):
                cell = _Item(v)
                if j in (3, 5, 6, 7, 10):
                    num = {3: it.quantity, 5: r.used, 6: r.n_used, 7: r.remaining, 10: r.minimum}[j]
                    if num is not None:
                        cell.setData(Qt.UserRole, float(num))
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                cell.setData(Qt.UserRole + 1, i)
                if r.level in LEVEL_COLOR:
                    cell.setBackground(LEVEL_COLOR[r.level])
                    cell.setForeground(QColor(0, 0, 0))
                if j == 7 and r.level == "empty":
                    cell.setToolTip("Zero or below: the quantity in elabFTW is probably out of date.")
                elif j == 2 and not it.containers:
                    cell.setToolTip("No container in elabFTW: neither place nor quantity is known.")
                t.setItem(i, j, cell)
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        for j in (0, 2):
            t.setColumnWidth(j, min(t.columnWidth(j), 340))
        n_low = sum(r.level in ("low", "empty") for r in self._shown)
        self.lbl_count.setText(f"{len(self._shown)} resources, {n_low} low or empty")
        src = f"read {self._fetched_at.replace('T', ' ')}" if self._fetched_at else "not read yet"
        if getattr(self, "_stored_in", ""):
            src += f"<br>kept in {self._stored_in}"
        self.lbl_src.setText(src)
        self.lbl_cant.setText(self._cantilever_text())
        if not self._busy and not self._booking:
            extra = getattr(self, "_after_booking_msg", "")
            self._after_booking_msg = ""
            n_wait = sum(r.n_used for r in self.rows)
            self.status.setText((extra + "<br>" if extra else "") +
                                (f"{n_wait} use(s) not booked yet" if n_wait else "everything booked"))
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
        self.use_label.setText(f"Growths that used “{r.item.title}”" if r else
                               "Growths that used the selected resource")
        self.use_table.setRowCount(len(uses))
        for i, u in enumerate(uses):
            amount = "1 piece" if u.what == "substrate" else (f"{u.amount:g} mg" if u.amount else "mass missing")
            if not R.counts(u):
                state = f"before {_de(R.BOOKING_START)}: not counted"
            elif R.booking_key(u.sample, u.what) in r.item.booked:
                state = "booked in elabFTW"
            elif u.what == "substrate" and self.settings_data.get("substrate", {}).get(u.sample) == R.SUB_NO:
                state = "not counted (no substrate taken from the stock)"
            elif u.what == "substrate" and self.settings_data.get("substrate", {}).get(u.sample) == R.SUB_BOOKED:
                state = "booked in elabFTW when the sample was created"
            elif u.what != "substrate" and not u.amount:
                state = "waits for the weighed mass"
            else:
                state = "not booked yet"
            for j, v in enumerate([u.sample, u.date, amount, u.what, state]):
                self.use_table.setItem(i, j, QTableWidgetItem(v))
        self.use_table.resizeColumnsToContents()
        self.draw_plot()

    # ------------------------------------------------------------ plots over time
    @staticmethod
    def _dt(t: str):
        try:
            return datetime.fromisoformat(t.replace(" ", "T"))
        except ValueError:
            return None

    def _stock_log(self):
        try:
            return R.load_log(self._database())
        except Exception:
            return {}, []

    def draw_plot(self, *_):
        if self.lower.currentIndex() != 1:
            return                                   # only drawn while visible
        fig = self.plot.figure
        fig.clear()
        ax = fig.add_subplot(111)
        mode = self.plot_mode.currentIndex()
        names, log = self._stock_log()
        r = self._current()
        if mode == 0:
            if r is None:
                ax.text(0.5, 0.5, "Select a resource in the table", ha="center", va="center",
                        transform=ax.transAxes)
            else:
                it = r.item
                t, q = R.stock_series(log, it.id)
                t = [self._dt(x) for x in t]
                if t:
                    ax.step(t, q, where="post", marker="o", ms=4, label=f"stock in eLab ({it.unit})")
                ct, cq = R.consumption_series(it, self.uses.get(it.id, []))
                ct = [self._dt(x) for x in ct]
                if ct:
                    ax.step(ct, cq, where="post", marker="s", ms=3, color="tab:red",
                            label=f"cumulative use by growths ({it.unit})")
                ax.set_title(it.title)
                ax.set_ylabel(it.unit or "quantity")
                if not t and not ct:
                    ax.text(0.5, 0.5, "No history yet: it is logged at every reload from elabFTW",
                            ha="center", va="center", transform=ax.transAxes)
                else:
                    ax.legend(loc="best")
        else:
            n = 0
            for row in self._shown:
                it = row.item
                if mode == 1:
                    t, q = R.stock_series(log, it.id)
                    top = max(q) if q else 0
                    if not t or top <= 0:
                        continue
                    xs, ys = [self._dt(x) for x in t], [v / top * 100 for v in q]
                else:
                    ct, cq = R.consumption_series(it, self.uses.get(it.id, []))
                    if not ct:
                        continue
                    xs, ys = [self._dt(x) for x in ct], cq
                ax.step(xs, ys, where="post", marker="o", ms=3, label=it.title[:28])
                n += 1
            if n == 0:
                ax.text(0.5, 0.5, "No data for the resources shown (history is logged at every reload)",
                        ha="center", va="center", transform=ax.transAxes)
            else:
                ax.set_ylabel("stock / maximum logged (%)" if mode == 1 else "cumulative use (own unit per resource)")
                ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small", ncol=1)
        ax.set_xlabel("date")
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        self.plot.draw()

    # ------------------------------------------------------------ manage
    def _write_ok(self) -> bool:
        try:
            if self._database().readonly:
                QMessageBox.information(self, "Resources", "The sample database is read-only here.")
                return False
        except Exception:
            return False
        return True

    def _need_row(self) -> R.Row | None:
        r = self._current()
        if r is None:
            QMessageBox.information(self, "Resources", "Select a resource in the table first.")
        return r

    def _save_settings(self):
        try:
            db = self._database()
            # the substrate answers are written elsewhere too (new sample): keep the stored ones
            self.settings_data["substrate"] = {**self.settings_data.get("substrate", {}),
                                               **R.load_settings(db)["substrate"]}
            R.save_settings(db, self.settings_data)
        except Exception as exc:
            show_error(self, "Resources", exc)
        self.recompute()

    def set_minimum(self):
        r = self._need_row()
        if r is None or not self._write_ok():
            return
        it, key = r.item, str(r.item.id)
        cur = R._f(self.settings_data["min"].get(key))
        v, ok = QInputDialog.getDouble(self, "Reorder limit", f"{it.title}: low at or below … {it.unit or ''}\n"
                                       "(0 = remove the own limit)", cur or 0.0, 0.0, 1e9, 3)
        if not ok:
            return
        if v > 0:
            self.settings_data["min"][key] = v
        else:
            self.settings_data["min"].pop(key, None)
        self._save_settings()

    def count_stock(self):
        r = self._need_row()
        if r is None or not self._write_ok():
            return
        it = r.item
        if not it.containers:
            QMessageBox.information(self, "Count stock", "This resource has no container in elabFTW.")
            return
        names = [f"#{c.id}  {c.location or 'container'}  ({_n(c.qty, c.unit) or '?'} {c.unit})" for c in it.containers]
        name, ok = QInputDialog.getItem(self, "Count stock", f"{it.title}: which container?", names, 0, False)
        if not ok:
            return
        c = it.containers[names.index(name)]
        v, ok = QInputDialog.getDouble(self, "Count stock", f"Counted quantity in {c.unit}:", c.qty or 0.0, 0.0, 1e9, 3)
        if not ok:
            return
        note, _ = QInputDialog.getText(self, "Count stock", "Note (optional):")
        if QMessageBox.question(self, "Count stock", f"Write to elabFTW?\n\n{it.title}: {_n(c.qty, c.unit) or '?'} → "
                                f"{_n(v, c.unit)} {c.unit}") != QMessageBox.Yes:
            return
        try:
            txt = B.set_stock(self.client_factory(), it, c.id, v, note.strip())
        except Exception as exc:
            show_error(self, "Count stock", exc)
            return
        self.status.setText(f"Written to elabFTW: {txt}")
        self.reload()

    def cancel_booking(self):
        r = self._need_row()
        if r is None or not self._write_ok():
            return
        it = r.item
        if not it.booked:
            QMessageBox.information(self, "Cancel a booking", f"{it.title} has no growth booking.")
            return
        key, ok = QInputDialog.getItem(self, "Cancel a booking", f"{it.title}: which booking (sample/slot) is given back?",
                                       sorted(it.booked), 0, False)
        if not ok:
            return
        note, _ = QInputDialog.getText(self, "Cancel a booking", "Reason (optional):")
        if QMessageBox.question(self, "Cancel a booking", f"Add the booked amount of {key} back to {it.title} in "
                                "elabFTW? The growth is not booked again.") != QMessageBox.Yes:
            return
        try:
            txt = B.cancel(self.client_factory(), it, key, note.strip()) or "was cancelled before"
        except Exception as exc:
            show_error(self, "Cancel a booking", exc)
            return
        self.status.setText(f"Written to elabFTW: {txt}")
        self.reload()

    def assign_unmatched(self):
        if not self.unmatched:
            QMessageBox.information(self, "Unassigned names", "Every precursor and substrate of the counted growths "
                                    "matches a resource.")
            return
        if not self._write_ok():
            return
        groups: dict[tuple[str, str], list[R.Unmatched]] = {}
        for u in self.unmatched:
            groups.setdefault((u.kind, u.text), []).append(u)
        for (kind, text), us in sorted(groups.items()):
            pool = [s for s in self.stock if s.kind == ("chemical" if kind == "chem" else "substrate")]
            names = ["(leave unassigned)"] + [s.title for s in pool]
            samples = ", ".join(sorted({u.sample for u in us})[:5])
            name, ok = QInputDialog.getItem(self, "Unassigned names", f"{'Precursor' if kind == 'chem' else 'Substrate'} "
                                            f"“{text}” (growths: {samples}) belongs to which resource?", names, 0, False)
            if not ok:
                break
            if name != names[0]:
                self.settings_data["alias"][R.alias_key(kind, text)] = pool[names.index(name) - 1].id
        self._save_settings()

    def open_in_elab(self):
        r = self._current()
        if r is None:
            return
        try:
            QDesktopServices.openUrl(QUrl(elab.entry_link(elab.load_config(), "items", r.item.id)))
        except Exception:
            pass
