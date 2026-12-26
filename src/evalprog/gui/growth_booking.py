"""Ask before anything of a new growth is subtracted from the elabFTW stock.

:func:`check` runs when the Database or the Resources tab is opened: it reads the lab book and the
inventory in the background and lists the growths that are not booked yet. Per sample a tick: ticked
is subtracted, unticked never (kept for the sample); 'Ask later' decides nothing.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.error
from datetime import date

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from evalprog import errlog
from evalprog.db import bookings as B
from evalprog.db import elab
from evalprog.db import growth_review as G
from evalprog.db import resources as R

from .db_widgets import BUS, current_db
from .widgets import info_label, settings, show_error

AUTO_KEY = "resources/auto_book"      # 'ask about new growths' (Resources tab)
PAUSE_S = 300                         # not more often than this when a tab is opened
YES, NO = "Subtract", "Do not subtract"

_last = 0.0
_job = None                           # running background job / open question


class _Job(QObject):
    done = Signal(object, object)     # result, error

    def __init__(self, fn, then):
        super().__init__()
        self.done.connect(then)

        def run():
            try:
                self.done.emit(fn(), None)
            except Exception as exc:  # noqa: BLE001
                self.done.emit(None, exc)

        threading.Thread(target=run, name="growth-booking", daemon=True).start()


def read(opener, start: str | None = None):
    """(stock, reviews, settings): sync the lab book, read the inventory and the new entries."""
    cfg = elab.load_config()
    client = elab.Client(cfg)
    db = opener()                     # own connection: sqlite objects are per thread
    try:
        if db.readonly:
            raise RuntimeError(db.readonly_reason)
        elab.sync(db, log=None)
        stock = R.refresh(cfg)
        cands = []
        for c in G.candidates(db, stock, start):
            try:
                mark = G.entry_mark(client, c.kind, c.elab_id)
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 404):
                    raise                     # one entry deleted or not readable: ask about the others
                errlog.log.warning("growth of %s: entry %s cannot be read (%s)", c.sample, c.elab_id, exc)
                continue
            if mark is False:                 # said at the entry: never subtract
                R.set_booking(db, c.sample, False)
            else:
                cands.append(c)
        st = R.load_settings(db)
    finally:
        db.close()
    reviews = [G.review(c, client.entity(c.kind, c.elab_id).get("body") or "", stock, st) for c in cands]
    return stock, [r for r in reviews if r.lines], st


def check(parent, force: bool = False, client_factory=None, quiet: bool = False):
    """Read the lab book and ask about new growths. ``force``: by button, also says when there is
    nothing (unless ``quiet``) and ignores the pause and the switch."""
    global _last, _job
    if _job is not None:
        return
    if not force:
        if os.environ.get("EVALPROG_SMOKE") or os.environ.get("EVALPROG_NO_SYNC"):
            return
        if time.monotonic() - _last < PAUSE_S and _last:
            return
        if str(settings().value(AUTO_KEY, "true")).lower() != "true":
            return
    try:
        db = current_db()
        if db.readonly or not elab.is_configured(elab.load_config()):
            if force:
                QMessageBox.information(parent, "New growths", "Needs elabFTW and a writable sample database.")
            return
    except Exception:  # noqa: BLE001
        return
    _last = time.monotonic()

    def then(result, err):
        global _job
        try:
            if err is not None:
                if force:
                    show_error(parent, "New growths", err)
                return
            BUS.changed.emit()
            stock, reviews, st = result
            if not reviews:
                if force and not quiet:
                    QMessageBox.information(parent, "New growths", "Nothing to book.")
                return
            dlg = GrowthDialog(reviews, stock, parent)
            if dlg.exec() != QDialog.Accepted:
                return
            answers = dlg.answers()
            bookings = apply(current_db(), answers)
            marks = [(rv, choice == YES) for rv, choice, _lines in answers]
            if marks:
                _job = _Job(lambda: _write((client_factory or B.writer)(), marks, bookings), booked)
                return
        except Exception as exc:  # noqa: BLE001
            show_error(parent, "New growths", exc)
        _job = None

    def booked(result, err):
        global _job
        _job = None
        if err is not None:
            show_error(parent, "Booking", err)
            return
        done, errors, unmarked, asked = result
        if not asked and not unmarked:          # nothing ticked
            return
        msg = "Subtracted in elabFTW:\n" + "\n".join("• " + t for t in done) if done else "Nothing was subtracted."
        if errors:
            msg += "\n\nFailed (asked again next time):\n" + "\n".join(f"• {b.text()}: {e}" for b, e in errors)
        if unmarked:
            msg += "\n\nComment at the entry not written (the choice is kept in the database): " + "; ".join(unmarked)
        QMessageBox.information(parent, "Booking", msg)
        getattr(parent, "reload", lambda: None)()

    _job = _Job(lambda: read(db.reopen), then)


def _write(client, marks: list, bookings: list):
    """Comment the decision at each entry, then subtract. Returns (done, errors, not commented, asked)."""
    unmarked = []
    for rv, subtract in marks:
        try:
            G.set_entry_mark(client, rv.kind, rv.elab_id, subtract)
        except Exception as exc:  # noqa: BLE001
            unmarked.append(f"{rv.sample} ({exc})")
    done, errors, _keys = B.book_all(client, bookings)
    return done, errors, unmarked, bool(bookings)


def apply(db, answers: list) -> list[B.Booking]:
    """Keep the decisions; returns what has to be subtracted. ``answers``: (review, choice,
    [(line, item or None, amount or None)])."""
    out = []
    for rv, choice, lines in answers:
        if choice == NO:
            R.set_booking(db, rv.sample, False)
            if R.substrate_choice(db, rv.sample) != R.SUB_BOOKED:
                R.set_substrate_choice(db, rv.sample, R.SUB_NO)
        if choice != YES:
            continue
        for line, item, amount in lines:
            if item is None or not amount:
                continue                       # stays open, asked again
            if line.item_id is None and line.name:
                st = R.load_settings(db)       # keep the assignment made by hand
                st["alias"][R.alias_key("sub" if line.slot == "substrate" else "chem", line.name)] = item.id
                R.save_settings(db, st)
            out.append(B.Booking(item.id, item.title, rv.sample, line.slot, amount,
                                 rv.date or date.today().isoformat()))
    return out


class GrowthDialog(QDialog):
    def __init__(self, reviews: list, stock: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New growths: subtract from the stock?")
        self.stock = sorted(stock, key=lambda s: s.title.lower())
        self.rows = []                          # (review, choice box, [(line, item box, mass, stock label)])
        inner = QWidget()
        il = QVBoxLayout(inner)
        for rv in reviews:
            box = QGroupBox()
            g = QGridLayout(box)
            choice = QCheckBox("subtract from the stock")
            choice.setChecked(True)
            choice.toggled.connect(lambda _on: self._update())
            head = QHBoxLayout()
            head.addWidget(QLabel(f"<b>{rv.sample}</b>  ({rv.date or 'no date'})"))
            head.addStretch(1)
            head.addWidget(choice)
            g.addLayout(head, 0, 0, 1, 5)
            fields = []
            row = 1
            for line in rv.lines:
                sub = line.slot == "substrate"
                cb = QComboBox()
                cb.addItem("(not assigned)", None)
                for s in self.stock:
                    if s.kind == ("substrate" if sub else "chemical"):
                        cb.addItem(s.title, s)
                cb.setCurrentIndex(next((i for i in range(1, cb.count()) if cb.itemData(i).id == line.item_id), 0))
                if line.item_id is not None and cb.currentIndex() == 0:    # linked resource of another category
                    item = next((s for s in self.stock if s.id == line.item_id), None)
                    if item is not None:
                        cb.addItem(item.title, item)
                        cb.setCurrentIndex(cb.count() - 1)
                mass = QLineEdit("" if line.amount is None else f"{line.amount:g}".replace(".", ","))
                mass.setFixedWidth(80)
                mass.setReadOnly(sub)
                cb.currentIndexChanged.connect(lambda _i: self._update())
                mass.textChanged.connect(lambda _t: self._update())
                left = QLabel()
                g.addWidget(QLabel(line.slot), row, 0)
                g.addWidget(cb, row, 1)
                g.addWidget(mass, row, 2)
                g.addWidget(QLabel("piece" if sub else "mg"), row, 3)
                g.addWidget(left, row, 4)
                row += 1
                if line.problems:
                    note = info_label(f"⚠ {'; '.join(line.problems)}. In the entry: “{line.text}”")
                    note.setStyleSheet("color: #b36b00;")
                    g.addWidget(note, row, 1, 1, 4)
                    row += 1
                fields.append((line, cb, mass, left))
            il.addWidget(box)
            self.rows.append((rv, choice, fields))
        il.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(inner)
        lay = QVBoxLayout(self)
        lay.addWidget(info_label(f"{len(reviews)} growth(s) not booked yet. Ticked growths are subtracted with OK, "
                                 "unticked ones never. Rows without a chemical or mass are not booked and asked again."))
        every = QHBoxLayout()
        for text, on in (("All yes", True), ("All no", False)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, v=on: [c.setChecked(v) for _rv, c, _f in self.rows])
            every.addWidget(b)
        every.addStretch(1)
        lay.addLayout(every)
        lay.addWidget(area, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("OK")
        bb.button(QDialogButtonBox.Ok).setAutoDefault(False)
        later = bb.button(QDialogButtonBox.Cancel)
        later.setText("Ask later")
        later.setDefault(True)               # Enter must not book
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(760, 560)
        self._update()

    @staticmethod
    def _amount(edit) -> float | None:
        try:
            v = float(edit.text().strip().replace(",", "."))
        except ValueError:
            return None
        return v if 0 < v < 1e5 else None

    def _update(self):
        """Stock before -> after, counted over all rows that will be subtracted."""
        taken: dict[int, float] = {}
        for _rv, choice, fields in self.rows:
            for line, cb, mass, left in fields:
                item, amount = cb.currentData(), self._amount(mass)
                left.setText("")
                if item is None or item.quantity is None:
                    continue
                use = R.to_unit(amount or 0.0, line.slot, item.unit)
                if use is None:
                    left.setText(f"stock {item.quantity:g} {item.unit}")
                    continue
                before = item.quantity - taken.get(item.id, 0.0)
                if choice.isChecked() and amount:
                    taken[item.id] = taken.get(item.id, 0.0) + use
                    left.setText(f"stock {before:g} → {before - use:g} {item.unit}")
                else:
                    left.setText(f"stock {before:g} {item.unit}")

    def answers(self) -> list:
        return [(rv, YES if choice.isChecked() else NO, [(line, cb.currentData(), self._amount(mass))
                                             for line, cb, mass, _ in fields])
                for rv, choice, fields in self.rows]
