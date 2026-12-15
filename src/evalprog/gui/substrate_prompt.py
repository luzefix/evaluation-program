"""Ask whether a new thin-film sample took a substrate (STO BOE) from the stock.

Old growths that are entered later must not lower the substrate count, so nothing is subtracted
without a Yes. The answer is kept per sample in the resource settings of the sample database
(:func:`evalprog.db.resources.substrate_choice`); the automatic booking of the Resources tab
follows it and asks the same question for growths it finds that nobody was asked about.
"""

from __future__ import annotations

from datetime import date

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QLabel, QMessageBox, QScrollArea,
                               QVBoxLayout, QWidget)

from evalprog.db import bookings as B
from evalprog.db import resources as R

FALLBACK_TITLE = "STO (001) BOE terminated"


def _stock(db) -> list[R.StockItem]:
    """Inventory as the Resources tab keeps it (sample database, else this PC's cache, the newer one)."""
    stock, fetched = [], ""
    try:
        stock, fetched = R.load_from_db(db)
    except Exception:  # noqa: BLE001
        pass
    local, lf = R.load_cache()
    return local if local and lf > fetched else stock


def ask_new_sample(parent, sample: str, client=None) -> str:
    """After a new thin-film sample (entry) was created: ask whether one STO BOE substrate is
    subtracted in elabFTW (default No). Yes books it right away with ``client`` (else the booking
    user's key). Returns a short status text ('' if nothing was asked)."""
    if not sample:
        return ""
    from .db_widgets import current_db
    try:
        db = current_db()
        if R.substrate_choice(db, sample) is not None:      # asked before (same sample again)
            return ""
    except Exception:  # noqa: BLE001
        db = None
    item = R.default_substrate(_stock(db)) if db is not None else None
    title = item.title if item else FALLBACK_TITLE
    box = QMessageBox(QMessageBox.Question, "Substrate from the stock",
                      f"New thin-film sample <b>{sample}</b>.<br><br>"
                      f"Subtract one substrate <b>{title}</b> from the stock in elabFTW?<br><br>"
                      "Choose <b>No</b> when you enter an old growth: its substrate was taken long ago.",
                      QMessageBox.Yes | QMessageBox.No, parent)
    box.setDefaultButton(QMessageBox.No)
    box.setEscapeButton(QMessageBox.No)
    yes = box.exec() == QMessageBox.Yes
    choice = R.SUB_YES if yes else R.SUB_NO
    msg = "no substrate subtracted" if not yes else ""
    if yes:
        if item is None:
            msg = (f"no '{FALLBACK_TITLE}' in the stock list yet (open the Resources tab once): the "
                   "substrate is subtracted by the automatic booking when the growth has its substrate")
        else:
            try:
                txt = B.book_substrate(client or B.writer(), item, sample, date.today().isoformat())
                choice = R.SUB_BOOKED
                msg = f"1 × {item.title} subtracted in elabFTW" if txt else f"{item.title} was booked before"
            except Exception as exc:  # noqa: BLE001
                msg = f"subtracting the substrate failed ({exc}); the automatic booking tries again"
                QMessageBox.warning(parent, "Substrate from the stock", f"Subtracting the substrate failed:\n{exc}")
    if db is not None:
        try:
            if db.readonly:
                raise PermissionError("the sample database is read-only")
            R.set_substrate_choice(db, sample, choice)
        except Exception as exc:  # noqa: BLE001
            msg += f"; answer not saved ({exc})"
    return msg


class SubstrateDecisionDialog(QDialog):
    """Growths found by the automatic booking whose substrate nobody decided on: tick the ones that
    took a substrate from the stock (all unticked = old data)."""

    def __init__(self, todo: list[B.Booking], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Substrates of new growths")
        lay = QVBoxLayout(self)
        lab = QLabel("These growths would subtract one substrate each from the stock in elabFTW. "
                     "Tick only the ones that really took a substrate now; leave old growths (entered "
                     "later) unticked. The answer is kept for each sample.")
        lab.setWordWrap(True)
        lay.addWidget(lab)
        inner = QWidget()
        il = QVBoxLayout(inner)
        self.checks: list[tuple[QCheckBox, B.Booking]] = []
        for b in todo:
            c = QCheckBox(f"{b.sample}  ({b.date}): 1 × {b.title}")
            il.addWidget(c)
            self.checks.append((c, b))
        il.addStretch(1)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(inner)
        lay.addWidget(sa)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Save answer")
        bb.button(QDialogButtonBox.Cancel).setText("Ask later")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(520, min(420, 160 + 26 * len(todo)))

    def answers(self) -> dict[str, bool]:
        """{sample: subtract a substrate?}"""
        return {b.sample: c.isChecked() for c, b in self.checks}
