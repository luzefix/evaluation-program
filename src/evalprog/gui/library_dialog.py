"""Dialog: take the orientation / contacts from the sample library of the lab book (read only)."""

from __future__ import annotations

from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from evalprog.core import harmonics as hh
from evalprog.db import library

from .widgets import combo, settings


class LibraryDialog(QDialog):
    """Choose a sample (row of the library). ``files``: the measurement files that get the orientation."""

    def __init__(self, client, libs: list, files: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Orientation from the lab-book sample library")
        self.resize(900, 460)
        self.client, self.libs, self.files = client, libs, files
        self.rows: list = []
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.cb_lib = combo([f"{t}  (#{i})" for _, i, t in libs])
        last = settings().value("library_id")
        for k, (_, i, _) in enumerate(libs):
            if str(i) == str(last):
                self.cb_lib.setCurrentIndex(k)
        b_load = QPushButton("Load")
        b_load.clicked.connect(self.load)
        top.addWidget(QLabel("Library entry:"))
        top.addWidget(self.cb_lib, 1)
        top.addWidget(b_load)
        lay.addLayout(top)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Sample", "contacted", "Orientation (library)", "j ∥ / H ∥ / normal",
                                              "H vs j", "Contacts"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table, 1)
        self.chk_match = QCheckBox("Take each file's sample from its name (newest contacting); "
                                   "the selected row is used for files without a match")
        self.chk_match.setChecked(True)
        lay.addWidget(self.chk_match)
        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Apply")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        if libs:
            self.load()

    def load(self):
        kind, eid, _ = self.libs[self.cb_lib.currentIndex()]
        try:
            self.rows = library.load_library(self.client, kind, eid)
        except Exception as exc:       # network / permission: shown, the dialog stays open
            self.lbl.setText(f"Library could not be read: {exc}")
            return
        settings().setValue("library_id", eid)
        self.table.setRowCount(len(self.rows))
        for r, row in enumerate(self.rows):
            o = hh.orientation_from_library(row)
            vals = [row["name"], row.get("contacted", ""), row.get("crystal_txt", ""),
                    "  /  ".join(x for x in (o.j_axis, o.H_axis, o.normal) if x) or "–", o.relation() or "–",
                    row.get("wiring_txt", "")]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        with_crystal = sum(1 for r in self.rows if r["crystal"])
        matched = sum(1 for p in self.files if library.match_rows(self.rows, p.name))
        self.lbl.setText(f"{len(self.rows)} library rows, {with_crystal} with crystal data. "
                         f"{matched} of {len(self.files)} file name(s) contain a sample of the library.")
        if self.rows and not self.table.selectedItems():
            self.table.selectRow(0)

    def selected_row(self):
        r = self.table.currentRow()
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def assignments(self, targets: list) -> dict:
        """path -> Orientation for the target files (None if there is nothing for a file)."""
        out = {}
        sel = self.selected_row()
        for p in targets:
            row = None
            if self.chk_match.isChecked():
                m = library.match_rows(self.rows, p.name)
                row = m[0] if m else None
            row = row or sel
            out[p] = hh.orientation_from_library(row) if row else None
        return out
