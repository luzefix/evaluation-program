"""Models in the lab book (eLabFTW): saved as attachments of the sample's entry and loaded from there, so that
another computer (for example the one at the PPMS) finds them by the sample name.

The calling program supplies the connection. LabBook(client, entry, save):
    client()     its eLabFTW client with entities(kind), _get(path), upload(kind, id, path, comment),
                 download(kind, id, upload id) -> bytes
    entry(name)  known entry (kind, id) of a sample or None
    save         False: loading only
    entries(client)  all experiments for the list
Only attachments are added; the text of the entry is never changed and nothing is deleted."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox, QHeaderView, QInputDialog, QLineEdit,
    QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

SUFFIX = ".lam3d"
MAX_BYTES = 5 * 1000 * 1000
TITLE = "Lab book"


@dataclass
class LabBook:
    client: Callable
    entry: Callable = lambda name: None
    save: bool = True
    entries: Callable = lambda client: client.entities("experiments")


def file_stem(name: str, now: datetime | None = None) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in name)
    return f"{safe}_lamella_{now or datetime.now():%Y%m%d-%H%M%S}"


def models(client, kind: str, eid: int) -> list[dict]:
    """Attached models of an entry, newest first."""
    ups = [u for u in client._get(f"{kind}/{int(eid)}/uploads") or []
           if str(u.get("real_name") or "").lower().endswith(SUFFIX)]
    return sorted(ups, key=lambda u: int(u.get("id") or 0), reverse=True)


class _Wait:
    def __enter__(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)

    def __exit__(self, *a):
        QApplication.restoreOverrideCursor()


class EntryPicker(QDialog):
    """Choose an experiment; the list starts with the entries that contain the sample name."""

    def __init__(self, parent, entries, name=""):
        super().__init__(parent)
        self.setWindowTitle("Choose the lab book entry of the sample")
        self.resize(760, 460)
        lay = QVBoxLayout(self)
        self.search = QLineEdit(name); self.search.setPlaceholderText("Search title, date, owner, ID")
        lay.addWidget(self.search)
        self.table = QTableWidget(len(entries), 4)
        self.table.setHorizontalHeaderLabels(["ID", "Title", "Date", "Owner"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for i, e in enumerate(entries):
            for j, t in enumerate((e.get("id"), e.get("title"), str(e.get("date") or "")[:10], e.get("fullname"))):
                self.table.setItem(i, j, QTableWidgetItem(str(t or "")))
        self.table.doubleClicked.connect(self.accept)
        lay.addWidget(self.table)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.search.textChanged.connect(self._filter)
        self._filter()

    def _filter(self, *_):
        words = self.search.text().lower().split()
        shown = []
        for i in range(self.table.rowCount()):
            hay = " ".join(self.table.item(i, j).text() for j in range(4)).lower()
            ok = all(w in hay for w in words)
            self.table.setRowHidden(i, not ok)
            if ok:
                shown.append(i)
        self.table.clearSelection()
        if len(shown) == 1:                         # several hits: the user has to choose
            self.table.selectRow(shown[0])

    def target(self):
        rows = [r.row() for r in self.table.selectionModel().selectedRows() if not self.table.isRowHidden(r.row())]
        return ("experiments", int(self.table.item(rows[0], 0).text())) if rows else None

    def accept(self):
        if self.target() is None:
            QMessageBox.information(self, TITLE, "Choose an entry in the list.")
            return
        super().accept()


def find_entry(parent, book: LabBook, client, name: str):
    """(kind, id) of the sample's entry: the one known to the program, else chosen in a list."""
    known = book.entry(name) if name else None
    if known:
        return known
    with _Wait():
        entries = list(book.entries(client))
    dlg = EntryPicker(parent, entries, name)
    return dlg.target() if dlg.exec() == QDialog.Accepted else None


def save_model(widget, book: LabBook):
    """Attach the model and a picture of the 3D view to the entry of the sample, after a confirmation."""
    name = widget.name.text().strip()
    if widget.img is None:
        return
    if not name:
        QMessageBox.information(widget, TITLE, "Enter the sample name first.")
        return
    try:
        client = book.client()
        target = find_entry(widget, book, client, name)
        if not target:
            return
        kind, eid = target
        with _Wait():
            title = (client._get(f"{kind}/{int(eid)}") or {}).get("title") or ""
        box = QMessageBox(QMessageBox.Question, TITLE,
                          f"Attach the 3D model and its picture to this entry?\n\n{title} (ID {eid})\n\n"
                          "The text of the entry is not changed.", QMessageBox.Save | QMessageBox.Cancel, widget)
        cb = QCheckBox("Include the SEM image (larger file, regions can still be changed by grey level)")
        box.setCheckBox(cb)
        if box.exec() != QMessageBox.Save:
            return
        with _Wait(), tempfile.TemporaryDirectory() as d:
            stem = os.path.join(d, file_stem(name))
            widget.save_project(stem + SUFFIX, with_image=cb.isChecked())
            size = os.path.getsize(stem + SUFFIX)
            if size > MAX_BYTES:
                raise ValueError(f"The model has {size / 1e6:.1f} MB, more than {MAX_BYTES / 1e6:.0f} MB. "
                                 "Save it without the SEM image.")
            client.upload(kind, eid, stem + SUFFIX, "Lamella 3D model")
            note = ""
            try:
                if not widget.v3d.grab().save(stem + ".png"):
                    raise OSError("picture could not be written")
                client.upload(kind, eid, stem + ".png", "Lamella 3D view")
            except Exception as ex:                 # the model itself is already stored
                note = f" The picture was not stored: {ex}"
        widget.msg(f"Model stored in the lab book: {title} (ID {eid}), {size / 1000:.0f} kB.{note}")
    except Exception as ex:
        QMessageBox.warning(widget, TITLE, f"The model was not stored: {ex}")


def load_model(widget, book: LabBook):
    """Load a model from the entry of the sample; several models: the newest is preselected."""
    name = widget.name.text().strip()
    try:
        client = book.client()
        target = find_entry(widget, book, client, name)
        if not target:
            return
        with _Wait():
            ups = models(client, *target)
        if not ups:
            QMessageBox.information(widget, TITLE, f"The entry (ID {target[1]}) contains no lamella model.")
            return
        k = 0
        if len(ups) > 1:
            texts = [f"{u.get('real_name')}   ({u.get('created_at') or ''}, ID {u.get('id')})" for u in ups]
            t, ok = QInputDialog.getItem(widget, TITLE, "Model (newest first)", texts, 0, False)
            if not ok:
                return
            k = texts.index(t)
        with _Wait(), tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model" + SUFFIX)
            with open(path, "wb") as fh:
                fh.write(client.download(*target, ups[k]["id"]))
            widget.open_project(path)
        if name:                                    # keep the sample name of the calling program
            widget.name.setText(name)
        widget.msg(f"Loaded from the lab book: {ups[k].get('real_name')}")
    except Exception as ex:
        QMessageBox.warning(widget, TITLE, f"The model cannot be loaded: {ex}")
