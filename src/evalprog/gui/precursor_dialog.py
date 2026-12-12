"""Dialog: complete the weighed precursors of a sample in its elabFTW entry."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from evalprog.db import elab, elab_users
from evalprog.db import precursors as P

from .widgets import info_label, show_error

MISSING_BG = QColor(255, 236, 179)


class PrecursorDialog(QDialog):
    """Shows the precursor cells of the sample's elabFTW entry; empty chemicals / masses can be
    filled in and are written into the template cells (and linked as resources)."""

    def __init__(self, db, sample: str, parent=None):
        super().__init__(parent)
        self.db, self.sample = db, sample
        s = db.get_sample(sample) or {}
        self.kind = s.get("elab_kind") or "experiments"
        self.eid = s.get("elab_id")
        self.entity = None
        self.slots: list[P.Slot] = []
        self.setWindowTitle(f"Precursors of {sample}")
        self.resize(820, 420)

        self.cb_user = QComboBox()
        self.users = elab_users.Users()
        names = self.users.names()
        self.cb_user.addItems(names)
        if self.users.last in names:
            self.cb_user.setCurrentText(self.users.last)
        self.cb_user.setToolTip("Writing needs a Read/Write API key of a user who may edit the entry "
                                "(users: Planner tab → Users …)")
        self.chk_all = QCheckBox("all resources (not only 'Chemicals')")
        self.chk_all.toggled.connect(self._fill_table)
        self.chk_unused = QCheckBox("show unused layers")
        self.chk_unused.toggled.connect(self._fill_table)
        self.chk_over = QCheckBox("allow changing filled values")
        self.chk_over.setToolTip("Normally only empty chemicals / masses can be entered")
        self.chk_over.toggled.connect(self._fill_table)
        b_reload = QPushButton("Reload entry")
        b_reload.clicked.connect(self.load)
        b_res = QPushButton("Update chemicals list")
        b_res.clicked.connect(self.on_refresh_resources)
        self.lbl = info_label("")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Layer", "Precursor", "Chemical (elabFTW resource)", "Weighed (mg)"])
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.bb = QDialogButtonBox()
        self.b_prev = self.bb.addButton("Preview", QDialogButtonBox.ActionRole)
        self.b_prev.clicked.connect(lambda: self.on_write(dry=True))
        self.b_write = self.bb.addButton("Write to elabFTW", QDialogButtonBox.AcceptRole)
        self.b_write.clicked.connect(lambda: self.on_write(dry=False))
        self.bb.addButton(QDialogButtonBox.Close).clicked.connect(self.reject)

        top = QHBoxLayout()
        top.addWidget(QLabel("elabFTW user"))
        top.addWidget(self.cb_user, 1)
        top.addWidget(b_reload)
        top.addWidget(b_res)
        opts = QHBoxLayout()
        for w in (self.chk_unused, self.chk_all, self.chk_over):
            opts.addWidget(w)
        opts.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(opts)
        lay.addWidget(self.lbl)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.bb)
        self.resources, self.fetched = P.load_cache()
        if not self.eid:
            self.lbl.setText(f"{sample} has no elabFTW entry (sync first, or the entry title does not "
                             f"contain the sample name).")
            self.b_write.setEnabled(False)
            self.b_prev.setEnabled(False)
        else:
            self.load()

    # ---------------------------------------------------------------- data
    def client(self) -> elab.Client:
        user = self.cb_user.currentText()
        if not user:
            raise RuntimeError("No elabFTW user with an API key (Planner tab → Users …, or Connection …).")
        return elab_users.client_for(user)

    def load(self):
        if not self.eid:
            return
        try:
            c = self.client()
            self.entity = c._get(f"{self.kind}/{int(self.eid)}")
        except Exception as exc:
            show_error(self, "Read elabFTW entry", exc)
            return
        self.slots = P.slots(self.entity.get("body") or "")
        if not self.resources:
            self.on_refresh_resources(quiet=True)
        self._fill_table()

    def on_refresh_resources(self, quiet=False):
        try:
            self.resources = P.fetch_resources(self.client())
            P.save_cache(self.resources)
            self.fetched = "now"
        except Exception as exc:
            if not quiet:
                show_error(self, "Update chemicals list", exc)
        self._fill_table()

    def _choices(self) -> list[P.Resource]:
        if self.chk_all.isChecked():
            return sorted(self.resources, key=lambda r: (r.category.lower(), r.title.lower()))
        return P.chemicals(self.resources)

    def _visible(self) -> list[P.Slot]:
        if self.chk_unused.isChecked():
            return self.slots
        used = {s.layer for s in self.slots if s.material or s.chem or s.mass is not None}
        return [s for s in self.slots if s.layer in used]

    def _fill_table(self, *_):
        if self.entity is None:
            return
        over = self.chk_over.isChecked()
        rows = self._visible()
        choices = self._choices()
        self.table.setRowCount(0)
        self._editors = []
        nmiss = 0
        for s in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            lay = QTableWidgetItem(s.layer_name + (f" ({s.material})" if s.material else ""))
            lay.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, 0, lay)
            pr = QTableWidgetItem(f"Prec{s.n}")
            pr.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, 1, pr)
            cb = QComboBox()
            cb.setEditable(True)
            cb.setInsertPolicy(QComboBox.NoInsert)
            cb.addItem("", None)
            for r in choices:
                cb.addItem(r.label if not self.chk_all.isChecked() else f"{r.category}: {r.label}", r)
            comp = QCompleter(cb.model(), cb)
            comp.setFilterMode(Qt.MatchContains)
            comp.setCaseSensitivity(Qt.CaseInsensitive)
            cb.setCompleter(comp)
            if s.chem:
                cur = next((k for k in range(cb.count()) if cb.itemData(k) is not None
                            and cb.itemData(k).id == s.chem_id), -1)
                if cur >= 0:
                    cb.setCurrentIndex(cur)
                else:
                    cb.setEditText(s.chem)
                cb.setEnabled(over)
            ed = QLineEdit("" if s.mass is None else f"{s.mass:g}")
            ed.setPlaceholderText("mg")
            ed.setEnabled(s.mass is None or over)
            if s.ideal:
                cb.setEnabled(False)
                ed.setEnabled(False)
                ed.setToolTip("Cell with an 'ideal' mass: change it in elabFTW")
            if s.missing and (s.material or s.chem or s.mass is not None):
                nmiss += 1
                for w in (cb, ed):
                    if w.isEnabled():
                        w.setStyleSheet(f"background: {MISSING_BG.name()};")
                lay.setBackground(QBrush(MISSING_BG))
            self.table.setCellWidget(i, 2, cb)
            self.table.setCellWidget(i, 3, ed)
            self._editors.append((s, cb, ed))
        link = elab.entry_link(elab.load_config(), self.kind, int(self.eid)) if elab.load_config().get("url") else ""
        nchem = len(P.chemicals(self.resources))
        self.lbl.setText(f"<b>{elab._clean(self.entity.get('title') or '')}</b> "
                         + (f"(<a href='{link}'>open in elabFTW</a>)" if link else "")
                         + f" — {nmiss} precursor(s) with missing values. Chemicals list: {nchem} chemicals"
                         + (f", updated {self.fetched}" if self.fetched else ", not loaded yet")
                         + ". Only the chemical and the mass in these cells are changed; nothing else.")
        self.lbl.setOpenExternalLinks(True)

    def fills(self) -> list[P.Fill]:
        out = []
        for s, cb, ed in self._editors:
            chem = None
            if cb.isEnabled():
                chem = cb.currentData()
                txt = cb.currentText().strip()
                if chem is None and txt and txt != s.chem:
                    match = [r for r in self.resources if txt in (r.title, r.label)]
                    if not match:
                        raise ValueError(f"{s.key}: '{txt}' is not an elabFTW resource. Pick one from the list "
                                         f"(or 'Update chemicals list' if it is new).")
                    chem = match[0]
                if chem is not None and chem.id == s.chem_id:
                    chem = None
            mass = None
            if ed.isEnabled() and ed.text().strip():
                try:
                    mass = float(ed.text().strip().replace(",", ".").replace("mg", "").strip())
                except ValueError:
                    raise ValueError(f"{s.key}: '{ed.text()}' is not a mass in mg") from None
                if mass <= 0 or mass > 1e5:
                    raise ValueError(f"{s.key}: {mass} mg is not plausible")
                if s.mass is not None and abs(mass - s.mass) < 1e-9:
                    mass = None
            if chem is not None or mass is not None:
                out.append(P.Fill(s.key, chem, mass))
        return out

    def on_write(self, dry: bool):
        try:
            fills = self.fills()
            if not fills:
                QMessageBox.information(self, "Precursors", "Nothing entered.")
                return
            c = self.client()
            pre = P.write(c, self.kind, int(self.eid), fills, dry_run=True, overwrite=self.chk_over.isChecked())
            if not pre.changes:
                QMessageBox.information(self, "Precursors", "Nothing to change (the cells are filled already).")
                return
            text = "\n".join("• " + ch for ch in pre.changes)
            if dry:
                QMessageBox.information(self, "Preview", f"These cells would be written:\n\n{text}")
                return
            if QMessageBox.question(self, "Write to elabFTW",
                                    f"Write into the elabFTW entry of {self.sample}?\n\n{text}\n\n"
                                    "The chemicals are also linked to the entry.") != QMessageBox.Yes:
                return
            res = P.write(c, self.kind, int(self.eid), fills, overwrite=self.chk_over.isChecked(),
                          expected_modified=(self.entity or {}).get("modified_at"))
            self.users.last = self.cb_user.currentText()
            self.users.save()
        except Exception as exc:
            show_error(self, "Precursors", exc)
            return
        msg = "Written:\n" + "\n".join("• " + ch for ch in res.changes)
        if res.link_errors:
            msg += "\n\nLinks not added: " + "; ".join(res.link_errors)
        msg += "\n\n" + self._update_db(res.entity)
        QMessageBox.information(self, "Precursors", msg)
        self.load()

    def _update_db(self, entity) -> str:
        """Take the new values into the (possibly shared) database right away."""
        if entity is None:
            return ""
        try:
            if self.db.readonly:
                return "The database is read-only right now; the next sync takes the values over."
            entry = elab.entry_from_entity(entity, self.kind)
            if entry is None or entry.sample != self.sample:
                return "The database is updated by the next sync."
            elab.apply_entry(self.db, entry, force=True)
            from .db_widgets import BUS
            BUS.changed.emit()
            return "Database updated."
        except Exception as exc:
            return f"Database not updated ({exc}); the next sync takes the values over."


def open_for(parent, db, sample: str):
    dlg = PrecursorDialog(db, sample, parent)
    dlg.exec()
