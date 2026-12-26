"""Dialog: the growth table of a sample's elabFTW entry, laid out as in the lab book, to
complete missing values (precursors with weighed masses, deposition volume, temperatures, ...)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTableWidget, QVBoxLayout, QWidget)

from evalprog.db import elab, elab_users
from evalprog.db import precursors as P

from .widgets import info_label, show_error

MISSING_CSS = "background: #ffecb3; color: black;"
FIELD_W = 70


def _num_text(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        return f"{v:g}".replace(".", ",")
    return str(v)


def _parse(text: str, numeric: bool):
    t = text.strip()
    if not t:
        return None
    try:
        return float(t.replace(",", ".").replace(" ", ""))
    except ValueError:
        if numeric:
            raise
        return t


class GrowthGridMixin:
    """Cell editors of the growth table, shared with the MAD growth tab. Needs ``chk_all``,
    ``chk_over``, ``resources``, ``_nmiss`` and ``_editors``."""

    def _choices(self) -> list[P.Resource]:
        if self.chk_all.isChecked():
            return sorted(self.resources, key=lambda r: (r.category.lower(), r.title.lower()))
        return P.precursors(self.resources)

    def _field(self, cell: P.Cell, key: str, placeholder: str, numeric=True):
        ed = QLineEdit(_num_text((cell.values or {}).get(key)))
        ed.setPlaceholderText(placeholder)
        ed.setMinimumWidth(FIELD_W if numeric else 2 * FIELD_W)
        filled = (cell.values or {}).get(key) not in (None, "")
        ed.setEnabled(cell.editable and (not filled or self.chk_over.isChecked()))
        if not filled and cell.used and cell.editable:
            ed.setStyleSheet(MISSING_CSS)
            self._nmiss += 1
        ed.setProperty("numeric", numeric)
        return ed

    def _chem_combo(self, cell: P.Cell, choices):
        cb = QComboBox()
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.NoInsert)
        cb.setMinimumWidth(190)
        cb.addItem("", None)
        for r in choices:
            cb.addItem(r.label if not self.chk_all.isChecked() else f"{r.category}: {r.label}", r)
        comp = QCompleter(cb.model(), cb)
        comp.setFilterMode(Qt.MatchContains)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        cb.setCompleter(comp)
        chem = (cell.values or {}).get("chem")
        if chem:
            cur = next((k for k in range(cb.count()) if cb.itemData(k) is not None
                        and cb.itemData(k).id == cell.values.get("chem_id")), -1)
            if cur >= 0:
                cb.setCurrentIndex(cur)
            else:
                cb.setEditText(chem)
            cb.setEnabled(cell.editable and self.chk_over.isChecked())
        else:
            cb.setEnabled(cell.editable)
            if cell.used:
                cb.setStyleSheet(MISSING_CSS)
                self._nmiss += 1
        return cb

    def _cell_widget(self, cell: P.Cell, choices):
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(3, 2, 3, 2)
        g.setHorizontalSpacing(4)
        g.setVerticalSpacing(2)
        fields, combo = {}, None
        name = QLabel(f"<b>{cell.label}</b>")
        if cell.kind == "text":
            lab = QLabel(cell.text)
            lab.setWordWrap(True)
            lab.setStyleSheet("color: gray;")
            g.addWidget(lab, 0, 0)
        elif cell.kind == "prec":
            combo = self._chem_combo(cell, choices)
            fields["mass"] = self._field(cell, "mass", "m")
            g.addWidget(name, 0, 0)
            g.addWidget(combo, 0, 1, 1, 2)
            g.addWidget(QLabel("m"), 1, 0)
            g.addWidget(fields["mass"], 1, 1)
            g.addWidget(QLabel("mg"), 1, 2)
            if not cell.editable:
                w.setToolTip("Cell with an 'ideal' mass: change it in elabFTW")
        elif cell.kind == "dep":
            fields["volume"] = self._field(cell, "volume", "volume")
            fields["sps"] = self._field(cell, "sps", "sps")
            g.addWidget(name, 0, 0)
            g.addWidget(fields["volume"], 0, 1)
            g.addWidget(QLabel("µl"), 0, 2)
            g.addWidget(QLabel("in"), 1, 0)
            g.addWidget(fields["sps"], 1, 1)
            g.addWidget(QLabel("sps"), 1, 2)
        elif cell.kind == "solvent":
            fields["volume"] = self._field(cell, "volume", "volume")
            g.addWidget(fields["volume"], 0, 0)
            g.addWidget(QLabel("ml"), 0, 1)
            g.addWidget(QLabel(cell.values.get("chem") or ""), 1, 0, 1, 2)
        else:   # eq / kv
            numeric = cell.kind == "eq" or isinstance((cell.values or {}).get("value"), (int, float))
            fields["value"] = self._field(cell, "value", "", numeric=cell.kind == "eq")
            if cell.kind == "kv" and not numeric:
                fields["value"].setMinimumWidth(2 * FIELD_W)
            g.addWidget(name, 0, 0)
            g.addWidget(fields["value"], 0, 1)
            if cell.unit:
                g.addWidget(QLabel(cell.unit), 0, 2)
        return w, fields, combo

    def edits(self) -> list[P.Edit]:
        out = []
        for c, fields, combo in self._editors:
            name = (c.layer + c.label).strip()
            vals, chem, clear = {}, None, []
            for k, ed in fields.items():
                if not ed.isEnabled():
                    continue
                try:
                    v = _parse(ed.text(), bool(ed.property("numeric")))
                except ValueError:
                    raise ValueError(f"{name}: '{ed.text()}' is not a number") from None
                old = (c.values or {}).get(k)
                if v is None and old not in (None, ""):
                    clear.append(k)                     # a filled field was emptied
                if v is None or v == old:
                    continue
                if isinstance(v, float) and k in ("mass", "volume") and not 0 < v < 1e5:
                    raise ValueError(f"{name}: {v:g} is not plausible")
                vals[k] = v
            if combo is not None and combo.isEnabled():
                txt = combo.currentText().strip()
                # the index stays at the old entry while another text is typed (or the text deleted)
                chem = combo.currentData() if txt == combo.itemText(combo.currentIndex()).strip() else None
                if not txt and (c.values or {}).get("chem"):
                    clear.append("chem")
                if chem is None and txt and txt != (c.values or {}).get("chem"):
                    match = [r for r in self.resources if txt in (r.title, r.label)]
                    if not match:
                        raise ValueError(f"{name}: '{txt}' is not an elabFTW resource. Pick one from the list "
                                         f"(or 'Update chemicals list' if it is new).")
                    chem = match[0]
                if chem is not None and chem.id == (c.values or {}).get("chem_id"):
                    chem = None
            if vals or chem is not None or clear:
                out.append(P.Edit(c.row, c.col, c.text, vals, chem, tuple(clear)))
        return out


class PrecursorDialog(GrowthGridMixin, QDialog):
    """Growth table of the entry as a grid of the same rows and columns as in elabFTW. Empty
    values can be entered (filled ones only with 'allow changing filled values'); only the
    edited cells are written, each read back and checked."""

    def __init__(self, db, sample: str, parent=None):
        super().__init__(parent)
        self.db, self.sample = db, sample
        s = db.get_sample(sample) or {}
        self.kind = s.get("elab_kind") or "experiments"
        self.eid = s.get("elab_id")
        self.entity = None
        self.grid: list[list[P.Cell]] = []
        self._editors = []
        self.setWindowTitle(f"Growth parameters of {sample} (elabFTW)")
        self.resize(1250, 560)

        self.cb_user = QComboBox()
        self.users = elab_users.Users()
        names = self.users.names()
        self.cb_user.addItems(names)
        if self.users.last in names:
            self.cb_user.setCurrentText(self.users.last)
        self.cb_user.setToolTip("Writing needs a Read/Write API key of a user who may edit the entry "
                                "(users: Planner tab → Users …)")
        self.chk_all = QCheckBox("all resources (not only precursors)")
        self.chk_all.toggled.connect(self._fill_table)
        self.chk_unused = QCheckBox("show unused layers")
        self.chk_unused.toggled.connect(self._fill_table)
        self.chk_over = QCheckBox("allow changing filled values")
        self.chk_over.setToolTip("Normally only empty fields can be entered")
        self.chk_over.toggled.connect(self._fill_table)
        b_reload = QPushButton("Reload entry")
        b_reload.clicked.connect(self.load)
        b_res = QPushButton("Update chemicals list")
        b_res.clicked.connect(self.on_refresh_resources)
        self.lbl = info_label("")
        self.lbl.setOpenExternalLinks(True)
        self.table = QTableWidget(0, 0)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(True)
        self.table.setSelectionMode(QTableWidget.NoSelection)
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
            self.entity = self.client()._get(f"{self.kind}/{int(self.eid)}")
        except Exception as exc:
            show_error(self, "Read elabFTW entry", exc)
            return
        self.grid = P.growth_table(self.entity.get("body") or "")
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

    def _fill_table(self, *_):
        if self.entity is None:
            return
        rows = [r for r in self.grid if self.chk_unused.isChecked() or all(c.used for c in r)]
        ncol = max((len(r) for r in rows), default=0)
        self.table.clear()
        self.table.setRowCount(len(rows))
        self.table.setColumnCount(ncol)
        self._editors, self._nmiss = [], 0
        choices = self._choices()
        for i, r in enumerate(rows):
            for c in r:
                w, fields, combo = self._cell_widget(c, choices)
                self.table.setCellWidget(i, c.col, w)
                if fields or combo is not None:
                    self._editors.append((c, fields, combo))
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        if ncol:
            hh.setSectionResizeMode(0, QHeaderView.Interactive)
            self.table.setColumnWidth(0, 110)
        self.table.resizeRowsToContents()
        cfg = elab.load_config()
        link = elab.entry_link(cfg, self.kind, int(self.eid)) if cfg.get("url") else ""
        nchem = len(P.chemicals(self.resources))
        if not self.grid:
            msg = "The entry has no growth table (template 'Thin Film Growth')."
        else:
            msg = (f"{self._nmiss} empty field(s) (yellow). Only the fields you fill in are written; "
                   f"the rest of the entry stays as it is.")
        self.lbl.setText(f"<b>{elab._clean(self.entity.get('title') or '')}</b> "
                         + (f"(<a href='{link}'>open in elabFTW</a>)" if link else "")
                         + f" — {msg} Chemicals list: {nchem} chemicals"
                         + (f", updated {self.fetched}." if self.fetched else ", not loaded yet."))

    # --------------------------------------------------------------- write
    def on_write(self, dry: bool):
        try:
            edits = self.edits()
            if not edits:
                QMessageBox.information(self, "Growth parameters", "Nothing entered.")
                return
            c = self.client()
            over = self.chk_over.isChecked()
            pre = P.write(c, self.kind, int(self.eid), edits=edits, dry_run=True, overwrite=over)
            if not pre.changes:
                QMessageBox.information(self, "Growth parameters", "Nothing to change.")
                return
            text = "\n".join("• " + ch for ch in pre.changes)
            if dry:
                QMessageBox.information(self, "Preview", f"These fields would be written:\n\n{text}")
                return
            if QMessageBox.question(self, "Write to elabFTW",
                                    f"Write into the elabFTW entry of {self.sample}?\n\n{text}\n\n"
                                    "New chemicals are also linked to the entry.") != QMessageBox.Yes:
                return
            res = P.write(c, self.kind, int(self.eid), edits=edits, overwrite=over,
                          expected_modified=(self.entity or {}).get("modified_at"))
            self.users.last = self.cb_user.currentText()
        except Exception as exc:
            show_error(self, "Growth parameters", exc)
            return
        msg = "Written:\n" + "\n".join("• " + ch for ch in res.changes)
        if res.link_errors:
            msg += "\n\nLinks not added: " + "; ".join(res.link_errors)
        msg += "\n\n" + self._update_db(res.entity)
        QMessageBox.information(self, "Growth parameters", msg)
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
