"""Dialog: choose an existing elabFTW entry (searchable, sortable) or create a new one,
and what to append (heading, text, figure, results)."""

from __future__ import annotations

import re
from datetime import date

from PySide6.QtCore import QDate, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QDateEdit, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from evalprog.db import elab, labbook, labbook_config

COLS = ["ID", "Title", "Category", "Status", "Date", "Owner", "Last change"]


class _NumItem(QTableWidgetItem):
    def __lt__(self, other):
        try:
            return int(self.text()) < int(other.text())
        except ValueError:
            return super().__lt__(other)


class ElabTargetDialog(QDialog):
    """``client``: an :class:`elab.Client`. ``sample``: preselects the sample's entry;
    ``elab_id``: its known entry id (from the database). ``technique``: decides the place in the
    entry; ``same(body, thin)``: Ref of the evaluation if the entry already contains it."""

    def __init__(self, client: elab.Client, title: str, sample: str = "", elab_id=None, parent=None,
                 entries: list | None = None, template: str = "", new_title: str = "", new_tags: str = "",
                 technique: str = "", same=None):
        super().__init__(parent)
        self.client = client
        self.template_hint = template        # template preselected for a new entry (thin films)
        self.sample = sample
        self.elab_id = elab_id
        self.setWindowTitle("Append to elabFTW")
        self.resize(980, 720)
        self.technique, self._same = technique, same
        self._entries = {}
        self._bodies = {}                    # (kind, id) -> main text of the entry
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(250)
        self._place_timer.timeout.connect(self._update_place)
        self._me = None

        self.rb_old = QRadioButton("existing entry")
        self.rb_new = QRadioButton("new entry")
        self.rb_old.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_old)
        grp.addButton(self.rb_new)
        self.rb_old.toggled.connect(self._mode)

        # --- existing
        self.cb_kind = QComboBox()
        self.cb_kind.addItems(["experiments", "items"])
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("search title, category, status, owner, ID …")
        self.chk_mine = QCheckBox("only mine")
        self.cb_cat_f = QComboBox()
        b_reload = QPushButton("Reload")
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(self.accept)
        self.ed_search.textChanged.connect(self._filter)
        self.chk_mine.toggled.connect(self._filter)
        self.cb_cat_f.currentIndexChanged.connect(self._filter)
        self.cb_kind.currentIndexChanged.connect(lambda *_: self.load(force=True))
        b_reload.clicked.connect(lambda: self.load(force=True))
        top = QHBoxLayout()
        for w in (QLabel("Type"), self.cb_kind, QLabel("Category"), self.cb_cat_f, self.ed_search,
                  self.chk_mine, b_reload):
            top.addWidget(w)
        self.box_old = QGroupBox("Choose an entry (click a header to sort, double-click to choose)")
        v = QVBoxLayout(self.box_old)
        v.addLayout(top)
        v.addWidget(self.table)

        # --- new
        self.ed_new_title = QLineEdit(new_title or sample)
        self.cb_template = QComboBox()
        self.cb_category = QComboBox()
        self.cb_status = QComboBox()
        self.de_date = QDateEdit(QDate.currentDate())
        self.de_date.setCalendarPopup(True)
        self.de_date.setDisplayFormat("yyyy-MM-dd")
        self.ed_tags = QLineEdit(new_tags)
        self.ed_tags.setPlaceholderText("comma separated, e.g. Thin Film, Oxides")
        self.cb_template.currentIndexChanged.connect(self._template_changed)
        self.box_new = QGroupBox("New experiment")
        f = QFormLayout(self.box_new)
        f.addRow("Title", self.ed_new_title)
        f.addRow("Template", self.cb_template)
        f.addRow("Category", self.cb_category)
        f.addRow("Status", self.cb_status)
        f.addRow("Date", self.de_date)
        f.addRow("Tags", self.ed_tags)

        # --- content
        self.ed_title = QLineEdit(title)
        self.ed_comment = QPlainTextEdit()
        self.ed_comment.setPlaceholderText("optional text above the figure")
        self.ed_comment.setMaximumHeight(70)
        self.chk_fig = QCheckBox("current figure (PNG, uploaded as attachment and shown in the text)")
        self.chk_fig.setChecked(True)
        self.chk_res = QCheckBox("table of the main results (the key measurement parameters are always listed)")
        self.chk_res.setChecked(True)
        self.chk_attach = QCheckBox("note the elabFTW link in the database entry")
        self.chk_attach.setChecked(bool(sample))
        self.lbl_place = QLabel()
        self.lbl_place.setWordWrap(True)
        self.cb_group = QComboBox()
        self.cb_group.setEditable(True)
        self.cb_group.lineEdit().setPlaceholderText("optional, e.g. H ∥ c or 2nd contacts")
        self.cb_group.setToolTip("Sub-heading below the method. Choose an existing group or type a new name; "
                                 "empty: directly below the method.")
        self.cb_replace = QComboBox()
        self.cb_replace.setToolTip("An export is always added. Choose a row here only to replace it; "
                                   "the old one is then kept collapsed under 'Previous evaluations'.")
        self.table.itemSelectionChanged.connect(self._place_timer.start)
        self.cb_group.currentTextChanged.connect(self._show_place)
        self.cb_replace.currentIndexChanged.connect(self._show_place)
        box_c = QGroupBox("What to add and where (existing text is not changed)")
        fc = QFormLayout(box_c)
        fc.addRow("Place", self.lbl_place)
        fc.addRow("Group", self.cb_group)
        fc.addRow("Mode", self.cb_replace)
        fc.addRow("Heading", self.ed_title)
        fc.addRow("Text", self.ed_comment)
        fc.addRow(self.chk_fig)
        fc.addRow(self.chk_res)
        fc.addRow(self.chk_attach)

        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.b_ok = bb.addButton("Append to elabFTW", QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(_row(self.rb_old, self.rb_new))
        lay.addWidget(self.box_old, 3)
        lay.addWidget(self.box_new)
        lay.addWidget(box_c)
        lay.addWidget(bb)
        self._update_place()
        self._mode()
        if entries is not None:          # for tests / cached lists
            self._entries["experiments"] = entries
            self._fill()
        else:
            self.load()

    # ------------------------------------------------------------ data
    def kind(self):
        return self.cb_kind.currentText()

    def load(self, force=False):
        kind = self.kind()
        if kind in self._entries and not force:
            self._fill()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._entries[kind] = list(self.client.entities(kind))
            if self._me is None:
                try:
                    self._me = self.client._get("users/me")
                except Exception:
                    self._me = {}
            if self.cb_template.count() == 0:
                self._load_new_lists()
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "elabFTW", f"Could not read the entries: {exc}")
            return
        QApplication.restoreOverrideCursor()
        self._fill()

    def _load_new_lists(self):
        self.templates = self.client._get("experiments_templates")
        self.categories = self.client._get("teams/current/experiments_categories")
        self.statuses = self.client._get("teams/current/experiments_status")
        self.cb_template.addItem("none", None)
        for t in self.templates:
            self.cb_template.addItem(t.get("title", ""), t)
        self.cb_category.addItem("–", None)
        for c in self.categories:
            self.cb_category.addItem(c.get("title", ""), c.get("id"))
        self.cb_status.addItem("–", None)
        for s in self.statuses:
            self.cb_status.addItem(s.get("title", ""), s.get("id"))
        # sensible defaults: the template / category of the sample's own entry, status 'Running'
        i = self.cb_status.findText("Running")
        if i >= 0:
            self.cb_status.setCurrentIndex(i)
        # thin films: always their template (fixed places for the characterisation methods)
        if self.template_hint:
            i = self.cb_template.findText(self.template_hint)
            if i >= 0:
                self.cb_template.setCurrentIndex(i)

    def _fill(self):
        ents = self._entries.get(self.kind(), [])
        cats = sorted({e.get("category_title") or "" for e in ents} - {""})
        cur = self.cb_cat_f.currentText()
        self.cb_cat_f.blockSignals(True)
        self.cb_cat_f.clear()
        self.cb_cat_f.addItems(["all"] + cats)
        self.cb_cat_f.setCurrentText(cur if cur in cats else "all")
        self.cb_cat_f.blockSignals(False)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        pick = None
        # the entry of the sample: 'CIO3 …', also a piece 'CIO3b', never 'CIO38'
        own = re.compile(re.escape(self.sample) + r"(?![0-9])", re.I) if self.sample else None
        for e in ents:
            i = self.table.rowCount()
            self.table.insertRow(i)
            vals = [str(e.get("id", "")), e.get("title") or "", e.get("category_title") or "",
                    e.get("status_title") or "", str(e.get("date") or "")[:10], e.get("fullname") or "",
                    str(e.get("modified_at") or "")[:16]]
            for j, v in enumerate(vals):
                it = _NumItem(v) if j == 0 else QTableWidgetItem(v)
                if j == 0:
                    it.setData(Qt.UserRole, e)
                self.table.setItem(i, j, it)
            if self.elab_id and e.get("id") == self.elab_id and self.kind() == "experiments":
                pick = e.get("id")
            elif pick is None and own and own.match((e.get("title") or "").strip()):
                pick = e.get("id")
        self.table.setSortingEnabled(True)
        self.table.sortItems(6, Qt.DescendingOrder)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(1, min(self.table.columnWidth(1), 360))
        self._filter()
        if pick is not None:
            self.select_id(pick)
        elif self.sample:
            self.ed_search.setText(self.sample)

    def select_id(self, eid):
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).text() == str(eid):
                self.table.selectRow(i)
                self.table.scrollToItem(self.table.item(i, 0))
                return True
        return False

    def _filter(self, *_):
        words = self.ed_search.text().lower().split()
        cat = self.cb_cat_f.currentText()
        me = (self._me or {}).get("fullname") or (
            f"{(self._me or {}).get('firstname', '')} {(self._me or {}).get('lastname', '')}".strip())
        for i in range(self.table.rowCount()):
            texts = [self.table.item(i, j).text() for j in range(len(COLS))]
            hay = " ".join(texts).lower()
            ok = all(w in hay for w in words)
            ok &= cat in ("all", "") or texts[2] == cat
            if self.chk_mine.isChecked() and me:
                ok &= texts[5] == me
            self.table.setRowHidden(i, not ok)

    def _template_changed(self, *_):
        t = self.cb_template.currentData()
        if t and t.get("category"):
            i = self.cb_category.findData(t["category"])
            if i >= 0:
                self.cb_category.setCurrentIndex(i)
        self._place_timer.start()

    def _mode(self, *_):
        self.box_old.setVisible(self.rb_old.isChecked())
        self.box_new.setVisible(self.rb_new.isChecked())
        self._place_timer.start()

    # ----------------------------------------------------------- place in the entry
    def _entry(self) -> dict:
        """The selected existing entry ({} if none or for a new one)."""
        rows = self.table.selectionModel().selectedRows() if self.rb_old.isChecked() else []
        return (self.table.item(rows[0].row(), 0).data(Qt.UserRole) or {}) if rows else {}

    def _body(self, entry: dict) -> str:
        key = (self.kind(), entry.get("id"))
        if key not in self._bodies:
            if self.client is None or not key[1]:
                return entry.get("body") or ""
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._bodies[key] = self.client.entity(*key).get("body") or ""
            except Exception:  # noqa: BLE001 - only the choices are missing then, the export still adds
                return ""
            finally:
                QApplication.restoreOverrideCursor()
        return self._bodies[key]

    def _slot(self) -> str | None:
        """Fixed place of the method if the target is a thin-film entry."""
        cat = self._entry().get("category_title") if self.rb_old.isChecked() else self.cb_category.currentText()
        return labbook_config.thin_film_slot(self.technique) if labbook_config.is_thin_film(cat) else None

    def _update_place(self):
        """Groups and replaceable rows of the selected entry; always back to 'add'."""
        self._place_timer.stop()
        body, slot = self._body(self._entry()), self._slot()
        section = labbook_config.SECTIONS[labbook_config.technique(self.technique)["section"]]
        text = self.cb_group.currentText()
        for cb in (self.cb_group, self.cb_replace):
            cb.blockSignals(True)
            cb.clear()
        self.cb_group.addItems([""] + ([] if slot else labbook.groups_in(body, section)))
        self.cb_group.setCurrentText("" if slot else text)
        self.cb_replace.addItem("add as new, nothing is overwritten", "")
        same = self._same(body, bool(slot)) if self._same and body else ""
        for ref, title in labbook.rows_for(body, section, slot):
            self.cb_replace.addItem(f"replace: {title} ({ref[3:7]}-{ref[7:9]}-{ref[9:11]} {ref[12:14]}:{ref[14:16]})"
                                    + (" – same evaluation" if ref == same else ""), ref)
        for cb in (self.cb_group, self.cb_replace):
            cb.blockSignals(False)
        self._same_here = bool(same)
        self._show_place()

    def _show_place(self, *_):
        slot, new = self._slot(), not self.replace_ref()
        self.cb_group.setEnabled(slot is None and new)
        self.cb_replace.setEnabled(self.cb_replace.count() > 1)
        section = labbook_config.SECTIONS[labbook_config.technique(self.technique)["section"]]
        where = f"characterisation table, row '{slot}'" if slot else " › ".join(
            x for x in (labbook.EVALUATION, section, self.group()) if x)
        if not new:
            where = "in place of the chosen row"
        elif self._same_here:
            where += "   (this evaluation is already in the entry; it stays, see Mode)"
        self.lbl_place.setText(where)

    def group(self) -> str:
        return self.cb_group.currentText().strip() if self.cb_group.isEnabled() else ""

    def replace_ref(self) -> str:
        """Ref of the row to replace, '' to add a new one."""
        return self.cb_replace.currentData() or ""

    # ---------------------------------------------------------- result
    def new_entry(self) -> dict | None:
        if not self.rb_new.isChecked():
            return None
        t = self.cb_template.currentData()
        return {"title": self.ed_new_title.text().strip(), "template": t.get("id") if t else None,
                "category": self.cb_category.currentData(), "status": self.cb_status.currentData(),
                "date": self.de_date.date().toString("yyyy-MM-dd"),
                "tags": [x.strip() for x in self.ed_tags.text().split(",") if x.strip()]}

    def user_name(self) -> str:
        """eLab name of the user of the API key (for the stamp of the row), '' if unknown."""
        me = self._me or {}
        return me.get("fullname") or f"{me.get('firstname', '')} {me.get('lastname', '')}".strip()

    def target(self):
        """(kind, id) of the chosen existing entry."""
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.table.isRowHidden(rows[0].row()):
            raise ValueError("Choose an entry in the list (or 'new entry').")
        return self.kind(), int(self.table.item(rows[0].row(), 0).text())

    def accept(self):
        try:
            if self.rb_new.isChecked():
                if not self.ed_new_title.text().strip():
                    raise ValueError("Enter a title for the new entry.")
            else:
                self.target()
        except ValueError as exc:
            QMessageBox.information(self, "elabFTW", str(exc))
            return
        if self._place_timer.isActive():         # another entry was chosen just now
            self._update_place()
        super().accept()


def _row(*widgets):
    h = QHBoxLayout()
    for w in widgets:
        h.addWidget(w)
    h.addStretch(1)
    return h


def today() -> str:
    return date.today().isoformat()
