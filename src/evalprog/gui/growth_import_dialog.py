"""Dialog: growth data from the header of a PyraMAD ellipsometry file into the lab book (elabFTW)."""

from __future__ import annotations

import html
import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFormLayout,
                               QHeaderView, QLineEdit, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QTextBrowser, QVBoxLayout)

from evalprog.core.ellipsometry.header import load_headers
from evalprog.db import elab, elab_users
from evalprog.db import growth_import as G
from evalprog.db import precursors as P

from .widgets import hbox, info_label, show_error

NEW = "new"


class GrowthImportDialog(QDialog):
    """Shows what the file holds, matches the precursors to the elabFTW chemicals and writes into a new or an
    existing entry. Nothing is written before 'Write to elabFTW' is confirmed."""

    def __init__(self, db, path, parent=None, connect: bool = True):
        super().__init__(parent)
        self.db, self.path = db, Path(path)
        self.headers = load_headers(self.path)
        self.resources, _ = P.load_cache()
        self.combos: dict[tuple[str, int], QComboBox] = {}
        self._searched = False                  # entries were searched for the present title
        self._previewed = None                  # (state, modified_at, Plan) of the last preview
        self.setWindowTitle(f"Import growth data: {self.path.name}")
        self.resize(1000, 760)

        self.cb_block = QComboBox()
        for i, h in enumerate(self.headers):
            self.cb_block.addItem(f"{i + 1} of {len(self.headers)}: {h.sample or '(no sample name)'}, {h.date}")
        self.cb_block.setCurrentIndex(len(self.headers) - 1)
        self.cb_block.setToolTip("PyraMAD writes the header at every start of the ellipsometry; the last one counts")
        self.cb_block.setEnabled(len(self.headers) > 1)

        self.cb_user = QComboBox()
        self.users = elab_users.Users()
        names = self.users.names()
        self.cb_user.addItems(names)
        if self.users.last in names:
            self.cb_user.setCurrentText(self.users.last)
        self.cb_user.setToolTip("Writing needs a Read/Write API key (users: Planner tab → Users …)")
        self.ed_title = QLineEdit()
        self.ed_title.textChanged.connect(self._title_changed)
        self.ed_title.setToolTip("Title of a new entry, also used to search for existing entries")
        self.cb_target = QComboBox()
        self.ed_other = QLineEdit()
        self.ed_other.setPlaceholderText("other entry: number or link")
        self.ed_other.setToolTip("Used instead of the selection on the left if filled in")
        b_find = QPushButton("Search entries")
        b_find.clicked.connect(lambda: self.on_connect())
        self.chk_over = QCheckBox("overwrite filled cells of the growth table")
        self.lbl = info_label("")

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Layer", "Precursor in the file", "Mass (mg)", "Chemical in elabFTW"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(230)
        self.view = QTextBrowser()

        form = QFormLayout()
        form.addRow("Header in the file", self.cb_block)
        form.addRow("elabFTW user", self.cb_user)
        form.addRow("Title", hbox(self.ed_title, b_find))
        form.addRow("Write into", hbox(self.cb_target, self.ed_other))
        form.addRow("", self.chk_over)
        bb = QDialogButtonBox()
        bb.addButton("Preview", QDialogButtonBox.ActionRole).clicked.connect(lambda: self.on_preview())
        self.b_write = bb.addButton("Write to elabFTW …", QDialogButtonBox.ActionRole)
        self.b_write.clicked.connect(lambda: self.on_write())
        bb.addButton(QDialogButtonBox.Close).clicked.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.lbl)
        lay.addWidget(self.table)
        lay.addWidget(self.view, 1)
        lay.addWidget(bb)

        self._set_targets([])
        self.cb_block.currentIndexChanged.connect(self._show_header)
        self._show_header()
        if connect:
            self.on_connect(quiet=True)

    # ---------------------------------------------------------------- file
    @property
    def header(self):
        return self.headers[self.cb_block.currentIndex()]

    def _show_header(self, *_):
        self.ed_title.setText(self.header.sample)
        self._set_targets([])
        self._fill_table()
        self._show_file()

    def _title_changed(self, *_):
        self._searched = False

    def _show_file(self):
        warn = "".join(f"<li>{html.escape(w)}</li>" for w in self.header.warnings)
        self.view.setHtml("<p><b>Content of the file</b> (press Preview to see what would be written)</p>"
                          + (f"<ul>{warn}</ul>" if warn else "") + G.block_html(self.header, self.path.name))

    def _fill_table(self):
        """Precursors with their chemical; a choice made by hand is kept when the list is updated."""
        chosen = {k: cb.currentData() for k, cb in self.combos.items() if cb.property("by_hand")}
        chems = P.chemicals(self.resources)
        match = G.match_all(self.header, chems)
        self.combos = {}
        self.table.setRowCount(0)
        for lay in self.header.layers:
            for i, p in enumerate(lay.precursors):
                row = self.table.rowCount()
                self.table.insertRow(row)
                mass = "" if p.mass_mg is None else f"{p.mass_mg:g}"
                for j, t in enumerate((G.layer_name(lay.layer), p.name, mass)):
                    self.table.setItem(row, j, QTableWidgetItem(t))
                cb = QComboBox()
                cb.addItem("(not chosen)", None)
                for c in chems:
                    cb.addItem(c.label, c)
                cb.setEditable(True)
                cb.setInsertPolicy(QComboBox.NoInsert)
                comp = QCompleter(cb.model(), cb)
                comp.setFilterMode(Qt.MatchContains)
                comp.setCaseSensitivity(Qt.CaseInsensitive)
                cb.setCompleter(comp)
                key = (lay.layer, i)
                want = chosen[key] if key in chosen else match[key]
                k = next((n for n in range(1, cb.count()) if want is not None and cb.itemData(n).id == want.id), 0)
                cb.setCurrentIndex(k)
                cb.setProperty("by_hand", key in chosen)
                cb.activated.connect(lambda _i, w=cb: w.setProperty("by_hand", True))
                self.table.setCellWidget(row, 3, cb)
                self.combos[key] = cb
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)

    def chemicals(self) -> dict:
        out = {}
        for key, cb in self.combos.items():
            i = cb.findText(cb.currentText().strip())       # typed text counts only if it is an entry of the list
            if i < 0:
                raise ValueError(f"'{cb.currentText()}' is not an elabFTW chemical. Pick one from the list.")
            out[key] = cb.itemData(i)
        return out

    # ------------------------------------------------------------- elabFTW
    def client(self) -> elab.Client:
        user = self.cb_user.currentText()
        if not user:
            raise RuntimeError("No elabFTW user with an API key (Planner tab → Users …, or Connection …).")
        return elab_users.client_for(user)

    def _set_targets(self, targets: list[G.Target]):
        self.cb_target.clear()
        for t in targets:
            self.cb_target.addItem(t.label, t.id)
        self.cb_target.addItem("New entry from the template 'MAD Sample'", NEW)
        self.cb_target.setCurrentIndex(0)           # an existing entry of the sample goes first

    def on_connect(self, quiet: bool = False):
        """Read the chemicals and search for entries of the sample."""
        self._searched = False
        try:
            c = self.client()
            self.resources = P.fetch_resources(c)
            P.save_cache(self.resources)
            found = G.find_entries(c, self.ed_title.text())
            linked = self.db.get_sample(G.sample_of(self.ed_title.text()) or "-") or {}
            eid = linked.get("elab_id")
            if eid and (linked.get("elab_kind") or "experiments") == "experiments" \
                    and int(eid) not in [t.id for t in found]:
                found.append(G.Target(int(eid), f"{linked.get('name', '')} (entry linked in the database)"))
        except Exception as exc:
            self.lbl.setText(f"elabFTW not reached: {html.escape(str(exc))}")
            if not quiet:
                show_error(self, "elabFTW", exc)
            return
        self._searched = True
        self._set_targets(found)
        self._fill_table()
        self.lbl.setText(f"{len(found)} existing entry/entries of this sample found."
                         if found else "No entry of this sample found: a new one will be created.")

    def target(self) -> int | None:
        """Id of the chosen entry, None for a new one."""
        t = self.ed_other.text().strip()
        if t:
            m = re.fullmatch(r"#?(\d+)", t) or re.search(r"experiments\.php\?(?:[^#]*&)?id=(\d+)", t)
            if not m:
                raise ValueError(f"'{t}' is neither an entry number nor a link to an experiment.")
            return int(m.group(1))
        d = self.cb_target.currentData()
        return None if d == NEW else int(d)

    def _state(self):
        """Everything the preview depends on."""
        chems = {k: (c.id if c else None) for k, c in self.chemicals().items()}
        return (self.cb_block.currentIndex(), self.cb_user.currentText(), self.target(), self.ed_title.text().strip(),
                self.chk_over.isChecked(), tuple(sorted(chems.items())))

    def on_preview(self) -> bool:
        self._previewed = None
        try:
            state, eid, c = self._state(), self.target(), self.client()
            if eid is None:
                if not self.ed_title.text().strip():
                    raise ValueError("Enter a title (sample name) for the new entry.")
                if not self._searched:
                    raise RuntimeError("Press 'Search entries' first, so that no second entry of the sample is made.")
                body, modified = G.template(c)[1], None
                where = f"New entry <b>{html.escape(self.ed_title.text().strip())}</b>"
            else:
                ent = c._get(f"experiments/{eid}")
                if ent.get("locked"):
                    raise PermissionError(f"Entry #{eid} is locked in elabFTW.")
                body, modified = ent.get("body") or "", ent.get("modified_at")
                where = f"Existing entry <b>#{eid} {html.escape(elab._clean(ent.get('title') or ''))}</b>"
            p = G.plan(body, self.header, self.chemicals(), self.chk_over.isChecked(), self.path.name)
        except Exception as exc:
            show_error(self, "Preview", exc)
            return False
        self._previewed = (state, modified, p)

        def ul(items):
            return "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>"
        self.view.setHtml(
            f"<p>{where}</p><p><b>Written into the growth table</b></p>"
            + (ul(p.changes) if p.changes else "<p>nothing</p>")
            + ("<p><b>Please check</b></p>" + ul(p.notes) if p.notes else "")
            + f"<p><b>{'Replaces the earlier import block' if p.replaces else 'New block below the table'}</b></p>"
            + G.block_html(self.header, self.path.name))
        return True

    def on_write(self):
        try:
            state = self._state()
        except Exception as exc:
            show_error(self, "Import growth data", exc)
            return
        if self._previewed is None or self._previewed[0] != state:
            if self.on_preview():
                self.lbl.setText("Check the preview below, then press 'Write to elabFTW …' again.")
            return
        _, modified, p = self._previewed
        eid = self.target()
        where = f"entry #{eid}" if eid is not None else f"a new entry '{self.ed_title.text().strip()}'"
        text = (f"Write into {where}?\n\n{len(p.changes)} cell(s) of the growth table and the block '{G.HEADING}'."
                + (f"\n{len(p.notes)} point(s) to check, see the preview." if p.notes else "")
                + "\n\nWeighed masses in the growth table are subtracted from the elabFTW inventory by the automatic "
                  "booking, as for masses entered by hand.")
        if QMessageBox.question(self, "Write to elabFTW", text) != QMessageBox.Yes:
            return
        self._previewed = None                      # whatever happens now, a second write needs a new preview
        try:
            res = G.write(self.client(), self.header, eid, self.ed_title.text(), self.chemicals(),
                          self.chk_over.isChecked(), self.path.name, modified)
            self.users.last = self.cb_user.currentText()
        except Exception as exc:
            show_error(self, "Import growth data", exc)
            self._searched = False                  # the entry may exist now: search again before creating one
            return
        link = elab.entry_link(connection(), "experiments", res.eid)
        msg = f"{'Created' if res.created else 'Changed'}: entry #{res.eid}\n{link}"
        if res.warnings:
            msg += "\n\nPlease check:\n" + "\n".join("• " + w for w in res.warnings)
        msg += "\n\n" + self._update_db(res.entity)
        QMessageBox.information(self, "Import growth data", msg)
        self.accept()

    def _update_db(self, entity: dict) -> str:
        """Take the entry into the sample database right away (else the next sync does it)."""
        try:
            if self.db.readonly:
                return "The database is read-only right now; the next sync takes the values over."
            entry = elab.entry_from_entity(entity, "experiments")
            if entry is None:
                return "The title contains no sample name such as CIO38: the entry is not taken into the database."
            elab.apply_entry(self.db, entry, force=True)
            from .db_widgets import BUS
            BUS.changed.emit()
            return f"Database updated ({entry.sample})."
        except Exception as exc:
            return f"Database not updated ({exc}); the next sync takes the values over."


def connection() -> dict:
    """Connection settings with the same default address as :func:`elab_users.client_for`."""
    cfg = elab.load_config()
    return cfg if cfg.get("url") else {**cfg, "url": "https://elab.physik.uni-augsburg.de"}


def open_for(parent, db, path):
    try:
        dlg = GrowthImportDialog(db, path, parent)
    except Exception as exc:
        show_error(parent, "Import growth data", exc, path=path)
        return
    dlg.exec()
