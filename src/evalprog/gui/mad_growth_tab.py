"""Tab "MAD growth": enter the growth data of a thin film and write it into its lab book entry.

The fields are the growth table of the elabFTW template 'MAD Sample', read from the template (new
sample) or from the sample's entry (existing one), so a changed template shows up here without a
code change. A new sample becomes an entry from the template; only entered cells are written.
"""

from __future__ import annotations

import html

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDateEdit, QFormLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLineEdit, QMessageBox, QPushButton, QTableWidget, QVBoxLayout,
                               QWidget)

from evalprog.db import elab, elab_users
from evalprog.db import growth_import as G
from evalprog.db import precursors as P
from evalprog.db import resources as R

from . import growth_booking
from .precursor_dialog import GrowthGridMixin, _num_text
from .widgets import hbox, info_label, show_error

LAYERS = [("L2 ", "layer 2"), ("L3 ", "layer 3"), ("cap ", "capping layer")]
# not taken over from another sample: these belong to one deposition only. Masses would also be
# subtracted from the inventory a second time.
NOT_COPIED = ("mass", "Sample Nr", "Substrate Nr")


class MADGrowthTab(GrowthGridMixin, QWidget):
    def __init__(self, parent=None, db=None):
        super().__init__(parent)
        self._db = db                          # callable -> Database (None: current_db)
        self.client_factory = elab_users.client_for
        self.eid: int | None = None            # None: a new sample
        self.entity = None
        self.body = ""                         # template or entry text the grid was built from
        self.grid: list[list[P.Cell]] = []
        self._editors: list = []
        self._nmiss = 0
        self.resources, _ = P.load_cache()
        self._build()

    # ---------------------------------------------------------------- build
    def _build(self):
        self.cb_user = QComboBox()
        self.users = elab_users.Users()
        self._fill_users()
        self.cb_user.setToolTip("Writing needs a Read/Write API key (users: Planner tab → Users …)")
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText("sample name = title of the entry, e.g. CIO38_STO(001)")
        self.ed_title.returnPressed.connect(self.on_open)
        self.ed_date = QDateEdit(QDate.currentDate())
        self.ed_date.setCalendarPopup(True)
        self.ed_date.setDisplayFormat("yyyy-MM-dd")

        self.cb_substrate = QComboBox()
        self.cb_substrate.setMinimumWidth(260)

        def button(text, slot, tip):
            b = QPushButton(text)
            b.clicked.connect(lambda: slot())
            b.setToolTip(tip)
            return b

        b_new = button("New sample", self.on_new, "Empty form from the lab book template")
        b_open = button("Open existing …", self.on_open, "Load the entry of the sample named above")
        self.b_copy = button("Copy from sample …", self.on_copy,
                             "Fill the empty fields with the values of another sample (without weighed masses, "
                             "sample and substrate number)")
        b_res = button("Update chemicals list", self.on_refresh_resources, "Read the chemicals from elabFTW")
        self.layer_boxes = {}
        for pre, name in LAYERS:
            c = QCheckBox(name)
            c.toggled.connect(lambda _on: self._show_layers())
            self.layer_boxes[pre] = c
        self.chk_all = QCheckBox("all resources (not only 'Chemicals')")
        self.chk_all.toggled.connect(lambda _on: self._rebuild())
        self.chk_over = QCheckBox("allow changing filled values")
        self.chk_over.toggled.connect(self._allow_changes)
        self.b_save = button("Create entry in the lab book …", self.on_save, "Asks before anything is written")

        self.lbl = info_label("Press 'New sample' to enter a growth, or type a sample name and press "
                              "'Open existing …' to complete one.")
        self.lbl.setOpenExternalLinks(True)
        self.table = QTableWidget(0, 0)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QTableWidget.NoSelection)

        form = QFormLayout()
        form.addRow("elabFTW user", self.cb_user)
        form.addRow("Sample", hbox(self.ed_title, "date", self.ed_date))
        form.addRow("Substrate", hbox(self.cb_substrate))
        buttons = QHBoxLayout()
        for w in (b_new, b_open, self.b_copy, b_res):
            buttons.addWidget(w)
        buttons.addStretch(1)
        opts = QHBoxLayout()
        for w in (*self.layer_boxes.values(), self.chk_all, self.chk_over):
            opts.addWidget(w)
        opts.addStretch(1)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(self.b_save)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addLayout(opts)
        lay.addWidget(self.lbl)
        lay.addWidget(self.table, 1)
        lay.addLayout(bottom)
        self.b_save.setEnabled(False)
        self.b_copy.setEnabled(False)

    def _fill_users(self):
        current = self.cb_user.currentText()
        self.users = elab_users.Users()
        names = self.users.names()
        self.cb_user.clear()
        self.cb_user.addItems(names)
        pick = current or self.users.last
        if pick in names:
            self.cb_user.setCurrentText(pick)

    def showEvent(self, event):
        self._fill_users()            # a user may have been added in another tab
        super().showEvent(event)

    def database(self):
        if self._db is not None:
            return self._db()
        from .db_widgets import current_db
        return current_db()

    def client(self) -> elab.Client:
        user = self.cb_user.currentText()
        if not user:
            raise RuntimeError("No elabFTW user with an API key (Planner tab → Users …, or Connection …).")
        return self.client_factory(user)

    # ----------------------------------------------------------------- grid
    def on_refresh_resources(self, quiet: bool = False):
        try:
            self.resources = P.fetch_resources(self.client())
            P.save_cache(self.resources)
        except Exception as exc:
            if not quiet:
                show_error(self, "Update chemicals list", exc)
        r = self.cb_substrate.currentData()
        sid, title = P.substrate_of(self.body)
        self._fill_substrates(r.id if r else sid, title)
        self._rebuild()

    def _typed(self) -> dict:
        """What is in the editors now: (row, col) -> {field: text, 'chem': text}."""
        out = {}
        for c, fields, combo in self._editors:
            vals = {k: ed.text() for k, ed in fields.items() if ed.isEnabled()}
            if combo is not None and combo.isEnabled():
                vals["chem"] = combo.currentText()
            out[(c.row, c.col)] = vals
        return out

    def _put(self, typed: dict, only_empty: bool = False) -> int:
        n = 0
        for c, fields, combo in self._editors:
            for k, text in typed.get((c.row, c.col), {}).items():
                if not text:
                    continue
                if k == "chem":
                    if combo is not None and combo.isEnabled() and not (only_empty and combo.currentText()):
                        i = combo.findText(text)
                        if i >= 0:
                            combo.setCurrentIndex(i)
                        else:
                            combo.setEditText(text)
                        n += 1
                elif k in fields and fields[k].isEnabled() and not (only_empty and fields[k].text()):
                    fields[k].setText(text)
                    n += 1
        return n

    def _rebuild(self, keep: bool = True):
        typed = self._typed() if keep else {}
        self.table.clear()
        self._editors, self._nmiss = [], 0
        ncol = max((len(r) for r in self.grid), default=0)
        self.table.setRowCount(len(self.grid))
        self.table.setColumnCount(ncol)
        choices = self._choices()
        for i, row in enumerate(self.grid):
            for cell in row:
                # of a layer without material yet, the fields are marked only once it is ticked
                box = self.layer_boxes.get(cell.layer)
                cell.used = box is None or box.isChecked()
                w, fields, combo = self._cell_widget(cell, choices)
                self.table.setCellWidget(i, cell.col, w)
                if fields or combo is not None:
                    self._editors.append((cell, fields, combo))
        self._put(typed)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        if ncol:
            hh.setSectionResizeMode(0, QHeaderView.Interactive)
            self.table.setColumnWidth(0, 110)
        self._show_layers()

    def _show_layers(self):
        for i, row in enumerate(self.grid):
            box = self.layer_boxes.get(row[0].layer) if row else None
            self.table.setRowHidden(i, box is not None and not box.isChecked())
        self.table.resizeRowsToContents()

    def _allow_changes(self, on: bool):
        self._rebuild()
        self.cb_substrate.setEnabled(on or self.eid is None or not P.substrate_of(self.body)[1])

    # "filled values" of a new sample are the defaults of the template: always editable
    def _field(self, cell, key, placeholder, numeric=True):
        ed = super()._field(cell, key, placeholder, numeric)
        if self.eid is None:
            ed.setEnabled(cell.editable)
        return ed

    def _chem_combo(self, cell, choices):
        cb = super()._chem_combo(cell, choices)
        if self.eid is None:
            cb.setEnabled(cell.editable)
        return cb

    def _fill_substrates(self, pick: int | None = None, title: str = ""):
        """Substrates of the inventory, with the one of the entry (or template) selected."""
        subs = sorted((r for r in self.resources if r.category in R.SUBSTRATE_CATEGORIES),
                      key=lambda r: r.title.lower())
        self.cb_substrate.clear()
        for r in subs:
            self.cb_substrate.addItem(r.title, r)
        i = next((k for k, r in enumerate(subs) if r.id == pick), -1)
        if i < 0:       # not (or no longer) in the list: shown, but not written
            self.cb_substrate.insertItem(0, title or "(not given)", None)
            i = 0
        self.cb_substrate.setCurrentIndex(i)

    def _new_substrate(self) -> P.Resource | None:
        """The chosen substrate if it differs from the one in the entry."""
        r = self.cb_substrate.currentData()
        if r is None or not self.cb_substrate.isEnabled() or r.id == P.substrate_of(self.body)[0]:
            return None
        return r

    def _show(self, body: str):
        self.body = body
        self.grid = P.growth_table(body)
        used = {r[0].layer for r in self.grid if r and any(
            c.kind == "kv" and c.label.lower() == "material" and (c.values or {}).get("value") for c in r)}
        for pre, box in self.layer_boxes.items():
            box.blockSignals(True)
            box.setChecked(pre in used)
            box.setEnabled(any(r and r[0].layer == pre for r in self.grid))
            box.blockSignals(False)
        self._rebuild(keep=False)
        new = self.eid is None
        sid, title = P.substrate_of(body)
        self._fill_substrates(sid, title)
        self.cb_substrate.setEnabled(new or not title or self.chk_over.isChecked())
        self.chk_over.setEnabled(not new)
        self.ed_date.setEnabled(new)
        self.b_save.setText("Create entry in the lab book …" if new else "Write changes to the lab book …")
        self.b_save.setEnabled(bool(self.grid))
        self.b_copy.setEnabled(bool(self.grid))

    # -------------------------------------------------------------- actions
    def _has_input(self) -> bool:
        try:
            return bool(self.grid and (self.edits() or self._new_substrate()))
        except ValueError:
            return True

    def _discard_ok(self) -> bool:
        return not self._has_input() or QMessageBox.question(
            self, "MAD growth", "Discard what you have entered and not written yet?") == QMessageBox.Yes

    def on_new(self):
        if not self._discard_ok():
            return
        try:
            c = self.client()
            body = G.template(c)[1]
        except Exception as exc:
            show_error(self, "Read the template", exc)
            return
        self.eid, self.entity = None, None
        if not self.resources:
            self._load_resources(c)
        self.ed_title.clear()
        self._show(body)
        self.lbl.setText("New sample. Only the fields you fill in are written into a new entry from the "
                         "template; the rest stays as in the template.")
        self.ed_title.setFocus()

    def _load_resources(self, client):
        try:
            self.resources = P.fetch_resources(client)
            P.save_cache(self.resources)
        except Exception:     # the chemicals can be read later with the button
            pass

    def _pick_entry(self, client, name: str, title: str):
        """Id of the entry of ``name``: asks if there are several. None: nothing found or cancelled."""
        found = G.find_entries(client, name)
        if not found:
            QMessageBox.information(self, title, f"No entry of '{name}' found in elabFTW.")
            return None
        if len(found) == 1:
            return found[0].id
        labels = [t.label for t in found]
        choice, ok = QInputDialog.getItem(self, title, "Entry", labels, 0, False)
        return found[labels.index(choice)].id if ok else None

    def on_open(self):
        name = self.ed_title.text().strip()
        if not name:
            QMessageBox.information(self, "Open entry", "Type the sample name first.")
            return
        if not self._discard_ok():
            return
        try:
            c = self.client()
            eid = self._pick_entry(c, name, "Open entry")
            if eid is None:
                return
            if not self.resources:
                self._load_resources(c)
            self._open(c, eid)
        except Exception as exc:
            show_error(self, "Open entry", exc)

    def _open(self, client, eid: int):
        ent = client._get(f"experiments/{int(eid)}")
        self.eid, self.entity = int(eid), ent
        title = elab._clean(ent.get("title") or "")
        self.ed_title.setText(title)
        if (day := QDate.fromString(str(ent.get("date") or "")[:10], "yyyy-MM-dd")).isValid():
            self.ed_date.setDate(day)
        self._show(ent.get("body") or "")
        cfg = elab.load_config()
        link = elab.entry_link(cfg, "experiments", self.eid) if cfg.get("url") else ""
        msg = (f"{self._nmiss} empty field(s) (yellow)." if self.grid
               else "This entry has no growth table (template 'MAD Sample').")
        self.lbl.setText(f"Existing entry <b>#{self.eid} {html.escape(title)}</b> "
                         + (f"(<a href='{link}'>open in elabFTW</a>)" if link else "") + f": {msg}")

    def on_copy(self):
        name, ok = QInputDialog.getText(self, "Copy from sample", "Sample name (e.g. CIO37)")
        if not ok or not name.strip():
            return
        try:
            c = self.client()
            eid = self._pick_entry(c, name.strip(), "Copy from sample")
            if eid is None:
                return
            source_body = c._get(f"experiments/{int(eid)}").get("body") or ""
            source = P.growth_table(source_body)
        except Exception as exc:
            show_error(self, "Copy from sample", exc)
            return
        by_key, used = {}, set()
        for row in source:
            for cell in row:
                by_key[(cell.layer, cell.kind, cell.label)] = cell.values or {}
                if cell.kind == "kv" and cell.label.lower() == "material" and (cell.values or {}).get("value"):
                    used.add(cell.layer)
        for pre, box in self.layer_boxes.items():
            if pre in used and box.isEnabled():
                box.setChecked(True)
        self._rebuild()
        k = next((k for k in range(self.cb_substrate.count()) if self.cb_substrate.itemData(k) is not None
                  and self.cb_substrate.itemData(k).id == P.substrate_of(source_body)[0]), -1)
        if k >= 0 and self.cb_substrate.isEnabled():
            self.cb_substrate.setCurrentIndex(k)
        values = {}
        for row in self.grid:
            for cell in row:
                if cell.layer in self.layer_boxes and cell.layer not in used:
                    continue
                if cell.label in NOT_COPIED:
                    continue
                src = by_key.get((cell.layer, cell.kind, cell.label), {})
                values[(cell.row, cell.col)] = {k: _num_text(v) for k, v in src.items()
                                                if k != "chem_id" and k not in NOT_COPIED}
        # in a new sample the template defaults give way to the other sample's values
        n = self._put(values, only_empty=self.eid is not None)
        self.lbl.setText(f"{n} field(s) taken over from {html.escape(name.strip())}. Weighed masses, sample and "
                         "substrate number are not copied. Check the values before writing.")

    def on_save(self):
        title = self.ed_title.text().strip()
        try:
            edits = self.edits()
            c = self.client()
            if self.eid is None:
                self._create(c, title, edits)
            else:
                self._change(c, edits)
        except Exception as exc:
            show_error(self, "MAD growth", exc)

    def _create(self, c: elab.Client, title: str, edits: list):
        if not title or not G.sample_of(title):
            raise ValueError("Enter the sample name (such as CIO38) as title of the entry.")
        sample = G.sample_of(title)
        same = [t for t in G.find_entries(c, title) if G.sample_of(t.title) == sample]
        if same:
            raise RuntimeError(f"There is already an entry of {sample}: {same[0].label}. Use 'Open existing …'.")
        tid, body = G.template(c)
        if body != self.body:
            raise RuntimeError("The template was changed in elabFTW meanwhile. Use 'Copy from sample …' or "
                               "note your values, then press 'New sample'.")
        changes = P.apply_edits(body, edits, overwrite=True)[1] if edits else []   # fails before anything exists
        substrate = self._new_substrate()
        chosen = self.cb_substrate.currentData()
        default_id = P.substrate_of(body)[0]
        if substrate is not None:
            P.set_substrate(body, substrate)
            changes.append(f"Substrate: {substrate.title}")
        text = "\n".join("• " + ch for ch in changes) or "(no values, the empty template)"
        if QMessageBox.question(self, "Create entry",
                                f"Create the lab book entry '{title}' with these values?\n\n{text}\n\n"
                                "Nothing is subtracted from the stock without asking you next.") \
                != QMessageBox.Yes:
            return
        category = (c.get_json(f"experiments_templates/{tid}") or {}).get("category")
        eid = int(c.create_experiment(title, template=tid, category=category,
                                      date=self.ed_date.date().toString("yyyy-MM-dd")))
        warn = []
        try:
            if edits or substrate is not None:
                res = P.write(c, "experiments", eid, edits=edits, overwrite=True, substrate=substrate)
                warn += res.link_errors or []
            if substrate is not None and default_id:      # drop the link the template brought along
                try:
                    c._request("DELETE", f"experiments/{eid}/items_links/{default_id}")
                except Exception:
                    pass
        except Exception as exc:
            warn.append(f"the values were NOT written ({exc}). Entry #{eid} exists: the form is kept, press "
                        "'Open existing …' only after noting your values.")
            self._done(eid, sample, warn, c, reload=False)
            return
        self._done(eid, sample, warn, c)

    def _change(self, c: elab.Client, edits: list):
        over = self.chk_over.isChecked()
        substrate = self._new_substrate()
        pre = P.write(c, "experiments", self.eid, edits=edits, dry_run=True, overwrite=over,
                      substrate=substrate) if edits or substrate is not None else None
        if pre is None or not pre.changes:
            QMessageBox.information(self, "MAD growth", "Nothing to change.")
            return
        sample = G.sample_of(elab._clean((self.entity or {}).get("title") or ""))
        text = "\n".join("• " + ch for ch in pre.changes)
        if QMessageBox.question(self, "Write to elabFTW",
                                f"Write into the entry of {sample or self.eid}?\n\n{text}") != QMessageBox.Yes:
            return
        res = P.write(c, "experiments", self.eid, edits=edits, overwrite=over, substrate=substrate,
                      expected_modified=(self.entity or {}).get("modified_at"))
        self._done(self.eid, sample, res.link_errors or [], c, created=False)

    def _done(self, eid: int, sample: str, warn: list, c, created: bool = True, reload: bool = True):
        self.users.last = self.cb_user.currentText()
        info = [f"Entry #{eid} {'created' if created else 'changed'}."]
        try:
            entity = c._get(f"experiments/{int(eid)}")
            info.append(self._update_db(entity, sample))
        except Exception as exc:
            info.append(f"Database not updated ({exc}); the next sync takes the values over.")
        if warn:
            info.append("Please check: " + "; ".join(warn))
        if reload:
            try:
                self._open(c, eid)
            except Exception as exc:
                info.append(f"The entry could not be read again ({exc}).")
        QMessageBox.information(self, "MAD growth", "\n\n".join(i for i in info if i))
        growth_booking.check(self, force=True, quiet=True)      # the question about the stock

    def _update_db(self, entity: dict, sample: str) -> str:
        db = self.database()
        if db.readonly:
            return "The database is read-only right now; the next sync takes the values over."
        entry = elab.entry_from_entity(entity, "experiments")
        if entry is None or entry.sample != sample:
            return "The database is updated by the next sync."
        elab.apply_entry(db, entry, force=True)
        from .db_widgets import BUS
        BUS.changed.emit()
        return f"Database updated ({sample})."
