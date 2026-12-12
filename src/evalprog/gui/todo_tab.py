"""To-dos tab: to-dos and problems that live in elabFTW (steps of entries + personal to-do list).

Nothing is stored by the program: every change is written to elabFTW at once and the list is read back.
"""

from __future__ import annotations

import os
import threading

from PySide6.QtCore import QDate, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog, QDialogButtonBox,
                               QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from evalprog.db import elab, elab_users
from evalprog.db import todos as T

from .widgets import combo, group, hbox, info_label, scroll_panel, show_error

COLS = ["Kind", "Text", "Entry (sample / measurement / device)", "Written", "Deadline", "Status", "Done"]
SCOPES = ["My entries", "Whole team"]
SHOW = ["Open", "Open + done", "Done"]
KINDS = ["To-dos and problems", "To-dos", "Problems"]
STATUS_COLOR = {"overdue": QColor(245, 190, 190), "problem": QColor(255, 225, 160)}
PERSONAL_LABEL = "Personal to-do list in elabFTW (no entry)"


class _Done(QObject):
    done = Signal(object, object)


def _client(user: str) -> elab.Client:
    if not user:
        raise RuntimeError("No elabFTW user with an API key (Planer tab → Users …, or Database tab → "
                           "Connection …).")
    return elab_users.client_for(user)


class TodoDialog(QDialog):
    """New to-do / problem: kind, text, where it goes (entry or personal list), deadline."""

    def __init__(self, client_fn, entries: list[dict], kind: str = T.TODO, entity: dict | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("New to-do or problem (elabFTW)")
        self.resize(640, 320)
        self._client_fn = client_fn
        self.cb_kind = combo(["To-do", "Problem"])
        self.cb_kind.setCurrentIndex(1 if kind == T.PROBLEM else 0)
        self.ed_text = QPlainTextEdit()
        self.ed_text.setPlaceholderText("What has to be done / what is wrong?")
        self.ed_text.setFixedHeight(80)
        self.cb_entry = QComboBox()
        self.cb_entry.setMinimumWidth(420)
        self.cb_entry.addItem(PERSONAL_LABEL, None)
        for e in entries:
            self._add_entry(e)
        if entity is not None:
            self._add_entry(entity, select=True)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Find an entry in elabFTW (sample, measurement, device) …")
        self.ed_search.returnPressed.connect(self.on_search)
        b_search = QPushButton("Search")
        b_search.clicked.connect(self.on_search)
        self.chk_dead = QCheckBox("Deadline")
        self.ed_dead = QDateEdit(QDate.currentDate().addDays(7))
        self.ed_dead.setCalendarPopup(True)
        self.ed_dead.setDisplayFormat("yyyy-MM-dd")
        self.ed_dead.setEnabled(False)
        self.chk_dead.toggled.connect(self.ed_dead.setEnabled)
        self.cb_entry.currentIndexChanged.connect(self._entry_changed)

        form = QFormLayout()
        form.addRow("Kind", self.cb_kind)
        form.addRow("Text", self.ed_text)
        form.addRow("In elabFTW at", self.cb_entry)
        row = QHBoxLayout()
        row.addWidget(self.ed_search, 1)
        row.addWidget(b_search)
        form.addRow("", row)
        row = QHBoxLayout()
        row.addWidget(self.chk_dead)
        row.addWidget(self.ed_dead)
        row.addStretch(1)
        form.addRow("", row)
        self.note = info_label("")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Write to elabFTW")
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(bb)
        self._entry_changed()

    def _add_entry(self, e: dict, select: bool = False):
        for i in range(1, self.cb_entry.count()):
            d = self.cb_entry.itemData(i)
            if d and d["kind"] == e["kind"] and int(d["id"]) == int(e["id"]):
                if select:
                    self.cb_entry.setCurrentIndex(i)
                return
        cat = f" [{e['category']}]" if e.get("category") else ""
        label = f"{e.get('title') or '?'}{cat}  ({'experiment' if e['kind'] == 'experiments' else 'resource'} " \
                f"{e['id']})"
        self.cb_entry.addItem(label, e)
        if select:
            self.cb_entry.setCurrentIndex(self.cb_entry.count() - 1)

    def _entry_changed(self, *_):
        personal = self.cb_entry.currentData() is None
        self.chk_dead.setEnabled(not personal)
        if personal:
            self.chk_dead.setChecked(False)
        self.note.setText("Goes to your personal to-do list in elabFTW. That list has no 'done' state: "
                          "marking it done removes it there." if personal else
                          "Written as a step of this entry: it shows in the entry and on elabFTW's to-do page.")

    def on_search(self):
        q = self.ed_search.text().strip()
        if not q:
            return
        try:
            found = T.search_entries(self._client_fn(), q)
        except Exception as exc:
            show_error(self, "Search elabFTW", exc)
            return
        if not found:
            self.note.setText(f"No entry found for “{q}”.")
            return
        for e in found:
            self._add_entry(e)
        self._add_entry(found[0], select=True)
        self.note.setText(f"{len(found)} entries found; pick one in the list.")

    def _ok(self):
        if not self.ed_text.toPlainText().strip():
            self.note.setText("Write a text first.")
            return
        self.accept()

    def values(self) -> dict:
        return {"kind": T.PROBLEM if self.cb_kind.currentIndex() == 1 else T.TODO,
                "text": self.ed_text.toPlainText().strip(), "entity": self.cb_entry.currentData(),
                "deadline": self.ed_dead.date().toString("yyyy-MM-dd") if self.chk_dead.isChecked() else ""}


class TodoTab(QWidget):
    def __init__(self, db=None, parent=None):
        super().__init__(parent)
        self._db = db
        self.todos: list[T.Todo] = []
        self._shown: list[T.Todo] = []
        self._sig = _Done()
        self._sig.done.connect(self._fetched)
        self._busy = False
        self._started = False
        self.users = elab_users.Users()

        # same layout as the Database tab: control panel left, table right
        panel, lay = scroll_panel(400)
        self.cb_user = QComboBox()
        self.cb_user.setToolTip("elabFTW user whose key is used (users: Planer tab → Users …)")
        self.b_reload = QPushButton("Reload")
        self.lbl_src = info_label("Everything is stored in elabFTW, nothing on this computer or the chair drive.")
        lay.addWidget(group("elabFTW", [("User", self.cb_user), self.b_reload, self.lbl_src]))

        self.scope = combo(SCOPES)
        self.scope.setToolTip("Steps in your own entries, or in all entries of the team")
        self.show_sel = combo(SHOW)
        self.kind = combo(KINDS)
        self.search = QLineEdit()
        self.search.setPlaceholderText("text, sample, entry, e.g. CIO38, PPMS")
        self.search.setClearButtonEnabled(True)
        lay.addWidget(group("Filter", [("Entries", self.scope), ("Status", self.show_sel), ("Kind", self.kind),
                                       ("Search", self.search)]))

        self.b_new = QPushButton("New to-do …")
        self.b_problem = QPushButton("New problem …")
        self.b_done = QPushButton("Done / solved …")
        self.b_reopen = QPushButton("Reopen")
        self.b_edit = QPushButton("Edit text …")
        self.b_dead = QPushButton("Deadline …")
        self.b_open = QPushButton("Open in elabFTW")
        lay.addWidget(group("To-dos and problems", [hbox(self.b_new, self.b_problem), hbox(self.b_done, self.b_reopen),
                                                    hbox(self.b_edit, self.b_dead), self.b_open]))
        lay.addWidget(group("Where they are stored", [info_label(
            "To-dos and problems of a sample, measurement or device are steps of that elabFTW entry (also on "
            "elabFTW's own to-do page); others go to your personal elabFTW to-do list. A problem is a step whose "
            "text starts with 'Problem:'; the solution is added to its text when it is closed. Done steps are "
            "listed for entries with open steps or that were written from here.")]))

        self.status = QLabel("")
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)   # own order until a click
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setSectionsMovable(True)
        self.table.setWordWrap(True)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.status)
        rl.addWidget(self.table, 1)
        main = QHBoxLayout(self)
        main.addWidget(panel)
        main.addWidget(right, 1)

        self._fill_users()
        self.scope.currentIndexChanged.connect(self.reload)
        self.cb_user.currentIndexChanged.connect(self.reload)
        for w in (self.show_sel, self.kind):
            w.currentIndexChanged.connect(self.fill)
        self.search.textChanged.connect(self.fill)
        self.b_reload.clicked.connect(self.reload)
        self.b_new.clicked.connect(lambda: self.on_new(T.TODO))
        self.b_problem.clicked.connect(lambda: self.on_new(T.PROBLEM))
        self.b_done.clicked.connect(self.on_done)
        self.b_reopen.clicked.connect(self.on_reopen)
        self.b_edit.clicked.connect(self.on_edit)
        self.b_dead.clicked.connect(self.on_deadline)
        self.b_open.clicked.connect(self.open_in_elab)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.itemDoubleClicked.connect(lambda *_: self.open_in_elab())
        self._sel_changed()

    # ------------------------------------------------------------ data
    def _fill_users(self):
        self.cb_user.blockSignals(True)
        self.cb_user.clear()
        names = self.users.names()
        self.cb_user.addItems(names)
        if self.users.last in names:
            self.cb_user.setCurrentText(self.users.last)
        self.cb_user.blockSignals(False)

    def client(self) -> elab.Client:
        return _client(self.cb_user.currentText())

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._started:
            self._started = True
            if not os.environ.get("EVALPROG_SMOKE") and not os.environ.get("EVALPROG_NO_SYNC"):
                QTimer.singleShot(200, self.reload)

    def reload(self, *_):
        if self._busy:
            return
        try:
            client = self.client()
        except Exception as exc:
            self.status.setText(str(exc))
            return
        scope = "team" if self.scope.currentIndex() == 1 else "user"
        known = T.load_known()
        self._busy = True
        self.b_reload.setEnabled(False)
        self.status.setText("Reading to-dos from elabFTW …")

        def work():
            try:
                res, err = T.fetch(client, scope, known), None
            except Exception as exc:     # noqa: BLE001 - shown in the status line
                res, err = None, exc
            self._sig.done.emit(res, err)

        threading.Thread(target=work, daemon=True).start()

    def _fetched(self, todos, err):
        self._busy = False
        self.b_reload.setEnabled(True)
        if err is not None:
            self.status.setText(f"elabFTW not reachable or refused ({err}).")
            return
        self.todos = todos
        self.fill()

    def _db_entries(self) -> list[dict]:
        """Sample entries known to the sample database (for the entry list of the dialog)."""
        try:
            if self._db is not None:
                db = self._db()
            else:
                from .db_widgets import current_db
                db = current_db()
            df = db.samples_frame()
        except Exception:
            return []
        out = []
        for _, r in df.iterrows():
            if r.get("elab_id") and str(r.get("elab_id")) != "nan":
                out.append({"kind": r.get("elab_kind") or "experiments", "id": int(r["elab_id"]),
                            "title": r.get("name") or ""})
        return out

    # ------------------------------------------------------------ view
    def _visible(self, t: T.Todo) -> bool:
        s = self.show_sel.currentIndex()
        if (s == 0 and t.done) or (s == 2 and not t.done):
            return False
        k = self.kind.currentIndex()
        if (k == 1 and t.kind != T.TODO) or (k == 2 and t.kind != T.PROBLEM):
            return False
        q = self.search.text().strip().lower()
        if q:
            hay = " ".join([t.text, t.where, t.solution]).lower()
            return all(w in hay for w in q.split())
        return True

    def fill(self, *_):
        self._shown = [t for t in self.todos if self._visible(t)]
        self._shown.sort(key=lambda t: (t.done, t.kind != T.PROBLEM, t.deadline or "9999", t.where))
        tb = self.table
        tb.setSortingEnabled(False)
        tb.setRowCount(len(self._shown))
        for i, t in enumerate(self._shown):
            text = t.text + (f"\nSolution: {t.solution}" if t.solution else "")
            vals = ["Problem" if t.kind == T.PROBLEM else "To-do", text, t.where, t.created, t.deadline[:10],
                    t.status, t.done_time]
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setData(Qt.UserRole, i)
                if not t.done and (t.status == "overdue" or t.kind == T.PROBLEM):
                    cell.setBackground(STATUS_COLOR["overdue" if t.status == "overdue" else "problem"])
                    cell.setForeground(QColor(0, 0, 0))
                elif t.done:
                    cell.setForeground(QColor(140, 140, 140))
                tb.setItem(i, j, cell)
        tb.setSortingEnabled(True)
        tb.resizeColumnsToContents()
        tb.setColumnWidth(1, min(max(tb.columnWidth(1), 260), 520))
        tb.setColumnWidth(2, min(tb.columnWidth(2), 300))
        tb.resizeRowsToContents()
        c = T.counts(self.todos)
        if not self._busy:
            self.status.setText(f"{c['open']} open to-dos, {c['problems']} open problems"
                                + (f", {c['overdue']} overdue" if c["overdue"] else "")
                                + f"  ·  {len(self._shown)} shown")
        self._sel_changed()

    def current(self) -> T.Todo | None:
        items = self.table.selectedItems()
        if not items:
            return None
        k = items[0].data(Qt.UserRole)
        return self._shown[k] if k is not None and 0 <= k < len(self._shown) else None

    def _sel_changed(self):
        t = self.current()
        self.b_done.setEnabled(t is not None and not t.done)
        self.b_reopen.setEnabled(t is not None and t.done and t.source == T.STEP)
        self.b_edit.setEnabled(t is not None)
        self.b_dead.setEnabled(t is not None and t.source == T.STEP and not t.done)
        self.b_open.setEnabled(t is not None and t.source == T.STEP)

    # ------------------------------------------------------------ actions
    def _run(self, title: str, fn):
        try:
            fn(self.client())
        except Exception as exc:
            show_error(self, title, exc)
            return False
        self.reload()
        return True

    def on_new(self, kind: str = T.TODO, entity: dict | None = None):
        cur = self.current()
        if entity is None and cur is not None and cur.source == T.STEP:
            entity = {"kind": cur.entity_kind, "id": cur.entity_id, "title": cur.entity_title}
        dlg = TodoDialog(self.client, self._db_entries(), kind, entity, self)
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        self._run("Write to elabFTW", lambda c: T.add(c, v["kind"], v["text"], v["entity"], v["deadline"]))

    def on_done(self):
        t = self.current()
        if t is None or t.done:
            return
        solution = ""
        if t.source == T.PERSONAL:
            if QMessageBox.question(self, "Done", "Personal to-dos have no 'done' state in elabFTW: it will be "
                                    f"removed from your list.\n\n{t.text}") != QMessageBox.Yes:
                return
        elif t.kind == T.PROBLEM:
            solution, ok = QInputDialog.getText(self, "Problem solved",
                                                "How was it solved? (added to the text in elabFTW, optional)")
            if not ok:
                return
        self._run("Write to elabFTW", lambda c: T.finish(c, t, solution))

    def on_reopen(self):
        t = self.current()
        if t is not None:
            self._run("Write to elabFTW", lambda c: T.reopen(c, t))

    def on_edit(self):
        t = self.current()
        if t is None:
            return
        text, ok = QInputDialog.getMultiLineText(self, "Edit text", "Text (written to elabFTW):", t.text)
        if ok and text.strip() and text.strip() != t.text:
            self._run("Write to elabFTW", lambda c: T.edit(c, t, text))

    def on_deadline(self):
        t = self.current()
        if t is None or t.source != T.STEP:
            return
        d, ok = QInputDialog.getText(self, "Deadline", "Deadline (YYYY-MM-DD, empty = none):",
                                     text=t.deadline[:10] or QDate.currentDate().addDays(7).toString("yyyy-MM-dd"))
        if not ok:
            return
        d = d.strip()
        if d and not QDate.fromString(d, "yyyy-MM-dd").isValid():
            QMessageBox.warning(self, "Deadline", "Use the form YYYY-MM-DD.")
            return
        self._run("Write to elabFTW", lambda c: T.set_deadline(c, t.entity_kind, t.entity_id, t.id, d))

    def open_in_elab(self):
        t = self.current()
        if t is None or t.source != T.STEP:
            return
        try:
            QDesktopServices.openUrl(QUrl(elab.entry_link(elab.load_config(), t.entity_kind, t.entity_id)))
        except Exception:
            pass
