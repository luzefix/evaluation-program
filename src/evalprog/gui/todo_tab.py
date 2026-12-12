"""To-dos tab: to-dos and problems that live in elabFTW (steps of entries, a shared group entry, the
personal to-do list), the discussion in the entry comments, and the own bookings of the elabFTW
scheduler with reminders.

Nothing is stored by the program: every change is written to elabFTW at once and the list is read back.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime

from PySide6.QtCore import QDate, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog, QDialogButtonBox,
                               QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

from evalprog.db import elab, elab_users
from evalprog.db import todos as T

from .widgets import combo, group, hbox, info_label, scroll_panel, settings, show_error

COLS = ["Kind", "Text", "From", "For", "Entry (sample / measurement / device)", "Written", "Deadline", "Status",
        "Done"]
SCOPES = ["My entries", "Whole team"]
SHOW = ["Open", "Open + done", "Done"]
KINDS = ["To-dos and problems", "To-dos", "Problems"]
PEOPLE = ["Everybody", "For me", "From me"]
STATUS_COLOR = {"overdue": QColor(245, 190, 190), "problem": QColor(255, 225, 160)}
GROUP = {"group": True}
GROUP_LABEL = f"Shared group list (elabFTW entry “{T.GROUP_TITLE}”, the team can read it)"
PERSONAL_LABEL = "Personal to-do list in elabFTW (private, no entry)"
EVERYBODY = "(everybody)"
REMIND_EVERY_MS = 10 * 60 * 1000


class _Sig(QObject):
    todos = Signal(object, object)
    comments = Signal(object, object, object)
    bookings = Signal(object, object)


def _client(user: str) -> elab.Client:
    if not user:
        raise RuntimeError("No elabFTW user with an API key (Planer tab → Users …, or Database tab → "
                           "Connection …).")
    return elab_users.client_for(user)


def _quiet() -> bool:
    return bool(os.environ.get("EVALPROG_SMOKE") or os.environ.get("EVALPROG_NO_SYNC"))


def _when(s: datetime, e: datetime) -> str:
    end = e.strftime("%H:%M") if e.date() == s.date() else e.strftime("%a %d.%m. %H:%M")
    return f"{s.strftime('%a %d.%m. %H:%M')} – {end}"


class TodoDialog(QDialog):
    """New to-do / problem: kind, text, for whom, where it goes (entry, group list, personal), deadline."""

    def __init__(self, client_fn, entries: list[dict], kind: str = T.TODO, entity: dict | None = None,
                 parent=None, people: list[str] = ()):
        super().__init__(parent)
        self.setWindowTitle("New to-do or problem (elabFTW)")
        self.resize(680, 340)
        self._client_fn = client_fn
        self.cb_kind = combo(["To-do", "Problem"])
        self.cb_kind.setCurrentIndex(1 if kind == T.PROBLEM else 0)
        self.ed_text = QPlainTextEdit()
        self.ed_text.setPlaceholderText("What has to be done / what is wrong?")
        self.ed_text.setFixedHeight(80)
        self.cb_to = combo([EVERYBODY] + list(people), editable=True)
        self.cb_to.setToolTip("Colleague or student who should take care of it (written into the text)")
        self.cb_entry = QComboBox()
        self.cb_entry.setMinimumWidth(440)
        self.cb_entry.addItem(GROUP_LABEL, GROUP)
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
        form.addRow("For", self.cb_to)
        form.addRow("In elabFTW at", self.cb_entry)
        form.addRow("", hbox(self.ed_search, b_search))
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
        for i in range(2, self.cb_entry.count()):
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
        d = self.cb_entry.currentData()
        personal = d is None
        self.chk_dead.setEnabled(not personal)
        self.cb_to.setEnabled(not personal)
        if personal:
            self.chk_dead.setChecked(False)
            self.cb_to.setCurrentIndex(0)
        self.note.setText(
            "Private: only you see it. elabFTW keeps no 'done' state there, marking it done removes it."
            if personal else
            "Written as a step of the shared group entry (created at the first use): the team can read and tick it."
            if d is GROUP or (isinstance(d, dict) and d.get("group")) else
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
        to = self.cb_to.currentText().strip()
        return {"kind": T.PROBLEM if self.cb_kind.currentIndex() == 1 else T.TODO,
                "text": self.ed_text.toPlainText().strip(), "entity": self.cb_entry.currentData(),
                "to": "" if to == EVERYBODY else to,
                "deadline": self.ed_dead.date().toString("yyyy-MM-dd") if self.chk_dead.isChecked() else ""}


class TodoTab(QWidget):
    def __init__(self, db=None, parent=None):
        super().__init__(parent)
        self._db = db
        self.todos: list[T.Todo] = []
        self._shown: list[T.Todo] = []
        self.me: dict = {}
        self.people: list[str] = []
        self.bookings: list[T.Booking] = []
        self._sig = _Sig()
        self._sig.todos.connect(self._fetched_all)
        self._sig.comments.connect(self._comments_done)
        self._sig.bookings.connect(self._bookings_done)
        self._busy = False
        self._started = False
        self._remind_timer = None
        self.users = elab_users.Users()

        # same layout as the Database tab: control panel left, table right
        panel, lay = scroll_panel(400)
        self.cb_user = QComboBox()
        self.cb_user.setToolTip("elabFTW user whose key is used (users: Planer tab → Users …)")
        self.b_reload = QPushButton("Reload")
        self.lbl_src = info_label("Everything is stored in elabFTW, nothing on this computer or the chair drive.")
        lay.addWidget(group("elabFTW", [("User", self.cb_user), self.b_reload, self.lbl_src]))

        self.lbl_book = info_label("")
        self.lbl_book.setTextFormat(Qt.RichText)
        self.chk_remind = QCheckBox("Remind me 24 h and 1 h before")
        self.chk_remind.setChecked(settings().value("todo_remind", True, type=bool))
        self.chk_remind.toggled.connect(lambda v: settings().setValue("todo_remind", v))
        lay.addWidget(group("My next measurement times (elabFTW scheduler)", [self.lbl_book, self.chk_remind]))

        self.scope = combo(SCOPES)
        self.scope.setToolTip("Steps in your own entries, or in all entries of the team")
        self.show_sel = combo(SHOW)
        self.kind = combo(KINDS)
        self.people_sel = combo(PEOPLE)
        self.search = QLineEdit()
        self.search.setPlaceholderText("text, name, sample, entry, e.g. CIO38, PPMS")
        self.search.setClearButtonEnabled(True)
        lay.addWidget(group("Filter", [("Entries", self.scope), ("Status", self.show_sel), ("Kind", self.kind),
                                       ("People", self.people_sel), ("Search", self.search)]))

        self.b_new = QPushButton("New to-do …")
        self.b_problem = QPushButton("New problem …")
        self.b_done = QPushButton("Done / solved …")
        self.b_reopen = QPushButton("Reopen")
        self.b_edit = QPushButton("Edit text …")
        self.b_to = QPushButton("For whom …")
        self.b_dead = QPushButton("Deadline …")
        self.b_open = QPushButton("Open in elabFTW")
        lay.addWidget(group("To-dos and problems", [hbox(self.b_new, self.b_problem), hbox(self.b_done, self.b_reopen),
                                                    hbox(self.b_edit, self.b_to), hbox(self.b_dead, self.b_open)]))
        lay.addWidget(group("Where they are stored", [info_label(
            "To-dos and problems of a sample, measurement or device are steps of that elabFTW entry (also on "
            "elabFTW's own to-do page); general ones are steps of the shared entry “To-dos und Probleme”, private "
            "notes go to your personal elabFTW to-do list. A problem is a step whose text starts with 'Problem:'; "
            "author, addressee and the solution are part of its text. The discussion is in the comments of the "
            "entry.")]))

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
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.status)
        tl.addWidget(self.table, 1)

        low = QWidget()
        ll = QVBoxLayout(low)
        ll.setContentsMargins(0, 0, 0, 0)
        self.lbl_disc = QLabel("Discussion (comments of the elabFTW entry)")
        self.chk_all_comments = QCheckBox("all comments of the entry")
        self.chk_all_comments.toggled.connect(self._show_comments)
        ll.addWidget(hbox(self.lbl_disc, self.chk_all_comments))
        self.disc = QTextBrowser()
        self.disc.setOpenExternalLinks(True)
        ll.addWidget(self.disc, 1)
        self.ed_comment = QLineEdit()
        self.ed_comment.setPlaceholderText("Reply / note about the selected item (written as comment in elabFTW)")
        self.ed_comment.returnPressed.connect(self.on_comment)
        self.b_comment = QPushButton("Add comment")
        self.b_comment.clicked.connect(self.on_comment)
        ll.addWidget(hbox(self.ed_comment, self.b_comment))
        self._comments: list[T.Comment] = []
        self._comments_for = None

        right = QSplitter(Qt.Vertical)
        right.addWidget(top)
        right.addWidget(low)
        right.setSizes([480, 220])
        main = QHBoxLayout(self)
        main.addWidget(panel)
        main.addWidget(right, 1)

        self._fill_users()
        self.scope.currentIndexChanged.connect(self.reload)
        self.cb_user.currentIndexChanged.connect(self.reload)
        for w in (self.show_sel, self.kind, self.people_sel):
            w.currentIndexChanged.connect(self.fill)
        self.search.textChanged.connect(self.fill)
        self.b_reload.clicked.connect(self.reload)
        self.b_new.clicked.connect(lambda: self.on_new(T.TODO))
        self.b_problem.clicked.connect(lambda: self.on_new(T.PROBLEM))
        self.b_done.clicked.connect(self.on_done)
        self.b_reopen.clicked.connect(self.on_reopen)
        self.b_edit.clicked.connect(self.on_edit)
        self.b_to.clicked.connect(self.on_to)
        self.b_dead.clicked.connect(self.on_deadline)
        self.b_open.clicked.connect(self.open_in_elab)
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.itemDoubleClicked.connect(lambda *_: self.open_in_elab())
        self._sel_changed()
        self._show_bookings()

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
            if not _quiet():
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
        need_people = not self.me
        self._busy = True
        self.b_reload.setEnabled(False)
        self.status.setText("Reading to-dos from elabFTW …")

        def work():
            try:
                me = T.me(client) if need_people else self.me
                res = {"todos": T.fetch(client, scope, known), "me": me,
                       "people": T.team_names(client) if need_people else self.people,
                       "bookings": T.bookings(client, me.get("userid"))}
                err = None
            except Exception as exc:     # noqa: BLE001 - shown in the status line
                res, err = None, exc
            self._sig.todos.emit(res, err)

        threading.Thread(target=work, daemon=True).start()

    def _fetched_all(self, res, err):
        if res is not None:
            self.me, self.people = res["me"], res["people"]
            self.bookings = res["bookings"]
            self._show_bookings()
        self._fetched(res["todos"] if res else None, err)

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
        p, name = self.people_sel.currentIndex(), self.me.get("fullname", "")
        if p == 1 and not t.for_user(name):
            return False
        if p == 2 and not T._same(t.author, name):
            return False
        q = self.search.text().strip().lower()
        if q:
            hay = " ".join([t.text, t.where, t.solution, t.author, t.to]).lower()
            return all(w in hay for w in q.split())
        return True

    def fill(self, *_):
        self._shown = [t for t in self.todos if self._visible(t)]
        self._shown.sort(key=lambda t: (t.done, t.kind != T.PROBLEM, t.deadline or "9999", t.where))
        tb = self.table
        tb.setSortingEnabled(False)
        tb.setRowCount(len(self._shown))
        me = self.me.get("fullname", "")
        for i, t in enumerate(self._shown):
            text = t.text + (f"\nLösung: {t.solution}" if t.solution else "")
            vals = ["Problem" if t.kind == T.PROBLEM else "To-do", text, t.author, t.to, t.where, t.created,
                    t.deadline[:10], t.status, t.done_time]
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setData(Qt.UserRole, i)
                if not t.done and (t.status == "overdue" or t.kind == T.PROBLEM):
                    cell.setBackground(STATUS_COLOR["overdue" if t.status == "overdue" else "problem"])
                    cell.setForeground(QColor(0, 0, 0))
                elif t.done:
                    cell.setForeground(QColor(140, 140, 140))
                if j == 3 and not t.done and t.for_user(me):
                    f = cell.font()
                    f.setBold(True)
                    cell.setFont(f)
                tb.setItem(i, j, cell)
        tb.setSortingEnabled(True)
        tb.resizeColumnsToContents()
        tb.setColumnWidth(1, min(max(tb.columnWidth(1), 260), 520))
        tb.setColumnWidth(4, min(tb.columnWidth(4), 300))
        tb.resizeRowsToContents()
        c = T.counts(self.todos)
        mine = sum(not t.done and t.for_user(me) for t in self.todos)
        if not self._busy:
            self.status.setText(f"{c['open']} open to-dos, {c['problems']} open problems"
                                + (f", {c['overdue']} overdue" if c["overdue"] else "")
                                + (f", {mine} for you" if mine else "")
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
        step = t is not None and t.source == T.STEP
        self.b_done.setEnabled(t is not None and not t.done)
        self.b_reopen.setEnabled(step and t.done)
        self.b_edit.setEnabled(t is not None)
        self.b_to.setEnabled(step)
        self.b_dead.setEnabled(step and not t.done)
        self.b_open.setEnabled(step)
        self.b_comment.setEnabled(step)
        self.ed_comment.setEnabled(step)
        self._load_comments(t)

    # ------------------------------------------------------------ discussion
    def _load_comments(self, t: T.Todo | None):
        if t is None or t.source != T.STEP:
            self._comments, self._comments_for = [], None
            self.disc.setHtml("<i>Select a to-do or problem of an entry to see its discussion.</i>"
                              if t is None else "<i>Private to-dos have no discussion.</i>")
            return
        key = (t.entity_kind, t.entity_id)
        if self._comments_for == key:
            self._show_comments()
            return
        self._comments_for = key
        self.disc.setHtml("<i>Reading comments …</i>")
        if _quiet():
            return
        try:
            client = self.client()
        except Exception:
            return

        def work():
            try:
                res, err = T.comments(client, *key), None
            except Exception as exc:     # noqa: BLE001
                res, err = None, exc
            self._sig.comments.emit(key, res, err)

        threading.Thread(target=work, daemon=True).start()

    def _comments_done(self, key, res, err):
        if key != self._comments_for:
            return
        if err is not None:
            self.disc.setHtml(f"<i>Comments not readable ({err}).</i>")
            return
        self._comments = res
        self._show_comments()

    def _show_comments(self, *_):
        t = self.current()
        if t is None or t.source != T.STEP:
            return
        cs = self._comments if self.chk_all_comments.isChecked() else T.for_item(self._comments, t)
        from html import escape
        if not cs:
            self.disc.setHtml("<i>No comments yet. Write one below: it is saved as comment of the entry "
                              f"“{escape(t.where)}” in elabFTW.</i>")
            return
        rows = []
        for c in cs:
            about = f" <span style='color:gray'>zu „{escape(c.about)}“</span>" if c.about and \
                self.chk_all_comments.isChecked() else ""
            rows.append(f"<p><b>{escape(c.author)}</b> <span style='color:gray'>{escape(c.time)}</span>{about}<br>"
                        f"{escape(c.text).replace(chr(10), '<br>')}</p>")
        self.disc.setHtml("".join(rows))

    def on_comment(self):
        t = self.current()
        text = self.ed_comment.text().strip()
        if t is None or t.source != T.STEP or not text:
            return
        try:
            client = self.client()
            T.add_comment(client, t, text)
            self._comments = T.comments(client, t.entity_kind, t.entity_id)
        except Exception as exc:
            show_error(self, "Comment in elabFTW", exc)
            return
        self.ed_comment.clear()
        self._show_comments()

    # ------------------------------------------------------------ bookings / reminders
    def _show_bookings(self):
        from html import escape
        times = T.merge_bookings(self.bookings)
        if not times:
            self.lbl_book.setText("No bookings in the next 14 days." if self.me else "Not read yet.")
            return
        rows = [f"<b>{escape(_when(s, e))}</b><br>{escape(', '.join(d))}" for s, e, d, _ in times[:6]]
        self.lbl_book.setText("<br>".join(rows))

    def start_reminders(self):
        """Check the own bookings now and every 10 minutes (called by the main window)."""
        if _quiet() or self._remind_timer is not None:
            return
        self._remind_timer = QTimer(self)
        self._remind_timer.timeout.connect(self.check_bookings)
        self._remind_timer.start(REMIND_EVERY_MS)
        QTimer.singleShot(3000, self.check_bookings)

    def check_bookings(self):
        if not self.chk_remind.isChecked():
            return
        try:
            client = self.client()
        except Exception:
            return
        me = dict(self.me)

        def work():
            try:
                uid = me.get("userid") or T.me(client).get("userid")
                res, err = T.bookings(client, uid), None
            except Exception as exc:     # noqa: BLE001 - offline: try again later
                res, err = None, exc
            self._sig.bookings.emit(res, err)

        threading.Thread(target=work, daemon=True).start()

    def _bookings_done(self, res, err):
        if err is not None or res is None:
            return
        self.bookings = res
        self._show_bookings()
        self.remind()

    def remind(self, now: datetime | None = None) -> list:
        """Show a reminder for each measurement time that starts within 24 h / 1 h (once each)."""
        if not self.chk_remind.isChecked():
            return []
        s = settings()
        done = set(s.value("todo_reminded", [], type=list) or [])
        due = T.due_reminders(self.bookings, done, now)
        for key, start, end, devs, label in due:
            done.add(key)
            box = QMessageBox(QMessageBox.Information, "Measurement time",
                              f"Your booking starts {label}:\n\n{_when(start, end)}\n{', '.join(devs)}", parent=self)
            box.setModal(False)
            box.setAttribute(Qt.WA_DeleteOnClose)
            if not _quiet():
                box.show()
        if due:
            s.setValue("todo_reminded", sorted(done)[-200:])
        return due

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
            entity = cur.entity
        dlg = TodoDialog(self.client, self._db_entries(), kind, entity, self, self.people)
        if dlg.exec() != QDialog.Accepted:
            return
        v = dlg.values()
        me = self.me.get("fullname", "")

        def write(c):
            ent = v["entity"]
            if isinstance(ent, dict) and ent.get("group"):
                ent = T.group_entry(c, create=True, owner=me)
            T.add(c, v["kind"], v["text"], ent, v["deadline"], author=me, to=v["to"])

        self._run("Write to elabFTW", write)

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

    def on_to(self):
        t = self.current()
        if t is None or t.source != T.STEP:
            return
        names = [EVERYBODY] + self.people
        cur = names.index(t.to) if t.to in names else 0
        who, ok = QInputDialog.getItem(self, "For whom", "Who should take care of it?", names, cur, True)
        if ok:
            who = "" if who.strip() == EVERYBODY else who.strip()
            if who != t.to:
                self._run("Write to elabFTW", lambda c: T.edit(c, t, t.text, to=who))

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
