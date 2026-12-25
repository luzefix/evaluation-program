"""Planer tab: measurement plan per sample, stored in elabFTW as extra fields (MESSPLAN_SCHEMA.md)."""

from __future__ import annotations

import copy
import datetime
import re
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from evalprog.db import elab, elab_users, messplan
from evalprog.db import messplan_schema as schema
from evalprog.db.messplan_schema import Task

from .common import run_async
from .widgets import combo, group, info_label, settings, show_error

FILM_SCOPES = ["thin films: mine", "thin films: my group", "thin films: all", "thin films: none"]
STATUS_FILTER = ["offen + läuft", "all"] + schema.STATES
RELOAD_MIN = 10
STATUS_COLOR = {"läuft": QColor(255, 235, 160), "erledigt": QColor(200, 235, 200),
                "verworfen": QColor(225, 225, 225)}
COLS = ["MP", "Titel", "Methode", "Projekt", "Messart", "T (K)", "Feld (T)", "Priorität", "Zuständig", "Frist",
        "Status", "Messeintrag", "Auftrag"]
# data files of a task -> analysis tab (by Messart)
KIND_TAB = {"R(H)": "R(H)", "Step R(H)": "R(H)", "Relaxation": "R(H)", "R(φ)": "R(H)", "f-Scan": "R(H)",
            "R(T)": "R(T)", "Step R(T)": "R(T)", "Rauschen": "Noise"}


class _Wait:
    def __enter__(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)

    def __exit__(self, *a):
        QApplication.restoreOverrideCursor()


# ---------------------------------------------------------------- dialogs
class UsersDialog(QDialog):
    """Add/remove elabFTW users; the API key goes to the Windows Credential Manager."""

    def __init__(self, users: elab_users.Users, parent=None):
        super().__init__(parent)
        self.setWindowTitle("elabFTW users")
        self.users = users
        lay = QVBoxLayout(self)
        lay.addWidget(info_label("Each user works with their own API key (Read/Write). The keys are kept in "
                                 "the Windows Credential Manager, not in a file. Keys set up in the lock-in "
                                 "measurement program on this PC are found as well."))
        self.list = QListWidget()
        lay.addWidget(self.list)
        row = QHBoxLayout()
        b_add, b_del = QPushButton("Add / new key …"), QPushButton("Remove")
        b_add.clicked.connect(self.on_add)
        b_del.clicked.connect(self.on_del)
        row.addWidget(b_add)
        row.addWidget(b_del)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.accept)
        lay.addWidget(bb)
        self._fill()

    def _fill(self):
        self.list.clear()
        self.list.addItems(self.users.names())

    def on_add(self):
        name, ok = QInputDialog.getText(self, "elabFTW user", "Name:")
        if not ok or not name.strip():
            return
        key, ok = QInputDialog.getText(self, "elabFTW user", f"API key of {name.strip()}:", QLineEdit.Password)
        if not ok or not key.strip():
            return
        try:
            self.users.add(name.strip(), key.strip())
        except Exception as exc:
            show_error(self, "elabFTW user", exc)
        self._fill()

    def on_del(self):
        it = self.list.currentItem()
        if it is None or it.text() == elab_users.SYNC_USER:
            return
        if QMessageBox.question(self, "elabFTW user", f"Remove {it.text()} and the stored key?") \
                == QMessageBox.Yes:
            self.users.remove(it.text())
            self._fill()


class ResourceDialog(QDialog):
    """Pick elabFTW resources (database items) with a search filter."""

    def __init__(self, items: list[dict], chosen: list[tuple], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Resources")
        self.resize(520, 520)
        lay = QVBoxLayout(self)
        self.ed = QLineEdit()
        self.ed.setPlaceholderText("filter (e.g. PPMS)")
        self.ed.textChanged.connect(self._filter)
        lay.addWidget(self.ed)
        self.lst = QListWidget()
        have = {i for i, _ in chosen}
        for r in items:
            it = QListWidgetItem(f"{r['title']}  [{r['cat']}]")
            it.setData(Qt.UserRole, (r["id"], r["title"]))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if r["id"] in have else Qt.Unchecked)
            self.lst.addItem(it)
        lay.addWidget(self.lst)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _filter(self, text):
        for i in range(self.lst.count()):
            it = self.lst.item(i)
            it.setHidden(bool(text) and text.lower() not in it.text().lower() and it.checkState() != Qt.Checked)

    def value(self) -> str:
        return "; ".join(f"{d[0]}:{d[1]}" for d in (self.lst.item(i).data(Qt.UserRole) for i in range(self.lst.count())
                                                    if self.lst.item(i).checkState() == Qt.Checked))


class TaskDialog(QDialog):
    """Edit one task. Values are stored exactly as the schema prescribes (German option names)."""

    TEXT = [("title", "Titel"), ("temperature", "Temperatur (K)"), ("field", "Feld (T)"), ("angle", "Winkel (°)"),
            ("frequency", "Frequenz (Hz)"), ("rate_T", "Rate T (K/min)"), ("rate_H", "Rate H (T/min)"),
            ("options", "Optionen (YAML)"), ("entry", "Messeintrag (experiment id)"), ("files", "Datei")]
    PARAMS = ("temperature", "field", "angle", "frequency")

    def __init__(self, task: Task, users, title: str, parent=None, author: str = "", items_fn=None):
        super().__init__(parent)
        self.author = author
        self.items_fn = items_fn
        self.resources = task.x("Ressourcen")
        self.setWindowTitle(title)
        self.orig = copy.deepcopy(task)
        self.task = copy.deepcopy(task)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        lay.addWidget(info_label(f"{task.tid if task.n else 'new task'} · Probe: {task.sample or '–'} · "
                                 f"Quelle: {task.source}"))
        self.cb_method = QComboBox()
        self.cb_method.setEditable(True)
        self.cb_method.addItems(messplan.METHODS)
        self.cb_method.setCurrentText(task.method or ("Widerstand" if task.kind != "Sonstiges" else ""))
        form.addRow("Methode", self.cb_method)
        self.ed_sample = QLineEdit(task.sample)
        self.ed_sample.setPlaceholderText("sample name (may be a sample that does not exist yet)")
        form.addRow("Probe", self.ed_sample)
        self.ed_project = QLineEdit(task.project)
        form.addRow("Projekt", self.ed_project)
        self.lbl_res = QLabel("")
        b_res = QPushButton("Resources …")
        b_res.setToolTip("Devices / chemicals from the elabFTW database; linked in the labbook entry of an order")
        b_res.clicked.connect(self.on_resources)
        row = QHBoxLayout()
        row.addWidget(self.lbl_res, 1)
        row.addWidget(b_res)
        form.addRow("Ressourcen", row)
        self._show_res()
        # growth: material + precursors (written into the growth table of the new sample entry)
        self.ed_material = QLineEdit(task.x("Material"))
        self.ed_material.setPlaceholderText("e.g. CIO")
        form.addRow("Material", self.ed_material)
        self.prec = []
        have = messplan.parse_precursors(task.x("Vorläufer"))
        for n in range(3):
            cb = QComboBox()
            cb.setEditable(True)
            cb.setInsertPolicy(QComboBox.NoInsert)
            ed = QLineEdit(have[n][2] if n < len(have) else "")
            ed.setPlaceholderText("m (mg)")
            ed.setMaximumWidth(90)
            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(cb, 1)
            hl.addWidget(ed)
            form.addRow(f"Prec{n + 1}", w)
            self.prec.append((w, cb, ed, have[n] if n < len(have) else None))
        self._chem_loaded = False
        self.chk_private = QCheckBox("Private: only I and the assigned person can see the labbook entry")
        self.chk_private.setChecked(bool(task.x("Privat")))
        form.addRow("", self.chk_private)
        self.ed_due = QLineEdit(task.x("Frist"))
        self.ed_due.setPlaceholderText("YYYY-MM-DD")
        form.addRow("Frist", self.ed_due)
        self.ed_details = QPlainTextEdit(task.x("Details"))
        self.ed_details.setMaximumHeight(70)
        self.ed_details.setPlaceholderText("what exactly: e.g. next sample to grow (target, substrate, T, p), "
                                           "FIB lamella (orientation, thickness, position), AFM scan size ...")
        form.addRow("Details / Konfiguration", self.ed_details)
        self.ed_hints = QPlainTextEdit(task.x("Hinweise"))
        self.ed_hints.setMaximumHeight(70)
        self.ed_hints.setPlaceholderText("what to pay special attention to (appears in the labbook order)")
        form.addRow("Worauf achten", self.ed_hints)
        self.cb_kind = combo(schema.KINDS, task.kind)
        form.addRow("Messart (resistance / schema)", self.cb_kind)
        self.ed = {}
        for a, lab in self.TEXT:
            self.ed[a] = QLineEdit(str(getattr(task, a) or ""))
            form.addRow(lab, self.ed[a])
            if a == "frequency":
                self.ed["current"] = QLineEdit(task.current)
                self.cb_unit = combo(schema.CURRENT_UNITS, task.current_unit or "µA")
                row = QHBoxLayout()
                row.addWidget(self.ed["current"], 1)
                row.addWidget(self.cb_unit)
                form.addRow("Strom", row)
                self._cur_row = row
        for a, ph in (("temperature", "2  |  2, 5, 10  |  300 -> 2  |  2:20:2"),
                      ("field", "9 -> -9 -> 9  |  0:9:0.25"), ("frequency", "771  |  log 10:10000:31"),
                      ("options", "{settle_s: 300, average_s: 5}")):
            self.ed[a].setPlaceholderText(ph)
        self.cb_prio = combo(schema.PRIOS, schema.norm("priority", task.priority) or "2 normal")
        form.addRow("Priorität", self.cb_prio)
        self.cb_user = QComboBox()
        self.cb_user.addItem("(all)", "")
        for uid, name in users:
            self.cb_user.addItem(name, str(uid))
        i = self.cb_user.findData(str(task.assignee).strip())
        if i < 0 and str(task.assignee).strip():
            self.cb_user.addItem(f"user {task.assignee}", str(task.assignee))
            i = self.cb_user.count() - 1
        self.cb_user.setCurrentIndex(max(i, 0))
        form.addRow("Zuständig", self.cb_user)
        self.cb_status = combo(schema.STATES, schema.norm("status", task.status) or "offen")
        form.addRow("Status", self.cb_status)
        self.ed_note = QPlainTextEdit(task.note)
        self.ed_note.setMaximumHeight(70)
        form.addRow("Notiz", self.ed_note)
        self.ed_seq = QPlainTextEdit(task.sequence)
        self.ed_seq.setMaximumHeight(70)
        self.ed_seq.setPlaceholderText("complete YAML sequence (optional, used unchanged by the measurement program)")
        form.addRow("Sequenz", self.ed_seq)
        lay.addLayout(form)
        self.form = form
        self.lst_follow = QListWidget()
        self.lst_follow.setMaximumHeight(110)
        for m in messplan.STANDARD:
            it = QListWidgetItem(m)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.lst_follow.addItem(it)
        self.lbl_follow = QLabel("Also plan these measurements for the new sample:")
        lay.addWidget(self.lbl_follow)
        lay.addWidget(self.lst_follow)
        self.cb_method.currentTextChanged.connect(self._toggle)
        self._toggle()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.on_ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _toggle(self, *_):
        """Resistance parameters only for resistance measurements; follow-up checklist only for a new growth."""
        m = self.cb_method.currentText().strip().lower()
        res = m in ("widerstand", "")
        for w in [self.ed[a] for a in ("temperature", "field", "angle", "frequency", "rate_T", "rate_H",
                                        "options")] + [self._cur_row, self.cb_kind, self.ed_seq]:
            self.form.setRowVisible(w, res)
        isg = m in messplan.GROWTH_METHODS
        for w in [self.ed_material] + [p[0] for p in self.prec]:
            self.form.setRowVisible(w, isg)
        if isg and not self._chem_loaded:
            self._load_chemicals()
        grow = isg and not self.orig.n
        self.lbl_follow.setVisible(grow)
        self.lst_follow.setVisible(grow)

    def _load_chemicals(self):
        self._chem_loaded = True
        try:
            items = [r for r in (self.items_fn() if self.items_fn else []) if r["cat"] == "Chemicals"]
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        for _, cb, _, cur in self.prec:
            cb.addItem("", 0)
            for r in items:
                cb.addItem(r["title"], r["id"])
            cb.setCurrentIndex(max(cb.findData(cur[0]), 0) if cur else 0)

    def precursors_value(self) -> str:
        out = []
        for _, cb, ed, _ in self.prec:
            i = cb.currentData() if cb.findText(cb.currentText()) >= 0 else None
            out.append(f"{i}|{cb.currentText().strip()}|{ed.text().strip()}" if i else "")
        while out and not out[-1]:
            out.pop()
        return ";".join(out)

    def followups(self) -> list[str]:
        if self.lst_follow.isHidden():
            return []
        return [self.lst_follow.item(i).text() for i in range(self.lst_follow.count())
                if self.lst_follow.item(i).checkState() == Qt.Checked]

    def _show_res(self):
        self.lbl_res.setText(", ".join(n for _, n in messplan.parse_resources(self.resources)) or "–")

    def on_resources(self):
        if self.items_fn is None:
            return
        try:
            items = self.items_fn()
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        d = ResourceDialog(items, messplan.parse_resources(self.resources), self)
        if d.exec() == QDialog.Accepted:
            self.resources = d.value()
            self._show_res()

    def on_ok(self):
        for a in self.PARAMS:
            err = schema.check_param(self.ed[a].text())
            if err:
                QMessageBox.warning(self, "Task", err)
                return
        due = self.ed_due.text().strip()
        if due and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", due):
            QMessageBox.warning(self, "Task", "Frist: YYYY-MM-DD.")
            return
        for _, _, ed, _ in self.prec:
            if ed.text().strip() and not re.fullmatch(r"\d+([.,]\d+)?", ed.text().strip()):
                QMessageBox.warning(self, "Task", "Precursor mass in mg (a number).")
                return
        e = self.ed["entry"].text().strip()
        if e and not e.isdigit():
            QMessageBox.warning(self, "Task", "Messeintrag: the id of an elabFTW experiment (a number).")
            return
        self.accept()

    def result_task(self) -> tuple[Task, set]:
        """The edited task and the names of the changed attributes."""
        t = self.task
        t.kind = self.cb_kind.currentText()
        method = self.cb_method.currentText().strip()
        if method and method != "Widerstand":
            t.kind = "Sonstiges"                  # schema has Messarten for resistance measurements only
        elif method == "Widerstand" and t.kind == "Sonstiges":
            t.kind = "R(H)"
        t.set_x("Methode", method)
        t.sample = self.ed_sample.text().strip()
        t.set_x("Projekt", self.ed_project.text().strip())
        t.set_x("Frist", self.ed_due.text().strip())
        t.set_x("Ressourcen", self.resources)
        t.set_x("Material", self.ed_material.text().strip() if method.lower() in messplan.GROWTH_METHODS else "")
        if method.lower() in messplan.GROWTH_METHODS and self._chem_loaded:
            t.set_x("Vorläufer", self.precursors_value())
        t.set_x("Privat", "ja" if self.chk_private.isChecked() else "")
        t.set_x("Details", self.ed_details.toPlainText().strip())
        t.set_x("Hinweise", self.ed_hints.toPlainText().strip())
        for a, _ in self.TEXT:
            setattr(t, a, self.ed[a].text().strip())
        t.current = self.ed["current"].text().strip().replace(",", ".")
        t.current_unit = self.cb_unit.currentText()
        for a in ("rate_T", "rate_H"):
            setattr(t, a, getattr(t, a).replace(",", "."))
        t.priority = self.cb_prio.currentText()
        t.assignee = self.cb_user.currentData() or ""
        t.status = self.cb_status.currentText()
        t.note = self.ed_note.toPlainText().strip()
        t.sequence = self.ed_seq.toPlainText().strip()
        if t.kind == "Sonstiges" and not t.title:
            t.title = method
        if not t.x("Von") and not self.orig.n:
            t.set_x("Von", self.author)
        if t.status == "erledigt" and self.orig.status != "erledigt" and not t.done_at:
            t.done_at = messplan.now_stamp()
        changed = {a for a in schema.ATTRS if getattr(t, a) != getattr(self.orig, a)}
        if t.current_unit != self.orig.current_unit:
            changed.add("current")
        return t, changed


class SettingsDialog(QDialog):
    """Group members and standard checklist of new thin films."""

    def __init__(self, users, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Checklist settings")
        lay = QVBoxLayout(self)
        lay.addWidget(info_label("New thin-film entries (category of the database sync) made by you or a group "
                                 "member on or after the start date get the standard checklist (Quelle = "
                                 "Auswerteprogramm), assigned to the person who made the sample. Measurements "
                                 "without an own Messart in the schema (XRD, AFM, ...) are written as Messart "
                                 "'Sonstiges' with their name as title. The member's entry must be writable "
                                 "with your API key."))
        form = QFormLayout()
        self.lst_group = QListWidget()
        grp = {str(u) for u in cfg.get("messplan_group") or []}
        for uid, name in users:
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, str(uid))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if str(uid) in grp else Qt.Unchecked)
            self.lst_group.addItem(it)
        form.addRow("Group (besides you)", self.lst_group)
        self.ed_std = QLineEdit(", ".join(cfg.get("messplan_standard") or messplan.STANDARD))
        form.addRow("Standard measurements", self.ed_std)
        self.chk_auto = QCheckBox("create the checklist automatically")
        self.chk_auto.setChecked(bool(cfg.get("messplan_auto", True)))
        form.addRow(self.chk_auto)
        self.ed_since = QLineEdit(str(cfg.get("messplan_auto_since") or datetime.date.today()))
        self.ed_since.setPlaceholderText("YYYY-MM-DD")
        form.addRow("for samples made from", self.ed_since)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self) -> dict:
        grp = [self.lst_group.item(i).data(Qt.UserRole) for i in range(self.lst_group.count())
               if self.lst_group.item(i).checkState() == Qt.Checked]
        std = [t.strip() for t in self.ed_std.text().split(",") if t.strip()]
        return {"messplan_group": grp, "messplan_standard": std, "messplan_auto": self.chk_auto.isChecked(),
                "messplan_auto_since": self.ed_since.text().strip()}


def _pick_entry(parent, title, candidates) -> dict | None:
    """Choose an entry from ``candidates`` ({kind, id, title}) or type kind/id."""
    items = [f"{c['kind'][:-1]} {c['id']}: {c['title']}" for c in candidates] + ["other entry (enter id) …"]
    it, ok = QInputDialog.getItem(parent, title, "Entry:", items, 0, False)
    if not ok:
        return None
    if it in items[:-1]:
        return candidates[items.index(it)]
    kind, ok = QInputDialog.getItem(parent, title, "Kind:", ["items", "experiments"], 0, False)
    if not ok:
        return None
    eid, ok = QInputDialog.getInt(parent, title, f"{kind[:-1]} id:", 1, 1, 10 ** 9)
    return {"kind": kind, "id": eid, "title": ""} if ok else None


# -------------------------------------------------------------------- tab
class PlanTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.users = elab_users.Users()
        self.planner: messplan.Planner | None = None
        self.samples: list[messplan.PlanSample] = []
        self.cur: messplan.PlanSample | None = None
        self._measured = {}
        self._suggestions = []
        self.open_files = None          # set by the main window: (paths, tab name, sample) -> None
        self._build()
        # keep in step with the lab book: reload regularly while nothing is unsaved
        self.timer = QTimer(self)
        self.timer.setInterval(RELOAD_MIN * 60 * 1000)
        self.timer.timeout.connect(self.auto_reload)
        self.timer.start()

    def _add_nav(self, lay):
        """'Database & lab book' bar at the bottom: links for the sample selected on the left."""
        from .db_widgets import NavBar
        self.nav = NavBar(self, lambda: self.cur.name if getattr(self, "cur", None) else "")
        lay.addWidget(self.nav.to_bar())

    # ------------------------------------------------------------------ UI
    def _build(self):
        lay = QVBoxLayout(self)
        QTimer.singleShot(0, lambda: self._add_nav(lay))
        top = QHBoxLayout()
        top.addWidget(QLabel("elabFTW user:"))
        self.cb_user = QComboBox()
        self._fill_users()
        top.addWidget(self.cb_user)
        b = QPushButton("Users …")
        b.clicked.connect(self.on_users)
        top.addWidget(b)
        b = QPushButton("Sample library …")
        b.clicked.connect(self.on_library)
        top.addWidget(b)
        self.cb_scope = combo(FILM_SCOPES, settings().value("plan/scope", FILM_SCOPES[1]))
        top.addWidget(self.cb_scope)
        b = self.b_load = QPushButton("Load from elabFTW")
        b.clicked.connect(lambda: self.on_load(wait=False))
        top.addWidget(b)
        b = QPushButton("Checklist settings …")
        b.clicked.connect(self.on_settings)
        top.addWidget(b)
        b = QPushButton("New order (group) …")
        b.setToolTip("Order without a sample or for a colleague, e.g. 'grow this sample next': stored in the "
                     "shared plan entry; 'Send to labbook' then creates the entry she sees")
        b.clicked.connect(self.on_group_order)
        top.addWidget(b)
        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        top.addWidget(self.lbl, 1)
        lay.addLayout(top)

        filt = QHBoxLayout()
        filt.addWidget(QLabel("Status:"))
        self.cb_fstatus = combo(STATUS_FILTER, STATUS_FILTER[0])
        self.cb_fstatus.currentIndexChanged.connect(self._refresh)
        filt.addWidget(self.cb_fstatus)
        filt.addWidget(QLabel("Zuständig:"))
        self.cb_fuser = QComboBox()
        self.cb_fuser.addItem("all", None)
        self.cb_fuser.currentIndexChanged.connect(self._refresh)
        filt.addWidget(self.cb_fuser)
        filt.addWidget(QLabel("Projekt:"))
        self.cb_fproj = QComboBox()
        self.cb_fproj.addItem("all", None)
        self.cb_fproj.currentIndexChanged.connect(self._refresh)
        filt.addWidget(self.cb_fproj)
        filt.addWidget(QLabel("Methode:"))
        self.cb_fmeth = QComboBox()
        self.cb_fmeth.addItem("all", None)
        self.cb_fmeth.currentIndexChanged.connect(self._refresh)
        filt.addWidget(self.cb_fmeth)
        filt.addStretch(1)
        lay.addLayout(filt)

        self.inner = QTabWidget()
        lay.addWidget(self.inner, 1)

        # --- per sample
        w = QWidget()
        sl = QHBoxLayout(w)
        split = QSplitter(Qt.Horizontal)
        sl.addWidget(split)
        self.lst = QListWidget()
        self.lst.currentRowChanged.connect(self.on_sample)
        split.addWidget(self.lst)
        right = QWidget()
        rl = QVBoxLayout(right)
        head = QHBoxLayout()
        self.lbl_sample = QLabel("")
        self.lbl_sample.setOpenExternalLinks(True)
        self.lbl_sample.setWordWrap(True)
        head.addWidget(self.lbl_sample, 1)
        self.b_target = QPushButton("Set plan entry …")
        self.b_target.setToolTip("Lamella item / sample preparation entry that holds the plan of this sample "
                                 "(sets 'plan' in lockin_samples of the library entry)")
        self.b_target.clicked.connect(self.on_set_target)
        head.addWidget(self.b_target)
        rl.addLayout(head)
        self.tbl = self._table(COLS)
        self.tbl.doubleClicked.connect(lambda *_: self.on_edit())
        rl.addWidget(self.tbl, 3)
        row = QHBoxLayout()
        for text, fn in (("New …", self.on_new), ("Edit …", self.on_edit), ("Duplicate", self.on_duplicate),
                         ("Discard (verworfen)", self.on_discard), ("Open entry", self.on_open_entry),
                         ("Open data files", self.on_open_files), ("Send to labbook …", self.on_send_order)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        b = QPushButton("Undo changes")
        b.clicked.connect(self.on_revert)
        row.addWidget(b)
        b = QPushButton("Save to elabFTW")
        b.clicked.connect(self.on_save)
        row.addWidget(b)
        rl.addLayout(row)
        bottom = QHBoxLayout()
        self.lbl_measured = info_label("")
        self.lbl_measured.setTextFormat(Qt.RichText)
        bottom.addWidget(group("Measured so far", [self.lbl_measured]), 2)
        self.lst_missing = QListWidget()
        b = QPushButton("Add checked")
        b.clicked.connect(self.on_add_missing)
        bottom.addWidget(group("Missing standard measurements", [self.lst_missing, b]), 1)
        self.lst_sugg = QListWidget()
        b = QPushButton("Add checked (Quelle = Vorschlag)")
        b.clicked.connect(self.on_add_suggestions)
        bottom.addWidget(group("Suggestions (rules of the schema)", [self.lst_sugg, b]), 2)
        rl.addLayout(bottom, 1)
        split.addWidget(right)
        split.setSizes([260, 1100])
        self.inner.addTab(w, "Per sample")

        # --- overview
        w = QWidget()
        ol = QVBoxLayout(w)
        ol.addWidget(info_label("Tasks of all loaded samples (filter above), running first, then priority and "
                                "number; unsaved changes included. Double-click jumps to the sample."))
        self.tbl_all = self._table(["Priorität", "Probe", "MP", "Titel", "Methode", "Projekt", "T (K)", "Feld (T)",
                                    "Zuständig", "Frist", "Status"])
        self.tbl_all.doubleClicked.connect(self.on_overview_jump)
        ol.addWidget(self.tbl_all)
        self.inner.addTab(w, "Overview")

    @staticmethod
    def _table(cols):
        t = QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.verticalHeader().setVisible(False)
        return t

    def _fill_users(self):
        cur = self.cb_user.currentText() or self.users.last
        self.cb_user.clear()
        self.cb_user.addItems(self.users.names())
        i = self.cb_user.findText(cur)
        if i >= 0:
            self.cb_user.setCurrentIndex(i)

    def _fill_user_filter(self):
        cur = self.cb_fuser.currentData()
        self.cb_fuser.blockSignals(True)
        self.cb_fuser.clear()
        self.cb_fuser.addItem("all", None)
        self.cb_fuser.addItem("mine (me or nobody)", "__mine__")
        for uid, name in self.planner.users():
            self.cb_fuser.addItem(name, str(uid))
        i = self.cb_fuser.findData(cur)
        self.cb_fuser.setCurrentIndex(max(i, 0))
        self.cb_fuser.blockSignals(False)

    # ------------------------------------------------------------- state
    def tgt(self, s=None) -> messplan.Target | None:
        s = s or self.cur
        return self.planner.target(s.target) if (s is not None and self.planner) else None

    def dirty(self) -> bool:
        return bool(self.planner) and any(t.dirty for t in self.planner.targets.values())

    def _fill_proj_filter(self):
        """Projects and methods that occur in the loaded plans."""
        tasks = [x for tg in self.planner.targets.values() for x in tg.tasks]
        for cb, vals in ((self.cb_fproj, {x.project for x in tasks}),
                         (self.cb_fmeth, {x.method or x.kind for x in tasks})):
            cur = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            cb.addItem("all", None)
            for v in sorted(v for v in vals if v):
                cb.addItem(v, v)
            cb.setCurrentIndex(max(cb.findData(cur), 0))
            cb.blockSignals(False)

    def _show(self, t: Task) -> bool:
        if self.cb_fproj.currentData() is not None and t.project != self.cb_fproj.currentData():
            return False
        if self.cb_fmeth.currentData() is not None and (t.method or t.kind) != self.cb_fmeth.currentData():
            return False
        f = self.cb_fstatus.currentText()
        if f == STATUS_FILTER[0] and not t.is_open:
            return False
        if f in schema.STATES and t.status != f:
            return False
        u = self.cb_fuser.currentData()
        if u == "__mine__":
            return t.mine(self.planner.userid())
        if u is not None:
            return str(t.assignee).strip() == u
        return True

    # ------------------------------------------------------------ loading
    def on_users(self):
        UsersDialog(self.users, self).exec()
        self._fill_users()

    def _client(self):
        user = self.cb_user.currentText()
        if not user:
            raise RuntimeError("Add an elabFTW user with an API key first (Users …).")
        return user, elab_users.client_for(user)

    def on_library(self):
        try:
            user, client = self._client()
            with _Wait():
                cands = (self.planner or messplan.Planner(client)).find_libraries()
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        cur = self.users.library(user)
        ref = _pick_entry(self, f"Sample library of {user}"
                          + (f" (now {cur['kind'][:-1]} {cur['id']})" if cur else ""), cands)
        if ref is not None:
            self.users.set_library(user, ref)
            self.on_load(wait=False)

    def on_settings(self):
        if self.planner is None:
            QMessageBox.information(self, "Planer", "Load from elabFTW first (the user list is needed).")
            return
        d = SettingsDialog(self.planner.users(), elab.load_config(), self)
        if d.exec() == QDialog.Accepted:
            cfg = elab.load_config()
            cfg.update(d.values())
            elab.save_config(cfg)
            self.planner.cfg.update(d.values())

    def auto_reload(self):
        if self.planner is not None and not self.dirty():
            self.on_load(quiet=True, wait=False)

    def on_load(self, quiet=False, wait=True):
        """Read the plans. ``wait=False``: in the background, the window stays usable; plans that
        were changed meanwhile are kept (the result is dropped)."""
        if not quiet and self.dirty() and QMessageBox.question(
                self, "Planer", "Unsaved changes are discarded. Load anyway?") != QMessageBox.Yes:
            return
        scope = self.cb_scope.currentText()
        settings().setValue("plan/scope", scope)

        def failed(exc):
            if quiet:
                self.lbl.setText(f"elabFTW: {exc}")
            else:
                show_error(self, "elabFTW", exc)

        cur = (self.cur.source, self.cur.probe) if self.cur else None
        try:
            user, client = self._client()
            lib = self.users.library(user)
            if wait or (not quiet and self.dirty()):       # dirty: the user agreed to discard the changes
                with _Wait():
                    self._loaded(user, lib, self._read_plans(client, lib, scope, cur))
                return
        except Exception as exc:
            failed(exc)
            return
        before = self._plan_state()

        def load_plans():
            try:
                return self._read_plans(client, lib, scope, cur), None
            except Exception as exc:
                return None, exc

        def done(out):
            res, exc = out
            if exc is not None:
                failed(exc)
            elif self._plan_changed(before):
                if not quiet:
                    self.lbl.setText("Not reloaded: a plan was changed or saved while loading. Load again.")
            else:
                self._loaded(user, lib, res)

        if run_async(self, load_plans, done, buttons=[self.b_load], busy_cursor=not quiet) and not quiet:
            self.lbl.setText("Reading elabFTW …")

    def _plan_state(self) -> tuple:
        """Planner and the metadata objects of its entries; every read, edit and save replaces them."""
        p = self.planner
        return p, {k: (t.base, t.local) for k, t in p.targets.items()} if p is not None else {}

    def _plan_changed(self, before: tuple) -> bool:
        planner, old = before
        if self.planner is not planner:
            return True
        now = self._plan_state()[1]
        return self.dirty() or any(k in old and (b is not old[k][0] or loc is not old[k][1])
                                   for k, (b, loc) in now.items()) or any(k not in old for k in now)

    @staticmethod
    def _read_plans(client, lib, scope: str, cur) -> dict:
        """Everything the tab shows, read from elabFTW (no widgets: runs in a background thread).
        ``cur``: (source, probe) of the selected sample, its linked entries are read as well."""
        notes = []
        planner = messplan.Planner(client)
        me = planner.me()
        planner.users()
        samples = planner.library_samples(lib) if lib else []
        if scope != FILM_SCOPES[3]:
            # one pass over the lab book for all scopes
            known = set(planner.targets)       # entries the library refers to
            films = planner.film_samples("all")
            mine, group = {planner.userid()}, planner.group_ids()
            # new samples of the group get their standard checklist first
            new = messplan.auto_checklists(planner, [s for s in films if s.owner_id in group], notes.append)
            if new:
                notes.insert(0, "checklist created: " + ", ".join(new))
            ids = {FILM_SCOPES[0]: mine, FILM_SCOPES[1]: group}.get(scope)
            films_shown = films if ids is None else [s for s in films if s.owner_id in ids]
            keep = known | {s.target for s in films_shown} | {s.target for s in films if s.owner_id in group}
            for s in films:                    # entries of others are not part of this view
                if s.target not in keep:
                    planner.targets.pop(s.target, None)
            samples += films_shown
        for s in samples:                      # plan entries referenced from the library
            planner.target(s.target)
        g = planner.group_sample()
        if g is not None:
            samples.insert(0, g)
        measured = {}
        sel = next((s for s in samples if (s.source, s.probe) == cur), samples[0] if samples else None)
        if sel is not None and sel.source != "group":
            try:
                measured[(sel.source, sel.probe)] = planner.measured(sel, sel.tasks(planner.target(sel.target)))
            except Exception:                  # read again (with a message) when it is shown
                pass
        return {"planner": planner, "me": me, "samples": samples, "notes": notes, "measured": measured}

    def _loaded(self, user, lib, res: dict):
        """Show what :meth:`_read_plans` has read."""
        samples, notes, me = res["samples"], res["notes"], res["me"]
        self.planner = res["planner"]
        self.users.last = user
        cur = (self.cur.source, self.cur.probe) if self.cur else None
        self.samples = samples
        self.cur = next((s for s in samples if (s.source, s.probe) == cur), None)
        self._measured = dict(res["measured"])
        self._fill_user_filter()
        self._fill_proj_filter()
        if not lib:
            notes.append("no sample library chosen (Sample library …)")
        stamp = datetime.datetime.now().strftime("%H:%M")
        self.lbl.setText(f"{me.get('fullname', '')}: {len(samples)} sample(s), updated {stamp}"
                         + ("  –  " + "; ".join(notes) if notes else ""))
        self._fill_samples()
        self._fill_overview()

    def _fill_samples(self):
        cur = self.cur
        self.lst.blockSignals(True)
        self.lst.clear()
        for s in self.samples:
            t = self.tgt(s)
            n = sum(x.is_open for x in s.tasks(t))
            tag = {"library": "lib", "group": "group"}.get(s.source, "film")
            it = QListWidgetItem(f"[{tag}] {s.name}  ({n} open)" + ("  *" if t.dirty else ""))
            it.setToolTip(f"{s.title}\nplan entry: {s.target[0][:-1]} {s.target[1]}"
                          + (" (library entry)" if s.shared else ""))
            self.lst.addItem(it)
        self.lst.blockSignals(False)
        if cur in self.samples:
            self.lst.setCurrentRow(self.samples.index(cur))
            self.on_sample(self.samples.index(cur))
        elif self.samples:
            self.lst.setCurrentRow(0)
            self.on_sample(0)
        else:
            self.on_sample(-1)

    def on_sample(self, row):
        self.cur = self.samples[row] if 0 <= row < len(self.samples) else None
        self._fill_tasks()
        self._fill_measured()

    def _url(self, kind, eid) -> str:
        return f"{self.planner.client.cfg['url']}/{'experiments' if kind == 'experiments' else 'database'}" \
               f".php?mode=view&id={int(eid)}"

    def _fill_tasks(self, select: int | None = None):
        s = self.cur
        self.tbl.setRowCount(0)
        self.b_target.setEnabled(s is not None and s.source == "library")
        if s is None:
            self.lbl_sample.setText("")
            return
        t = self.tgt(s)
        self.lbl_sample.setText(
            f"<b>{s.name}</b> – plan in <a href='{self._url(*s.target)}'>{t.title or s.target}</a>"
            + (" (library entry, tasks with Probe = this sample)" if s.shared else "")
            + (" <i>– unsaved changes</i>" if t.dirty else "")
            + (f"<br><span style='color:#a00'>{t.error}</span>" if t.error else ""))
        for task in messplan.sort_tasks(x for x in s.tasks(t) if self._show(x)):
            i = self.tbl.rowCount()
            self.tbl.insertRow(i)
            vals = [task.tid, task.label(), task.method or task.kind, task.project, task.kind, task.temperature,
                    task.field, task.priority, self.planner.user_name(task.assignee), task.x("Frist"),
                    task.status, task.entry, "✓ #" + task.x("Auftragseintrag") if task.x("Auftragseintrag") else ""]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole, task.n)
                c = STATUS_COLOR.get(task.status)
                if c is not None:
                    it.setBackground(c)
                    it.setForeground(QColor("#18212B"))
                self.tbl.setItem(i, j, it)
            if task.n == select:
                self.tbl.selectRow(i)
        self.tbl.resizeColumnsToContents()

    def _fill_measured(self):
        s = self.cur
        self.lst_missing.clear()
        self.lst_sugg.clear()
        self._suggestions = []
        if s is None or self.planner is None:
            self.lbl_measured.setText("")
            return
        tasks = s.tasks(self.tgt(s))
        if s.source == "group":
            self.lbl_measured.setText("Shared plan for orders without a sample (e.g. next growth) and for "
                                      "projects. Orders to colleagues: select a task, then "
                                      "'Send to labbook …'.")
            return
        k = (s.source, s.probe)
        if k not in self._measured:
            try:
                with _Wait():
                    self._measured[k] = self.planner.measured(s, tasks)
            except Exception as exc:
                self.lbl_measured.setText(f"Could not read the linked entries: {exc}")
                return
        meas = self._measured[k]
        self.lbl_measured.setText("<br>".join(f"<b>{t}</b> ({len(v)}): {', '.join(v)}" for t, v in meas.items())
                                  or "Nothing measured yet (no linked entries, no finished tasks).")
        for m in self.planner.missing_standard(tasks, meas):
            it = QListWidgetItem(m)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.lst_missing.addItem(it)
        self._suggestions = schema.suggest(tasks, s.probe)
        for i, sg in enumerate(self._suggestions):
            par = " ".join(x for x in (sg.temperature and f"{sg.temperature} K", sg.field and f"{sg.field} T",
                                       sg.frequency and f"{sg.frequency} Hz") if x)
            it = QListWidgetItem(f"{sg.kind} {par} [{sg.priority}] – {sg.note}")
            it.setData(Qt.UserRole, i)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.lst_sugg.addItem(it)

    def _fill_overview(self):
        self.tbl_all.setRowCount(0)
        if self.planner is None:
            return
        rows, seen = [], set()
        for idx, s in enumerate(self.samples):
            for task in s.tasks(self.tgt(s)):
                if (s.target, task.n) in seen or not self._show(task):
                    continue
                seen.add((s.target, task.n))
                rows.append((idx, s, task))
        rows.sort(key=lambda r: (r[2].status != "läuft", r[2].prio, r[1].name, r[2].n))
        for idx, s, task in rows:
            i = self.tbl_all.rowCount()
            self.tbl_all.insertRow(i)
            for j, v in enumerate([task.priority, task.sample_name() or s.name, task.tid, task.label(),
                                   task.method or task.kind, task.project, task.temperature, task.field,
                                   self.planner.user_name(task.assignee), task.x("Frist"), task.status]):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole, idx)
                c = STATUS_COLOR.get(task.status)
                if c is not None:
                    it.setBackground(c)
                    it.setForeground(QColor("#18212B"))
                self.tbl_all.setItem(i, j, it)
        self.tbl_all.resizeColumnsToContents()

    def _refresh(self, *_):
        if self.planner is None:
            return
        self._fill_tasks()
        self._fill_overview()

    def _changed(self, select=None):
        if self.cur is not None:
            self._measured.pop((self.cur.source, self.cur.probe), None)
        self._fill_samples()
        self._fill_tasks(select)
        self._fill_overview()
        if self.planner is not None:
            self._fill_proj_filter()

    def _selected(self) -> Task | None:
        r = self.tbl.currentRow()
        it = self.tbl.item(r, 0) if r >= 0 else None
        if it is None or self.cur is None:
            return None
        n = it.data(Qt.UserRole)
        return next((t for t in self.tgt().tasks if t.n == n), None)

    def _ready(self) -> bool:
        if self.cur is None or self.planner is None:
            return False
        if self.tgt().error:
            QMessageBox.warning(self, "Planer", self.tgt().error)
            return False
        return True

    # ------------------------------------------------------------ actions
    def _add_task(self, t: Task, title="New task") -> bool:
        d = TaskDialog(t, self.planner.users(), title, self, self.planner.me().get("fullname", ""),
                       self.planner.resources)
        if d.exec() != QDialog.Accepted:
            return False
        q, _ = d.result_task()
        if q.method.lower() in messplan.GROWTH_METHODS and q.sample_name() and not any(
                x.name.lower() == q.sample_name().lower() for x in self.samples if x.source != "group"):
            return self._new_sample_entry(q, d.followups())
        tgt = self.tgt()
        q.n = schema.next_number(tgt.local)
        tgt.change(q, schema.ATTRS)
        added = [q.tid]
        for name in d.followups():                  # what to measure on the new sample afterwards
            f = messplan.standard_task(tgt.local, name, q.sample, q.assignee, "manuell")
            f.set_x("Projekt", q.project)
            tgt.change(f, schema.ATTRS)
            added.append(f.tid)
        self._changed(q.n)
        msg = f"Added {', '.join(added)}."
        if self.cur.source == "group":              # the shared plan has nothing else to review: save at once
            try:
                with _Wait():
                    self.planner.save(tgt)
                msg += " Saved to elabFTW."
            except Exception as exc:
                show_error(self, "elabFTW", exc)
            self._changed(q.n)
        else:
            msg += " Not saved yet: 'Save to elabFTW'."
        self.lbl.setText(msg)
        return True

    def _new_sample_entry(self, q: Task, follow: list[str]) -> bool:
        """Growth of a sample that does not exist yet: a new labbook entry from the thin-film template named
        like the sample (material, precursors in its table, hint in one extra field); the growth and the
        planned measurements become to-dos of that entry. The entry stays a normal sample entry for the
        other evaluation methods."""
        if QMessageBox.question(self, "Planer", f"Create the labbook entry '{q.sample_name()}' from the "
                                f"thin-film template (to-dos for {self.planner.user_name(q.assignee)}, "
                                f"{'private' if q.x('Privat') else 'visible to the team'})?") != QMessageBox.Yes:
            return False
        try:
            with _Wait():
                eid, warn = self.planner.create_sample_entry(q, follow)
                key = ("experiments", eid)
                tgt = self.planner.target(key, fetch=True)
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return False
        name = q.sample_name()
        s = messplan.PlanSample(name, name, "film", key, self.planner.userid(), title=tgt.title)
        self.samples.append(s)
        self._fill_samples()
        self.lst.setCurrentRow(self.samples.index(s))
        from .substrate_prompt import ask_new_sample
        sub = ask_new_sample(self, name, self.planner.client)
        self.lbl.setText(f"Labbook entry #{eid} '{name}' created; to-dos: growth"
                         + (f" + {', '.join(follow)}" if follow else "") + (f"; substrate: {sub}" if sub else "")
                         + (f". {warn}" if warn else ""))
        if warn:
            QMessageBox.warning(self, "Planer", warn)
        return True

    def _ask_method(self) -> str | None:
        m, ok = QInputDialog.getItem(self, "New task", "What do you want to do?", messplan.METHODS, 0, False)
        return m if ok else None

    def on_new(self):
        if self._ready():
            self._new_with_method(self.cur.probe)

    def on_edit(self):
        t = self._selected()
        if t is None or not self._ready():
            return
        d = TaskDialog(t, self.planner.users(), f"Task {t.tid}", self, self.planner.me().get("fullname", ""),
                       self.planner.resources)
        if d.exec() == QDialog.Accepted:
            q, changed = d.result_task()
            if changed:
                self.tgt().change(q, changed)
                self._changed(q.n)

    def on_duplicate(self):
        t = self._selected()
        if t is None or not self._ready():
            return
        q = copy.deepcopy(t)
        q.n, q.status, q.entry, q.done_at, q.files, q.source = 0, "offen", "", "", "", "manuell"
        self._add_task(q, f"Copy of {t.tid}")

    def _new_with_method(self, sample: str):
        m = self._ask_method()
        if m is None:
            return
        t = Task(0, sample=sample, assignee=self.planner.userid(), kind="R(H)" if m == "Widerstand" else "Sonstiges")
        t.set_x("Methode", m)
        if m != "Widerstand":
            t.title = m
        self._add_task(t, f"New task: {m}")

    def on_group_order(self):
        if self.planner is None:
            self.on_load()
        if self.planner is None:
            return
        try:
            with _Wait():
                g = self.planner.group_sample()
            if g is None:
                if QMessageBox.question(self, "Planer", "There is no shared plan entry yet. Create the "
                                        f"elabFTW experiment '{messplan.GROUP_PLAN_TITLE} – Gruppe'?") \
                        != QMessageBox.Yes:
                    return
                with _Wait():
                    g = self.planner.group_sample(create=True)
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        if not any(s.source == "group" for s in self.samples):
            self.samples.insert(0, g)
        else:
            g = next(s for s in self.samples if s.source == "group")
        self._fill_samples()
        self.inner.setCurrentIndex(0)
        self.lst.setCurrentRow(self.samples.index(g))
        if self._ready():
            self._new_with_method("")

    def on_send_order(self):
        """Labbook entry (German) + to-do step for the person the task is assigned to."""
        t = self._selected()
        if t is None or not self._ready():
            return
        if self.tgt().dirty:
            QMessageBox.information(self, "Planer", "Save the plan to elabFTW first.")
            return
        if t.x("Auftragseintrag"):
            QMessageBox.information(self, "Planer", f"{t.tid} already has the labbook entry "
                                    f"#{t.x('Auftragseintrag')}.")
            return
        if not str(t.assignee).strip() or str(t.assignee) == self.planner.userid():
            QMessageBox.information(self, "Planer", "Assign the task to a colleague (Zuständig) first.")
            return
        if QMessageBox.question(self, "Planer", f"Create an English labbook entry for {t.tid} ({t.label()}) "
                                f"({'private' if t.x('Privat') else 'visible to the team'}) and a to-do for {self.planner.user_name(t.assignee)}?") \
                != QMessageBox.Yes:
            return
        try:
            with _Wait():
                eid, warn = self.planner.create_order(
                    t, self._url(*self.cur.target), self.cur.target if self.cur.source == "film" else None)
                t.set_x("Auftragseintrag", str(eid))
                self.tgt().change(t, {"extra"})
                self.planner.save(self.tgt())
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        self._changed(t.n)
        self.lbl.setText(f"{t.tid}: labbook entry #{eid} created.")
        if warn:
            QMessageBox.warning(self, "Planer", warn)

    def on_discard(self):
        t = self._selected()
        if t is None or not self._ready():
            return
        if QMessageBox.question(self, "Planer", f"Set {t.tid} ({t.label()}) to 'verworfen'? Tasks are never "
                                "deleted (schema).") != QMessageBox.Yes:
            return
        t.status = "verworfen"
        self.tgt().change(t, {"status"})
        self._changed(t.n)

    def on_open_entry(self):
        if self.planner is None:
            return
        t = self._selected()
        if t is not None and t.entry.strip().isdigit():
            QDesktopServices.openUrl(QUrl(self._url("experiments", t.entry.strip())))
        elif self.cur is not None:
            QDesktopServices.openUrl(QUrl(self._url(*self.cur.target)))

    def _data_root(self) -> Path | None:
        p = settings().value("plan/data_root", "")
        if not p or not Path(p).is_dir():
            p = QFileDialog.getExistingDirectory(self, "Data folder of the measurement program (data\\)",
                                                 str(p or ""))
            if not p:
                return None
            settings().setValue("plan/data_root", p)
        return Path(p)

    def on_open_files(self):
        t = self._selected()
        if t is None:
            return
        root = self._data_root()
        if root is None:
            return
        paths = [root / f.strip() for f in t.files.split(";") if f.strip()]
        paths = [p for p in paths if p.is_file()]
        if not paths:                                         # file names of the task start with MP<n>_
            pat = f"MP{t.n:03d}_*"
            found = set(root.glob(pat)) | set(root.glob(f"*/{pat}")) | set(root.glob(f"*/*/{pat}"))
            paths = sorted(p for p in found if p.suffix.lower() in (".h5", ".hdf5", ".csv", ".dat", ".txt"))
        if not paths:
            QMessageBox.information(self, "Planer", f"No data files of {t.tid} found in {root}.")
            return
        tab = KIND_TAB.get(t.kind)
        if tab is None or self.open_files is None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths[0].parent)))
            return
        self.open_files(paths, tab, t.sample_name() or (self.cur.name if self.cur else ""))

    def on_add_missing(self):
        if not self._ready():
            return
        tgt, added = self.tgt(), None
        for i in range(self.lst_missing.count()):
            it = self.lst_missing.item(i)
            if it.checkState() == Qt.Checked:
                t = messplan.standard_task(tgt.local, it.text(), self.cur.probe, self.planner.userid(),
                                           "Auswerteprogramm")
                tgt.change(t, schema.ATTRS)
                added = t.n
        if added is not None:
            self._changed(added)

    def on_add_suggestions(self):
        if not self._ready():
            return
        tgt, added = self.tgt(), None
        for i in range(self.lst_sugg.count()):
            it = self.lst_sugg.item(i)
            if it.checkState() == Qt.Checked:
                t = copy.deepcopy(self._suggestions[it.data(Qt.UserRole)])
                t.n = schema.next_number(tgt.local)
                t.source = "Vorschlag"
                t.sample = self.cur.probe
                t.priority = schema.norm("priority", t.priority)
                tgt.change(t, schema.ATTRS)
                added = t.n
        if added is not None:
            self._changed(added)

    def on_revert(self):
        t = self.tgt()
        if t is not None and t.dirty:
            t.local, t.dirty = copy.deepcopy(t.base), {}
            self._changed()

    def on_save(self):
        t = self.tgt()
        if t is None or not t.dirty:
            return
        try:
            with _Wait():
                lost = self.planner.save(t)
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        self._changed()
        msg = f"{self.cur.name}: plan saved to elabFTW."
        if lost:
            msg += " Changed in the meantime by someone else, their value was kept: " + ", ".join(lost)
            QMessageBox.information(self, "Planer", msg)
        self.lbl.setText(msg)

    def on_set_target(self):
        s = self.cur
        if s is None or s.source != "library" or self.planner is None:
            return
        if self.tgt().dirty:
            QMessageBox.information(self, "Planer", "Save or undo the changes of this sample first.")
            return
        try:
            with _Wait():
                cands = []
                for kind in ("items", "experiments"):
                    for e in self.planner.client.entities(kind):
                        title = elab._clean(e.get("title") or "")
                        if s.name.lower() in title.lower():
                            cands.append({"kind": kind, "id": int(e["id"]), "title": title})
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        ref = _pick_entry(self, f"Plan entry of {s.probe}", cands)
        if ref is None:
            return
        if s.shared and any(t.sample_name().lower() == s.name.lower() for t in self.tgt().tasks):
            QMessageBox.information(self, "Planer", "Tasks of this sample already in the library entry stay "
                                    "there; new tasks go to the chosen entry.")
        try:
            with _Wait():
                self.planner.set_plan_entry(s, ref)
                self.planner.target(s.target, fetch=True)
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        self._changed()

    def on_overview_jump(self, idx):
        it = self.tbl_all.item(idx.row(), 0)
        if it is None:
            return
        self.inner.setCurrentIndex(0)
        self.lst.setCurrentRow(int(it.data(Qt.UserRole)))

    # ------------------------------------------- follow-up from an analysis
    def plan_followup(self, sample: str, **values) -> bool:
        """New task with Quelle = Auswerteprogramm for ``sample``, prefilled with ``values``
        (kind, temperature, field, ...)."""
        if self.planner is None:
            self.on_load()
        if self.planner is None:
            return False
        n = sample.split("|")[0].strip().lower()
        cands = [s for s in self.samples if s.name.lower() == n]
        if not cands:
            QMessageBox.information(self, "Planer", f"Sample '{sample}' is neither in your sample library nor "
                                    "among the loaded thin films.")
            return False
        s = max(cands, key=lambda s: (s.source == "library", s.probe))   # newest contacting in the library
        self.inner.setCurrentIndex(0)
        self.lst.setCurrentRow(self.samples.index(s))
        self.on_sample(self.samples.index(s))
        if not self._ready():
            return False
        t = Task(0, sample=s.probe, assignee=self.planner.userid(), source="Auswerteprogramm")
        for k, v in values.items():
            if v not in (None, ""):
                setattr(t, k, str(v))
        return self._add_task(t, f"Follow-up measurement: {s.name}")
