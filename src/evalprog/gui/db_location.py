"""Where the sample database lives: shared (chair drive) or only on this computer.

Shown once at the first start of a version that knows shared databases, and from the
Database tab ("Database location …")."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
                               QLabel, QLineEdit, QMessageBox, QProgressDialog, QPushButton, QRadioButton,
                               QVBoxLayout)

from evalprog.db import shared
from evalprog.db.store import DEFAULT_PATH, Database

from .widgets import hbox, settings

ASKED_KEY = "db_location_asked"


def _run_busy(parent, text, fn):
    """Run ``fn`` in a thread while a busy dialog keeps the window alive; returns its result."""
    out = {}

    def work():
        try:
            out["res"] = fn()
        except Exception as exc:          # noqa: BLE001 – shown to the user
            out["exc"] = exc

    dlg = QProgressDialog(text, None, 0, 0, parent)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(300)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive():
        QApplication.processEvents()
        t.join(0.05)
    dlg.close()
    if "exc" in out:
        raise out["exc"]
    return out.get("res")


def _describe(path: Path) -> str:
    if not path.parent.exists():
        return "folder not reachable"
    if not path.exists():
        return "does not exist yet"
    try:
        db = Database(path, readonly=True)
        try:
            n = db.counts()
        finally:
            db.close()
        return f"exists: {n['samples']} samples, {n['measurements']} measurements"
    except Exception as exc:
        return f"cannot be read: {exc}"


class DatabaseLocationDialog(QDialog):
    def __init__(self, current: Path, archive_root: str | None, first_start=False, parent=None):
        super().__init__(parent)
        self.current = Path(current)
        self.setWindowTitle("Sample database")
        self.resize(640, 0)
        lay = QVBoxLayout(self)
        intro = ("Where should the sample database be?<br>A <b>shared</b> database on the chair drive can be "
                 "used by several people at the same time (each save is short and locked; edits of the "
                 "same sample by two people are detected). If the drive cannot be reached the program "
                 "shows a read-only copy and keeps new measurements until the drive is back.")
        if first_start:
            intro = "<b>New: shared sample database.</b><br>" + intro
        lab = QLabel(intro + f"<br><br>Current database: {self.current}")
        lab.setWordWrap(True)
        lay.addWidget(lab)

        self.rb_shared = QRadioButton("Shared database (several people, e.g. on the chair drive)")
        self.ed_shared = QLineEdit()
        default = ""
        if shared.is_network_path(self.current):
            default = str(self.current)
        elif archive_root and shared.reachable(Path(archive_root) / "x", 3):
            default = str(shared.default_shared_path(archive_root))
        self.ed_shared.setText(default)
        self.ed_shared.setPlaceholderText(r"e.g. \\server\share\LUS\_evalprog_database\evalprog.sqlite")
        b_browse = QPushButton("Folder …")
        b_browse.clicked.connect(self._browse)
        self.lbl_shared = QLabel("")
        self.lbl_shared.setWordWrap(True)
        self.chk_merge = QCheckBox("Add my current samples and measurements to it (nothing there is overwritten)")
        self.chk_merge.setChecked(True)

        self.rb_local = QRadioButton("Only on this computer")
        self.ed_local = QLineEdit(str(self.current if not shared.is_network_path(self.current) else DEFAULT_PATH))

        grp = QButtonGroup(self)
        grp.addButton(self.rb_shared)
        grp.addButton(self.rb_local)
        (self.rb_shared if default or shared.is_network_path(self.current) else self.rb_local).setChecked(True)
        for w in (self.rb_shared, hbox(self.ed_shared, b_browse), self.lbl_shared, self.chk_merge,
                  self.rb_local, self.ed_local):
            lay.addWidget(w)
        note = QLabel("Before anything is copied, a backup of your database is stored in "
                      f"{shared.LOCAL_BACKUPS}. Your current file is never changed or deleted.")
        note.setWordWrap(True)
        lay.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        if first_start:
            bb.button(QDialogButtonBox.Cancel).setText("Later")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.ed_shared.editingFinished.connect(self._update)
        self.rb_shared.toggled.connect(self._update)
        self._update()

    def _browse(self):
        start = str(Path(self.ed_shared.text()).parent) if self.ed_shared.text() else "G:\\"
        d = QFileDialog.getExistingDirectory(self, "Folder for the shared database", start)
        if d:
            from evalprog.db.archive import unc_path
            self.ed_shared.setText(str(Path(unc_path(d)) / shared.DB_NAME))
            self._update()

    def target(self) -> Path:
        t = Path(self.ed_shared.text().strip())
        return t / shared.DB_NAME if t.suffix.lower() not in (".sqlite", ".db") else t

    def _update(self, *_):
        on = self.rb_shared.isChecked()
        for w in (self.ed_shared, self.lbl_shared, self.chk_merge):
            w.setEnabled(on)
        self.ed_local.setEnabled(not on)
        if not on or not self.ed_shared.text().strip():
            self.lbl_shared.setText("")
            self.chk_merge.setVisible(False)
            return
        t = self.target()
        same = self.current.exists() and t.exists() and t.resolve() == self.current.resolve()
        desc = _describe(t)
        if not t.exists() and t.parent.exists():
            desc += " – your current database will be copied there"
        self.lbl_shared.setText(desc)
        self.chk_merge.setVisible(t.exists() and not same and self.current.exists())

    # --------------------------------------------------------------- apply
    def accept(self):
        s = settings()
        if self.rb_local.isChecked():
            p = Path(self.ed_local.text().strip() or DEFAULT_PATH)
            s.setValue("db_path", "" if p == DEFAULT_PATH else str(p))
            s.setValue(ASKED_KEY, "1")
            super().accept()
            return
        if not self.ed_shared.text().strip():
            QMessageBox.information(self, "Sample database", "Choose the folder for the shared database.")
            return
        t = self.target()
        if not shared.reachable(t):
            QMessageBox.warning(self, "Sample database", f"The folder {t.parent} cannot be reached.")
            return
        try:
            if self.current.exists() and (not t.exists() or self.chk_merge.isChecked()):
                rep = _run_busy(self, "Copying the database …",
                                lambda: shared.migrate(self.current, t, merge_if_exists=self.chk_merge.isChecked()))
            else:
                rep = None
            chk = Database(t)         # creates it if neither existed; checks the schema
            chk.close()
        except Exception as exc:
            from .widgets import show_error
            show_error(self, "Sample database", exc)
            return
        s.setValue("db_path", str(t))
        s.setValue(ASKED_KEY, "1")
        if rep is not None:
            QMessageBox.information(self, "Sample database", f"The program now uses\n{t}\n\n{rep}")
        super().accept()


def ask_location(parent=None, first_start=False) -> bool:
    """Show the dialog; True if the location was set (the caller re-opens the database)."""
    from .db_widgets import archive_root, db_path
    cur = Path(db_path() or DEFAULT_PATH)
    dlg = DatabaseLocationDialog(cur, archive_root(parent, ask=False), first_start, parent)
    return bool(dlg.exec())


def first_start_check(parent=None):
    """Ask once where the database should be (skipped when it is set by $EVALPROG_DB or already set)."""
    if os.environ.get("EVALPROG_DB") or os.environ.get("EVALPROG_SMOKE"):
        return
    s = settings()
    if str(s.value(ASKED_KEY, "")) == "1":
        return
    if s.value("db_path", ""):
        s.setValue(ASKED_KEY, "1")       # already moved by hand earlier
        return
    ask_location(parent, first_start=True)
