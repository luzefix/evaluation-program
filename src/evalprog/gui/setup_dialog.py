"""First start on a new computer: where the database and the archive of evaluated data live,
and a check for a newer release on GitHub.

Shown once (setting ``setup_done``); File > Setup … opens it again. Without it a colleague
would silently write into the default archive folder of somebody else."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from evalprog import __version__, errlog
from evalprog.db.store import DEFAULT_PATH

from .widgets import settings

REPO = "luzefix/evaluation-program"
RELEASES = f"https://github.com/{REPO}/releases"


def needed() -> bool:
    """Show the dialog at start? Never in tests / smoke runs or with an explicit database."""
    if os.environ.get("EVALPROG_SMOKE") or os.environ.get("EVALPROG_DB") or os.environ.get("EVALPROG_NO_SETUP"):
        return False
    return not settings().value("setup_done")


class SetupDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Evaluation Program – setup")
        v = QVBoxLayout(self)
        v.addWidget(QLabel(
            "<b>Where should the program keep your data?</b><br>"
            "The database holds all evaluated results. The archive folder receives copies of raw and "
            "evaluated files (e.g. your own folder on the chair drive). Both can be changed later "
            "under File &gt; Setup …"))
        form = QFormLayout()
        s = settings()
        from .db_widgets import _default_archive_ok, DEFAULT_ARCHIVE
        arch = s.value("archive_root", "") or (DEFAULT_ARCHIVE if _default_archive_ok() else "")
        self.ed_db = self._row(form, "Database file", s.value("db_path", "") or str(DEFAULT_PATH), self._pick_db)
        self.ed_arch = self._row(form, "Archive folder", arch, self._pick_arch)
        v.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _row(self, form, label, value, pick):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        ed = QLineEdit(str(value))
        ed.setMinimumWidth(380)
        b = QPushButton("…")
        b.clicked.connect(pick)
        h.addWidget(ed, 1)
        h.addWidget(b)
        form.addRow(label, w)
        return ed

    def _pick_db(self):
        p, _ = QFileDialog.getSaveFileName(self, "Database file", self.ed_db.text(), "SQLite (*.sqlite)",
                                           options=QFileDialog.DontConfirmOverwrite)
        if p:
            self.ed_db.setText(p)

    def _pick_arch(self):
        start = self.ed_arch.text() or ("G:\\" if Path("G:\\").exists() else str(Path.home()))
        d = QFileDialog.getExistingDirectory(self, "Archive folder", start)
        if d:
            self.ed_arch.setText(d)

    def accept(self):
        s = settings()
        db = self.ed_db.text().strip()
        if db and Path(db) != DEFAULT_PATH:
            s.setValue("db_path", db)
        elif db:
            s.remove("db_path")
        arch = self.ed_arch.text().strip()
        if arch:
            s.setValue("archive_root", arch)
        s.setValue("setup_done", "1")
        super().accept()


def run_setup(parent=None) -> bool:
    return SetupDialog(parent).exec() == QDialog.Accepted


# ------------------------------------------------------------------ updates
def _vtuple(v: str):
    out = []
    for p in v.lstrip("vV").split("."):
        num = "".join(ch for ch in p if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


def latest_release(timeout=5.0) -> tuple[str, str] | None:
    """(version, page url) of the newest GitHub release, None if offline / none published."""
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/latest",
                                 headers={"Accept": "application/vnd.github+json",
                                          "User-Agent": "evaluation-program"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data.get("tag_name", ""), data.get("html_url", RELEASES)
    except Exception:
        errlog.log.info("update check failed", exc_info=True)
        return None


def check_updates(parent):
    rel = latest_release()
    if rel is None:
        QMessageBox.information(parent, "Updates", f"Could not reach GitHub.\nReleases: {RELEASES}")
        return
    tag, url = rel
    if _vtuple(tag) > _vtuple(__version__):
        if QMessageBox.question(parent, "Updates", f"Version {tag} is available (you have {__version__}).\n"
                                "Open the download page?") == QMessageBox.Yes:
            QDesktopServices.openUrl(QUrl(url))
    else:
        QMessageBox.information(parent, "Updates", f"Version {__version__} is up to date.")
