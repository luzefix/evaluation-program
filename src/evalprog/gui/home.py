"""Start page: pick up where you left off (recent files, last evaluations in the database) or
start a new evaluation (one tile per measurement)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import theme
from .pictures import Picture
from .sidebar import DESCRIPTIONS, SECTIONS, glyph, glyph_icon
from .widgets import settings

RECENT_KEY = "recent_files"
RECENT_MAX = 14


# ------------------------------------------------------------------ recent files (QSettings)
def recent_files() -> list[dict]:
    try:
        data = json.loads(str(settings().value(RECENT_KEY, "[]")))
        return [d for d in data if isinstance(d, dict) and d.get("path")]
    except Exception:
        return []


def add_recent(page: str, widget: str, paths):
    """Remember files opened in an analysis page (newest first, one entry per file)."""
    now = dt.datetime.now().isoformat(timespec="minutes")
    old = [d for d in recent_files() if d["path"] not in {str(p) for p in paths}]
    new = [{"page": page, "widget": widget, "path": str(p), "time": now} for p in paths]
    settings().setValue(RECENT_KEY, json.dumps((new + old)[:RECENT_MAX]))


def _ago(iso: str) -> str:
    try:
        t = dt.datetime.fromisoformat(str(iso).replace("Z", ""))
    except ValueError:
        return str(iso or "")
    d = dt.datetime.now() - t
    if d.days >= 7:
        return f"{t:%d.%m.%Y}"
    if d.days >= 1:
        return f"{d.days} d ago"
    if d.seconds >= 3600:
        return f"{d.seconds // 3600} h ago"
    return f"{max(d.seconds // 60, 1)} min ago"


def _greeting() -> str:
    h = dt.datetime.now().hour
    return "Good morning" if 5 <= h < 12 else "Good afternoon" if h < 18 else "Good evening"


# ------------------------------------------------------------------ widgets
class _Card(QFrame):
    def __init__(self, title: str, hint: str = ""):
        super().__init__()
        self.setObjectName("homeCard")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(16, 14, 16, 14)
        self.lay.setSpacing(6)
        t = QLabel(title)
        t.setObjectName("homeCardTitle")
        self.lay.addWidget(t)
        if hint:
            h = QLabel(hint)
            h.setObjectName("homeHint")
            h.setWordWrap(True)
            self.lay.addWidget(h)


class _Tile(QFrame):
    """One measurement: glyph, name, one line of description; click opens the page."""

    def __init__(self, name: str, on_click: Callable[[str], None]):
        super().__init__()
        self.setObjectName("homeTile")
        self.setAttribute(Qt.WA_Hover)
        self.setCursor(Qt.PointingHandCursor)
        self._on_click = on_click
        self.setToolTip(DESCRIPTIONS.get(name, name))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(78)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(12)
        self.icon = QLabel()
        self.icon.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.name = name
        text = QVBoxLayout()
        text.setSpacing(1)
        n = QLabel(name)
        n.setObjectName("homeTileName")
        d = QLabel(DESCRIPTIONS.get(name, ""))
        d.setObjectName("homeHint")
        d.setWordWrap(True)
        for w in (n, d):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            text.addWidget(w)
        lay.addWidget(self.icon, 0, Qt.AlignTop)
        lay.addLayout(text, 1)
        self.recolor()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.rect().contains(ev.position().toPoint()):
            self._on_click(self.name)
        super().mouseReleaseEvent(ev)

    def recolor(self):
        self.icon.setPixmap(glyph(self.name, theme.tokens().accent, 28))


class HomePage(QWidget):
    """``go(name)`` opens a sidebar page, ``reopen(entry)`` a recent file,
    ``open_rows(rows)`` database measurements in their analysis tab."""

    def __init__(self, go: Callable[[str], None], reopen: Callable[[dict], None],
                 open_rows: Callable[[list], None], db: Callable = None, parent=None):
        super().__init__(parent)
        self.setObjectName("homePage")
        self.go, self.reopen, self.open_rows, self.db = go, reopen, open_rows, db

        self.hello = QLabel()
        self.hello.setObjectName("homeHello")
        self.stats = QLabel()
        self.stats.setObjectName("homeHint")

        # continue: recent files
        self.c_recent = _Card("Continue", "Files you opened recently. Double-click to open them again.")
        self.l_recent = self._list(self.c_recent)
        self.l_recent.itemActivated.connect(lambda it: self.reopen(it.data(Qt.UserRole)))
        # last evaluations
        self.c_db = _Card("Last evaluations", "Saved to the database. Double-click to load the raw data.")
        self.l_db = self._list(self.c_db)
        self.l_db.itemActivated.connect(lambda it: self.open_rows([it.data(Qt.UserRole)]))

        # new evaluation: tiles by section
        self.c_new = _Card("Start a new evaluation")
        self.tiles = []
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.grid = grid
        self.c_new.lay.addLayout(grid)
        self.rebuild_tiles([n for _, ns in SECTIONS for n in ns if n not in ("TEM", "Start")])

        top = QHBoxLayout()
        top.setSpacing(14)
        top.addWidget(self.c_recent, 1)
        top.addWidget(self.c_db, 1)

        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(28, 18, 28, 28)
        v.setSpacing(14)
        head = QHBoxLayout()
        words = QVBoxLayout()
        words.addStretch(1)
        words.addWidget(self.hello)
        words.addWidget(self.stats)
        head.addLayout(words, 1)
        head.addWidget(Picture("mad_setup", 150, "The MAD system"))
        v.addLayout(head)
        v.addSpacing(4)
        v.addLayout(top)
        v.addWidget(self.c_new)
        v.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidget(inner)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(area)

    def rebuild_tiles(self, pages):
        """One tile per page of the methods that are shown in the window."""
        for t in self.tiles:
            self.grid.removeWidget(t)
            t.deleteLater()
        self.tiles = []
        names = [n for n in pages if n not in ("TEM", "Start")]
        for i, name in enumerate(names):
            t = _Tile(name, self.go)
            self.tiles.append(t)
            self.grid.addWidget(t, i // 3, i % 3)

    @staticmethod
    def _list(card) -> QListWidget:
        lw = QListWidget()
        lw.setObjectName("homeList")
        lw.setIconSize(QSize(20, 20))
        lw.setMinimumHeight(220)
        lw.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lw.setTextElideMode(Qt.ElideMiddle)
        card.lay.addWidget(lw, 1)
        return lw

    def showEvent(self, ev):
        self.refresh()
        super().showEvent(ev)

    def restyle(self):
        for t in self.tiles:
            t.recolor()
        self.refresh()

    def refresh(self):
        self.hello.setText(_greeting())
        # recent files
        self.l_recent.clear()
        for d in recent_files():
            p = Path(d["path"])
            it = QListWidgetItem(glyph_icon(d.get("page", "")), f"{p.name}\n{d.get('page', '')} · {p.parent} · {_ago(d.get('time'))}")
            it.setData(Qt.UserRole, d)
            it.setToolTip(str(p))
            if not p.exists():
                it.setText(it.text() + "  (missing)")
                it.setFlags(Qt.NoItemFlags)
            self.l_recent.addItem(it)
        if not self.l_recent.count():
            it = QListWidgetItem("Nothing yet. Pick a measurement below and add its files.")
            it.setFlags(Qt.NoItemFlags)
            self.l_recent.addItem(it)
        # database
        self.l_db.clear()
        rows, stats = [], ""
        try:
            db = self.db() if self.db else None
            if db is not None:
                cur = db.con.execute(
                    "SELECT m.id, m.technique, s.name, m.label, m.saved_at, m.raw_path FROM measurements m "
                    "JOIN samples s ON s.id = m.sample_id ORDER BY m.saved_at DESC LIMIT 12")
                rows = [dict(id=i, technique=t, sample=s, label=lab or "", saved_at=at, raw_path=raw)
                        for i, t, s, lab, at, raw in cur.fetchall()]
                n_s = db.con.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
                n_m = db.con.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
                stats = f"{n_s} samples and {n_m} evaluated measurements in the database"
        except Exception:
            stats = "Database not available"
        self.stats.setText(stats)
        page_of = {"R(H)": "R(H)", "XRC": "XRD", "f-Scan": "f-Sweep"}
        for r in rows:
            page = page_of.get(r["technique"], r["technique"])
            label = f" – {r['label']}" if r["label"] else ""
            it = QListWidgetItem(glyph_icon(page), f"{r['sample']}{label}\n{r['technique']} · {_ago(r['saved_at'])}")
            it.setData(Qt.UserRole, r)
            if not r["raw_path"]:
                it.setFlags(Qt.ItemIsEnabled)
            self.l_db.addItem(it)
        if not self.l_db.count():
            it = QListWidgetItem("No evaluations saved yet.")
            it.setFlags(Qt.NoItemFlags)
            self.l_db.addItem(it)
