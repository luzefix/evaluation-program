"""Marks of saved evaluations in the file lists and drop-down menus of the analysis tabs.

A measurement is marked once its evaluation was stored with *Save to database*:

* green check mark: saved, the evaluation on screen is the saved one;
* orange pencil: saved, but steps or results were changed since then;
* grey ring: saved by an older program version (no analysis steps stored).

The state is told by the shape of the symbol and the tool tip, the colour only supports it.
A tab registers its widgets with ``db.marks.add(widget, key)``; ``key(row, data, text)`` returns
``(raw file, label)`` of the measurement in that row (label None: any curve of the file) or None.
"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from evalprog.db import evaluated as ev

SAVED, CHANGED, OLD = "saved", "changed", "old"
COLORS = {SAVED: "#2e9e44", CHANGED: "#d9822b", OLD: "#8a8f98"}
TEXT = {SAVED: "✔ evaluation saved", CHANGED: "✎ saved, but changed since then (not saved)",
        OLD: "○ saved by an older program version, without analysis steps"}
_TIP0, _STATE = Qt.UserRole + 57, Qt.UserRole + 58
_ICONS: dict = {}
_INDEX: dict = {}           # techniques -> ev.Index, emptied when the database changes


def icon(state: str) -> QIcon:
    if state not in _ICONS:
        n = 64
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        c = QColor(COLORS[state])
        if state == OLD:
            p.setPen(QPen(c, 7))
            p.drawEllipse(14, 14, 36, 36)
        elif state == SAVED:
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawEllipse(4, 4, 56, 56)
            p.setPen(QPen(QColor("white"), 8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(18, 34), QPointF(28, 44), QPointF(46, 22)]))
        else:                                   # pencil
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(18, 36), QPointF(44, 10), QPointF(54, 20), QPointF(28, 46)]))
            p.drawPolygon(QPolygonF([QPointF(15, 40), QPointF(24, 49), QPointF(9, 55)]))
        p.end()
        _ICONS[state] = QIcon(pm)
    return _ICONS[state]


def index_for(techniques) -> ev.Index:
    """Saved measurements of ``techniques`` (one query per database change, shared by all tabs)."""
    from .db_widgets import current_db
    db = current_db()
    key = (str(db.path), tuple(techniques))
    if key not in _INDEX:
        _INDEX[key] = ev.Index(ev.entries(db, techniques))
    return _INDEX[key]


def invalidate():
    _INDEX.clear()


class SavedMarks(QObject):
    """Keeps the marks of one tab up to date (``owner``: its SaveToDB)."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.targets: list = []             # (widget, key function)
        self.changed: set = set()           # keys of saved entries that differ from the screen
        self.kept: list = []                # entries saved while the shared database is offline
        self.hooks: list = []               # called after every refresh (saved view of the Comparison)
        self._results: dict = {}            # entry key -> saved results
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.refresh)
        from .db_widgets import BUS
        BUS.changed.connect(self._db_changed)
        self._dirty = False                 # refresh when the tab is shown
        self._watched = None
        self.later()

    def add(self, widget, key):
        """``widget``: QListWidget or QComboBox."""
        self.targets.append((widget, key))
        m = widget.model()
        m.rowsInserted.connect(self.later)
        m.rowsRemoved.connect(self.later)
        m.modelReset.connect(self.later)
        self.later()

    def later(self, *_):
        self._timer.start()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and self._dirty:
            self.later()
        return False

    def _db_changed(self):
        invalidate()
        self.later()

    # ------------------------------------------------------------ state
    def index(self) -> ev.Index:
        from .db_widgets import current_db
        idx = index_for(self.owner.techniques())
        if self.kept and not getattr(current_db(), "offline", False):
            self.kept.clear()               # merged into the shared database meanwhile
        return ev.Index(idx.items + self.kept) if self.kept else idx

    def _state(self, es) -> str:
        """State of one row from the newest entry of every curve it stands for."""
        newest = {(ev.norm_path(e.raw_path), e.label): e for e in es}.values()
        with_steps = [e for e in newest if e.evaluation is not None]
        if not with_steps:
            return OLD if es else ""
        return CHANGED if any(e.key in self.changed for e in with_steps) else SAVED

    def check(self, ms):
        """Compares the current evaluation ``ms`` with what is saved."""
        from .db_widgets import current_db
        idx, db = self.index(), current_db()
        for m in ms:
            e = idx.newest(m.raw_path, m.label or "") if m.raw_path else None
            if e is None or e.evaluation is None or e.id < 0:   # kept offline: results not readable here
                continue
            if e.key not in self._results:
                self._results[e.key] = ev.saved_results(db, e.id)
            if ev.unchanged(e, self._results[e.key], m):
                self.changed.discard(e.key)
            else:
                self.changed.add(e.key)
        self.later()

    def status(self, ms):
        """('' / saved / changed, saved entries) of the measurements ``ms``."""
        idx = self.index()
        found = [e for m in ms if m.raw_path for e in [idx.newest(m.raw_path, m.label or "")] if e is not None]
        state = "" if not found else CHANGED if any(e.key in self.changed for e in found) else SAVED
        return state, found

    def saved(self):
        """The tab has just saved: read the entries again, nothing counts as changed."""
        self.changed.clear()
        self._results.clear()
        self._db_changed()

    def keep_offline(self, m):
        """Entry waiting in the outbox: marked too, although the readable copy lacks it."""
        self.kept.append(ev.Entry(-1 - len(self.kept), m.sample, m.technique, str(m.raw_path or ""),
                                  m.label or "", datetime.now().isoformat(timespec="seconds"),
                                  (m.settings or {}).get(ev.KEY)))

    # ------------------------------------------------------------ drawing
    def refresh(self):
        tab = self.owner.host or self.owner.parent
        try:
            if tab is not None and self._watched is not tab:
                tab.installEventFilter(self)
                self._watched = tab
            self._dirty = tab is not None and not tab.isVisible()
        except RuntimeError:
            return
        if self._dirty:                     # hidden tab: no database query now
            return
        try:
            idx = self.index()
        except Exception:                   # database not readable right now: keep the old marks
            return
        for w, key in list(self.targets):
            try:
                self._mark(w, key, idx)
            except RuntimeError:            # widget deleted
                self.targets.remove((w, key))
        for f in self.hooks:
            f()

    def _mark(self, w, key, idx):
        model = w.model()
        w.blockSignals(True)                # an icon is no user change (itemChanged redraws the tab)
        try:
            for i in range(model.rowCount()):
                q = model.index(i, 0)
                k = key(i, q.data(Qt.UserRole), str(q.data(Qt.DisplayRole) or ""))
                es = idx.find(*k) if k and k[0] else []
                state = self._state(es)
                sig = f"{state}|{es[-1].id if es else ''}"
                if (q.data(_STATE) or "|") == sig:
                    continue
                if q.data(_STATE) is None:
                    model.setData(q, q.data(Qt.ToolTipRole) or "", _TIP0)
                tip = str(q.data(_TIP0) or "")
                if state:
                    e = es[-1]
                    txt = f"{TEXT[state]}: {e.when}, sample {e.sample}"
                    if e.evaluation is not None:
                        txt += "".join(f"\n{n}. {ev.step_text(s)}" for n, s in enumerate(e.all_steps(), 1))
                    tip = f"{tip}\n{txt}".strip()
                model.setData(q, icon(state) if state else None, Qt.DecorationRole)
                model.setData(q, QBrush(QColor(COLORS[state])) if state in (SAVED, CHANGED) else None,
                              Qt.ForegroundRole)
                model.setData(q, tip or None, Qt.ToolTipRole)
                model.setData(q, sig, _STATE)
        finally:
            w.blockSignals(False)
