"""Side navigation of the main window.

The main QTabWidget stays (all code that calls ``tabs.setCurrentWidget`` etc. keeps working);
only its tab bar is hidden and replaced by this sidebar: measurements grouped by what they
measure, each with a small line drawing of the curve it typically shows. The sidebar can be
folded to icons only.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from . import theme

# sidebar sections: (heading, tab titles) – tabs not listed go under "More"
SECTIONS = [
    ("Structure", ["XRD", "RSM", "AFM", "Ellipsometry", "TEM"]),
    ("Transport", ["R(T)", "R(H) / Harmonics", "Noise", "Relaxation", "f-Sweep"]),
    ("Magnetism", ["MPMS"]),
    ("Lab", ["Database", "Planer"]),
]
DESCRIPTIONS = {
    "XRD": "2θ-ω scans and rocking curves: substrate calibration, film peaks, lattice constants",
    "RSM": "Reciprocal space maps: peak positions, strain and relaxation",
    "AFM": "Topography: corrections, roughness, profiles and step heights",
    "Ellipsometry": "Ψ and Δ spectra: optical constants and thickness",
    "TEM": "Planned",
    "R(T)": "Resistance against temperature: transitions, RRR and fits",
    "R(H) / Harmonics": "Field sweeps: harmonics, Hall, symmetrisation, comparison of temperatures",
    "Noise": "Noise spectra from lock-in time traces",
    "Relaxation": "Lock-in signal after a field or temperature step, with relaxation fits",
    "f-Sweep": "Lock-in signal against frequency, with RC, Debye and resonator fits",
    "MPMS": "Magnetisation M(T) and M(H): background, loops, Curie-Weiss, T_C",
    "Database": "Every evaluated measurement and sample, synced with elabFTW",
    "Planer": "Measurement plan per sample, synced with elabFTW",
}
LOGO = Path(__file__).resolve().parents[3] / "assets" / "evalprog.png"


# ------------------------------------------------------------------ glyphs
def _curve(fn, n=60, x0=0.0, x1=1.0):
    return [(x0 + (x1 - x0) * i / (n - 1), fn(x0 + (x1 - x0) * i / (n - 1))) for i in range(n)]


def _glyph_paths(name: str):
    """Line drawings in a unit square (x right, y up)."""
    g = math.exp
    if name == "XRD":           # substrate peak with film peak beside it
        return [_curve(lambda x: 0.08 + 0.82 * g(-((x - 0.62) / 0.035) ** 2) + 0.32 * g(-((x - 0.38) / 0.07) ** 2), 90)]
    if name == "RSM":           # reciprocal space map: two nested ellipses + a second spot
        out = []
        for r, cx, cy in ((0.30, 0.42, 0.55), (0.17, 0.42, 0.55), (0.10, 0.74, 0.25)):
            out.append([(cx + r * math.cos(t) * 1.1, cy + r * 0.7 * math.sin(t))
                        for t in [2 * math.pi * i / 40 for i in range(41)]])
        return out
    if name == "AFM":           # terraces with step edges
        return [[(0.05, 0.2), (0.3, 0.2), (0.3, 0.42), (0.55, 0.42), (0.55, 0.64), (0.8, 0.64),
                 (0.8, 0.86), (0.95, 0.86)]]
    if name == "Ellipsometry":  # polarisation ellipse, tilted, with axis
        a, b, tilt = 0.42, 0.18, 0.6
        pts = [(0.5 + a * math.cos(t) * math.cos(tilt) - b * math.sin(t) * math.sin(tilt),
                0.5 + a * math.cos(t) * math.sin(tilt) + b * math.sin(t) * math.cos(tilt))
               for t in [2 * math.pi * i / 48 for i in range(49)]]
        return [pts, [(0.1, 0.5), (0.9, 0.5)]]
    if name == "TEM":           # lattice fringes
        return [[(0.1 + 0.2 * i, 0.12), (0.1 + 0.2 * i, 0.88)] for i in range(5)]
    if name == "R(T)":          # superconducting transition
        return [_curve(lambda x: 0.12 + 0.7 / (1 + g(-(x - 0.4) / 0.03)) + 0.12 * max(x - 0.4, 0), 70)]
    if name == "R(H) / Harmonics":  # hysteresis loop
        up = _curve(lambda x: 0.5 + 0.38 * math.tanh((x - 0.58) / 0.08), 50, 0.05, 0.95)
        dn = _curve(lambda x: 0.5 + 0.38 * math.tanh((x - 0.42) / 0.08), 50, 0.95, 0.05)
        return [up, dn]
    if name == "Noise":         # 1/f spectrum with jitter
        return [[(x, 0.15 + 0.7 / (1 + 9 * x) + 0.05 * math.sin(37 * x) * math.sin(13 * x))
                 for x in [0.05 + 0.9 * i / 70 for i in range(71)]]]
    if name == "Relaxation":    # exponential decay after a step
        return [[(0.05, 0.2), (0.2, 0.2), (0.2, 0.85)] + _curve(lambda x: 0.2 + 0.65 * g(-(x - 0.2) / 0.15), 50, 0.2, 0.95)]
    if name == "f-Sweep":       # chirp
        return [_curve(lambda x: 0.5 + 0.32 * math.sin(2 * math.pi * (1.5 * x + 3 * x * x)), 120, 0.05, 0.95)]
    if name == "MPMS":          # M(H) loop, square
        up = _curve(lambda x: 0.5 + 0.36 * math.tanh((x - 0.6) / 0.04), 50, 0.05, 0.95)
        dn = _curve(lambda x: 0.5 + 0.36 * math.tanh((x - 0.4) / 0.04), 50, 0.95, 0.05)
        return [up, dn, [(0.5, 0.06), (0.5, 0.94)]]
    if name == "Database":      # stacked cylinder
        out = []
        for y in (0.78, 0.5, 0.22):
            out.append([(0.5 + 0.36 * math.cos(t), y + 0.09 * math.sin(t)) for t in
                        [math.pi + math.pi * i / 24 for i in range(25)]])
        out.append([(0.5 + 0.36 * math.cos(t), 0.78 + 0.09 * math.sin(t)) for t in
                    [2 * math.pi * i / 40 for i in range(41)]])
        out += [[(0.14, 0.78), (0.14, 0.22)], [(0.86, 0.78), (0.86, 0.22)]]
        return out
    if name == "Planer":        # checklist
        out = []
        for i, y in enumerate((0.78, 0.5, 0.22)):
            out.append([(0.38, y), (0.92, y)])
            if i < 2:
                out.append([(0.08, y), (0.15, y - 0.07), (0.27, y + 0.08)])
            else:
                out.append([(0.1, y - 0.07), (0.1, y + 0.07), (0.24, y + 0.07), (0.24, y - 0.07), (0.1, y - 0.07)])
        return out
    return [[(0.2, 0.5), (0.8, 0.5)], [(0.5, 0.2), (0.5, 0.8)]]


def glyph(name: str, colour: str, size: int = 22) -> QPixmap:
    scale = 3
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(colour), 1.7 * scale)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    m, w = 2.5 * scale, (size - 5) * scale
    for pts in _glyph_paths(name):
        path = QPainterPath()
        for i, (x, y) in enumerate(pts):
            pt = QPointF(m + x * w, m + (1 - y) * w)
            path.moveTo(pt) if i == 0 else path.lineTo(pt)
        p.drawPath(path)
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


def glyph_icon(name: str) -> QIcon:
    t = theme.tokens()
    icon = QIcon()
    icon.addPixmap(glyph(name, t.text_muted), QIcon.Normal)
    icon.addPixmap(glyph(name, t.accent), QIcon.Selected)
    icon.addPixmap(glyph(name, t.accent), QIcon.Active)
    return icon


# ------------------------------------------------------------------ sidebar
class Sidebar(QFrame):
    """Navigation list bound to a QTabWidget (whose own tab bar it hides)."""

    folded = Signal(bool)
    ROLE_INDEX = Qt.UserRole + 1

    def __init__(self, tabs, version: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.tabs = tabs
        tabs.tabBar().hide()
        self._wide = 196

        head = QWidget()
        head.setObjectName("sidebarHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(14, 12, 8, 10)
        self.logo = QLabel()
        if LOGO.exists():
            pm = QPixmap(str(LOGO))
            if not pm.isNull():
                pm = pm.scaled(28 * 2, 28 * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                pm.setDevicePixelRatio(2)
                self.logo.setPixmap(pm)
        self.title = QLabel(f"<b>EvalProg</b><br><span style='font-size:8pt'>{version}</span>")
        self.title.setObjectName("sidebarTitle")
        self.btn_fold = QToolButton()
        self.btn_fold.setObjectName("sidebarFold")
        self.btn_fold.setText("‹")
        self.btn_fold.setToolTip("Fold the sidebar to icons")
        self.btn_fold.clicked.connect(lambda: self.set_folded(not self.is_folded()))
        hl.addWidget(self.logo)
        hl.addWidget(self.title, 1)
        hl.addWidget(self.btn_fold)

        self.list = QListWidget()
        self.list.setObjectName("sidebarList")
        self.list.setIconSize(QSize(22, 22))
        self.list.setFrameShape(QFrame.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._on_item)
        tabs.currentChanged.connect(self._on_tab)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(head)
        lay.addWidget(self.list, 1)
        self.rebuild()
        self.setFixedWidth(self._wide)

    # -------------------------------------------------------------- content
    def rebuild(self):
        self.list.blockSignals(True)
        self.list.clear()
        titles = {self.tabs.tabText(i): i for i in range(self.tabs.count())}
        used = set()
        sections = [(h, [t for t in names if t in titles]) for h, names in SECTIONS]
        rest = [t for t in titles if not any(t in names for _, names in SECTIONS)]
        if rest:
            sections.append(("More", rest))
        for heading, names in sections:
            if not names:
                continue
            h = QListWidgetItem(heading)
            h.setFlags(Qt.NoItemFlags)
            h.setData(Qt.UserRole, "heading")
            f = QFont(self.list.font())
            f.setPointSizeF(8)
            f.setBold(True)
            h.setFont(f)
            h.setForeground(QColor(theme.tokens().text_muted))
            h.setSizeHint(QSize(0, 30))
            self.list.addItem(h)
            for name in names:
                it = QListWidgetItem(glyph_icon(name), name)
                it.setData(self.ROLE_INDEX, titles[name])
                it.setToolTip(name)
                it.setSizeHint(QSize(0, 34))
                self.list.addItem(it)
                used.add(name)
        self.list.blockSignals(False)
        self._on_tab(self.tabs.currentIndex())

    def restyle(self):
        """Redraw the glyphs in the colours of the current theme."""
        folded = self.is_folded()
        self.rebuild()
        self.set_folded(folded)

    # -------------------------------------------------------------- sync
    def _on_item(self, cur, _prev=None):
        if cur is None:
            return
        idx = cur.data(self.ROLE_INDEX)
        if idx is not None and idx != self.tabs.currentIndex():
            self.tabs.setCurrentIndex(int(idx))

    def _on_tab(self, index):
        for r in range(self.list.count()):
            it = self.list.item(r)
            if it.data(self.ROLE_INDEX) == index:
                self.list.blockSignals(True)
                self.list.setCurrentItem(it)
                self.list.blockSignals(False)
                return

    # -------------------------------------------------------------- folding
    def is_folded(self) -> bool:
        return self.width() < self._wide

    def set_folded(self, fold: bool):
        self.title.setVisible(not fold)
        self.logo.setVisible(not fold)
        self.btn_fold.setText("›" if fold else "‹")
        self.btn_fold.setToolTip("Show the names" if fold else "Fold the sidebar to icons")
        for r in range(self.list.count()):
            it = self.list.item(r)
            heading = it.data(Qt.UserRole) == "heading"
            if heading:
                it.setHidden(fold)
            else:
                name = it.toolTip()
                it.setText("" if fold else name)
        self.setFixedWidth(52 if fold else self._wide)
        self.folded.emit(fold)


class PageHeader(QFrame):
    """Title and one line on what the current tab does, above the tab content."""

    def __init__(self, tabs, parent=None):
        super().__init__(parent)
        self.setObjectName("pageHeader")
        self.tabs = tabs
        self.icon = QLabel()
        self.title = QLabel()
        self.title.setObjectName("pageTitle")
        self.sub = QLabel()
        self.sub.setObjectName("pageSubtitle")
        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(self.title)
        text.addWidget(self.sub)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 10, 16, 8)
        lay.setSpacing(12)
        lay.addWidget(self.icon)
        lay.addLayout(text, 1)
        tabs.currentChanged.connect(self.update_page)
        self.update_page()

    def update_page(self, *_):
        name = self.tabs.tabText(self.tabs.currentIndex())
        self.title.setText(name)
        self.sub.setText(DESCRIPTIONS.get(name, ""))
        self.icon.setPixmap(glyph(name, theme.tokens().accent, 30))
