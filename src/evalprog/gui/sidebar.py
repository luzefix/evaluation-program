"""Side navigation of the main window.

The main QTabWidget stays (all code that calls ``tabs.setCurrentWidget`` etc. keeps working);
only its tab bar is hidden and replaced by this sidebar: measurements grouped by what they
measure, each with a small line drawing of the curve it typically shows. The sidebar can be
folded to icons only.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from evalprog import registry

from . import theme

# sidebar sections: (heading, page names) from evalprog.registry – tabs not listed go under "More"
SECTIONS = [("", ["Start"])] + registry.sections()
# sidebar entries that show one tab with only some of its sub-tabs; all entries of the same
# tab share its files, sample data and results (it is one widget)
VIEWS = {
    "R(H)": ("R(H) / Harmonics", ["Preview", "Phase (optional)", "R(T)", "R(φ)", "Hall", "MR", "Comparison", "Orientation"]),
    "Induction": ("R(H) / Harmonics", ["Preview", "Phase", "MR inductance", "Hall − NHE", "Hall AHE + THE", "Comparison"]),
    "Higher harmonics": ("R(H) / Harmonics", ["Preview", "R(φ)", "Heating (3f)", "Comparison"]),
}

DESCRIPTIONS = {
    "XRD": "2θ-ω scans and rocking curves: substrate calibration, film peaks, lattice constants",
    "XRR": "X-ray reflectivity: layer thickness, density and roughness (Parratt fit in a chosen range)",
    "RSM": "Reciprocal space maps: peak positions, strain and relaxation",
    "AFM": "Topography: corrections, roughness, profiles and step heights",
    "Ellipsometry": "Ψ and Δ spectra: optical constants and thickness",
    "TEM": "Cross sections (.dm3/.dm4): film thickness, interface width, lattice repeats and strain",
    "EBSD": "Orientation maps (.ang/.ctf/.h5oina): IPF maps, grains and size statistics, misorientation, pole figures",
    "Lamella 3D": "SEM image of a FIB lamella: 3D model, channel width, contact distances and pads for the lock-in program",
    "Start": "Pick up where you left off, or start a new evaluation",
    "R(T)": "Resistance against temperature: transitions, RRR and fits",
    "R(H) / Harmonics": "Field sweeps: harmonics, Hall, symmetrisation, comparison of temperatures",
    "R(H)": "Field sweeps: preview, R(T), R(φ), Hall, MR (with optional phase), comparison of temperatures; same files as the other views",
    "Induction": "Own workflow: preview, phase, MR inductance, Hall − NHE, Hall AHE + THE, comparison; analysed files per measurement",
    "Higher harmonics": "2f / 3f lock-in signals and heating (3f); same files as R(H)",
    "IV": "Current-voltage curves (Keithley 2611A + PPMS): Ic±, diode effect η, symmetry in I and H, γ",
    "Noise": "Noise spectra from lock-in time traces",
    "Relaxation": "Lock-in signal after a field or temperature step, with relaxation fits",
    "f-Sweep": "Lock-in signal against frequency, with RC, Debye and resonator fits",
    "MPMS": "Magnetisation M(T) and M(H): background, loops, Curie-Weiss, T_C",
    "Heat capacity": "PPMS heat capacity: addenda, γ and θ_D, phonon background, entropy, Schottky, T_c / T_N",
    "Phase diagram": "H–T phase diagram of a sample from the transitions saved in the database",
    "Database": "Every evaluated measurement and sample, synced with elabFTW",
    "Sample explorer": "Search all samples and plot one quantity against another: Tc, thickness, strain, growth parameters",
    "Planer": "Measurement plan per sample, synced with elabFTW",
    "To-dos": "To-dos and problems of samples, measurements and devices, kept in elabFTW",
    "Crystal growth": "Entry mask for crystal growers: furnace, starting materials, temperature program, push to the lab book",
    "MAD growth": "Entry mask for thin films grown by MAD: the growth table of the lab book template",
    "Resources": "Substrates, precursors and consumables from the elabFTW inventory: place, quantity, bookings",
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
    if name == "XRR":           # Kiessig fringes on a falling curve
        return [_curve(lambda x: 0.9 - 0.75 * x + 0.07 * math.cos(2 * math.pi * 5.5 * x) * (1 - 0.5 * x), 120, 0.05, 0.95)]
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
    if name == "EBSD":          # grain mosaic
        return [[(0.08, 0.3), (0.35, 0.18), (0.5, 0.45), (0.3, 0.62), (0.08, 0.3)],
                [(0.35, 0.18), (0.75, 0.1), (0.8, 0.4), (0.5, 0.45)],
                [(0.8, 0.4), (0.92, 0.7), (0.62, 0.9), (0.3, 0.62)],
                [(0.5, 0.45), (0.3, 0.62), (0.62, 0.9), (0.92, 0.7), (0.8, 0.4)],
                [(0.08, 0.3), (0.3, 0.62), (0.2, 0.9)]]
    if name == "Lamella 3D":    # flat box in perspective
        return [[(0.08, 0.42), (0.55, 0.22), (0.92, 0.5), (0.45, 0.7), (0.08, 0.42)],
                [(0.08, 0.42), (0.08, 0.28), (0.55, 0.08), (0.92, 0.36), (0.92, 0.5)], [(0.55, 0.22), (0.55, 0.08)]]
    if name == "R(T)":          # superconducting transition
        return [_curve(lambda x: 0.12 + 0.7 / (1 + g(-(x - 0.4) / 0.03)) + 0.12 * max(x - 0.4, 0), 70)]
    if name == "Start":         # house
        return [[(0.12, 0.5), (0.5, 0.88), (0.88, 0.5)],
                [(0.22, 0.6), (0.22, 0.1), (0.78, 0.1), (0.78, 0.6)],
                [(0.42, 0.1), (0.42, 0.36), (0.58, 0.36), (0.58, 0.1)]]
    if name == "Induction":     # Hall step: antisymmetric S-curve
        return [_curve(lambda x: 0.5 + 0.38 * math.tanh((x - 0.5) / 0.18), 60, 0.05, 0.95)]
    if name == "Higher harmonics":  # fundamental with its 2nd harmonic riding on it
        return [_curve(lambda x: 0.5 + 0.22 * math.sin(2 * math.pi * 1.5 * x)
                       + 0.16 * math.sin(2 * math.pi * 4.5 * x), 120, 0.05, 0.95)]
    if name in ("R(H) / Harmonics", "R(H)"):  # hysteresis loop
        up = _curve(lambda x: 0.5 + 0.38 * math.tanh((x - 0.58) / 0.08), 50, 0.05, 0.95)
        dn = _curve(lambda x: 0.5 + 0.38 * math.tanh((x - 0.42) / 0.08), 50, 0.95, 0.05)
        return [up, dn]
    if name == "IV":            # flat, then steep rise: critical current
        return [_curve(lambda x: 0.5 + 0.4 * math.copysign(min(1.0, (abs(x - 0.5) / 0.25) ** 3), x - 0.5), 80, 0.05, 0.95)]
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
    if name == "Heat capacity":  # lambda anomaly on a rising background
        return [_curve(lambda x: 0.12 + 0.35 * x ** 2 + 0.5 * g(-((x - 0.55) / 0.04) ** 2) / (1 + 2 * max(x - 0.55, 0)), 120, 0.05, 0.95)]
    if name == "Phase diagram":  # dome-shaped phase boundary with data points
        dome = _curve(lambda x: 0.12 + 0.72 * max(0.0, 1 - ((x - 0.12) / 0.8) ** 2) ** 0.5, 60, 0.12, 0.92)
        axes = [(0.06, 0.94), (0.06, 0.08), (0.95, 0.08)]
        dots = [[(x - 0.025, y), (x + 0.025, y)] for x, y in ((0.3, 0.81), (0.6, 0.66), (0.82, 0.4))]
        return [axes, dome] + dots
    if name == "Database":      # stacked cylinder
        out = []
        for y in (0.78, 0.5, 0.22):
            out.append([(0.5 + 0.36 * math.cos(t), y + 0.09 * math.sin(t)) for t in
                        [math.pi + math.pi * i / 24 for i in range(25)]])
        out.append([(0.5 + 0.36 * math.cos(t), 0.78 + 0.09 * math.sin(t)) for t in
                    [2 * math.pi * i / 40 for i in range(41)]])
        out += [[(0.14, 0.78), (0.14, 0.22)], [(0.86, 0.78), (0.86, 0.22)]]
        return out
    if name == "Sample explorer":   # scatter plot in axes
        return [[(0.08, 0.92), (0.08, 0.08), (0.94, 0.08)]] + [
            [(x - 0.05, y), (x, y + 0.05), (x + 0.05, y), (x, y - 0.05), (x - 0.05, y)]
            for x, y in ((0.26, 0.28), (0.42, 0.52), (0.6, 0.46), (0.72, 0.74), (0.86, 0.64))]
    if name == "Planer":        # checklist
        out = []
        for i, y in enumerate((0.78, 0.5, 0.22)):
            out.append([(0.38, y), (0.92, y)])
            if i < 2:
                out.append([(0.08, y), (0.15, y - 0.07), (0.27, y + 0.08)])
            else:
                out.append([(0.1, y - 0.07), (0.1, y + 0.07), (0.24, y + 0.07), (0.24, y - 0.07), (0.1, y - 0.07)])
        return out
    if name == "To-dos":        # warning triangle with a tick list
        return [[(0.5, 0.9), (0.08, 0.14), (0.92, 0.14), (0.5, 0.9)], [(0.5, 0.64), (0.5, 0.36)],
                [(0.5, 0.26), (0.5, 0.22)]]
    if name == "MAD growth":    # nozzle spraying onto a heated substrate
        return [[(0.38, 0.92), (0.62, 0.92), (0.54, 0.7), (0.46, 0.7), (0.38, 0.92)],
                [(0.46, 0.6), (0.3, 0.32)], [(0.5, 0.6), (0.5, 0.32)], [(0.54, 0.6), (0.7, 0.32)],
                [(0.18, 0.22), (0.82, 0.22), (0.82, 0.1), (0.18, 0.1), (0.18, 0.22)]]
    if name == "Crystal growth":     # crucible with a temperature ramp
        return [[(0.2, 0.85), (0.28, 0.2), (0.72, 0.2), (0.8, 0.85)], [(0.1, 0.85), (0.9, 0.85)],
                [(0.36, 0.5), (0.5, 0.62), (0.64, 0.38)]]
    if name == "Resources":     # flask
        return [[(0.4, 0.92), (0.4, 0.62), (0.12, 0.12), (0.88, 0.12), (0.6, 0.62), (0.6, 0.92)],
                [(0.34, 0.92), (0.66, 0.92)], [(0.24, 0.34), (0.76, 0.34)]]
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
    page_changed = Signal(str)          # name of the entry now shown
    ROLE_INDEX = Qt.UserRole + 1
    ROLE_VIEW = Qt.UserRole + 2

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
        keep = getattr(self, "_current", None)
        self.list.blockSignals(True)
        self.list.clear()
        titles = {self.tabs.tabText(i): i for i in range(self.tabs.count())}
        for view, (tab, _subs) in VIEWS.items():
            if tab in titles:
                titles[view] = titles[tab]
        viewed = {tab for tab, _ in VIEWS.values()}
        used = set()
        sections = [(h, [t for t in names if t in titles]) for h, names in SECTIONS]
        rest = [t for t in titles if t not in viewed and not any(t in names for _, names in SECTIONS)]
        if rest:
            sections.append(("More", rest))
        for heading, names in sections:
            if not names:
                continue
            if not heading:
                h = QListWidgetItem("")
                h.setFlags(Qt.NoItemFlags)
                h.setData(Qt.UserRole, "heading")
                h.setSizeHint(QSize(0, 4))
                self.list.addItem(h)
            else:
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
                it.setData(self.ROLE_VIEW, name)
                it.setToolTip(name)
                it.setSizeHint(QSize(0, 34))
                self.list.addItem(it)
                used.add(name)
        self.list.blockSignals(False)
        self._current = keep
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
        if idx is None:
            return
        view = cur.data(self.ROLE_VIEW)      # read now: building a tab can rebuild the list (item deleted)
        self._show(view)
        if idx != self.tabs.currentIndex():
            self.tabs.setCurrentIndex(int(idx))
        self.page_changed.emit(view)

    def _on_tab(self, index):
        """The tab was changed from code (e.g. 'open in analysis tab'): select its entry; for a
        tab with several entries keep the one already shown."""
        items = [self.list.item(r) for r in range(self.list.count())
                 if self.list.item(r).data(self.ROLE_INDEX) == index]
        if not items:
            return
        it = next((i for i in items if i.data(self.ROLE_VIEW) == self._current), items[0])
        self.list.blockSignals(True)
        self.list.setCurrentItem(it)
        self.list.blockSignals(False)
        self._show(it.data(self.ROLE_VIEW))
        self.page_changed.emit(it.data(self.ROLE_VIEW))

    def _show(self, name):
        """Show only the sub-tabs of a view (all sub-tabs for a plain tab)."""
        prev = getattr(self, "_current", None)
        if not hasattr(self, "_last_sub"):
            self._last_sub = {}
        prev_inner = self._inner(prev)
        if prev_inner is not None and prev != name:
            cur_sub = prev_inner.tabText(prev_inner.currentIndex())
            if cur_sub in VIEWS.get(prev, ("", ()))[1]:      # only a sub-tab of that view (else: endless switching)
                self._last_sub[prev] = cur_sub
        self._current = name
        if name not in VIEWS:
            return
        tab_name, subs = VIEWS[name]
        inner = self._inner(name)
        # building a tab on first use rebuilds the list, which "shows" the entry of the old tab in between:
        # without this the first click on 'Induction' ended on 'R(H)' with all its sub-tabs
        self._current = name
        if inner is None:
            return
        if not getattr(inner, "_ep_follow", False):
            inner._ep_follow = True
            inner.currentChanged.connect(lambda i, t=tab_name, w=inner: self._follow(t, w, i))
        for i in range(inner.count()):
            inner.setTabVisible(i, inner.tabText(i) in subs)
        if prev != name:
            # back on this page: the sub-tab used last, else the first one listed for the view
            want = self._last_sub.get(name, subs[0])
            idx = next((i for i in range(inner.count()) if inner.tabText(i) == want), None)
            if idx is not None:
                inner.blockSignals(True)
                inner.setCurrentIndex(idx)
                inner.blockSignals(False)
                inner.currentChanged.emit(idx)
        if not inner.isTabVisible(inner.currentIndex()):
            first = next((i for i in range(inner.count()) if inner.isTabVisible(i)), 0)
            inner.setCurrentIndex(first)

    def _inner(self, name):
        """Sub-tab widget of the tab behind a view (None for plain pages)."""
        if name not in VIEWS:
            return None
        idx = next((i for i in range(self.tabs.count()) if self.tabs.tabText(i) == VIEWS[name][0]), None)
        if idx is None:
            return None
        ensure = getattr(self.tabs, "ensure_hook", None)
        if ensure is not None:
            ensure(idx)                    # the tab may still be an unbuilt placeholder
        return getattr(self.tabs.widget(idx), "tabs", None)

    def _follow(self, tab_name, inner, i):
        """The tab itself jumped to a sub-tab of the other view (e.g. 'Orientation' after loading):
        switch the sidebar to that view."""
        if i < 0 or inner.isTabVisible(i) or getattr(self, "_following", False):
            return
        self._following = True
        try:
            self._follow_to(tab_name, inner, i)
        finally:
            self._following = False

    def _follow_to(self, tab_name, inner, i):
        sub = inner.tabText(i)
        view = next((v for v, (t, subs) in VIEWS.items() if t == tab_name and sub in subs), None)
        for r in range(self.list.count()):
            it = self.list.item(r)
            if view and it.data(self.ROLE_VIEW) == view:
                self.list.setCurrentItem(it)
                inner.setCurrentIndex(i)
                return

    def select(self, name: str):
        """Show a page by its sidebar name (e.g. from a tile of the start page)."""
        name = {"Inductance": "Induction", "Hall & MR": "R(H)"}.get(name, name)      # old names of the pages
        for r in range(self.list.count()):
            it = self.list.item(r)
            if it.data(self.ROLE_VIEW) == name:
                self.list.setCurrentItem(it)
                return True
        return False

    def current_name(self) -> str:
        return self._current or self.tabs.tabText(self.tabs.currentIndex())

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
        self.name = None
        self.update_page()

    def update_page(self, name=None):
        if isinstance(name, str):
            self.name = name
        name = self.name or self.tabs.tabText(self.tabs.currentIndex())
        self.title.setText(name)
        self.sub.setText(DESCRIPTIONS.get(name, ""))
        self.icon.setPixmap(glyph(name, theme.tokens().accent, 30))
