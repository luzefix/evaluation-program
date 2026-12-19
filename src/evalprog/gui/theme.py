"""One look for the whole program: colours, Qt style sheet and matplotlib defaults.

Design idea ("cryostat"): cool, quiet greys so the data stays in front; one accent colour
(liquid-nitrogen teal) marks where to act next: the numbered step titles of the control
panel, the current tab and the primary ▶ buttons. A warm amber is reserved for things
that leave the program (database / elabFTW). Plots always sit on white "paper", also in the
dark theme, so what you see is what gets exported.

Usage: ``theme.apply(app, mode)`` once at start-up (mode "light", "dark" or "system"),
``theme.set_mode(mode)`` to switch at run time. Buttons get their role automatically
(see ``button_role``); nothing in the tabs has to change. A widget can opt in explicitly
with ``widget.setProperty("role", "primary" | "accent" | "subtle")``.
"""

from __future__ import annotations

from evalprog import errlog

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QPushButton

MODES = ("light", "dark", "system")


@dataclass(frozen=True)
class Tokens:
    window: str        # behind everything
    panel: str         # control panel / group cards
    surface: str       # inputs, lists, tables
    surface_alt: str   # alternate rows, hover
    border: str
    border_strong: str
    text: str
    text_muted: str
    accent: str        # teal: steps, current tab, primary buttons
    accent_hover: str
    accent_soft: str   # selection background
    on_accent: str
    amber: str         # database / elabFTW
    amber_hover: str
    danger: str
    highlight_text: str  # text on the light status highlights (tables)


LIGHT = Tokens(
    window="#E9EDF1", panel="#F6F8FA", surface="#FFFFFF", surface_alt="#F1F4F7",
    border="#D2D9E1", border_strong="#AEB8C4", text="#18212B", text_muted="#5A6676",
    accent="#0B7A83", accent_hover="#09666E", accent_soft="#D3ECEE", on_accent="#FFFFFF",
    amber="#B86E12", amber_hover="#9A5C0E", danger="#B4352C", highlight_text="#18212B",
)

DARK = Tokens(
    window="#14181D", panel="#1B2026", surface="#232A31", surface_alt="#2A323A",
    border="#323B45", border_strong="#4A5562", text="#E3E8ED", text_muted="#9AA6B3",
    accent="#38AEB7", accent_hover="#52BFC7", accent_soft="#1E4A4F", on_accent="#0D1316",
    amber="#E0A04A", amber_hover="#EBB466", danger="#E0736A", highlight_text="#18212B",
)

# matplotlib colour cycle: readable on white, distinguishable, colour-blind friendly order
PLOT_CYCLE = ["#0B7A83", "#C2531B", "#3D5DB8", "#7A9A1E", "#A23B72", "#D19A00",
              "#5B6676", "#2E9E6E", "#8C5BD6", "#B4352C"]

_current = {"mode": "light", "tokens": LIGHT}
listeners = []      # called after every theme change (widgets that draw with theme colours)


def tokens() -> Tokens:
    """Colours of the active theme (for code that draws its own highlights)."""
    return _current["tokens"]


def mode() -> str:
    return _current["mode"]


# ------------------------------------------------------------------ button roles
_PRIMARY_PREFIX = ("▶",)
_ACCENT_WORDS = ("Save to database", "Save to elabFTW", "Sync now")
_SUBTLE_TEXTS = {"Remove", "Clear", "✕", "Remove fit", "Remove selected", "Remove correction",
                 "Untick all", "None", "Undo changes", "Reset to default", "Reset stages"}


def button_role(text: str) -> str:
    """Role of a push button from its text: the ▶ buttons start an evaluation (primary),
    database / elabFTW buttons send data out (accent), removing / clearing is quiet (subtle)."""
    t = (text or "").replace("&&", "&").strip()
    if t.startswith(_PRIMARY_PREFIX):
        return "primary"
    if any(t.startswith(w) for w in _ACCENT_WORDS):
        return "accent"
    if t in _SUBTLE_TEXTS:
        return "subtle"
    return ""


class _RoleTagger(QObject):
    """Gives every push button its role when Qt polishes it, so buttons made later (dialogs,
    sub-tabs built on demand) get the same look without touching the tabs."""

    def eventFilter(self, obj, ev):
        if ev.type() != QEvent.Type.Polish:
            return False
        if type(obj).__name__ == "NavigationToolbar2QT" and not getattr(obj, "_ep_paper", False):
            obj._ep_paper = True
            _recolor_toolbar(obj)
            return False
        if isinstance(obj, QPushButton) and obj.property("role") is None:
            role = button_role(obj.text())
            obj.setProperty("role", role)
            if role:
                obj.setCursor(Qt.PointingHandCursor)
                # the property changed after the style sheet was matched: match again
                obj.style().unpolish(obj)
                obj.style().polish(obj)
        return False


# ------------------------------------------------------------------ style sheet
def _icons(t: Tokens) -> dict:
    """Small chevrons and a tick mark in the theme colours, drawn once into a temp folder
    (a style sheet can only take images from files)."""
    import tempfile
    from pathlib import Path
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPainter, QPen, QPixmap
    folder = Path(tempfile.gettempdir()) / "evalprog_theme"
    folder.mkdir(exist_ok=True)
    shapes = {"down": [(2, 6), (9, 12), (16, 6)], "up": [(2, 12), (9, 6), (16, 12)],
              "check": [(3.5, 9.5), (7.5, 13.5), (14.5, 5)]}
    out = {}
    for name, colour in (("down", t.text_muted), ("up", t.text_muted), ("down_off", t.border_strong),
                         ("up_off", t.border_strong), ("check", t.on_accent)):
        pts = shapes[name.split("_")[0]]
        f = folder / f"{name}_{colour.lstrip('#')}.png"
        if not f.exists():
            pm = QPixmap(18, 18)
            pm.fill(Qt.transparent)
            qp = QPainter(pm)
            qp.setRenderHint(QPainter.Antialiasing)
            pen = QPen(QColor(colour), 2.2 if name == "check" else 1.8)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            qp.setPen(pen)
            qp.drawPolyline([QPointF(x, y) for x, y in pts])
            qp.end()
            pm.save(str(f))
        out[name] = f.as_posix()
    return out


def stylesheet(t: Tokens) -> str:
    icons = _icons(t)
    return f"""
* {{ outline: 0; }}
QWidget {{ color: {t.text}; }}
QMainWindow, QDialog {{ background: {t.window}; }}
QToolTip {{ background: {t.text}; color: {t.window}; border: 0; padding: 5px 7px; border-radius: 4px; }}

/* ---------- main tab bar: the one bold element ---------- */
QTabWidget::pane {{ border: 1px solid {t.border}; border-radius: 6px; background: {t.panel}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{
    background: transparent; color: {t.text_muted}; padding: 7px 14px; margin-right: 2px;
    border: 0; border-bottom: 2px solid transparent; font-weight: 500;
}}
QTabBar::tab:hover {{ color: {t.text}; border-bottom: 2px solid {t.border_strong}; }}
QTabBar::tab:selected {{ color: {t.accent}; border-bottom: 2px solid {t.accent}; font-weight: 600; }}
QTabBar::tab:disabled {{ color: {t.border_strong}; }}
QTabWidget#mainTabs > QTabBar::tab {{ padding: 9px 16px; font-size: 10.5pt; }}
QTabWidget#mainTabs > QTabBar::tab:selected {{ border-bottom: 3px solid {t.accent}; }}
QTabWidget#mainTabs::pane {{ border: 0; border-radius: 0;
                             background: {t.window}; }}

/* ---------- sidebar navigation + page header ---------- */
QFrame#sidebar {{ background: {t.panel}; border: 0; border-right: 1px solid {t.border}; }}
QLabel#sidebarTitle {{ color: {t.text}; font-size: 11pt; }}
QToolButton#sidebarFold {{ border: 0; background: transparent; color: {t.text_muted}; font-size: 14pt;
                           padding: 0 6px; }}
QToolButton#sidebarFold:hover {{ color: {t.accent}; }}
QListWidget#sidebarList {{ background: transparent; border: 0; outline: 0; padding: 2px 0 8px 0; }}
QListWidget#sidebarList::item {{ color: {t.text}; padding: 2px 8px; margin: 1px 8px;
                                 border-radius: 6px; border-left: 3px solid transparent; }}
QListWidget#sidebarList::item:disabled {{ color: {t.text_muted}; padding-left: 10px; }}
QListWidget#sidebarList::item:hover:enabled {{ background: {t.surface_alt}; }}
QListWidget#sidebarList::item:selected {{ background: {t.accent_soft}; color: {t.accent};
                                          border-left: 3px solid {t.accent}; }}
QFrame#pageHeader {{ background: {t.window}; border: 0; }}
QLabel#pageTitle {{ color: {t.text}; font-size: 15pt; font-weight: 600; }}
QLabel#pageSubtitle {{ color: {t.text_muted}; font-size: 9pt; }}

/* ---------- start page ---------- */
QWidget#homePage, QWidget#homePage QScrollArea > QWidget > QWidget {{ background: {t.window}; }}
QLabel#homeHello {{ color: {t.text}; font-size: 22pt; font-weight: 600; }}
QLabel#homeHint {{ color: {t.text_muted}; font-size: 8.5pt; }}
QFrame#homeCard {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 10px; }}
QLabel#homeCardTitle {{ color: {t.accent}; font-size: 11pt; font-weight: 600; }}
QListWidget#homeList {{ border: 0; background: transparent; }}
QListWidget#homeList::item {{ padding: 6px 4px; border-radius: 6px; border-bottom: 1px solid {t.border}; }}
QListWidget#homeList::item:hover:enabled {{ background: {t.surface_alt}; }}
QFrame#homeTile {{ background: {t.panel}; border: 1px solid {t.border}; border-radius: 8px; }}
QFrame#homeTile:hover {{ background: {t.accent_soft}; border-color: {t.accent}; }}
QLabel#homeTileName {{ color: {t.text}; font-size: 10.5pt; font-weight: 600; }}

/* ---------- control panel: numbered step groups ---------- */
QScrollArea {{ border: 0; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollArea#controlPanel {{ background: {t.panel}; border: 1px solid {t.border}; border-radius: 6px; }}
QGroupBox {{
    background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px;
    margin-top: 14px; padding: 12px 5px 6px 5px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left; left: 8px; top: 1px;
    padding: 0 4px; color: {t.accent}; font-weight: 600; font-size: 10pt;
}}
QGroupBox::indicator {{ width: 14px; height: 14px; }}
/* each kind of step gets its own coloured edge, so files / sample / evaluation / fit / export are told apart */
QGroupBox[kind="files"] {{ border-left: 4px solid #3D5DB8; }}
QGroupBox[kind="files"]::title {{ color: #3D5DB8; }}
QGroupBox[kind="sample"] {{ border-left: 4px solid {t.border_strong}; }}
QGroupBox[kind="sample"]::title {{ color: {t.text_muted}; }}
QGroupBox[kind="eval"] {{ border-left: 4px solid {t.accent}; background: {t.accent_soft}; }}
QGroupBox[kind="fit"] {{ border-left: 4px solid #8C5BD6; }}
QGroupBox[kind="fit"]::title {{ color: #8C5BD6; }}
QGroupBox[kind="export"] {{ border-left: 4px solid {t.text_muted}; }}
QGroupBox[kind="export"]::title {{ color: {t.text_muted}; }}
QGroupBox[kind="db"], QGroupBox#dbBar {{ border-left: 4px solid {t.amber}; }}
QGroupBox[kind="db"]::title, QGroupBox#dbBar::title {{ color: {t.amber}; }}
QWidget#actionBar {{ background: {t.panel}; border: 1px solid {t.border}; border-radius: 6px; }}
QLabel#actionBarLabel {{ color: {t.accent}; font-weight: 600; }}

QLabel {{ background: transparent; }}
QLabel:disabled {{ color: {t.text_muted}; }}

/* ---------- buttons ---------- */
QPushButton, QToolButton {{
    background: {t.surface}; color: {t.text}; border: 1px solid {t.border_strong};
    border-radius: 5px; padding: 5px 11px; min-height: 18px;
}}
QToolButton {{ padding: 4px 7px; }}
QPushButton:hover, QToolButton:hover {{ background: {t.surface_alt}; border-color: {t.accent}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {t.accent_soft}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.text_muted}; border-color: {t.border};
                                              background: {t.panel}; }}
QPushButton:focus, QToolButton:focus {{ border: 1px solid {t.accent}; }}
QPushButton[role="primary"] {{
    background: {t.accent}; color: {t.on_accent}; border: 1px solid {t.accent};
    font-weight: 600; padding: 7px 12px;
}}
QPushButton[role="primary"]:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[role="primary"]:disabled {{ background: {t.border}; border-color: {t.border};
                                        color: {t.text_muted}; }}
QPushButton[role="accent"] {{ color: {t.amber}; border: 1px solid {t.amber}; font-weight: 600; }}
QPushButton[role="accent"]:hover {{ background: {t.amber}; color: {t.on_accent}; }}
QPushButton[role="subtle"] {{ background: transparent; border-color: {t.border}; color: {t.text_muted}; }}
QPushButton[role="subtle"]:hover {{ color: {t.danger}; border-color: {t.danger}; }}
QToolButton::menu-indicator {{ subcontrol-position: right center; right: 4px; }}

/* ---------- inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QTimeEdit, QDateTimeEdit {{
    background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 4px;
    padding: 3px 6px; min-height: 18px; selection-background-color: {t.accent_soft};
    selection-color: {t.text};
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {t.text_muted}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{ border: 1px solid {t.accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: {t.panel}; color: {t.text_muted}; border-color: {t.border};
}}
QLineEdit[readOnly="true"] {{ background: {t.panel}; }}
QComboBox QAbstractItemView {{
    background: {t.surface}; border: 1px solid {t.border_strong}; selection-background-color: {t.accent_soft};
    selection-color: {t.text}; outline: 0;
}}
QComboBox {{ padding-right: 20px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 18px; border: 0; }}
QAbstractSpinBox {{ padding-right: 18px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border; width: 16px; border: 0; border-left: 1px solid {t.border}; background: transparent;
}}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 4px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 4px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t.accent_soft}; }}
QComboBox::down-arrow, QAbstractSpinBox::down-arrow {{ image: url({icons['down']}); width: 9px; height: 9px; }}
QAbstractSpinBox::up-arrow {{ image: url({icons['up']}); width: 9px; height: 9px; }}
QComboBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:disabled {{ image: url({icons['down_off']}); }}
QAbstractSpinBox::up-arrow:disabled {{ image: url({icons['up_off']}); }}
QCheckBox, QRadioButton {{ spacing: 6px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; }}
QRadioButton::indicator {{ border: 1px solid {t.border_strong}; border-radius: 8px; background: {t.surface}; }}
QRadioButton::indicator:hover {{ border-color: {t.accent}; }}
QRadioButton::indicator:checked {{ border: 4px solid {t.accent}; background: {t.surface}; width: 8px; height: 8px; }}
QCheckBox::indicator {{ border: 1px solid {t.border_strong}; border-radius: 3px; background: {t.surface}; }}
QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url({icons['check']}); }}
QCheckBox::indicator:indeterminate {{ background: {t.accent_soft}; border-color: {t.accent}; }}

/* ---------- lists, tables, log ---------- */
QListWidget, QListView, QTreeView, QTableView, QTableWidget, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background: {t.surface}; border: 1px solid {t.border}; border-radius: 5px;
    alternate-background-color: {t.surface_alt}; selection-background-color: {t.accent_soft};
    selection-color: {t.text};
}}
QListWidget::item, QListView::item {{ padding: 3px 4px; }}
QListWidget::item:hover, QListView::item:hover, QTreeView::item:hover {{ background: {t.surface_alt}; }}
QListWidget::item:selected, QListView::item:selected, QTreeView::item:selected,
QTableView::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
QTableView {{ gridline-color: {t.border}; }}
QHeaderView::section {{
    background: {t.panel}; color: {t.text_muted}; border: 0; border-bottom: 1px solid {t.border};
    border-right: 1px solid {t.border}; padding: 4px 6px; font-weight: 600;
}}
QTableCornerButton::section {{ background: {t.panel}; border: 0; }}
QPlainTextEdit#logPanel {{
    background: {t.panel}; color: {t.text_muted}; font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 8.5pt; padding: 4px;
}}

/* ---------- splitters, scroll bars, menus, status bar ---------- */
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QSplitter::handle:hover {{ background: {t.accent_soft}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {t.border_strong}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.text_muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMenuBar {{ background: {t.window}; border-bottom: 1px solid {t.border}; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {t.accent_soft}; border-radius: 4px; }}
QMenu {{ background: {t.surface}; border: 1px solid {t.border_strong}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 6px; }}
QStatusBar {{ background: {t.window}; color: {t.text_muted}; border-top: 1px solid {t.border}; }}
QProgressBar {{ border: 1px solid {t.border}; border-radius: 4px; background: {t.surface};
                text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t.accent}; width: 14px; margin: -6px 0; border-radius: 7px; }}

/* matplotlib toolbar above every plot */
/* toolbar + plot read as one white sheet of paper (also in the dark theme, so the
   matplotlib icons stay dark on light) */
NavigationToolbar2QT {{ background: #FFFFFF; border: 0; border-bottom: 1px solid #E3E8ED;
                        spacing: 2px; padding: 2px; }}
NavigationToolbar2QT QToolButton {{ border: 1px solid transparent; background: transparent; padding: 3px; }}
NavigationToolbar2QT QToolButton:hover {{ border-color: #AEB8C4; background: #F1F4F7; }}
NavigationToolbar2QT QToolButton:checked {{ background: #D3ECEE; border-color: #0B7A83; }}
NavigationToolbar2QT QToolButton:disabled {{ background: transparent; border-color: transparent; }}
NavigationToolbar2QT QLabel {{ color: #5A6676; background: transparent; }}
"""


def palette(t: Tokens) -> QPalette:
    p = QPalette()
    c = QColor
    for role, val in ((QPalette.Window, t.window), (QPalette.WindowText, t.text), (QPalette.Base, t.surface),
                      (QPalette.AlternateBase, t.surface_alt), (QPalette.Text, t.text),
                      (QPalette.Button, t.surface), (QPalette.ButtonText, t.text),
                      (QPalette.Highlight, t.accent), (QPalette.HighlightedText, t.on_accent),
                      (QPalette.ToolTipBase, t.text), (QPalette.ToolTipText, t.window),
                      (QPalette.PlaceholderText, t.text_muted), (QPalette.Link, t.accent),
                      (QPalette.Mid, t.border), (QPalette.Dark, t.border_strong),
                      (QPalette.Light, t.surface), (QPalette.Midlight, t.surface_alt)):
        p.setColor(role, c(val))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c(t.text_muted))
    return p


# ------------------------------------------------------------------ matplotlib
def plot_defaults():
    """Plot look shared by every tab: white paper, ticks inside on all four sides (as in
    journals), light dashed grid when a plot asks for one, a calm colour cycle. The plot
    presets (screen / paper / talk) and the font-size dialog still set sizes on top."""
    import matplotlib
    from cycler import cycler
    matplotlib.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#3A434D", "axes.labelcolor": "#18212B", "text.color": "#18212B",
        "xtick.color": "#3A434D", "ytick.color": "#3A434D",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.size": 4.0, "ytick.major.size": 4.0, "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "axes.prop_cycle": cycler(color=PLOT_CYCLE),
        "grid.color": "#B8C1CB", "grid.linestyle": "--", "grid.linewidth": 0.6,
        "legend.frameon": True, "legend.framealpha": 0.85, "legend.edgecolor": "#D2D9E1",
        "legend.fancybox": False, "image.cmap": "viridis",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "mathtext.fontset": "dejavusans",
    })


# ------------------------------------------------------------------ apply
def _system_is_dark(app: QApplication) -> bool:
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:
        return False


def apply(app: QApplication | None = None, mode_: str = "light"):
    """Set style, palette, style sheet and plot defaults. Safe to call again to switch."""
    app = app or QApplication.instance()
    if mode_ not in MODES:
        mode_ = "light"
    dark = mode_ == "dark" or (mode_ == "system" and _system_is_dark(app))
    t = DARK if dark else LIGHT
    _current.update(mode=mode_, tokens=t)
    app.setStyle("Fusion")
    font = QFont("Segoe UI", 9)
    font.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(font)
    app.setPalette(palette(t))
    app.setStyleSheet(stylesheet(t))
    if not getattr(app, "_ep_role_tagger", None):
        app._ep_role_tagger = _RoleTagger(app)
        app.installEventFilter(app._ep_role_tagger)
    plot_defaults()
    for fn in list(listeners):
        try:
            fn()
        except Exception:
            errlog.log.info("theme listener %r failed", fn, exc_info=True)
    # matplotlib toolbars pick their icon colour from the palette when they are built: rebuild icons
    for w in app.allWidgets():
        if type(w).__name__ == "NavigationToolbar2QT":
            _recolor_toolbar(w)


def _recolor_toolbar(tb):
    """matplotlib draws its toolbar icons dark or light depending on the palette at build time:
    give the toolbar the light palette and redraw its icons, so they stay dark on the white sheet."""
    try:
        files = {text: image for text, _tip, image, _cb in tb.toolitems if text}
        tb.setPalette(palette(LIGHT))     # the toolbar sits on white paper in both themes
        for a in tb.actions():
            image = files.get(a.text())
            if image:
                a.setIcon(tb._icon(image + ".png"))
    except Exception:
        pass


def set_mode(mode_: str):
    from .widgets import settings
    settings().setValue("theme", mode_)
    apply(QApplication.instance(), mode_)


def saved_mode() -> str:
    from .widgets import settings
    m = str(settings().value("theme", "light"))
    return m if m in MODES else "light"


def tag(widget, role: str):
    """Set a role by hand (``primary``, ``accent``, ``subtle``) for buttons the text rule misses."""
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget
