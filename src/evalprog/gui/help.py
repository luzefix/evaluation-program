"""F1 help (Help menu): the README section of the visible page in a window."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QDialog, QTabWidget, QTextBrowser, QVBoxLayout

import evalprog

from .. import i18n
from . import method_help

# page title (sidebar / sub-tab) -> README heading
SECTIONS = {
    "2θ-ω scan": "XRD", "XRD": "XRD", "Rocking curve": "Rocking curve", "XRR": "XRR", "RSM": "RSM",
    "R(T)": "R(T)", "IV": "IV", "R(H) / Harmonics": "R(H) / Harmonics", "Noise": "Noise",
    "Relaxation": "Relaxation and f-Sweep", "f-Sweep": "Relaxation and f-Sweep", "AFM": "AFM", "TEM": "TEM", "EBSD": "EBSD", "Lamella 3D": "Lamella 3D",
    "Phase diagram": "Phase diagram", "Ellipsometry": "Ellipsometry", "Database": "Database", "Sample explorer": "Sample explorer",
    "Planer": "Database", "Resources": "Resources", "Crystal growth": "Resources", "MAD growth": "Database", "To-dos": "To-dos", "Start": "Everyday workflow",
}


def readme_path() -> Path | None:
    for p in (Path(__file__).resolve().parents[3] / "README.md",       # source checkout
              Path(evalprog.__file__).resolve().parent / "README.md"):  # stand-alone app
        if p.exists():
            return p
    return None


def section(text: str, heading: str) -> str:
    """The '## heading' section (with its ### sub-sections) of a markdown text, '' if missing."""
    m = re.search(rf"^## {re.escape(heading)}\s*$", text, re.M)
    if not m:
        return ""
    nxt = re.search(r"^## ", text[m.end():], re.M)
    return text[m.start(): m.end() + (nxt.start() if nxt else len(text))].strip()


def page_title(window) -> str:
    tabs = window.tabs
    w = tabs.currentWidget()
    if w is window.__dict__.get("xrd_tabs"):
        return w.tabText(w.currentIndex())
    return tabs.tabText(tabs.currentIndex())


def help_text(title: str) -> str:
    p = readme_path()
    if p is None:
        return "The help text (README.md) was not found."
    text = p.read_text(encoding="utf-8")
    sec = section(text, SECTIONS.get(title, title))
    workflow = section(text, "Everyday workflow")
    if not sec:
        sec = f"# {title}\n\nNo help section for this page yet."
    return sec + ("\n\n---\n\n" + workflow if workflow and sec != workflow else "")


def show_help(window):
    title = page_title(window)
    dlg = QDialog(window)
    dlg.setWindowTitle(f"Help – {title}")
    dlg.resize(780, 720)
    v = QVBoxLayout(dlg)
    tb = QTextBrowser()
    tb.setOpenExternalLinks(True)
    tb.setMarkdown(help_text(title))
    if title in method_help.PAGES:
        # methods with equations first, the README section of the page behind it
        tabs = QTabWidget()
        eq = QTextBrowser()
        method_help.set_help(eq, title, i18n.language(), dlg.palette().color(QPalette.Text).name())
        tabs.addTab(eq, "Methods and equations")
        tabs.addTab(tb, "Program help (English)")
        v.addWidget(tabs)
    else:
        v.addWidget(tb)
    dlg.show()
    return dlg

