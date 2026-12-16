"""Drag & drop of data files (and folders) onto the main window or onto a tab header.

Where the files go:
* dropped on a tab header  -> that tab (if it takes the file type, otherwise the type decides);
* dropped elsewhere        -> by file type; for ambiguous types (.dat, .txt, .csv, .h5, .xrdml …) the
  visible tab wins if it takes the type, else the file header / name is sniffed, and if that is still
  open a small dialog asks.
Several files and folders (searched recursively) can be dropped at once."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QInputDialog, QTabBar

MAX_FILES = 400

# technique key -> (tab attribute, label, extensions it takes, loader name)
_T = {
    "xrd": ("xrd", "XRD 2θ-ω", {".xy", ".txt", ".csv", ".dat", ".xrdml"}),
    "rocking": ("rocking", "XRD rocking curve", {".xrdml", ".xy", ".txt", ".csv", ".dat"}),
    "xrr": ("xrr", "XRR", {".xrdml", ".xy", ".txt", ".dat", ".csv", ".asc"}),
    "rsm": ("rsm", "RSM", {".xrdml", ".csv"}),
    "rt": ("rt", "R(T)", {".dat", ".txt", ".csv", ".lvm", ".h5"}),
    "harmonics": ("harmonics", "R(H) / Harmonics", {".txt", ".dat", ".csv", ".lvm", ".h5"}),
    "noise": ("noise", "Noise", {".h5", ".hdf5", ".csv"}),
    "relaxation": ("relaxation", "Relaxation", {".h5", ".hdf5", ".csv", ".dat", ".txt"}),
    "fsweep": ("fsweep", "f-Sweep", {".h5", ".hdf5", ".csv", ".dat", ".txt"}),
    "afm": ("afm", "AFM", {".spm", ".txt", ".asc", ".dat"}),
    "mpms": ("mpms", "MPMS", {".dat"}),
    "heatcap": ("heatcap", "Heat capacity", {".dat", ".csv", ".txt"}),
    "ellipsometry": ("ellipsometry", "Ellipsometry", {".txt", ".dat"}),
    "tem": ("tem", "TEM", {".dm3", ".dm4"}),
    "ebsd": ("ebsd", "EBSD", {".ang", ".ctf", ".h5oina"}),
}
_UNIQUE = {".dm3": "tem", ".dm4": "tem", ".ang": "ebsd", ".ctf": "ebsd", ".h5oina": "ebsd",
           ".spm": "afm", ".lvm": None, ".asc": None}
_ALL_EXT = set().union(*(v[2] for v in _T.values()))


def _loader(w, key):
    t = getattr(w, _T[key][0])
    if key in ("rocking", "xrr", "harmonics", "relaxation", "fsweep"):
        return t, (lambda p: t.add_files([p]))
    if key in ("rt", "noise", "mpms", "heatcap"):
        return t, t.add_file
    if key == "ellipsometry":
        return t, t.load_film
    return t, t.load


def expand(urls) -> list[Path]:
    """Dropped local files / folders -> list of files (folders recursively, only known types)."""
    out: list[Path] = []
    for u in urls:
        p = Path(u)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file() and (q.suffix.lower() in _ALL_EXT or re.fullmatch(r"\.\d{3}", q.suffix)):
                    out.append(q)
                if len(out) >= MAX_FILES:
                    break
        elif p.is_file():
            out.append(p)
        if len(out) >= MAX_FILES:
            break
    return out


def _head(path: Path, n=6000) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(n).decode("utf-8", "ignore")
    except OSError:
        return ""


def candidates(path: Path) -> list[str]:
    """Techniques whose tab takes this file, in order of preference."""
    ext = path.suffix.lower()
    if re.fullmatch(r"\.\d{3}", ext):                       # Nanoscope files .000, .001 …
        return ["afm"]
    if ext in _UNIQUE and _UNIQUE[ext]:
        return [_UNIQUE[ext]]
    return [k for k, (_a, _l, exts) in _T.items() if ext in exts]


def sniff(path: Path, cands: list[str]) -> str | None:
    """Pick one of ``cands`` from the file header / name; None if it cannot be decided."""
    head = _head(path)
    low = head.lower()
    name = path.stem.lower()
    ext = path.suffix.lower()
    if ext == ".xrdml":
        if "rsm" in cands and (low.count("<scan ") > 1 or re.search(r'<scan[^>]*scanmode="[^"]*(map|area)', low)):
            return "rsm"
        if "xrr" in cands and (re.search(r"xrr|refl", name) or "reflectivity" in low):
            return "xrr"
        if "rocking" in cands and (re.search(r"rock|omega.?scan|\bxrc\b", name)
                                   or (">omega<" in low and ">omega-2theta<" not in low)):
            return "rocking"
        return "xrd" if "xrd" in cands else None
    if ext in (".xy", ".asc", ".csv", ".txt", ".dat"):
        if "xrr" in cands and re.search(r"xrr|refl", name):
            return "xrr"
        if "rocking" in cands and re.search(r"rock|xrc|omega", name):
            return "rocking"
    if ext in (".dat", ".txt"):
        if "ellipsometry" in cands and re.search(r"^time\[s\]", head, re.M | re.I):
            return "ellipsometry"
        if "[header]" in low:
            if "heatcap" in cands and re.search(r"heat.?capacity|\bhc\b|puck|addenda|thermal", low):
                return "heatcap"
            if "mpms" in cands and re.search(r"mpms|moment|vsm", low):
                return "mpms"
    if ext in (".h5", ".hdf5") and re.search(r"noise|psd|spectr", name) and "noise" in cands:
        return "noise"
    if "noise" in cands and re.search(r"noise", name):
        return "noise"
    if "relaxation" in cands and re.search(r"relax", name):
        return "relaxation"
    if "fsweep" in cands and re.search(r"f.?sweep|f.?scan|freq", name):
        return "fsweep"
    if "afm" in cands and re.search(r"afm|topo", name) and ext != ".csv":
        return "afm"
    return None


class DropFilter(QObject):
    """Event filter for the main window and the tab bars."""

    def __init__(self, window):
        super().__init__(window)
        self.w = window

    # which technique key belongs to a tab widget (None: does not take data files)
    def _key_of(self, tab):
        for k, (attr, _l, _e) in _T.items():
            if self.w.__dict__.get(attr) is tab:             # never builds a tab just to compare
                return k
        mkey = self.w.method_of(tab)                           # a tab that is not built yet
        if mkey:
            from evalprog import registry
            owned = set(registry.BY_KEY[mkey].attr_names)
            return next((k for k, (attr, _l, _e) in _T.items() if attr in owned), None)
        return None

    def _tab_under(self, bar: QTabBar, pos):
        i = bar.tabAt(pos)
        if i < 0:
            return None
        parent = bar.parent()                          # the QTabWidget owning the bar
        return parent.widget(i) if parent is not None and hasattr(parent, "widget") else None

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t not in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop):
            return False
        md = ev.mimeData()
        if not md.hasUrls():
            return False
        if t in (QEvent.DragEnter, QEvent.DragMove):
            ev.acceptProposedAction()
            return True
        target = None
        if isinstance(obj, QTabBar):
            target = self._tab_under(obj, ev.position().toPoint())
            if target is self.w.__dict__.get("xrd_tabs"):  # outer XRD tab: sub-tab visible there
                target = target.currentWidget()
        urls = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
        ev.acceptProposedAction()
        try:
            self.handle(urls, target)
        except Exception as exc:                          # never let a drop crash the program
            from evalprog import errlog
            errlog.log.warning("drop failed", exc_info=True)
            self.w.statusBar().showMessage(f"Drop failed: {exc}", 8000)
        return True

    # ------------------------------------------------------------------
    def handle(self, urls, target=None):
        w = self.w
        files = expand(urls)
        if not files:
            w.statusBar().showMessage("Nothing to load in the dropped items.", 6000)
            return
        pref = self._key_of(target if target is not None else w.current_tab())
        n, last, errs, asked = 0, None, [], {}
        for p in files:
            c = candidates(p)
            if not c:
                errs.append(f"{p.name}: file type {p.suffix or '(none)'} not supported")
                continue
            if pref in c:
                key = pref
            else:
                key = c[0] if len(c) == 1 else (sniff(p, c) or asked.get(p.suffix.lower()) or self._ask(p, c, asked))
            if key is None:
                continue
            try:
                tab, load = _loader(w, key)
                load(str(p))
                n += 1
                last = tab
            except Exception as exc:
                errs.append(f"{p.name}: {exc}")
        if last is not None:
            w.show_tab(last)
        msg = f"{n} file(s) loaded by drag & drop"
        if errs:
            msg += f"; skipped: {'; '.join(errs[:3])}" + (" …" if len(errs) > 3 else "")
        w.statusBar().showMessage(msg, 10000)

    def _ask(self, path, cands, asked):
        labels = [_T[k][1] for k in cands]
        item, ok = QInputDialog.getItem(self.w, "Drag & drop", f"Which tab should take\n{path.name}\n"
                                        "(and all further files of this type in this drop)?",
                                        labels, 0, False)
        if not ok:
            return None
        key = cands[labels.index(item)]
        asked[path.suffix.lower()] = key
        return key


def install(window):
    """Accept drops on the main window and on the tab headers (main tabs and XRD sub-tabs)."""
    window.setAcceptDrops(True)
    f = DropFilter(window)
    window._drop_filter = f
    window.installEventFilter(f)
    xt = window.__dict__.get("xrd_tabs")                    # its bar is added when the XRD tab is built
    for bar in (window.tabs.tabBar(),) + ((xt.tabBar(),) if xt is not None else ()):
        bar.setAcceptDrops(True)
        bar.installEventFilter(f)
