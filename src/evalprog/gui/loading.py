"""One way to bring measurement files into an analysis tab.

Every route into a tab goes through :func:`import_files`: the *Add files …* button, drag & drop,
the start page ('open again'), *Open selected in analysis tab* of the Database tab, sessions and
the batch evaluation. So every method behaves the same after loading:

* all files of one call are added at once (one evaluation, one 'Which sample?' per folder);
* the last added file becomes the highlighted one (plot, evaluation and sample field follow it);
* each file gets its own sample: recognised from the name or asked on the first evaluation;
* the files go into the 'recent files' list of the start page.

``IMPORTERS`` is the only table of which tab takes which file types and database techniques;
dropload.py, session.py, workflow.py and the main window read it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


def _uniq(it):
    return list(dict.fromkeys(str(p) for p in it if p))


def _attr_paths(attr, sub=None):
    def f(t):
        items = getattr(t, attr, []) or []
        return _uniq((x[sub] if isinstance(sub, str) and isinstance(x, dict) else sub(x) if callable(sub) else x)
                     for x in items)
    return f


@dataclass(frozen=True)
class Importer:
    attr: str                       # window attribute of the tab
    label: str                      # shown when a drop has to ask which tab
    exts: frozenset                 # file types it takes
    techniques: tuple = ()          # database techniques opened in this tab
    page: str = ""                  # sidebar page (default: tab title)
    paths: Callable = field(default=lambda t: [], compare=False)   # files loaded in the tab now


IMPORTERS: dict[str, Importer] = {
    "xrd": Importer("xrd", "XRD 2θ-ω", frozenset({".xy", ".txt", ".csv", ".dat", ".xrdml"}), ("XRD",), "XRD",
                    _attr_paths("entries", lambda e: e["scan"].path)),
    "rocking": Importer("rocking", "XRD rocking curve", frozenset({".xrdml", ".xy", ".txt", ".csv", ".dat"}),
                        ("XRC",), "XRD", _attr_paths("entries", lambda e: e["scan"].path)),
    "xrr": Importer("xrr", "XRR", frozenset({".xrdml", ".xy", ".txt", ".dat", ".csv", ".asc"}), ("XRR",), "XRR",
                    _attr_paths("scans", lambda s: s.path)),
    "rsm": Importer("rsm", "RSM", frozenset({".xrdml", ".csv"}), ("RSM",), "RSM", _attr_paths("entries", "path")),
    "afm": Importer("afm", "AFM", frozenset({".spm", ".txt", ".asc", ".dat"}), ("AFM",), "AFM",
                    _attr_paths("images", lambda f: f.path)),
    "ellipsometry": Importer("ellipsometry", "Ellipsometry", frozenset({".txt", ".dat"}), ("Ellipsometry",),
                             "Ellipsometry", lambda t: _uniq([getattr(getattr(t, "film", None), "path", None)])),
    "tem": Importer("tem", "TEM", frozenset({".dm3", ".dm4"}), ("TEM",), "TEM", _attr_paths("files", lambda f: f.path)),
    "ebsd": Importer("ebsd", "EBSD", frozenset({".ang", ".ctf", ".h5oina"}), ("EBSD",), "EBSD",
                     _attr_paths("maps", lambda m: m.path)),
    "rt": Importer("rt", "R(T)", frozenset({".dat", ".txt", ".csv", ".lvm", ".h5"}), ("R(T)",), "R(T)",
                   _attr_paths("datasets", lambda d: d.path)),
    "harmonics": Importer("harmonics", "R(H) / Harmonics", frozenset({".txt", ".dat", ".csv", ".lvm", ".h5"}),
                          ("R(H)", "R(φ)", "R(H) stepwise"), "R(H)", _attr_paths("files")),
    "iv": Importer("iv", "IV characteristics", frozenset({".h5", ".hdf5", ".csv"}), ("IV",), "IV",
                   lambda t: _uniq(getattr(t, "loaded_paths", lambda: [])())),
    "noise": Importer("noise", "Noise", frozenset({".h5", ".hdf5", ".csv"}), ("Noise",), "Noise",
                      _attr_paths("files", lambda f: f.path)),
    "relaxation": Importer("relaxation", "Relaxation", frozenset({".h5", ".hdf5", ".csv", ".dat", ".txt"}),
                           ("Relaxation",), "Relaxation", _attr_paths("files")),
    "fsweep": Importer("fsweep", "f-Sweep", frozenset({".h5", ".hdf5", ".csv", ".dat", ".txt"}), ("f-Scan",),
                       "f-Sweep", _attr_paths("files")),
    "mpms": Importer("mpms", "MPMS", frozenset({".dat"}), ("MPMS",), "MPMS",
                     _attr_paths("datasets", lambda x: x[0].path)),
    "heatcap": Importer("heatcap", "Heat capacity", frozenset({".dat", ".csv", ".txt"}), ("Heat capacity",),
                        "Heat capacity", lambda t: _uniq(e["data"].path for e in getattr(t, "entries", []))),
}

ALL_EXTS = frozenset().union(*(i.exts for i in IMPORTERS.values()))


def key_for_technique(technique: str) -> str | None:
    """Importer key of the tab that opens database rows of ``technique``."""
    return next((k for k, i in IMPORTERS.items() if technique in i.techniques), None)


def key_for_tab(window, tab) -> str | None:
    return next((k for k, i in IMPORTERS.items() if window.__dict__.get(i.attr) is tab), None)


def add_to_tab(tab, paths):
    """Adds ``paths`` to ``tab`` with the tab's own loader (all at once where the tab can)."""
    paths = [str(p) for p in paths]
    if hasattr(tab, "add_files"):
        tab.add_files(paths)
        return
    one = getattr(tab, "add_file", None) or getattr(tab, "load", None) or getattr(tab, "load_film")
    for p in paths:
        one(p)


def import_files(window, key: str, paths, show: bool = True, remember: bool = True) -> list[str]:
    """Loads ``paths`` into the tab ``key`` (see module text). Returns messages for files that
    could not be loaded (missing files; read errors are shown by the tab itself)."""
    imp = IMPORTERS[key]
    tab = getattr(window, imp.attr)
    problems = [f"{Path(p).name}: not found" for p in paths if not Path(str(p)).exists()]
    ok = [str(p) for p in paths if Path(str(p)).exists()]
    already = set(imp.paths(tab))
    new = [p for p in dict.fromkeys(ok) if p not in already]
    if new:
        add_to_tab(tab, new)
    elif ok and hasattr(tab, "db"):
        tab.db.set_source(ok[-1])                 # already loaded: just show its sample
    if remember and new:
        try:
            from .home import add_recent
            add_recent(imp.page, imp.attr, new)
        except Exception:
            pass
    if show:
        if hasattr(window, "show_tab"):
            window.show_tab(tab)
        if imp.page and hasattr(window, "sidebar"):
            try:
                window.sidebar.select(imp.page)
            except Exception:
                pass
    return problems
