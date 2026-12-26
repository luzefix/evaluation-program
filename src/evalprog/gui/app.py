"""Main window."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QIcon
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QInputDialog, QMainWindow, QMessageBox,
                               QTabWidget, QVBoxLayout, QWidget)

from evalprog import __version__, i18n, materials, profile, registry

from evalprog.db import elab

from .db_widgets import _fkey, current_db, raw_to_open
from . import help as page_help
from . import session
from . import setup_dialog
from . import workspace_dialog
from . import workflow
from . import theme
from .common import PlotFontsDialog, load_plot_fonts
from .home import HomePage, add_recent
from .sidebar import LOGO, PageHeader, Sidebar
from .widgets import OPENED_HOOKS
from .widgets import settings


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        load_plot_fonts()
        self.setWindowTitle(f"Evaluation Program {__version__}")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")     # styled by gui/theme.py
        self.tabs.setDocumentMode(True)
        # methods (tabs) come from evalprog.registry; a tab is created when it is first shown
        self._attr_owner = registry.attr_owner()
        self._widgets = {}          # method key -> placeholder or real tab widget
        self._placeholders = {}     # placeholder widget -> method key
        self._shown = set()         # keys that have a tab in self.tabs
        self._built = set()
        self._building = set()
        self.tabs.currentChanged.connect(self._ensure_index)
        self.tabs.ensure_hook = self._ensure_index
        self.home = HomePage(go=lambda name: self.sidebar.select(name), reopen=self.reopen_recent,
                             open_rows=self.open_measurements, db=current_db)
        self.tabs.insertTab(0, self.home, "Start")
        self.profile = profile.current()
        for key in self.profile.visible():
            self.show_method(key, update=False)
        OPENED_HOOKS.append(self._remember_files)
        self.setCentralWidget(self._frame())
        self.home.rebuild_tiles(self.page_names())
        self._menus()
        session.install(self)
        workflow.install(self)
        s = settings()
        geo = s.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1500, 950)
        self.tabs.setCurrentIndex(0)          # always open on the start page
        if self.windowIcon().isNull() and LOGO.exists():
            self.setWindowIcon(QIcon(str(LOGO)))
        # elabFTW: check on start and then every hour whether the daily sync is due
        self._sync_thread = None
        self.sync_timer = QTimer(self)
        self.sync_timer.setInterval(3600 * 1000)
        self.sync_timer.timeout.connect(self.auto_sync)
        if not os.environ.get("EVALPROG_SMOKE") and not os.environ.get("EVALPROG_NO_SYNC"):
            QTimer.singleShot(5000, self.auto_sync)
            self.sync_timer.start()
            # elabFTW resources (chemicals for the precursor dialog): refresh the cache once per start
            from evalprog.db import precursors
            QTimer.singleShot(8000, lambda: precursors.refresh_in_background())
        # shared database: notice changes by others, drive lost / back, local copy, daily backup
        from .db_widgets import SharedWatch
        self.shared_watch = SharedWatch(lambda msg: self.statusBar().showMessage(msg, 60000))
        if not os.environ.get("EVALPROG_SMOKE"):
            self.shared_watch.start()

    # -------------------------------------------------------------- methods (lazy tabs)
    def __getattr__(self, name):
        """window.<attr> of a registered method creates (and shows) its tab on first use."""
        d = self.__dict__
        if name.startswith("_") or "_attr_owner" not in d or name not in d["_attr_owner"]:
            raise AttributeError(name)
        key = d["_attr_owner"][name]
        if key in d["_building"]:
            raise AttributeError(name)
        self.ensure_method(key)
        if name not in self.__dict__:
            raise AttributeError(name)
        return self.__dict__[name]

    def is_built(self, key: str) -> bool:
        return key in self._built

    def peek(self, attr: str):
        """The tab widget behind a window attribute if it exists already, else None (never builds)."""
        return self.__dict__.get(attr)

    def method_of(self, widget):
        """Key of the method whose tab ``widget`` is (also an unbuilt placeholder), else None."""
        if widget in self._placeholders:
            return self._placeholders[widget]
        return next((k for k, w in self._widgets.items() if w is widget), None)

    def _tab_position(self, key: str) -> int:
        n = 1                                              # the Start page
        for m in registry.METHODS:
            if m.key == key:
                return n
            if m.key in self._shown:
                n += 1
        return n

    def show_method(self, key: str, update: bool = True):
        """Put the tab of a method into the window (an empty placeholder until it is first shown)."""
        if key in self._shown or key not in registry.BY_KEY:
            return
        m = registry.BY_KEY[key]
        w = self._widgets.get(key)
        if w is None:
            w = QWidget()
            self._widgets[key] = w
            self._placeholders[w] = key
        self._shown.add(key)
        self.tabs.blockSignals(True)
        cur = self.tabs.currentWidget()
        self.tabs.insertTab(self._tab_position(key), w, m.title)
        if cur is not None:
            self.tabs.setCurrentWidget(cur)
        self.tabs.blockSignals(False)
        if update:
            self._tabs_changed()

    def hide_method(self, key: str, update: bool = True):
        """Take the tab out of the window; a tab that was built keeps its data for later."""
        if key not in self._shown:
            return
        self._shown.discard(key)
        w = self._widgets.get(key)
        i = self.tabs.indexOf(w) if w is not None else -1
        if i >= 0:
            self.tabs.blockSignals(True)
            self.tabs.removeTab(i)
            self.tabs.blockSignals(False)
        if update:
            self._tabs_changed()

    def ensure_method(self, key: str):
        """Create the tab of a method (import its module) and show it."""
        if key in self._built or key in self._building:
            return
        m = registry.BY_KEY[key]
        self._building.add(key)
        try:
            builder = getattr(self, "_build_" + key, None)
            if builder is not None:
                widget = builder(m)
            else:
                import importlib
                widget = getattr(importlib.import_module(f"evalprog.gui.{m.module}"), m.cls)()
                setattr(self, key, widget)
            self._built.add(key)
        finally:
            self._building.discard(key)
        old = self._widgets.get(key)
        self._widgets[key] = widget
        if old is not None and old in self._placeholders:      # swap the placeholder for the real tab
            del self._placeholders[old]
            i = self.tabs.indexOf(old)
            if i >= 0:
                cur = self.tabs.currentIndex()
                self.tabs.blockSignals(True)
                self.tabs.removeTab(i)
                self.tabs.insertTab(i, widget, m.title)
                self.tabs.setCurrentIndex(cur)
                self.tabs.blockSignals(False)
            old.deleteLater()
        if key not in self._shown:
            self.show_method(key)               # a method outside the workspace that is needed now
            return
        self._tabs_changed()

    def _ensure_index(self, i: int = -1):
        w = self.tabs.widget(i if i >= 0 else self.tabs.currentIndex())
        key = self._placeholders.get(w)
        if key:
            self.ensure_method(key)

    def _tabs_changed(self):
        if hasattr(self, "sidebar"):
            self.sidebar.rebuild()
            self.home.rebuild_tiles(self.page_names())

    def page_names(self) -> list:
        """Sidebar pages of the methods that have a tab, in registry order."""
        return [p for m in registry.METHODS if m.key in self._shown for p in m.page_names]

    def apply_profile(self, p):
        """Show the methods of a profile (new ones are added, removed ones taken out)."""
        self.profile = p
        keep = set(p.visible())
        for m in registry.METHODS:
            if m.key in keep:
                self.show_method(m.key, update=False)
            elif m.key in self._shown:
                self.hide_method(m.key, update=False)
        self._tabs_changed()
        self.statusBar().showMessage("Workspace applied.", 5000)

    # builders of tabs that need wiring (all others: registry module/class)
    def _build_xrd(self, m):
        from .rocking_tab import RockingTab
        from .xrd_tab import XRDTab
        self.xrd, self.rocking = XRDTab(), RockingTab()
        # XRD tab: 2theta-omega scans and rocking curves as sub-tabs
        self.xrd_tabs = QTabWidget()
        self.xrd_tabs.addTab(self.xrd, "2θ-ω scan")
        self.xrd_tabs.addTab(self.rocking, "Rocking curve")
        f = getattr(self, "_drop_filter", None)
        if f is not None:
            self.xrd_tabs.tabBar().setAcceptDrops(True)
            self.xrd_tabs.tabBar().installEventFilter(f)
        return self.xrd_tabs

    def _build_database(self, m):
        from .db_tab import DatabaseTab
        self.database = DatabaseTab()
        self.database.open_in_tab = self.open_measurements
        return self.database

    def _build_plan(self, m):
        from .plan_tab import PlanTab
        self.plan = PlanTab()
        self.plan.open_files = self.open_plan_files
        return self.plan

    def _build_todos(self, m):
        from .todo_tab import TodoTab
        self.todos = TodoTab()
        self.todos.start_reminders()            # booking reminders (elabFTW scheduler)
        return self.todos

    def _frame(self):
        """Sidebar | (page header over the tabs). The tab bar of self.tabs is hidden by the sidebar."""
        self.sidebar = Sidebar(self.tabs, __version__)
        self.header = PageHeader(self.tabs)
        self.sidebar.page_changed.connect(self.header.update_page)
        self.header.update_page(self.sidebar.current_name())
        theme.listeners.append(self._restyle)
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.header)
        v.addWidget(self.tabs, 1)
        frame = QWidget()
        h = QHBoxLayout(frame)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self.sidebar)
        h.addWidget(right, 1)
        self.sidebar.set_folded(settings().value("sidebar_folded", "false") in (True, "true"))
        self.sidebar.folded.connect(lambda f: settings().setValue("sidebar_folded", bool(f)))
        return frame

    def _restyle(self):
        self.sidebar.restyle()
        self.header.update_page()
        self.home.restyle()

    # -------------------------------------------------------------- start page: recent files
    _NOT_RECENT = ("Reference measurement", "Import R(T) table")   # helper files, not measurements

    def _analysis_widget(self, w):
        """The analysis tab a widget belongs to (attribute name on the window) and its page name."""
        tabs = {id(v): k for k, v in vars(self).items()
                if isinstance(v, QWidget) and (self.tabs.indexOf(v) >= 0 or self._in_xrd(v))}
        while w is not None and id(w) not in tabs:
            w = w.parentWidget()
        if w is None:
            return None, None
        if w is self.peek("harmonics"):
            page = self.sidebar.current_name()
            page = page if page in ("R(H)", "Induction", "Higher harmonics") else "R(H)"
        elif self._in_xrd(w):
            page = "XRD"
        else:
            page = self.tabs.tabText(self.tabs.indexOf(w))
        return tabs[id(w)], page

    def _in_xrd(self, w) -> bool:
        xt = self.peek("xrd_tabs")
        return xt is not None and xt.indexOf(w) >= 0

    def _remember_files(self, parent, paths, title):
        if any(title.startswith(t) for t in self._NOT_RECENT):
            return
        key, page = self._analysis_widget(parent)
        if key and any(hasattr(getattr(self, key), m) for m in ("add_files", "add_file", "load")):
            add_recent(page, key, paths)

    def reopen_recent(self, entry: dict):
        from .loading import IMPORTERS, import_files
        key = next((k for k, i in IMPORTERS.items() if i.attr == entry.get("widget")), None)
        if key is None:
            return
        if not Path(entry["path"]).exists():
            QMessageBox.warning(self, "Open again", f"Raw file(s) not found:\n{entry['path']}")
            return
        try:
            import_files(self, key, [entry["path"]])
        except Exception as exc:
            QMessageBox.warning(self, "Open again", f"Could not open {entry['path']}:\n{exc}")
            return
        self.sidebar.select(entry.get("page", ""))

    def open_measurements(self, rows):
        """Load the raw files of database rows into their analysis tabs."""
        from .loading import IMPORTERS, import_files, key_for_technique
        from evalprog.core.harmonics import real_path            # '<file>_DEV…_xx.h5' → '<file>.h5'
        by_tech, missing, copies = {}, [], []
        for r in rows:
            found = raw_to_open(r)
            if found:
                if not real_path(r["raw_path"]).exists():
                    copies.append(found)
                # "open": the file that is loaded (the chair-drive copy if the original is gone)
                by_tech.setdefault(r["technique"], []).append(dict(r, open=found))
            else:
                missing.append(str(r.get("raw_path") or f"{r['sample']} {r['technique']}: no raw file stored"))
        if missing:
            QMessageBox.warning(self, "Open measurement",
                                "Raw file(s) not found:\n" + "\n".join(dict.fromkeys(missing)))
        last = None
        for tech, rs in by_tech.items():
            key = key_for_technique(tech)
            if key is None:
                continue
            paths = list(dict.fromkeys(r["open"] for r in rs))
            tab = getattr(self, IMPORTERS[key].attr)
            # each file keeps the sample it was saved under (no 'Which sample?' on opening)
            for r in rs:
                tab.db.set_file_sample(r["raw_path"], r["sample"], r.get("label"))
                if not real_path(r["raw_path"]).exists():
                    tab.db.set_file_sample(r["open"], r["sample"], r.get("label"))
            for p in paths:
                tab.db._file_samples.setdefault(_fkey(p), rs[-1]["sample"])
            if key == "rt":                  # lock-in setup stored with the entry: no dialog
                for r in sorted((r for r in rs if r.get("id") is not None), key=lambda r: int(r["id"])):
                    try:
                        stored = (current_db().measurement(int(r["id"])).get("settings") or {}).get("_zi_setup")
                    except KeyError:
                        continue
                    if stored:
                        tab.use_setup(r["open"], stored)
            import_files(self, key, paths, show=False)
            tab.db.set_source(paths[-1])
            self._restore_controls(tab, rs)
            if key == "rt":                  # a file may hold several samples: the curve(s) of the rows
                tab.show_curves([(r["open"], r.get("label")) for r in rs])
            if tech in ("R(H)", "R(φ)"):
                tab.on_run(write=False)      # evaluated with the restored settings, only to look at
                # stored Hall fits (THE residual) again; the results carry the path that was loaded
                tab.restore_saved([r if real_path(r["raw_path"]).exists() else {**r, "raw_path": r["open"]}
                                   for r in rs])
            last = tab
        if last is not None:
            self.show_tab(last)
        if copies:
            self.statusBar().showMessage("Raw file not found: opened the copy on the chair drive "
                                         f"({copies[-1]}).", 30000)

    def _restore_controls(self, tab, rows):
        """Settings of the tab as they were when the (last) row was saved: the evaluation opens
        exactly as stored. Older entries without stored controls keep the current settings."""
        from .db_widgets import apply_controls
        mid = next((r.get("id") for r in reversed(rows) if r.get("id") is not None), None)
        if mid is None:
            return
        try:
            m = current_db().measurement(int(mid))
        except Exception:
            return
        ctl = (m.get("settings") or {}).get("_controls")
        when = str(m.get("saved_at") or "")[:16].replace("T", " ")
        if not ctl:
            self.statusBar().showMessage(f"Opened with the current settings (the entry of {when} has no stored "
                                         "settings: saved by an older version).", 15000)
            return
        bad = apply_controls(tab, ctl)
        self._restore_thickness(tab, rows)
        self.statusBar().showMessage(f"Opened with the settings saved on {when}"
                                     + (f" ({len(bad)} could not be set)" if bad else "") + ".", 15000)

    def _restore_thickness(self, tab, rows):
        """Every opened entry with the thickness it was evaluated with, for its own sample. If the sample
        has another one now, that is shown and the warning of the entry stays."""
        from evalprog.db import thickness as th
        if not hasattr(tab, "thick"):
            return
        for r in rows:
            try:
                st = current_db().measurement(int(r["id"])).get("settings") or {}
            except (KeyError, TypeError, ValueError):
                continue
            if st.get("geometry") == "as in the file":         # ρ was in the file, the field was not used
                continue
            src = str(st.get("thickness_source") or "")
            tab.thick.use(r["sample"], th.used_nm(st), src if src.startswith(th.OWN) else "of the saved entry")

    def open_plan_files(self, paths, which, sample=""):
        """Data files of a plan task (Planer tab) into their analysis tab."""
        paths = [str(p) for p in paths]
        if which == "R(H)":
            tab = self.harmonics
            tab.add_files(paths)
        elif which == "R(T)":
            tab = self.rt
            loaded = {str(d.path) for d in tab.datasets}
            for p in paths:
                if p not in loaded:
                    tab.add_file(p)
        elif which == "Noise":
            tab = self.noise
            for p in paths:
                tab.add_file(p)
        else:
            return
        if sample and hasattr(tab, "db"):
            tab.db.ed_sample.setText(sample)
            tab.db._on_name()
        self.show_tab(tab)

    def followup_values(self, tab) -> dict:
        """Messart, temperature and field of the current analysis for a follow-up task."""
        import numpy as np
        out = {}
        if tab is self.peek("harmonics"):
            sweeps = [r for r in tab._sorted_sweeps() if r.T_K is not None]
            out["kind"] = "R(H)"
            if sweeps:
                temps = sorted({round(float(r.T_K), 1) for r in sweeps})
                out["temperature"] = ", ".join(f"{t:g}" for t in temps)
                out["field"] = "9 -> -9 -> 9"
        elif tab is self.peek("rt") and tab.datasets:
            d = tab.datasets[-1]
            out["kind"] = "R(T)"
            T = np.asarray(d.temperature, float)
            T = T[np.isfinite(T)]
            if T.size:
                out["temperature"] = f"{T.max():.0f} -> {T.min():.3g}"
            if getattr(d, "field_oe", None) is not None:
                H = np.asarray(d.field_oe, float)
                H = H[np.isfinite(H)]
                if H.size:
                    out["field"] = f"{np.median(H) / 1e4:.3g}"
        elif tab is self.peek("noise"):
            out["kind"] = "Rauschen"
        return out

    def plan_followup(self):
        """'Plan follow-up measurement' from the current analysis: new task in the Planer tab
        (Quelle = Auswerteprogramm), sample and temperature/field taken from the analysis."""
        tab = self.current_tab()
        sample = tab.db.ed_sample.text().strip() if hasattr(tab, "db") else ""
        if not sample:
            sample, ok = QInputDialog.getText(self, "Plan follow-up measurement", "Sample:")
            if not ok or not sample.strip():
                return
        try:
            values = self.followup_values(tab)
        except Exception:
            values = {}
        self.tabs.setCurrentWidget(self.plan)
        self.plan.plan_followup(sample.strip(), **values)

    def show_tab(self, tab):
        """Bring an analysis tab to the front (also the sub-tabs of the XRD tab)."""
        if self._in_xrd(tab):
            self.xrd_tabs.setCurrentWidget(tab)
            tab = self.xrd_tabs
        self.tabs.setCurrentWidget(tab)

    def current_tab(self):
        """The visible analysis tab (resolves the XRD sub-tabs)."""
        w = self.tabs.currentWidget()
        return w.currentWidget() if w is self.peek("xrd_tabs") else w

    def auto_sync(self):
        try:
            cfg = elab.load_config()
            db = current_db()
            if db.readonly or not (elab.is_configured(cfg) and cfg.get("auto_sync", True) and elab.due(db)):
                return
        except Exception:
            return
        from .db_tab import start_sync
        self.statusBar().showMessage("elabFTW: checking for new entries …")
        start_sync(self, on_done=lambda msg, ok: self.statusBar().showMessage(msg, 0 if not ok else 30000))

    def set_language(self, lang: str):
        i18n.set_saved_language(lang)
        if lang != i18n.language():
            QMessageBox.information(self, "Language / Sprache", "Restart the program to apply the language.")

    def _menus(self):
        m = self.menuBar().addMenu("&File")
        a = QAction("Setup (database, archive folder) …", self)
        a.triggered.connect(lambda: setup_dialog.run_setup(self))
        m.addAction(a)
        m.addSeparator()
        quit_ = QAction("Quit", self)
        quit_.setShortcut("Ctrl+Q")
        quit_.triggered.connect(self.close)
        m.addAction(quit_)
        m = self.menuBar().addMenu("&View")
        a = QAction("Plot font sizes …", self)
        a.triggered.connect(lambda: PlotFontsDialog.open_dialog(self))
        m.addAction(a)
        tm = m.addMenu("Theme")
        group = QActionGroup(self)
        for key, name in (("light", "Light"), ("dark", "Dark"), ("system", "Like Windows")):
            a = QAction(name, self, checkable=True)
            a.setChecked(theme.mode() == key)
            a.triggered.connect(lambda _=False, k=key: theme.set_mode(k))
            group.addAction(a)
            tm.addAction(a)
        lm = m.addMenu("Language / Sprache")
        group = QActionGroup(self)
        for key, name in i18n.LANGUAGES.items():
            a = QAction(name, self, checkable=True)
            a.setChecked(i18n.saved_language() == key)
            a.triggered.connect(lambda _=False, k=key: self.set_language(k))
            group.addAction(a)
            lm.addAction(a)
        self._method_menu = self.menuBar().addMenu("M&ethods")
        self._method_menu.aboutToShow.connect(self._fill_method_menu)
        m = self.menuBar().addMenu("&Settings")
        a = QAction("Workspace and methods …", self)
        a.triggered.connect(lambda: workspace_dialog.run_workspace(self))
        m.addAction(a)
        m = self.menuBar().addMenu("&Plan")
        a = QAction("Plan follow-up measurement …", self)
        a.setShortcut("Ctrl+Shift+P")
        a.triggered.connect(self.plan_followup)
        m.addAction(a)
        m = self.menuBar().addMenu("&Materials")
        a = QAction("Open user materials folder", self)
        a.triggered.connect(self.open_materials)
        m.addAction(a)
        a = QAction("Reload materials", self)
        a.triggered.connect(materials.reload)
        m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        a = QAction("Help for this page", self)
        a.setShortcut("F1")
        a.setShortcutVisibleInContextMenu(True)
        a.triggered.connect(lambda: page_help.show_help(self))
        m.addAction(a)
        a = QAction("Open performance log (freezes)", self)
        a.setToolTip("Every freeze of the window > 0.25 s with the code that caused it")
        a.triggered.connect(self.open_perf_log)
        m.addAction(a)
        a = QAction("Open error log", self)
        a.setToolTip("Files that could not be read and calculations that failed, with details")
        a.triggered.connect(self.open_error_log)
        m.addAction(a)
        a = QAction("Check for updates …", self)
        a.triggered.connect(lambda: setup_dialog.check_updates(self))
        m.addAction(a)
        a = QAction("About", self)
        a.triggered.connect(lambda: QMessageBox.about(
            self, "Evaluation Program",
            f"Evaluation Program {__version__}<br>Thin-film XRD, RSM, transport and AFM analysis."))
        m.addAction(a)

    def _fill_method_menu(self):
        """All methods; those outside the workspace are opened (and imported) on demand."""
        menu = self._method_menu
        menu.clear()
        mine = set(self.profile.visible())
        for title, items in (("Methods in your workspace", [m for m in registry.METHODS if m.key in mine]),
                             ("Other methods", [m for m in registry.METHODS if m.key not in mine])):
            if not items:
                continue
            sub = menu.addMenu(title) if title.startswith("Other") else menu
            if sub is menu:
                menu.addSection(title)
            for m in items:
                a = QAction(f"{m.title}   ({m.group})", self, checkable=True)
                a.setChecked(m.key in self._shown)
                a.triggered.connect(lambda _=False, k=m.key: self.open_method(k))
                sub.addAction(a)
        menu.addSeparator()
        a = QAction("Workspace and methods …", self)
        a.triggered.connect(lambda: workspace_dialog.run_workspace(self))
        menu.addAction(a)

    def open_method(self, key: str):
        """Show a method (also one outside the workspace) and go to its page."""
        self.show_method(key)
        self.ensure_method(key)
        self.sidebar.select(registry.BY_KEY[key].page_names[0])

    def open_perf_log(self):
        from .stallwatch import PERF_LOG
        if not PERF_LOG.exists():
            QMessageBox.information(self, "Performance log", f"No freeze logged yet.\n{PERF_LOG}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(PERF_LOG)))

    def open_error_log(self):
        from evalprog.errlog import LOG_FILE
        if not LOG_FILE.exists():
            QMessageBox.information(self, "Error log", f"No error logged yet.\n{LOG_FILE}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_FILE)))

    def open_materials(self):
        materials.USER_DIR.mkdir(parents=True, exist_ok=True)
        for name in ("substrates.json", "films.json"):
            f = materials.USER_DIR / name
            if not f.exists():
                f.write_text('{\n  "_comment": "Entries here override or extend the built-in table '
                             f'({name}). Copy an entry from the built-in file as a template."\n}}\n',
                             encoding="utf-8")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(materials.USER_DIR)))

    def closeEvent(self, ev):
        s = settings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("tab", self.tabs.currentIndex())
        self.shared_watch.stop()
        super().closeEvent(ev)


CRASH_LOG = Path.home() / ".evaluation_program" / "crash.log"


def install_crash_log():
    """Crash log: Python exceptions (also in threads) and hard crashes (access violation in
    Qt / matplotlib / h5py: stack of all threads) go to ~/.evaluation_program/crash.log."""
    import datetime
    import faulthandler
    import threading
    import traceback
    try:
        CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
        if CRASH_LOG.exists() and CRASH_LOG.stat().st_size > 2_000_000:
            CRASH_LOG.replace(CRASH_LOG.with_suffix(".log.old"))
        fh = open(CRASH_LOG, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None
    fh.write(f"\n===== start {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (Evaluation Program {__version__}) =====\n")
    faulthandler.enable(file=fh, all_threads=True)

    def log_exc(kind, etype, value, tb):
        fh.write(f"\n--- {kind} {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ---\n")
        fh.write("".join(traceback.format_exception(etype, value, tb)))
        fh.flush()

    old_hook = sys.excepthook

    def hook(etype, value, tb):
        log_exc("uncaught exception", etype, value, tb)
        old_hook(etype, value, tb)

    sys.excepthook = hook
    threading.excepthook = lambda a: log_exc(f"exception in thread {a.thread.name if a.thread else '?'}",
                                             a.exc_type, a.exc_value, a.exc_traceback)
    return fh


def run(argv=None) -> int:
    _crash_fh = install_crash_log()      # keep the file object alive
    from evalprog import errlog
    errlog.install()                     # ~/.evaluation_program/evalprog.log
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Evaluation Program")
    app.setOrganizationName("EvaluationProgram")
    i18n.install(i18n.saved_language())       # before any widget is built
    theme.apply(app, theme.saved_mode())
    from .db_location import first_start_check
    first_start_check()                       # shared (chair drive) or local database? asked once
    w = MainWindow()
    w.show()
    if workspace_dialog.needed():
        QTimer.singleShot(0, lambda: workspace_dialog.run_workspace(w, first=True))
    if setup_dialog.needed():
        QTimer.singleShot(0, lambda: setup_dialog.run_setup(w))
    from . import stallwatch
    w._stallwatch = stallwatch.install(w)     # ~/.evaluation_program/perf.log
    if os.environ.get("EVALPROG_SMOKE"):
        return 0
    code = app.exec()
    from evalprog.core.export import wait_exports
    from .common import finish_jobs
    done = finish_jobs()
    wait_exports()
    if not done:                 # a long fit is still running: nothing of it is needed any more
        os._exit(code)
    return code
