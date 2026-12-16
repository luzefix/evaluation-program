"""Main window."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QIcon
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QInputDialog, QMainWindow, QMessageBox,
                               QTabWidget, QVBoxLayout, QWidget)

from evalprog import __version__, materials

from evalprog.db import elab

from .afm_tab import AFMTab
from .crystal_growth_tab import CrystalGrowthTab
from .db_tab import DatabaseTab, start_sync
from .db_widgets import current_db
from .ellipsometry_tab import EllipsometryTab
from .placeholder import PLANNED, PlaceholderTab
from .harmonics_tab import HarmonicsTab
from .heatcap_tab import HeatCapacityTab
from .mpms_tab import MPMSTab
from .noise_tab import NoiseTab
from .fsweep_tab import FreqSweepTab
from .phase_tab import PhaseDiagramTab
from .plan_tab import PlanTab
from .relaxation_tab import RelaxationTab
from .resources_tab import ResourcesTab
from .todo_tab import TodoTab
from .rsm_tab import RSMTab
from .rocking_tab import RockingTab
from .rt_tab import RTTab
from .ebsd_tab import EBSDTab
from .tem_tab import TEMTab
from .xrr_tab import XRRTab
from . import help as page_help
from . import session
from . import setup_dialog
from . import workflow
from . import theme
from .common import PlotFontsDialog, load_plot_fonts
from .home import HomePage, add_recent
from .sidebar import LOGO, PageHeader, Sidebar
from .widgets import OPENED_HOOKS
from .widgets import settings
from .xrd_tab import XRDTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        load_plot_fonts()
        self.setWindowTitle(f"Evaluation Program {__version__}")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")     # styled by gui/theme.py
        self.tabs.setDocumentMode(True)
        self.xrd = XRDTab()
        self.rsm = RSMTab()
        self.rt = RTTab()
        self.rocking = RockingTab()
        # XRD tab: 2theta-omega scans and rocking curves as sub-tabs
        self.xrd_tabs = QTabWidget()
        self.xrd_tabs.addTab(self.xrd, "2θ-ω scan")
        self.xrd_tabs.addTab(self.rocking, "Rocking curve")
        self.tabs.addTab(self.xrd_tabs, "XRD")
        self.xrr = XRRTab()
        self.tabs.addTab(self.xrr, "XRR")
        self.tabs.addTab(self.rsm, "RSM")
        self.tabs.addTab(self.rt, "R(T)")
        self.harmonics = HarmonicsTab()
        self.tabs.addTab(self.harmonics, "R(H) / Harmonics")
        self.noise = NoiseTab()
        self.tabs.addTab(self.noise, "Noise")
        self.relaxation = RelaxationTab()
        self.tabs.addTab(self.relaxation, "Relaxation")
        self.fsweep = FreqSweepTab()
        self.tabs.addTab(self.fsweep, "f-Sweep")
        self.afm = AFMTab()
        self.tabs.addTab(self.afm, "AFM")
        self.mpms = MPMSTab()
        self.tabs.addTab(self.mpms, "MPMS")
        self.heatcap = HeatCapacityTab()
        self.tabs.addTab(self.heatcap, "Heat capacity")
        self.phase = PhaseDiagramTab()
        self.tabs.addTab(self.phase, "Phase diagram")
        self.ellipsometry = EllipsometryTab()
        self.tabs.addTab(self.ellipsometry, "Ellipsometry")
        self.tem = TEMTab()
        self.tabs.addTab(self.tem, "TEM")
        self.ebsd = EBSDTab()
        self.tabs.addTab(self.ebsd, "EBSD")
        self.database = DatabaseTab()
        self.database.open_in_tab = self.open_measurements
        self.tabs.addTab(self.database, "Database")
        self.plan = PlanTab()
        self.plan.open_files = self.open_plan_files
        self.tabs.addTab(self.plan, "Planer")
        self.resources = ResourcesTab()
        self.tabs.addTab(self.resources, "Resources")
        self.crystal = CrystalGrowthTab()
        self.tabs.addTab(self.crystal, "Crystal growth")
        self.todos = TodoTab()
        self.tabs.addTab(self.todos, "To-dos")
        self.todos.start_reminders()            # booking reminders (elabFTW scheduler)
        for title, text in PLANNED:
            self.tabs.addTab(PlaceholderTab(title, text), title)
        self.home = HomePage(go=lambda name: self.sidebar.select(name), reopen=self.reopen_recent,
                             open_rows=self.open_measurements, db=current_db)
        self.tabs.insertTab(0, self.home, "Start")
        OPENED_HOOKS.append(self._remember_files)
        self.setCentralWidget(self._frame())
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
                if isinstance(v, QWidget) and (self.tabs.indexOf(v) >= 0 or self.xrd_tabs.indexOf(v) >= 0)}
        while w is not None and id(w) not in tabs:
            w = w.parentWidget()
        if w is None:
            return None, None
        if w is self.harmonics:
            page = self.sidebar.current_name()
            page = page if page in ("R(H)", "Higher harmonics") else "R(H)"
        elif self.xrd_tabs.indexOf(w) >= 0:
            page = "XRD"
        else:
            page = self.tabs.tabText(self.tabs.indexOf(w))
        return tabs[id(w)], page

    def _remember_files(self, parent, paths, title):
        if any(title.startswith(t) for t in self._NOT_RECENT):
            return
        key, page = self._analysis_widget(parent)
        if key and any(hasattr(getattr(self, key), m) for m in ("add_files", "add_file", "load")):
            add_recent(page, key, paths)

    def reopen_recent(self, entry: dict):
        tab = getattr(self, entry.get("widget", ""), None)
        if tab is None or not Path(entry["path"]).exists():
            return
        try:
            if hasattr(tab, "add_files"):
                tab.add_files([entry["path"]])
            elif hasattr(tab, "add_file"):
                tab.add_file(entry["path"])
            else:
                tab.load(entry["path"])
        except Exception as exc:
            QMessageBox.warning(self, "Open again", f"Could not open {entry['path']}:\n{exc}")
            return
        self.show_tab(tab)
        self.sidebar.select(entry.get("page", ""))

    def open_measurements(self, rows):
        """Load the raw files of database rows into their analysis tabs."""
        by_tech = {}
        for r in rows:
            by_tech.setdefault(r["technique"], []).append(r)
        last = None
        for tech, rs in by_tech.items():
            paths = list(dict.fromkeys(r["raw_path"] for r in rs))
            sample = rs[-1]["sample"]
            if tech == "XRD":
                for p in paths:
                    self.xrd.load(p)
                tab = self.xrd
            elif tech == "XRC":
                self.rocking.add_files(paths)
                tab = self.rocking
            elif tech == "XRR":
                self.xrr.add_files(paths)
                tab = self.xrr
            elif tech == "RSM":
                for p in paths:
                    self.rsm.load(p)
                tab = self.rsm
            elif tech == "AFM":
                for p in paths:
                    self.afm.load(p)
                tab = self.afm
            elif tech == "TEM":
                for p in paths:
                    self.tem.load(p)
                tab = self.tem
            elif tech == "EBSD":
                for p in paths:
                    self.ebsd.load(p)
                tab = self.ebsd
            elif tech == "MPMS":
                for p in paths:
                    self.mpms.load(p)
                tab = self.mpms
            elif tech == "Heat capacity":
                for p in paths:
                    self.heatcap.load(p)
                tab = self.heatcap
            elif tech == "Noise":
                for p in paths:
                    self.noise.add_file(p)
                tab = self.noise
            elif tech in ("Relaxation", "f-Scan"):
                tab = self.relaxation if tech == "Relaxation" else self.fsweep
                tab.add_files(paths)
            elif tech in ("R(H)", "R(φ)"):
                self.harmonics.add_files(paths)
                tab = self.harmonics
                tab.on_run()
            elif tech == "R(T)":
                loaded = {str(d.path) for d in self.rt.datasets}
                for p in paths:
                    if str(p) not in loaded:
                        self.rt.add_file(p)
                tab = self.rt
            else:
                continue
            tab.db.ed_sample.setText(sample)
            tab.db._on_name()
            last = tab
        if last is not None:
            self.show_tab(last)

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
        if tab is self.harmonics:
            sweeps = [r for r in tab._sorted_sweeps() if r.T_K is not None]
            out["kind"] = "R(H)"
            if sweeps:
                temps = sorted({round(float(r.T_K), 1) for r in sweeps})
                out["temperature"] = ", ".join(f"{t:g}" for t in temps)
                out["field"] = "9 -> -9 -> 9"
        elif tab is self.rt and tab.datasets:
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
        elif tab is self.noise:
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
        if self.xrd_tabs.indexOf(tab) >= 0:
            self.xrd_tabs.setCurrentWidget(tab)
            tab = self.xrd_tabs
        self.tabs.setCurrentWidget(tab)

    def current_tab(self):
        """The visible analysis tab (resolves the XRD sub-tabs)."""
        w = self.tabs.currentWidget()
        return w.currentWidget() if w is self.xrd_tabs else w

    def auto_sync(self):
        try:
            cfg = elab.load_config()
            db = current_db()
            if db.readonly or not (elab.is_configured(cfg) and cfg.get("auto_sync", True) and elab.due(db)):
                return
        except Exception:
            return
        self.statusBar().showMessage("elabFTW: checking for new entries …")
        start_sync(self, on_done=lambda msg, ok: self.statusBar().showMessage(msg, 0 if not ok else 30000))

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
    theme.apply(app, theme.saved_mode())
    from .db_location import first_start_check
    first_start_check()                       # shared (chair drive) or local database? asked once
    w = MainWindow()
    w.show()
    if setup_dialog.needed():
        QTimer.singleShot(0, lambda: setup_dialog.run_setup(w))
    from . import stallwatch
    w._stallwatch = stallwatch.install(w)     # ~/.evaluation_program/perf.log
    if os.environ.get("EVALPROG_SMOKE"):
        return 0
    return app.exec()
