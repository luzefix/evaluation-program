"""Main window."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QTabWidget

from evalprog import __version__, materials

from evalprog.db import elab

from .afm_tab import AFMTab
from .db_tab import DatabaseTab, start_sync
from .db_widgets import current_db
from .placeholder import PLANNED, PlaceholderTab
from .harmonics_tab import HarmonicsTab
from .mpms_tab import MPMSTab
from .noise_tab import NoiseTab
from .fsweep_tab import FreqSweepTab
from .relaxation_tab import RelaxationTab
from .rsm_tab import RSMTab
from .rocking_tab import RockingTab
from .rt_tab import RTTab
from . import session
from .widgets import settings
from .xrd_tab import XRDTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Evaluation Program {__version__}")
        self.tabs = QTabWidget()
        self.xrd = XRDTab()
        self.rsm = RSMTab()
        self.rt = RTTab()
        self.rocking = RockingTab()
        # XRD tab: 2theta-omega scans and rocking curves as sub-tabs
        self.xrd_tabs = QTabWidget()
        self.xrd_tabs.addTab(self.xrd, "2θ-ω scan")
        self.xrd_tabs.addTab(self.rocking, "Rocking curve")
        self.tabs.addTab(self.xrd_tabs, "XRD")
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
        self.database = DatabaseTab()
        self.database.open_in_tab = self.open_measurements
        self.tabs.addTab(self.database, "Database")
        for title, text in PLANNED:
            self.tabs.addTab(PlaceholderTab(title, text), title)
        self.setCentralWidget(self.tabs)
        self._menus()
        session.install(self)
        s = settings()
        geo = s.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1500, 950)
        self.tabs.setCurrentIndex(int(s.value("tab", 0)))
        # elabFTW: check on start and then every hour whether the daily sync is due
        self._sync_thread = None
        self.sync_timer = QTimer(self)
        self.sync_timer.setInterval(3600 * 1000)
        self.sync_timer.timeout.connect(self.auto_sync)
        if not os.environ.get("EVALPROG_SMOKE") and not os.environ.get("EVALPROG_NO_SYNC"):
            QTimer.singleShot(5000, self.auto_sync)
            self.sync_timer.start()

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
            elif tech == "RSM":
                for p in paths:
                    self.rsm.load(p)
                tab = self.rsm
            elif tech == "AFM":
                for p in paths:
                    self.afm.load(p)
                tab = self.afm
            elif tech == "MPMS":
                for p in paths:
                    self.mpms.load(p)
                tab = self.mpms
            elif tech == "Noise":
                for p in paths:
                    self.noise.add_file(p)
                tab = self.noise
            elif tech in ("Relaxation", "f-Scan"):
                tab = self.relaxation if tech == "Relaxation" else self.fsweep
                tab.add_files(paths)
            elif tech == "R(H)":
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
            if not (elab.is_configured(cfg) and cfg.get("auto_sync", True) and elab.due(current_db())):
                return
        except Exception:
            return
        self.statusBar().showMessage("elabFTW: checking for new entries …")
        start_sync(self, on_done=lambda msg, ok: self.statusBar().showMessage(msg, 0 if not ok else 30000))

    def _menus(self):
        m = self.menuBar().addMenu("&File")
        quit_ = QAction("Quit", self)
        quit_.setShortcut("Ctrl+Q")
        quit_.triggered.connect(self.close)
        m.addAction(quit_)
        m = self.menuBar().addMenu("&Materials")
        a = QAction("Open user materials folder", self)
        a.triggered.connect(self.open_materials)
        m.addAction(a)
        a = QAction("Reload materials", self)
        a.triggered.connect(materials.reload)
        m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(lambda: QMessageBox.about(
            self, "Evaluation Program",
            f"Evaluation Program {__version__}<br>Thin-film XRD, RSM, transport and AFM analysis."))
        m.addAction(a)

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
        super().closeEvent(ev)


def run(argv=None) -> int:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Evaluation Program")
    app.setOrganizationName("EvaluationProgram")
    w = MainWindow()
    w.show()
    if os.environ.get("EVALPROG_SMOKE"):
        return 0
    return app.exec()
