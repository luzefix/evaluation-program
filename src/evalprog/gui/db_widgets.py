"""Widgets shared by the analysis tabs for saving results into the database."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QLabel, QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QWidget)

from evalprog.core.export import save_canvas
from evalprog.db import evaluated, samefile
from evalprog.db.naming import guess_sample
from evalprog.db.store import SAMPLE_TYPES, Database, Measurement, get_db

from .widgets import combo, group, info_label, settings, show_error


class _Bus(QObject):
    changed = Signal()          # database content changed (saved, synced, edited)


BUS = _Bus()
_EMIT = None
_NAMES = None            # sample names, shared by all tabs (one query per database change)


def _invalidate_names():
    global _NAMES
    _NAMES = None


BUS.changed.connect(_invalidate_names)


def _fkey(path) -> str:
    """Key of a raw file in the per-file sample map (case-insensitive absolute path)."""
    try:
        return str(Path(str(path)).resolve()).lower()
    except Exception:
        return str(path).lower()


# copy on the chair drive that was opened instead of a missing raw file -> the original path, so that
# saving again replaces the entry instead of adding one for the copy
_RAW_ALIASES: dict[str, str] = {}


def original_raw(raw_path):
    """``raw_path`` with a chair-drive copy (also names derived from it) turned back into the original."""
    if not raw_path or not _RAW_ALIASES:
        return raw_path
    from evalprog.core.harmonics import real_path
    copy = real_path(raw_path)
    orig = _RAW_ALIASES.get(_fkey(copy))
    if not orig:
        return raw_path
    if _fkey(raw_path) == _fkey(copy):
        return orig
    o = Path(orig)
    return str(o.parent / Path(str(raw_path)).name.replace(copy.stem, o.stem, 1))


NOT_BACKED_UP = "❗ not backed up"


def chair_root():
    """Archive folder on the chair drive, without asking for one."""
    return archive_root(None, ask=False)


def raw_to_open(row: dict) -> str | None:
    """File to load for a database row: the raw file, else its copy on the chair drive, else None."""
    from evalprog.core.harmonics import real_path
    from evalprog.db import push
    raw = row.get("raw_path")
    if not raw:
        return None
    if real_path(raw).exists():
        return str(real_path(raw))
    try:
        db = current_db()
        recorded = [p for role, p in db.files(int(row["id"])) if role == "raw data copy"]
        series = (db.get_sample(row["sample"]) or {}).get("series")
        copy = push.find_copy(archive_root(None, ask=False), row["sample"], raw, recorded, series)
    except Exception:  # noqa: BLE001 - no copy to be had: reported as missing
        return None
    if copy is None:
        return None
    # the copy has the name of the file, not of one lock-in / section in it
    from evalprog.core.harmonics import _VIRTUAL
    p = Path(str(raw))
    orig = p if p.stem.lower() == copy.stem.lower() else p.with_name(_VIRTUAL.sub("", p.stem) + p.suffix)
    _RAW_ALIASES[_fkey(copy)] = str(orig)
    return str(copy)


def quality_warnings(ms, technique: str = "") -> list:
    from evalprog.db.quality import warnings_for
    try:
        return warnings_for(ms, technique)
    except Exception as exc:  # noqa: BLE001 - never a reason not to save, but it must be seen
        from evalprog import errlog
        errlog.log.warning("plausibility check failed", exc_info=True)
        return [f"the plausibility check failed ({exc})"]


def sample_names() -> list:
    """Sample names of the current database (cached until the next change)."""
    global _NAMES
    if _NAMES is None:
        try:
            _NAMES = list(current_db().sample_names())
        except Exception:
            return []
    return _NAMES


def changed_soon():
    """Emit BUS.changed once after a burst of saves (e.g. automatic saving)."""
    global _EMIT
    if _EMIT is None:
        _EMIT = QTimer()
        _EMIT.setSingleShot(True)
        _EMIT.setInterval(300)
        _EMIT.timeout.connect(BUS.changed.emit)
    _EMIT.start()


def db_path() -> str | None:
    """Database file: $EVALPROG_DB, else the one chosen in the Database tab, else the default."""
    import os
    p = os.environ.get("EVALPROG_DB") or settings().value("db_path", "")
    return str(p) if p else None


_CUR: tuple | None = None   # (path setting, Database) of the GUI thread


def current_db() -> Database:
    """The database of the GUI thread. A shared one that cannot be reached opens as its local
    read-only copy (see evalprog.db.shared); :class:`SharedWatch` switches back and forth."""
    global _CUR
    p = db_path() or ""
    if _CUR is None or _CUR[0] != p:
        from evalprog.db import shared
        if _CUR is not None:
            try:
                _CUR[1].close()
            except Exception:
                pass
        _CUR = (p, shared.open_database(p) if p else get_db(None))
    return _CUR[1]


def _set_current(db: Database):
    global _CUR
    old = _CUR[1] if _CUR else None
    _CUR = (db_path() or "", db)
    if old is not None and old is not db:
        try:
            old.close()
        except Exception:
            pass


def db_status(db: Database | None = None) -> str:
    """One line for the GUI: shared / local, read-only, waiting measurements."""
    from evalprog.db import shared
    db = db or current_db()
    if getattr(db, "offline", False):
        n = shared.pending(db.shared_path)
        return (f"<b>Drive not reachable</b> – read-only copy from {db.since or '?'}"
                + (f"; {n} measurement(s) waiting to be added" if n else ""))
    if db.readonly:
        return f"<b>read-only</b>: {db.readonly_reason}"
    return "shared database (several users)" if db.network else "on this computer only"


class SharedWatch:
    """Keeps an eye on a shared database without ever blocking the window.

    A background thread checks every ``interval`` s whether the drive is reachable and whether
    someone else changed the database (PRAGMA data_version of its own read-only connection),
    refreshes the local copy, makes the daily backup and adds measurements saved while offline.
    A timer in the GUI thread only reads its results and switches the database / reloads."""

    def __init__(self, on_message=None, interval: float = 20.0):
        import threading
        self.on_message = on_message or (lambda msg: None)
        self.interval = interval
        self._lock = threading.Lock()
        self._changed = False
        self._online = None
        self._messages = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="shared-db-watch", daemon=True)
        self._timer = QTimer()
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._poll)
        self._path = db_path() or ""
        self._seen = None           # (database, data_version) of the window's own connection

    def start(self):
        try:
            db = current_db()
            self._seen = (id(db), db.data_version())
        except Exception:  # noqa: BLE001
            pass
        self._thread.start()
        self._timer.start()

    def stop(self):
        self._stop.set()
        self._timer.stop()

    # --------------------------------------------------- background thread
    def _say(self, msg):
        with self._lock:
            self._messages.append(msg)

    def _loop(self):
        import sqlite3
        from datetime import datetime, timedelta
        from evalprog.db import shared
        con, version, last_cache = None, None, None
        while not self._stop.is_set():
            path = self._path
            if not path or not shared.is_network_path(path):
                self._stop.wait(self.interval)
                continue
            online = shared.reachable(path)
            if online:
                try:
                    if con is None:
                        con = Database(path, readonly=True)
                        version = con.data_version()
                    v = con.data_version()
                    if v != version:
                        version = v
                        with self._lock:
                            self._changed = True
                except (sqlite3.Error, OSError):
                    online = False
                    con = None
            if not online and con is not None:
                try:
                    con.close()
                except Exception:
                    pass
                con = None
            with self._lock:
                self._online = online
            if online:
                try:
                    if shared.pending(path):
                        db = Database(path)
                        try:
                            rep = shared.flush_outbox(db)
                        finally:
                            db.close()
                        if rep is not None:
                            self._say(f"Drive back: measurements saved meanwhile were added ({rep}).")
                            with self._lock:
                                self._changed = True
                except Exception as exc:          # noqa: BLE001 – try again next round
                    self._say(f"Shared database: measurements saved offline not added yet ({exc})")
                if last_cache is None or datetime.now() - last_cache > timedelta(hours=2):
                    try:
                        shared.daily_backup(path)
                        shared.refresh_cache(path)    # fails while the GUI still has the old copy open
                        last_cache = datetime.now()
                    except Exception:                 # noqa: BLE001 – next round
                        pass
            self._stop.wait(self.interval)

    # ---------------------------------------------------------- GUI thread
    def _poll(self):
        from evalprog.db import shared
        p = db_path() or ""
        if p != self._path:
            self._path = p
            return
        with self._lock:
            changed, online, msgs = self._changed, self._online, self._messages
            self._changed, self._messages = False, []
        for m in msgs:
            self.on_message(m)
        if not p or online is None:
            return
        db = current_db()
        offline = getattr(db, "offline", False)
        if offline and online:
            try:
                _set_current(Database(p))
            except Exception:
                return
            self.on_message("Shared database reachable again.")
            changed = True
        elif not offline and not online and shared.cache_path(p).exists():
            _set_current(shared.OfflineDatabase(p, shared.cache_time(p)))
            self.on_message("Shared database not reachable: working with the read-only copy; "
                            "new measurements are kept and added later.")
            changed = True
        if changed:
            try:            # the change may be one of this window: its tabs know it already
                db = current_db()
                seen = (id(db), db.data_version())
                own, self._seen = seen == self._seen, seen
                if own:
                    return
            except Exception:  # noqa: BLE001 - reload if in doubt
                pass
            changed_soon()


DEFAULT_ARCHIVE = "G:\\LUS"
_DEFAULT_OK = None       # is DEFAULT_ARCHIVE reachable? (checked once: a network drive can take seconds)


def _default_archive_ok() -> bool:
    global _DEFAULT_OK
    if _DEFAULT_OK is None:
        _DEFAULT_OK = Path(DEFAULT_ARCHIVE).is_dir()
    return _DEFAULT_OK


def archive_root(parent=None, ask: bool = True) -> str | None:
    """Folder for the archive of evaluated data (e.g. on the chair drive): $EVALPROG_ARCHIVE_ROOT,
    else the saved setting; asks once if none is set."""
    import os
    p = os.environ.get("EVALPROG_ARCHIVE_ROOT") or settings().value("archive_root", "")
    if p:
        return str(p)
    if _default_archive_ok():                  # chair drive folder 'LUS' (default for now)
        return DEFAULT_ARCHIVE
    if not ask:
        return None
    start = "G:\\" if Path("G:\\").exists() else str(Path.home())
    d = QFileDialog.getExistingDirectory(parent, "Archive folder for evaluated data (e.g. on the chair drive)",
                                         start)
    if d:
        settings().setValue("archive_root", d)
    return d or None


# techniques whose samples are usually bulk crystals (default sample type of a new sample)
_CRYSTAL_TECHNIQUES = ("MPMS", "Heat capacity", "EBSD")


def default_sample_type(technique: str) -> str:
    """Sample type proposed for a new sample: crystals for bulk methods or the crystal workspace."""
    try:
        from evalprog import profile
        ws = profile.current().workspace
    except Exception:
        ws = "both"
    if technique in _CRYSTAL_TECHNIQUES or ws == "crystals":
        return "bulk crystal"
    return "thin film"


def known_sample(name: str) -> str | None:
    """The database spelling of ``name`` if that sample exists, else None."""
    if not name:
        return None
    low = name.strip().lower()
    return next((n for n in sample_names() if n.lower() == low), None)


def _new_samples_allowed() -> bool:
    """Scripts and tests may create samples without asking ($EVALPROG_AUTO_NEW_SAMPLE=1)."""
    import os
    return os.environ.get("EVALPROG_AUTO_NEW_SAMPLE", "") not in ("", "0")


def goto_database(widget, name: str):
    """Database tab of the main window, filtered to sample ``name``."""
    w = widget.window() if widget is not None else None
    tab = getattr(w, "database", None) if w is not None else None
    if tab is None:
        return
    if hasattr(w, "show_tab"):
        w.show_tab(tab)
    if hasattr(tab, "show_sample"):
        tab.show_sample(name)


def goto_labbook(parent, name: str):
    """Opens the elabFTW entry of sample ``name`` in the browser."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    from evalprog.db import elab
    known = known_sample(name)
    if not known:
        QMessageBox.information(parent, "Lab book", "Enter or choose a sample of the database first.")
        return
    cfg = elab.load_config()
    s = current_db().get_sample(known) or {}
    if not s.get("elab_id") or not cfg.get("url"):
        QMessageBox.information(parent, "Lab book",
                                f"No elabFTW entry is known for {known} (or elabFTW is not set up). "
                                "Sync the database with elabFTW in the Database tab.")
        return
    QDesktopServices.openUrl(QUrl(elab.entry_link(cfg, s.get("elab_kind") or "experiments", int(s["elab_id"]))))


def _controls_of(tab) -> dict:
    """Values of the tab's controls (sp_*, cb_*, chk_*), see gui/workflow.py; {} on failure."""
    try:
        from .workflow import current_values
        return {k: v for k, v in current_values(tab).items() if isinstance(v, (bool, int, float, str))}
    except Exception:
        return {}


def apply_controls(tab, values: dict) -> list[str]:
    """Sets stored control values on ``tab`` (combo boxes first); returns the ones that failed."""
    from .common import set_widget_value
    from .workflow import preset_widgets
    widgets = preset_widgets(tab)
    if hasattr(tab, "thick"):              # belongs to the sample: ThicknessField.use()
        values = {k: v for k, v in values.items() if widgets.get(k) is not tab.thick.sp}
    bad = []
    for k in sorted(values, key=lambda k: not k.startswith("cb_")):
        w = widgets.get(k)
        if w is None or not set_widget_value(w, values[k]):
            bad.append(k)
    return bad


class SampleDialog(QDialog):
    """Which sample is this file? Asked when the name is not recognised from the file name.
    A sample that is not in the database yet is only created if 'new sample' is ticked."""

    def __init__(self, parent, technique: str, path: str = "", guess: str = "", stype: str = ""):
        super().__init__(parent)
        from PySide6.QtWidgets import QLabel, QVBoxLayout
        self.setWindowTitle("Which sample?")
        self.setMinimumWidth(460)
        v = QVBoxLayout(self)
        what = f"<b>{Path(path).name}</b>" if path else "this measurement"
        v.addWidget(QLabel(f"The sample of {what} ({technique}) was not recognised from the file name.<br>"
                           "Choose an existing sample or enter a new one."))
        self.cb_name = QComboBox()
        self.cb_name.setEditable(True)
        self.cb_name.addItems(sorted(sample_names(), key=str.lower))
        self.cb_name.setCurrentText(guess)
        self.cb_name.lineEdit().setPlaceholderText("sample name, e.g. CIO9")
        comp = QCompleter(sample_names(), self.cb_name)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setFilterMode(Qt.MatchContains)
        self.cb_name.setCompleter(comp)
        self.cb_type = combo(SAMPLE_TYPES)
        self.cb_type.setCurrentText(stype or default_sample_type(technique))
        self.chk_new = QCheckBox("create this as a new sample in the database")
        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        f = QFormLayout()
        f.addRow("Sample", self.cb_name)
        f.addRow("Sample type", self.cb_type)
        v.addLayout(f)
        v.addWidget(self.chk_new)
        v.addWidget(self.lbl)
        bb = QDialogButtonBox()
        self.b_ok = bb.addButton("Use this sample", QDialogButtonBox.AcceptRole)
        bb.addButton("Do not save this file", QDialogButtonBox.RejectRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.cb_name.currentTextChanged.connect(self._update)
        self.chk_new.toggled.connect(self._update)
        self._update()

    def _update(self, *_):
        name = self.cb_name.currentText().strip()
        known = known_sample(name)
        self.chk_new.setVisible(bool(name) and known is None)
        self.cb_type.setEnabled(known is None)
        if known:
            s = None
            try:
                s = current_db().get_sample(known)
            except Exception:
                pass
            if s:
                self.cb_type.setCurrentText(s.get("sample_type") or self.cb_type.currentText())
            self.lbl.setText(f"Existing sample <b>{known}</b>: results are added to it.")
        elif name:
            self.lbl.setText(f"<span style='color:#b35c00'>'{name}' is not in the database.</span> "
                             "Tick the box to create it, or pick an existing sample.")
        else:
            self.lbl.setText("")
        self.b_ok.setEnabled(bool(name) and (known is not None or self.chk_new.isChecked()))

    def result_value(self) -> tuple[str, str, bool]:
        """(name, sample type, new sample?)"""
        name = self.cb_name.currentText().strip()
        known = known_sample(name)
        return (known or name), self.cb_type.currentText(), known is None


def ask_sample(parent, technique: str, path: str = "", guess: str = "", stype: str = ""):
    """Shows :class:`SampleDialog`; returns (name, type, new) or None. Replaced in tests."""
    d = SampleDialog(parent, technique, path, guess, stype)
    return d.result_value() if d.exec() == QDialog.Accepted else None


class SaveToDB:
    """'Database' group for an analysis tab.

    ``build`` is called on *Save* and returns a :class:`Measurement` without the
    sample name (it is taken from the editable box), or raises ``ValueError``.
    Call :meth:`set_source` after loading a file to pre-fill the sample name.

    Only the *Save to database* button writes an evaluation (changing a slider never does). It
    stores results, curves and the analysis steps with their parameters (``Measurement.steps``,
    ``Curve.steps``, see evalprog.db.evaluated). ``marks`` shows in the lists of the tab which
    measurements are saved.
    """

    def __init__(self, technique: str, build: Callable[[], Measurement], parent=None,
                 name_edit: QLineEdit | None = None, figure: Callable | None = None,
                 title: Callable[[], str] | None = None, main_axes: Callable | None = None,
                 kind: Callable[[], str | None] | None = None, extra_techniques=(),
                 labbook_figures: Callable | None = None):
        self.technique = technique
        self.extra_techniques = tuple(extra_techniques)   # other techniques this tab saves (R(H) tab: R(T))
        # kind of evaluation currently shown (e.g. 'XRF' for the fringes sub-tab of the XRD tab); an
        # export of another kind is its own row in the lab book, it never replaces the other one
        self._kind = kind
        # several figures for one lab book row (e.g. AFM image and height histogram); None: ``figure``
        self.labbook_figures = labbook_figures
        # main panel of the figure for the lab book (None: the whole figure); zoom, residual and
        # derivative panels are left out of the lab book, the key results go into a label instead
        self.main_axes = main_axes
        self.title = title          # heading for elabFTW entries (None: technique + file name)
        self.build = build
        self.parent = parent
        self.figure = figure or (lambda: parent.plot.figure)
        self.own_edit = name_edit is None
        self.ed_sample = name_edit or QLineEdit()
        self.ed_sample.setPlaceholderText("e.g. CIO9 (guessed from file name)")
        self.ed_sample.setToolTip("Sample name. Guessed from the file name; correct it if needed.")
        self.ed_sample.editingFinished.connect(self._on_name)
        self.cb_type = combo(SAMPLE_TYPES)
        self.cb_type.setCurrentText(default_sample_type(technique))
        self._confirmed_new = set()     # new sample names the user agreed to create (lower case)
        self._asked = set()             # source files already asked about (no second pop-up)
        self._source = ""
        self.sample_hooks: list[Callable] = []   # f(name, sample record or None) when the sample changes
        # sample of every loaded file (key: _fkey(path)); a tab may hold files of several samples,
        # each measurement is saved under the sample of its own raw file
        self._file_samples: dict[str, str] = {}
        # a file with one sample per channel: f(path, label or None) -> (channel, sample from the file
        # name), ('', '') for an ordinary file. The samples are then kept per (file, channel)
        self.channel_hook: Callable | None = None
        self._channel_samples: dict[tuple, str] = {}
        self._part = ""                 # channel shown now ('' for an ordinary file)
        self._last_sample = ""          # proposed in the pop-up when the next file is not recognised
        self._ask_timer = QTimer()
        self._ask_timer.setSingleShot(True)
        self._ask_timer.setInterval(0)
        self._ask_timer.timeout.connect(self._ask_now)
        self.ed_note = QLineEdit()
        self.ed_note.setPlaceholderText("optional note")
        self.chk_replace = QCheckBox("overwrite earlier entry of this file")
        self.chk_replace.setChecked(True)
        self.chk_auto = QCheckBox("also save automatically after each evaluation / export")
        self.chk_auto.setToolTip("Off (default): an evaluation is stored only with 'Save to database'")
        self.chk_auto.setChecked(str(settings().value(f"db_autosave_{technique}", "false")).lower() == "true")
        self.chk_auto.toggled.connect(lambda v: settings().setValue(f"db_autosave_{technique}",
                                                                    "true" if v else "false"))
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(lambda: self._save(silent=True))
        self.btn = QPushButton("Save to database")
        self.btn.setToolTip("Stores results, evaluated curves and the analysis steps with their parameters. "
                            "The measurement is then marked in the lists, and the Comparison can use it "
                            "('Use evaluated data').")
        self.btn.clicked.connect(self.on_save)
        self.chk_raw = QCheckBox("copy the raw file to the chair drive")
        self.chk_raw.setToolTip("On 'Save to database': copies the raw file to <archive>/<series>/<sample>/<method>/raw/ "
                                "in the background, if it is not there yet. The original stays where it is.")
        self.chk_raw.setChecked(str(settings().value("archive_copy_raw", "true")).lower() == "true")
        self.chk_raw.toggled.connect(lambda v: settings().setValue("archive_copy_raw", "true" if v else "false"))
        self._raw_queue: list = []
        self.lbl_raw = QLabel()             # ❗ raw file only here (USB stick, local disk)
        self.lbl_raw.setWordWrap(True)
        self.lbl_raw.setStyleSheet("color: #c62828; font-weight: 600;")
        self.lbl_raw.setVisible(False)
        self.btn_elab = QPushButton("Append plot to elabFTW entry …")
        self.btn_elab.setToolTip("Adds one row (figure, key measurement parameters, main results, data path) "
                                 "to the 'Messtag' block of an elabFTW entry, same layout for every tab "
                                 "(asks before sending)")
        self.btn_elab.clicked.connect(self.on_elab)
        self.btn_arch = QPushButton("Archive to chair drive")
        self.btn_arch.setToolTip("Writes results, curves and figure into <archive>/<series>/<sample>/<method>/ "
                                 "(a second evaluation of the same file gets _v2, nothing is overwritten) "
                                 "and updates the series overview")
        self.btn_arch.clicked.connect(self.on_archive)
        self.chk_loc = QCheckBox("write the data location at the top of the elabFTW entry")
        self.chk_loc.setChecked(str(settings().value("archive_write_location", "true")).lower() == "true")
        self.chk_loc.toggled.connect(lambda v: settings().setValue("archive_write_location",
                                                                   "true" if v else "false"))
        self.btn_go_db = QPushButton("→ Database")
        self.btn_go_db.setToolTip("Shows all saved measurements of this sample in the Database tab")
        self.btn_go_db.clicked.connect(self.on_go_database)
        self.btn_go_lab = QPushButton("→ Lab book")
        self.btn_go_lab.setToolTip("Opens the elabFTW entry of this sample in the browser")
        self.btn_go_lab.clicked.connect(self.on_go_labbook)
        self.badge = info_label("")
        self.badge.setObjectName("dbBadge")
        self.badge.setWordWrap(False)
        # main results of the current evaluation (labbook_config.KEY_RESULTS), shown on top of the bar
        self.lbl_key = info_label("")
        self.lbl_key.setObjectName("keyResults")
        self.lbl_key.setVisible(False)
        self._key_timer = QTimer()
        self._key_timer.setSingleShot(True)
        self._key_timer.setInterval(300)
        self._key_timer.timeout.connect(self.update_key_results)
        self.lbl = info_label("")
        rows = [("Sample", self.ed_sample)] if self.own_edit else []
        self.group = group("Database", rows + [("Sample type", self.cb_type), ("Note", self.ed_note),
                                               self.chk_auto, self.chk_replace, self.chk_raw, self.btn,
                                               self.btn_arch,
                                               self.chk_loc, self.btn_elab, self.btn_go_db, self.btn_go_lab,
                                               self.badge, self.lbl, self.lbl_key, self.lbl_raw])
        self.ed_sample.textChanged.connect(lambda *_: self._set_badge())
        self._set_badge()
        BUS.changed.connect(self._refresh_completer)
        self._refresh_completer()
        from .saved_marks import SavedMarks
        self.host = None                # widget with the loaded files, if it is not ``parent``
        self._pending_files: dict[str, list] = {}   # exports of evaluations that are not saved yet
        self.marks = SavedMarks(self)
        self._touch = False             # evaluated since the last check
        self._touched: set = set()      # files evaluated or saved since the program started: only these
        #                                 can differ from what is saved (a file that was only loaded cannot)
        self._state = ""                # '', 'saved' or 'changed' (since it was saved)
        # a changed control may change the evaluation: compared with the saved one a moment later
        self._ctl_timer = QTimer()
        self._ctl_timer.setSingleShot(True)
        self._ctl_timer.setInterval(900)
        self._ctl_timer.timeout.connect(self._controls_changed)
        QTimer.singleShot(0, self._watch_controls)

    # ----------------------------------------------------------- saved / changed since
    def techniques(self) -> tuple:
        """Database techniques whose entries belong to this tab."""
        from .loading import IMPORTERS, key_for_technique
        k = key_for_technique(self.technique)
        return tuple(dict.fromkeys((self.technique, *(IMPORTERS[k].techniques if k else ()),
                                    *self.extra_techniques)))

    def loaded_files(self) -> list:
        """Raw files loaded in the tab now."""
        from .loading import IMPORTERS, key_for_technique
        k = key_for_technique(self.technique)
        try:
            return IMPORTERS[k].paths(self.host or self.parent) if k else []
        except Exception:
            return []

    def _watch_controls(self):
        from PySide6.QtWidgets import QAbstractSlider, QAbstractSpinBox
        from .common import ComparisonPanel
        try:
            ws = (self.host or self.parent).findChildren(QWidget)
        except (AttributeError, RuntimeError):
            return
        skip = [w for w in ws if isinstance(w, ComparisonPanel)] + [self.group]
        for w in ws:
            if any(p.isAncestorOf(w) for p in skip):
                continue
            if isinstance(w, QAbstractSpinBox) and hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._later_check)
            elif isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._later_check)
            elif isinstance(w, QCheckBox):
                w.toggled.connect(self._later_check)
            elif isinstance(w, QAbstractSlider) and hasattr(w, "sliderReleased"):
                w.sliderReleased.connect(self._later_check)

    def _later_check(self, *_):
        self._ctl_timer.start()

    def _controls_changed(self):
        try:
            idx = self.marks.index()
            if any(idx.find(p) for p in self.loaded_files()):
                self.update_key_results()
        except Exception:
            pass

    def _check_saved(self, ms):
        """Badge and marks: is what the tab shows the saved evaluation?"""
        try:
            if self._touch:
                self._touched.update(evaluated.norm_path(m.raw_path) for m in ms)
                self._touch = False
            self.marks.check([m for m in ms if evaluated.norm_path(m.raw_path) in self._touched])
            state, found = self.marks.status(ms)
        except Exception:
            return
        if state == "changed":
            n = sum(1 for e in found if e.key in self.marks.changed)
            self._set_badge("✎ changed since it was saved" + (f" ({n} of {len(found)})" if len(found) > 1 else "")
                            + " – press Save to keep it", warn=True)
        elif state == "saved":
            missing = len(ms) - len(found)
            self._set_badge(f"✔ evaluation saved {max(e.when for e in found)}"
                            + (f" ({missing} more not saved)" if missing > 0 else ""))
        elif self._state:
            self._set_badge()
        self._state = state

    def to_bar(self) -> QWidget:
        """Re-arranges the 'Database' group as a compact two-row bar (for the bottom of a tab):
        row 1 sample / type / note, row 2 the buttons and tick boxes. Returns the bar; the old
        group is dropped (all widgets move over, so every reference stays valid)."""
        from PySide6.QtWidgets import QFormLayout, QGridLayout, QGroupBox, QLabel
        old = self.group
        form = old.layout()
        fields, others = [], []
        for i in range(form.rowCount()):
            lab = form.itemAt(i, QFormLayout.LabelRole)
            fld = form.itemAt(i, QFormLayout.FieldRole)
            span = form.itemAt(i, QFormLayout.SpanningRole)
            if lab is not None and fld is not None and lab.widget() is not None and fld.widget() is not None:
                fields.append((lab.widget().text(), fld.widget()))
            elif span is not None and span.widget() is not None:
                others.append(span.widget())
            elif fld is not None and fld.widget() is not None:
                others.append(fld.widget())
        bar = QGroupBox("Database && lab book")
        bar.setObjectName("dbBar")
        g = QGridLayout(bar)
        g.setContentsMargins(8, 4, 8, 4)
        g.setVerticalSpacing(3)
        col = 0
        for text, w in fields:
            g.addWidget(QLabel(text), 1, col)
            g.addWidget(w, 1, col + 1)
            col += 2
        g.addWidget(self.lbl_key, 0, 0, 1, max(col, 1))
        g.setColumnStretch(col - 1 if col else 0, 1)
        row2 = QHBoxLayout()
        others = [w for w in others if w is not self.lbl_key]
        info = [w for w in others if isinstance(w, QLabel) and w is not self.badge]
        if self.badge in others:
            row2.addWidget(self.badge)          # saved / not saved: first thing on the left
        for w in others:
            if w not in info and w is not self.badge:
                row2.addWidget(w)
        row2.addStretch(1)
        for w in info:
            row2.addWidget(w)
        g.addLayout(row2, 2, 0, 1, max(col, 1))
        old.hide()
        old.setParent(None)
        self.group = bar

        # fold: collapsed = one row with the sample, the saved / not-saved badge and the save button
        keep = {self.btn, self.badge, self.ed_sample, self.lbl_key, self.lbl_raw}
        keep_labels = {w for w in bar.findChildren(QLabel) if w.text() == fields[0][0]} if fields else set()
        hide_when_folded = [w for w in bar.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
                            if w not in keep and w not in keep_labels]

        def fold(on):
            for w in hide_when_folded:
                w.setVisible(on)
            self.lbl_key.setVisible(on)
        from PySide6.QtWidgets import QToolButton
        tb = QToolButton()
        tb.setText("more ▾")
        tb.setCheckable(True)
        tb.setToolTip("Show all database / lab book options")

        def toggled(on):
            tb.setText("less ▴" if on else "more ▾")
            fold(on)
        tb.toggled.connect(toggled)
        row2.addWidget(tb)
        fold(False)
        return bar

    def _refresh_completer(self):
        names = sample_names()
        c = QCompleter(names, self.ed_sample)
        c.setCaseSensitivity(Qt.CaseInsensitive)
        self.ed_sample.setCompleter(c)

    def _mark_raw(self):
        """❗ under the save bar while the raw file of the highlighted measurement is not on the
        chair drive."""
        from evalprog.core.harmonics import real_path
        from evalprog.db import push
        state = None
        try:
            if self._source and not getattr(current_db(), "offline", False):     # drive gone: would block
                raw = real_path(original_raw(self._source))
                name = self.sample()
                series = (current_db().get_sample(name) or {}).get("series") if name else None
                # opened from the chair-drive copy: the loaded file itself is the safe one
                state = push.backed_up(chair_root(), name or "?", self._source, (), series) or \
                    push.backed_up(chair_root(), name or "?", raw, (), series)
        except Exception:  # noqa: BLE001 - only a hint
            state = None
        self.lbl_raw.setText("❗ Raw data not backed up: the file is not on the chair drive (it is copied "
                             "there by 'Save to database').")
        self.lbl_raw.setVisible(state is False)

    def _on_name(self):
        name = self.sample()
        if self._source and name and self._sample_ok(name):
            self._note_sample(known_sample(name) or name)
        try:
            s = current_db().get_sample(name)
        except Exception:
            s = None
        for hook in self.sample_hooks:        # settings of the tab from the sample record (presets.py)
            try:
                hook(name, dict(s) if s else None)
            except Exception:
                pass
        if s:
            self.cb_type.setCurrentText(s["sample_type"])
            self.cb_type.setEnabled(False)
            self.cb_type.setToolTip("Existing sample: edit its type in the Database tab")
        else:
            self.cb_type.setEnabled(True)
            self.cb_type.setToolTip("")

    def sample(self) -> str:
        return self.ed_sample.text().strip()

    # ---- sample of a file, or of one channel of it
    def _channel(self, path, label=None) -> tuple:
        try:
            return self.channel_hook(path, label) if self.channel_hook and path else ("", "")
        except Exception:
            return "", ""

    def _src_id(self) -> str:
        """What the sample field stands for: the source file, with its channel if it has several samples."""
        return f"{self._source}|{self._part}" if self._part else self._source

    def _note_sample(self, name: str):
        if self._part:
            self._channel_samples[(_fkey(self._source), self._part)] = name
        else:
            self._file_samples[_fkey(self._source)] = name

    def set_file_sample(self, path, name: str, label=None):
        """Sample a saved measurement belongs to (opened from the database)."""
        part = self._channel(path, label or "")[0]
        if part:
            self._channel_samples[(_fkey(path), part)] = name
        else:
            self._file_samples[_fkey(path)] = name

    def set_source(self, path):
        """A file was loaded or highlighted: shows its sample. That is the sample chosen for this
        file before, else the one recognised from the file name. If neither exists the field is
        emptied (never the sample of the previous file) and the user is asked on the first
        evaluation or save of the file."""
        if not path:
            return
        if self.sample():
            self._last_sample = self.sample()
        self._source = str(path)
        self._part, guess = self._channel(path)
        name = self._channel_samples.get((_fkey(path), self._part)) if self._part else \
            self._file_samples.get(_fkey(path))
        if not name:
            if not self._part:
                guess = guess_sample(path, sample_names())
            name = known_sample(guess) or guess
            if known_sample(guess):
                self._note_sample(name)
        self.ed_sample.blockSignals(True)
        self.ed_sample.setText(name or "")
        self.ed_sample.blockSignals(False)
        self._on_name()
        self._mark_raw()
        self.lbl.setText("")
        self._state = ""
        self._ctl_timer.start()        # saved evaluation of this file?
        self._set_badge()      # not recognised: asked on the first evaluation / save (see auto)

    def sample_for(self, raw_path, label=None) -> str:
        """Sample chosen / recognised for the raw file ``raw_path`` ('' if none). Matches also
        derived names such as '<file>_DEV123_d0.h5' of '<file>.h5'. ``label``: the measurement in the
        file, for files with one sample per channel."""
        if not raw_path:
            return ""
        part, guess = self._channel(raw_path, label)
        if part:
            return self._channel_samples.get((_fkey(raw_path), part)) or known_sample(guess) or ""
        k = _fkey(raw_path)
        if k in self._file_samples:
            return self._file_samples[k]
        stem = Path(str(raw_path)).stem.lower()
        best, found = "", ""
        for fk, name in self._file_samples.items():
            fs = Path(fk).stem.lower()
            # 'cio3' is not the file of 'cio38': the name must end there
            if len(fs) > len(best) and (stem == fs or stem.startswith(fs) and not stem[len(fs)].isalnum()) \
                    and Path(fk).parent == Path(k).parent:
                best, found = fs, name
        return found

    def _unassigned(self, ms) -> list:
        """Raw files of ``ms`` that have no sample yet and are not the highlighted file (whose
        sample is the one in the field)."""
        out = []
        for m in ms:
            p = getattr(m, "raw_path", "") or ""
            if p and not self.sample_for(p, m.label) and _fkey(p) != _fkey(self._source) and p not in out:
                out.append(p)
        return out

    def _ask_files(self, paths) -> bool:
        """'Which sample?' for files without a sample. One answer covers every other file of the
        same folder with the same name guess (e.g. ten field sweeps of one lamella). False if the
        user declined."""
        todo = list(paths)
        while todo:
            p = todo.pop(0)
            guess = guess_sample(p, sample_names())
            r = ask_sample(self.parent, self.technique, p, guess or self.sample() or self._last_for(p),
                           self.cb_type.currentText())
            self._asked.add(str(p))
            if r is None:
                return False
            name, stype, new = r
            if new:
                self._confirmed_new.add(name.lower())
                self.cb_type.setCurrentText(stype)
            same = [q for q in todo if Path(q).parent == Path(p).parent
                    and guess_sample(q, sample_names()) == guess]
            for q in [p] + same:
                self._file_samples[_fkey(q)] = name
                self._asked.add(str(q))
            todo = [q for q in todo if q not in same]
        return True

    def _last_for(self, path) -> str:
        """Sample of the last file chosen in the same folder whose name starts the same (proposed in
        the pop-up for a file that is not recognised); '' for a file in another folder, so the name of another sample is never proposed."""
        def head(k):         # first part of the file name without a time stamp: 'HoAgGeL13', 'YbCr6Ge6'
            return re.sub(r"^\d{8}_\d{6}_", "", Path(k).stem.lower()).split("_")[0]

        k0 = _fkey(path)
        return next((n for k, n in reversed(list(self._file_samples.items()))
                     if Path(k).parent == Path(k0).parent and head(k) == head(k0)), "")

    def _ask_now(self):
        """Pop-up 'Which sample?' for the current source file (and other loaded files without one)."""
        loose, self._loose = getattr(self, "_loose", []), []
        if loose:
            if self._ask_files(loose) and self.chk_auto.isChecked():
                self._timer.start()
            self._set_badge()
            return
        src = self._source
        if self._src_id() in self._asked or self._sample_ok(self.sample()):
            return
        self._asked.add(self._src_id())
        r = ask_sample(self.parent, self.technique, src, self.sample() or self._last_for(src),
                       self.cb_type.currentText())
        if r is None:
            self.lbl.setText("Not saved to the database: no sample chosen for this file.")
            self._set_badge()
            return
        self._apply_choice(*r)
        if self.chk_auto.isChecked():
            self._timer.start()

    def _apply_choice(self, name: str, stype: str, new: bool):
        self.ed_sample.setText(name)
        if self._source:
            self._note_sample(name)
        if new:
            self._confirmed_new.add(name.lower())
            self.cb_type.setEnabled(True)
            self.cb_type.setCurrentText(stype)
        self._on_name()
        self._set_badge()

    def _sample_ok(self, name: str) -> bool:
        """May results be saved for ``name``: existing sample, or a new one the user confirmed."""
        return bool(name) and (known_sample(name) is not None or name.lower() in self._confirmed_new
                               or _new_samples_allowed())

    def _ask_later(self, paths):
        """Files without a sample found by an automatic save: asked once the evaluation is done."""
        self._loose = [p for p in paths if str(p) not in self._asked]
        if self._loose:
            self._ask_timer.start()

    def _set_badge(self, saved: str = "", warn: bool = False):
        """Coloured state next to the buttons: saved / not saved / new sample to confirm."""
        name = self.sample()
        if saved and warn:
            txt, col = saved, "#b35c00"
        elif saved:
            txt, col = saved, "#2e7d32"
        elif not name:
            txt, col = "● no sample – nothing is saved", "#b35c00"
        elif not self._sample_ok(name):
            txt, col = f"● '{name}' is not in the database – press Save to confirm it", "#b35c00"
        else:
            txt, col = f"● sample {known_sample(name) or name}" + \
                ("" if known_sample(name) else " (new)"), "#555555"
        self.badge.setText(f"<span style='color:{col}'><b>{txt}</b></span>")

    def on_go_database(self):
        goto_database(self.parent, self.sample())

    def on_go_labbook(self):
        goto_labbook(self.parent, self.sample())

    def on_save(self):
        self._timer.stop()
        self._save(silent=False)

    def auto(self):
        """Call after every evaluation: saves (debounced) if automatic saving is on."""
        self._touch = True
        self._key_timer.start()
        if not self._sample_ok(self.sample()) and self._src_id() not in self._asked:
            self._ask_timer.start()          # 'Which sample?' once the evaluation has finished
            return
        if self.chk_auto.isChecked() and self.sample():
            self._timer.start()
        else:
            self._set_badge()

    def _thickness_warnings(self, ms) -> list:
        """Evaluations made with another thickness than the one of their sample (not on purpose)."""
        from evalprog.db import thickness
        out, known = [], {}
        for m in ms:
            try:
                name = self.sample_for(getattr(m, "raw_path", ""), m.label) or self.sample()
                if not name or thickness.used_nm(m.settings) is None:
                    continue
                if name not in known:
                    known[name] = thickness.of_sample(current_db(), name)
                out.append(thickness.warning(m.settings, known[name]))
            except Exception:
                from evalprog import errlog
                errlog.log.warning("thickness check failed", exc_info=True)
        return list(dict.fromkeys(w for w in out if w))

    def update_key_results(self):
        """'Result: c = 3.950 Å · ε_zz = −0.21 %' from the measurement the tab would save now."""
        from evalprog.db import labbook
        try:
            ms = self.build()
        except Exception:
            ms = None
        ms = [] if ms is None else (ms if isinstance(ms, list) else [ms])
        lines = []
        for tech in dict.fromkeys((m.technique or self.technique) for m in ms):
            try:
                lines += labbook.key_lines(tech, [m for m in ms if (m.technique or self.technique) == tech])
            except Exception:
                pass
        if len(lines) > 6:
            lines = lines[:6] + [f"… ({len(lines) - 6} more)"]
        text = "<b>Result:</b>&nbsp; " + " &nbsp;·&nbsp; ".join(lines) if lines else ""
        warn = quality_warnings(ms, self.technique) + self._thickness_warnings(ms) if ms else []
        if warn:
            text += ("<br>" if text else "") + "<span style='color:#b35c00'><b>⚠ check:</b> " + \
                " · ".join(warn) + "</span>"
        names = list(dict.fromkeys(n for n in (self.sample_for(getattr(m, "raw_path", ""), m.label) for m in ms) if n))
        if len(names) > 1:
            text += ("<br>" if text else "") + f"Files of {len(names)} samples: {', '.join(names)} " \
                "(each is saved under its own sample)"
        self.lbl_key.setText(text)
        self.lbl_key.setVisible(bool(text))
        if ms:
            self._check_saved(ms)

    def attach(self, path, role="export"):
        """Call after writing an evaluated file: notes its path at the saved evaluation. If that is
        not saved (or changed since), the path is kept and goes in with *Save to database*."""
        if not path:
            return
        if not self.chk_auto.isChecked():
            self._attach_only([(role, str(path))])
            return
        if not self.sample():
            self.lbl.setText("Enter a sample name to keep track of exported files in the database.")
            return
        self._timer.stop()
        self._save(silent=True, files=[(role, str(path))])

    def _attach_only(self, files, note=True):
        """Adds file links to the saved entries of the current evaluation without saving it."""
        links = all(str(p).startswith(("http://", "https://")) for _r, p in files)
        done = 0
        try:
            ms = self.build()
            ms = ms if isinstance(ms, list) else [ms]
            self._check_saved(ms)
            db = current_db()
            if not getattr(db, "offline", False):
                for m in ms:
                    e = self.marks.index().newest(m.raw_path, m.label or "") if m.raw_path else None
                    if e is None or e.id < 0 or (e.key in self.marks.changed and not links):
                        continue
                    db.add_files(e.id, files)
                    done += 1
        except Exception:
            done = 0
        if done:
            if note:
                self.lbl.setText(f"file {Path(files[-1][1]).name} noted at the saved evaluation.")
            return
        self._pending_files.setdefault(self._src_id(), []).extend(files)
        text = "this evaluation is not in the database yet – press 'Save to database' to keep it."
        self.lbl.setText(self.lbl.text() + "<br>" + text if not note else "Exported; " + text)

    def _save(self, silent=False, files=()) -> str | None:
        """Saves the evaluation of the tab; returns why it was not saved, None if it was."""
        name = self.sample()

        def fail(msg, exc=None):
            if silent:
                self.lbl.setText(f"Not saved to database: {msg}")
            elif exc is not None:
                show_error(self.parent, "Save to database", exc)
            else:
                QMessageBox.information(self.parent, "Save to database", msg)
            return msg

        if not name or not self._sample_ok(name):
            if silent:
                self._set_badge()
                return fail("no sample chosen." if not name else
                            f"'{name}' is not in the database; press 'Save to database' to confirm it.")
            r = ask_sample(self.parent, self.technique, self._source, name, self.cb_type.currentText())
            if r is None:
                self._set_badge()
                return "no sample chosen"
            self._apply_choice(*r)
            name = self.sample()
        try:
            ms = self.build()
        except ValueError as exc:
            return fail(str(exc))
        except Exception as exc:
            return fail(str(exc), exc)
        ms = ms if isinstance(ms, list) else [ms]
        # files of other samples in the same tab: each one is saved under its own sample
        loose = self._unassigned(ms)
        if loose:
            if silent:
                self._set_badge()
                self._ask_later(loose)
                return fail(f"{len(loose)} file(s) without a sample (e.g. {Path(loose[0]).name}).")
            if not self._ask_files(loose):
                self._set_badge()
                return "no sample chosen"
        # results that look wrong (bad fit, undefined error, ...) are not saved automatically
        warn = quality_warnings(ms, self.technique) + self._thickness_warnings(ms)
        if warn:
            if silent:
                self._set_badge(f"⚠ not saved automatically: {warn[0]}", warn=True)
                return fail("check the evaluation: " + "; ".join(warn) + ". Press 'Save to database' to keep "
                            "it anyway.")
            ans = QMessageBox.question(
                self.parent, "Save to database",
                "This evaluation looks unreliable:\n\n• " + "\n• ".join(warn) + "\n\nSave it anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return "declined"
        try:
            db = current_db()
            per = {}
            for m in ms:
                per[id(m)] = self.sample_for(getattr(m, "raw_path", ""), m.label) or name
            names = list(dict.fromkeys(per.values()))
            new_names = [n for n in names if db.get_sample(n) is None]
            files = list(files) + self._pending_files.get(self._src_id(), [])
            offline = getattr(db, "offline", False)
            raws = []
            for m in ms:
                m.sample = per[id(m)]
                m.raw_path = original_raw(m.raw_path)        # opened from the chair-drive copy
                m.technique = m.technique or self.technique
                m.sample_type = self.cb_type.currentText()
                if self.ed_note.text().strip():
                    m.notes = self.ed_note.text().strip()
                m.files = list(m.files) + list(files)
                ctl = _controls_of(self.parent)
                if ctl:     # the tab's controls, to open the evaluation again exactly as saved
                    m.settings = dict(m.settings or {}, _controls=ctl)
                if warn:
                    m.notes = ((m.notes or "") + " ⚠ " + "; ".join(warn)).strip()
                evaluated.attach(m)         # analysis steps, what each curve is
            relink = []                     # entries of the same files under another path or sample
            if self.chk_replace.isChecked() and not offline:
                relink = samefile.earlier(db, ms)
                other = [(m, s) for m, _i, s in relink if s.lower() != m.sample.lower()]
                if other:
                    if silent:
                        self._set_badge()
                        return fail(f"{Path(str(other[0][0].raw_path)).name} is already saved for "
                                    f"{other[0][1]}. Press 'Save to database' to move the entry or keep both.")
                    move = self._ask_move(other)
                    if move is None:
                        self._set_badge()
                        return "declined"
                    if not move:
                        relink = [r for r in relink if r[2].lower() == r[0].sample.lower()]
            with db.batch():                # one write for all of them
                for m, old, _s in relink:   # replaced by the new evaluation below
                    db.relink_measurement(old, m.raw_path, m.sample)
                mids = [db.save_measurement(m, replace=self.chk_replace.isChecked()) for m in ms]
            for mid, m in zip(mids, ms):
                if offline:
                    self.marks.keep_offline(m)
                elif m.raw_path and Path(m.raw_path).parent.exists():
                    raws.append((mid, m.sample, (db.get_sample(m.sample) or {}).get("series"), m.technique, m.raw_path))
            self._pending_files.pop(self._src_id(), None)
            self._touched.update(evaluated.norm_path(m.raw_path) for m in ms)
        except Exception as exc:
            return fail(str(exc), exc)
        nres, ncur = sum(len(m.results) for m in ms), sum(len(m.curves) for m in ms)
        nst = max((len(m.steps) + max((len(c.steps) for c in m.curves), default=0) for m in ms), default=0)
        what = (f"{len(ms)} measurements, " if len(ms) > 1 else "") + f"{nres} result(s)" + \
            (f", {ncur} curve(s)" if ncur else "") + (f", {nst} analysis step(s)" if nst else "")
        if files:
            what += f", file {Path(files[-1][1]).name}"
        if len(names) > 1:
            counts = {n: sum(1 for v in per.values() if v == n) for n in names}
            who = ", ".join(f"{n} ({k})" for n, k in counts.items())
        else:
            who = names[0] if names else name
        from datetime import datetime
        if getattr(db, "offline", False):
            self.lbl.setText(f"{datetime.now():%H:%M:%S} kept {what} for <b>{who}</b> on this computer: "
                             "the shared database cannot be reached; it is added automatically later.")
            self._set_badge(f"✔ kept {datetime.now():%H:%M} for {who} (offline)")
        else:
            self.lbl.setText(f"saved {what}" + (f" (new sample: {', '.join(new_names)})" if new_names else "")
                             + (f" for {who}" if len(names) > 1 else "") + ".")
            self._set_badge(f"✔ saved {datetime.now():%H:%M} for {who}")
        for n in new_names:
            if "film" in self.cb_type.currentText().lower():
                # a new thin-film sample: did it take a substrate from the stock? (asked once per sample)
                from .substrate_prompt import ask_new_sample
                sub = ask_new_sample(self.parent, n)
                if sub:
                    self.lbl.setText(self.lbl.text() + f" Substrate of {n}: {sub}.")
        self._on_name()
        self.marks.saved()
        changed_soon()
        self._keep_raw(db, raws)

    def _ask_move(self, other) -> bool | None:
        """Files saved for another sample before: True = move these entries, False = keep both,
        None = do not save. ``other``: (measurement, sample of the earlier entry)."""
        lines = [f"{Path(str(m.raw_path)).name}: {s} → {m.sample}" for m, s in other]
        lines = lines[:8] + ([f"… (+{len(lines) - 8})"] if len(lines) > 8 else [])
        box = QMessageBox(self.parent)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Save to database")
        box.setText("Already saved for another sample:\n\n" + "\n".join(lines))
        box.setInformativeText("Move the entry to the new sample? A row in the lab book of the old sample and "
                               "files copied to its folder on the chair drive stay there.")
        move = box.addButton("Move entry", QMessageBox.AcceptRole)
        both = box.addButton("Keep both", QMessageBox.NoRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(move)
        box.setEscapeButton(cancel)
        box.exec()
        return True if box.clickedButton() is move else False if box.clickedButton() is both else None

    def _keep_raw(self, db, raws):
        """Copies the raw files of saved measurements to the chair drive in the background."""
        import os
        if not raws or not self.chk_raw.isChecked():
            return
        # a private database without a chosen archive folder: nothing is put on the drive unasked
        if not (db.network or os.environ.get("EVALPROG_ARCHIVE_ROOT") or settings().value("archive_root", "")):
            return
        root = archive_root(ask=False)
        if root:
            self._raw_queue.append((root, raws))
            self._next_raw()

    def _next_raw(self):
        from .common import run_async
        if not self._raw_queue or "copy_raw_files" in self.parent.__dict__.get("_async_jobs", {}):
            return
        root, raws = self._raw_queue.pop(0)

        def copy_raw_files():
            from evalprog.db import push
            t, out = push.FolderTransport(root), []
            for mid, sample, series, tech, raw in raws:
                try:
                    out.append((mid, raw, push.copy_raw(t, sample, tech, raw, series), ""))
                except Exception as exc:  # noqa: BLE001 - the measurement is saved, only the copy failed
                    out.append((mid, raw, None, str(exc) or type(exc).__name__))
            return out

        def done(out):
            from evalprog import errlog
            bad = list(dict.fromkeys(f"{Path(raw).name}: {err}" for _m, raw, _p, err in out if err))
            for mid, _raw, path, _err in out:
                if path:
                    try:
                        current_db().add_files(mid, [("raw data copy", str(path))])
                    except Exception:  # noqa: BLE001 - entry replaced meanwhile or drive gone
                        pass
            if bad:
                errlog.log.warning("raw file not copied: %s", "; ".join(bad))
                self.lbl.setText(self.lbl.text() + "<br><b>Raw file not copied</b> to the chair drive: " + "; ".join(bad))
            elif any(p for _m, _r, p, _e in out):
                self.lbl.setText(self.lbl.text() + " Raw file copied to the chair drive.")
            self._mark_raw()
            QTimer.singleShot(0, self._next_raw)

        run_async(self.parent, copy_raw_files, done, busy_cursor=False)

    def _of_sample(self, ms, name: str):
        """(measurements of sample ``name``, note about files of other samples in the tab)."""
        keep, other = [], []
        for m in ms:
            s = self.sample_for(getattr(m, "raw_path", ""), m.label) or name
            if s.lower() == name.lower():
                keep.append(m)
            else:
                other.append(s)
        note = (f"Only the files of {name}; those of {', '.join(dict.fromkeys(other))} are left out "
                "(highlight one of them to do the same for it)." if other else "")
        return keep, note

    def _ask_warnings(self, ms, title: str, question: str):
        """Plausibility warnings of ``ms`` after the user agreed to go on; None if not."""
        warn = quality_warnings(ms, self.technique) + self._thickness_warnings(ms)
        if warn and QMessageBox.question(
                self.parent, title, "This evaluation looks unreliable:\n\n• " + "\n• ".join(warn) + f"\n\n{question}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return None
        return warn

    # ----------------------------------------------------------- archive
    def on_archive(self):
        """Store the evaluated data of this tab on the (chair) drive and note where it is."""
        from evalprog.db import archive as ar, elab
        from PySide6.QtWidgets import QApplication
        import tempfile
        name = self.sample()
        if not name:
            QMessageBox.information(self.parent, "Archive", "Enter the sample name first.")
            return
        if not self._sample_ok(name):          # no new sample from a typo
            r = ask_sample(self.parent, self.technique, self._source, name, self.cb_type.currentText())
            if r is None:
                return
            self._apply_choice(*r)
            name = self.sample()
        root = archive_root(self.parent)
        if not root:
            return
        try:
            ms = self.build()
        except ValueError as exc:
            QMessageBox.information(self.parent, "Archive", str(exc))
            return
        except Exception as exc:
            show_error(self.parent, "Archive", exc)
            return
        ms = ms if isinstance(ms, list) else [ms]
        loose = self._unassigned(ms)
        if loose and not self._ask_files(loose):
            return
        ms, other = self._of_sample(ms, name)
        if not ms:
            QMessageBox.information(self.parent, "Archive", f"No evaluated file of {name} in this tab.")
            return
        warn = self._ask_warnings(ms, "Archive", "Archive it anyway?")
        if warn is None:
            return
        db = current_db()
        s = db.get_sample(name) or {}
        series = s.get("series") or None
        for m in ms:
            m.sample, m.technique = name, m.technique or self.technique
            m.sample_type = self.cb_type.currentText()
            if self.ed_note.text().strip():
                m.notes = self.ed_note.text().strip()
            if warn:
                m.notes = ((m.notes or "") + " ⚠ " + "; ".join(warn)).strip()
        fig = None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            try:
                fig = Path(tempfile.gettempdir()) / f"evalprog_{os_getpid()}.png"
                save_canvas(self.figure(), fig, 200)
            except Exception:
                fig = None
            res = ar.archive(root, ms, fig, series)
            files = [(role, str(p)) for role, p in res.files]
            for m in ms:
                m.files = files
            if not s:
                db.ensure_sample(name, self.cb_type.currentText())
            if not (db.get_sample(name) or {}).get("series"):
                db.update_sample(name, series=ar.series_of(name, series))
            raws = []
            with db.batch():
                for m in ms:
                    m.raw_path = original_raw(m.raw_path)    # opened from the chair-drive copy
                    ctl = _controls_of(self.parent)
                    if ctl:
                        m.settings = dict(m.settings or {}, _controls=ctl)
                    evaluated.attach(m)
                    mid = db.save_measurement(m, replace=self.chk_replace.isChecked())
                    if m.raw_path and Path(m.raw_path).parent.exists() and not getattr(db, "offline", False):
                        raws.append((mid, m.sample, (db.get_sample(m.sample) or {}).get("series"), m.technique,
                                     m.raw_path))
            self.marks.saved()
            self._keep_raw(db, raws)
            overview = ar.series_overview(db, root, name, series)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            show_error(self.parent, "Archive", exc)
            return
        finally:
            if fig is not None:
                try:
                    fig.unlink()
                except OSError:
                    pass
        folder = ar.sample_folder(root, name, series)
        msg = [f"Archived to <b>{ar.unc_path(folder)}</b> "
               f"(version {max(res.versions.values()) if res.versions else 1}"
               + (f", {res.unchanged} unchanged" if res.unchanged else "") + ")"]
        cfg = elab.load_config()
        loc = (db.get_sample(name) or {})
        if self.chk_loc.isChecked() and loc.get("elab_id") and elab.is_configured(cfg):
            try:
                para = elab.location_html(ar.unc_path(folder), ar.unc_path(overview[0]) if overview else None,
                                          drive_path=folder)
                changed = elab.Client(cfg).update_location(loc.get("elab_kind") or "experiments",
                                                           int(loc["elab_id"]), para)
                msg.append("elabFTW: data location " + ("written to the top of the entry" if changed
                                                         else "already up to date"))
            except Exception as exc:
                msg.append(f"elabFTW location not written: {exc}")
        elif self.chk_loc.isChecked() and not loc.get("elab_id"):
            msg.append("no elabFTW entry linked to this sample")
        QApplication.restoreOverrideCursor()
        if other:
            msg.append(other)
        self.lbl.setText("<br>".join(msg))
        changed_soon()

    # ------------------------------------------------------------ elabFTW
    def export_technique(self) -> str:
        """Technique of the evaluation sent to elabFTW (section, parameters, results, place)."""
        try:
            return (self._kind() if self._kind else None) or self.technique
        except Exception:  # noqa: BLE001
            return self.technique

    def _retag(self, ms):
        """The measurements as an evaluation of the exported kind (same data, other technique)."""
        tech = self.export_technique()
        if tech == self.technique:
            return ms
        import copy
        ms = [copy.copy(m) for m in ms]
        for m in ms:
            if m.technique in (self.technique, "", None):   # not e.g. the R(T) curves of the R(H) tab
                m.technique = tech
        return ms

    def labbook_row(self, ms, title: str, note: str = "", user: str = "", with_results: bool = True):
        """The lab book row of this export: same structure for every tab; which parameters and
        results it shows is set per technique in ``evalprog/db/labbook_config.py``."""
        from evalprog.db import archive as ar, labbook
        data = [ar.unc_path(m.raw_path) for m in ms if m.raw_path]
        archive = self._archive_folders(ms)
        tech = self.export_technique()
        ms = self._retag(ms)
        return labbook.build_row(tech, ms, title, note=note, user=user, data=data,
                                 with_results=with_results, archive=archive)

    def _archive_folders(self, ms) -> list:
        """Folders on the chair drive where these evaluations were archived (from the database)."""
        from evalprog.db import archive as ar
        name = self.sample()
        if not name:
            return []
        out = []
        try:
            db = current_db()
            for m in ms:
                mid = db.find_measurement(name, m.technique or self.technique, m.raw_path, m.label)
                for role, path in (db.files(mid) if mid else []):
                    if role in ("results csv", "curves csv", "figure"):
                        out.append(ar.unc_path(Path(path).parent))
        except Exception:  # noqa: BLE001
            return []
        return list(dict.fromkeys(out))

    def on_elab(self):
        from evalprog.db import elab
        if not elab.is_configured():
            QMessageBox.information(self.parent, "elabFTW", "Set up the elabFTW connection first "
                                    "(Database tab → elabFTW → Connection …).")
            return
        try:
            ms = self.build()
        except Exception as exc:
            QMessageBox.information(self.parent, "elabFTW", str(exc))
            return
        ms = ms if isinstance(ms, list) else [ms]
        from .elab_dialog import ElabTargetDialog
        cfg = elab.load_config()
        client = elab.Client(cfg)
        sample = self.sample()
        other = ""
        warn = self._ask_warnings(ms, "elabFTW", "Write it into the lab book anyway?")
        if warn is None:
            return
        if sample:
            ms, other = self._of_sample(ms, sample)
            if not ms:
                QMessageBox.information(self.parent, "elabFTW", f"No evaluated file of {sample} in this tab.")
                return
            if other:
                QMessageBox.information(self.parent, "elabFTW", other)
        s = current_db().get_sample(sample) if sample else None
        src = next((Path(m.raw_path).name for m in ms if m.raw_path), "")
        default_title = (self.title() if self.title else "") or (f"{self.export_technique()}: {src}" if src else self.export_technique())
        from evalprog.db import labbook_config as lcfg
        thin = bool(lcfg.thin_film_slot(self.export_technique()))
        long_title = default_title                # as earlier versions wrote it
        # a new entry of a thin-film method is the sample entry itself; every other new entry is a
        # measurement entry '<Probe> – <Messart> – <Datum>' (LABBOOK_STYLE.md 1)
        from evalprog.db import labbook as lb
        default_title = lb.short_title(long_title, self.export_technique(), [m.raw_path for m in ms], thin)
        new_title = sample if (thin or not sample) else \
            " – ".join(x for x in (sample, self.export_technique(), lb.day_of(ms)) if x)
        new_tags = ", ".join(x for x in (sample, self.export_technique(), lb.mp_of(ms)) if x)
        from evalprog.db import archive as ar
        data = [ar.unc_path(m.raw_path) for m in ms if m.raw_path]
        titles = [default_title, long_title, *(lb.file_stem(d) for d in data[:1])]
        if lb.mp_of(ms):
            titles += [f"{lb.mp_of(ms)} · Auswertung: {x}" for x in titles]

        def same(body, thin_entry):               # Ref of this evaluation if the entry has it already
            return lb.find_ref(body, titles, data, thin=thin_entry)

        dlg = ElabTargetDialog(client, default_title, sample, (s or {}).get("elab_id"), self.parent,
                               template=lcfg.THIN_FILM["template"] if thin else "",
                               new_title=new_title, new_tags=new_tags, technique=self.export_technique(),
                               same=same)
        if not dlg.exec():
            return
        import tempfile
        from PySide6.QtWidgets import QApplication
        fig_paths = []
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            new = dlg.new_entry()
            if new:
                kind, eid = "experiments", client.create_experiment(**new)
            else:
                kind, eid = dlg.target()
            from evalprog.db import labbook
            note = "\n".join(x for x in (dlg.ed_comment.toPlainText().strip(),
                                        "⚠ Auswertung prüfen: " + "; ".join(warn) if warn else "") if x)
            row = self.labbook_row(ms, dlg.ed_title.text().strip(), note,
                                   dlg.user_name(), with_results=dlg.chk_res.isChecked())
            row.group, row.replace = dlg.group(), dlg.replace_ref()
            if dlg.chk_fig.isChecked():
                p = Path(tempfile.gettempdir()) / labbook.figure_name(sample, row.technique, row.when, row.mp)
                fig_paths = self._labbook_paths(p, ms)
            link = elab.append_row(cfg, kind, eid, row, fig_paths, client=client)
            self._connect_entry(client, kind, eid, s, sample, row, new is not None)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            show_error(self.parent, "elabFTW", exc)
            return
        finally:
            for p in fig_paths:
                try:
                    p.unlink()
                except OSError:
                    pass
        QApplication.restoreOverrideCursor()
        sub = ""
        if new and thin and sample:          # a new thin-film sample: did it take a substrate from the stock?
            from .substrate_prompt import ask_new_sample
            sub = ask_new_sample(self.parent, sample, client)
        self.lbl.setText(f'Added to elabFTW ({row.placed}): <a href="{link}">{link}</a>'
                         + (f"; substrate: {sub}" if sub else ""))
        self.lbl.setOpenExternalLinks(True)
        if dlg.chk_attach.isChecked():
            # link of the entry and of the row (Ref): the Database tab opens the lab book from them
            files = [("elabFTW entry", link), ("elabFTW row", f"{link}#{row.ref}")]
            if self.chk_auto.isChecked():
                self._save(silent=True, files=files)
            else:
                self._attach_only(files, note=False)

    def _connect_entry(self, client, kind, eid, sample_row, sample, row, is_new):
        """Link a measurement entry with the sample entry and tag it (best effort, never fails the export)."""
        try:
            tags = [x for x in (sample, row.technique, row.mp) if x]
            if not is_new:
                client.add_tags(kind, eid, tags)
            from evalprog.db import labbook_config as lcfg
            sid = (sample_row or {}).get("elab_id")
            if sid and not lcfg.thin_film_slot(row.technique) and not (
                    int(sid) == int(eid) and ((sample_row or {}).get("elab_kind") or "experiments") == kind):
                client.link_entries(kind, eid, (sample_row or {}).get("elab_kind") or "experiments", int(sid))
        except Exception:  # noqa: BLE001
            pass


    def _labbook_paths(self, path, ms) -> list:
        """The PNG file(s) of the lab book row."""
        if self.labbook_figures is None:
            return [self._labbook_figure(path, ms)]
        return [save_canvas(fig, path if i == 0 else path.with_name(f"{path.stem}_{i + 1}{path.suffix}"), 150)
                for i, fig in enumerate(self.labbook_figures())]

    def _labbook_figure(self, path, ms):
        """PNG for the lab book: only the main panel with the key results as a label, if the tab
        names its main panel and it is shown; else the whole figure."""
        from evalprog.core.export import save_main_axes
        from evalprog.db import labbook
        fig = self.figure()
        ax = None
        if self.main_axes is not None:
            try:
                ax = self.main_axes()
            except Exception:  # noqa: BLE001
                ax = None
        if ax is None or ax.figure is not fig:
            return save_canvas(fig, path, 150)
        return save_main_axes(fig, ax, path, 150, labbook.key_lines(self.export_technique(), self._retag(ms)))


def os_getpid() -> int:
    import os
    return os.getpid()


def file_date(path) -> str | None:
    """Measurement date (ISO): from the file name (20261226_1405…), else the modification time of
    the raw file. Works for the names of single lock-ins / sections of a file too."""
    try:
        from datetime import datetime
        from evalprog.core.harmonics import real_path
        m = re.search(r"(?<!\d)(20\d\d)[-_]?(\d\d)[-_]?(\d\d)(?:[-_T]?(\d\d)[-_:]?(\d\d)(?:[-_:]?(\d\d))?)?(?!\d)",
                      Path(path).name)
        if m:
            try:
                return datetime(*(int(x or 0) for x in m.groups())).isoformat(timespec="seconds")
            except ValueError:            # digits that are no date
                pass
        return datetime.fromtimestamp(real_path(path).stat().st_mtime).isoformat(timespec="seconds")
    except (OSError, TypeError, ValueError):
        return None


class NavBar:
    """'Database & lab book' bar of a tab that saves nothing itself (Phase diagram, Planer,
    Crystal growth): the sample it shows and the links to the Database tab and the lab book."""

    def __init__(self, parent, sample: Callable[[], str]):
        from PySide6.QtWidgets import QGroupBox, QLabel
        self.parent, self.sample = parent, sample
        self.group = QGroupBox("Database && lab book")
        self.group.setObjectName("dbBar")
        h = QHBoxLayout(self.group)
        h.setContentsMargins(8, 4, 8, 4)
        self.lbl = QLabel("")
        b_db, b_lab = QPushButton("→ Database"), QPushButton("→ Lab book")
        b_db.setToolTip("Saved measurements of this sample in the Database tab")
        b_lab.setToolTip("elabFTW entry of this sample")
        b_db.clicked.connect(lambda: goto_database(self.parent, self.sample()))
        b_lab.clicked.connect(lambda: goto_labbook(self.parent, self.sample()))
        h.addWidget(self.lbl)
        h.addStretch(1)
        h.addWidget(b_db)
        h.addWidget(b_lab)
        t = QTimer(self.group)
        t.setInterval(700)
        t.timeout.connect(self._refresh)
        t.start()
        self._refresh()

    def _refresh(self):
        try:
            name = self.sample() or ""
        except Exception:
            name = ""
        k = known_sample(name)
        self.lbl.setText(f"Sample: <b>{k}</b>" if k else
                         (f"Sample: {name} (not in the database)" if name else "No sample selected"))

    def to_bar(self):
        return self.group
