"""Database tab: browse, filter and sort all saved measurements, compare them."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressDialog, QPushButton,
                               QSplitter, QTableView, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from evalprog.core.harmonics import real_path
from evalprog.db import elab
from evalprog.db.overview import default_columns, per_sample
from evalprog.db.store import BASE_COLUMNS, SAMPLE_TYPES, TECHNIQUES, ConflictError, Database

from . import column_picker
from .common import _THREADS
from .db_widgets import BUS, NOT_BACKED_UP, archive_root, chair_root, current_db, db_status
from .widgets import PlotWidget, combo, fmt, group, hbox, info_label, scroll_panel, settings, show_error, spin

PRECURSOR_COL = "precursors"
MEASUREMENT_COLUMNS = {"id", "technique", "date", "backup", "label", "measured_at", "saved_at", "raw_path", "files"}
OPS = ["=", "≠", "<", "≤", ">", "≥", "contains", "is set", "is empty"]
NORMALISE = ["none", "max = 1", "min-max", "at x (value below)"]
COLORS = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:pink",
          "tab:gray", "tab:olive", "tab:cyan"]


def _not_backed_up(db, full) -> set:
    """Ids of measurements whose raw file is neither on the chair drive nor copied there."""
    from evalprog.db import push
    root, out, manifests = chair_root(), set(), {}
    if not root or not len(full) or getattr(db, "offline", False) or not Path(root).is_dir():
        return out
    recorded: dict = {}
    for mid, path in db.con.execute("SELECT measurement_id, path FROM files WHERE role = 'raw data copy'"):
        recorded.setdefault(mid, []).append(path)
    series = {n: s for n, s in db.con.execute("SELECT name, series FROM samples")}
    m = full[full["id"].notna()]
    for mid, sample, raw in zip(m["id"], m["sample"], m["raw_path"]):
        if isinstance(raw, str) and raw and push.backed_up(root, sample, raw, recorded.get(int(mid), ()),
                                                           series.get(sample), manifests, checked=True) is False:
            out.add(mid)
    return out


def datetime_now() -> str:
    from datetime import datetime
    return f"{datetime.now():%H:%M:%S}"


# ------------------------------------------------------------------ model
class FrameModel(QAbstractTableModel):
    """Read-only pandas DataFrame model; sorting is numeric where possible."""

    def __init__(self, df=None):
        super().__init__()
        self.checks: dict = {}           # measurement id -> warnings (not "flags": a method of the model, Qt crashes)
        self._set(df if df is not None else pd.DataFrame())

    def _set(self, df):
        # cell values as a plain object array: df.iat per cell copies df.attrs (the column
        # groups) every time – 120 000 cells took 30 s in resizeColumnsToContents
        self.df = df
        self._vals = df.to_numpy(dtype=object)
        key = "ids" if "ids" in df.columns else "id" if "id" in df.columns else None
        # warnings of each row (see evalprog.db.quality), from the measurements it consists of
        self._warn = [list(dict.fromkeys(w for i in (v if isinstance(v, (list, tuple)) else [v])
                                         for w in self.checks.get(i, []))) for v in df[key]] \
            if key and self.checks else []

    def set_frame(self, df):
        self.beginResetModel()
        self._set(df.reset_index(drop=True))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._vals[index.row(), index.column()]
        warn = self._warn[index.row()] if self._warn else []
        if warn and self.df.columns[index.column()] == "sample":
            if role == Qt.DisplayRole:
                return f"⚠ {v}"
            if role == Qt.ForegroundRole:
                return QColor("#b35c00")
            if role == Qt.ToolTipRole:
                return "Check this evaluation:\n• " + "\n• ".join(warn)
        if role == Qt.DisplayRole:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return ""
            if isinstance(v, (float, np.floating)):
                return fmt(float(v))
            return str(v)
        if role == Qt.ToolTipRole and isinstance(v, str) and len(v) > 30:
            return v
        if role == Qt.TextAlignmentRole and isinstance(v, (int, float, np.number)):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return str(self.df.columns[section])
            return str(section + 1)
        return None

    def sort(self, column, order=Qt.AscendingOrder):
        if self.df.empty:
            return
        col = self.df.columns[column]
        self.layoutAboutToBeChanged.emit()
        key = pd.to_numeric(self.df[col], errors="coerce")
        if key.notna().sum() < self.df[col].notna().sum():
            key = self.df[col].astype(str).str.lower()
        idx = key.sort_values(ascending=order == Qt.AscendingOrder, na_position="last", kind="stable").index
        self._set(self.df.loc[idx].reset_index(drop=True))
        self.layoutChanged.emit()


# ----------------------------------------------------------------- filters
def apply_filter(df: pd.DataFrame, col: str, op: str, value: str) -> pd.DataFrame:
    if col not in df.columns:
        return df
    s = df[col]
    if op == "is set":
        return df[s.notna() & (s.astype(str) != "")]
    if op == "is empty":
        return df[s.isna() | (s.astype(str) == "")]
    if op == "contains":
        return df[s.astype(str).str.contains(value, case=False, regex=False, na=False)]
    num = pd.to_numeric(s, errors="coerce")
    try:
        v = float(value.replace(",", "."))
    except ValueError:
        v = None
    if v is not None and num.notna().any():
        m = {"=": num == v, "≠": num != v, "<": num < v, "≤": num <= v, ">": num > v, "≥": num >= v}[op]
        return df[m.fillna(False)]
    st = s.astype(str).str.lower()
    val = value.lower()
    m = {"=": st == val, "≠": st != val, "<": st < val, "≤": st <= val, ">": st > val, "≥": st >= val}[op]
    return df[m]


class FilterRow(QWidget):
    changed = Signal()
    removed = Signal(object)

    def __init__(self, columns):
        super().__init__()
        self.cb_col = combo(columns, editable=True)
        self.cb_col.setMinimumWidth(130)
        self.cb_op = combo(OPS)
        self.ed_val = QLineEdit()
        self.ed_val.setPlaceholderText("value")
        b = QPushButton("✕")
        b.setFixedWidth(26)
        b.clicked.connect(lambda: self.removed.emit(self))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.cb_col, self.cb_op, self.ed_val, b):
            lay.addWidget(w)
        self.cb_col.currentTextChanged.connect(self.changed)
        self.cb_op.currentIndexChanged.connect(self.changed)
        self.ed_val.editingFinished.connect(self.changed)

    def set_columns(self, columns):
        cur = self.cb_col.currentText()
        self.cb_col.blockSignals(True)
        self.cb_col.clear()
        self.cb_col.addItems(columns)
        self.cb_col.setCurrentText(cur)
        self.cb_col.blockSignals(False)

    def apply(self, df):
        return apply_filter(df, self.cb_col.currentText(), self.cb_op.currentText(), self.ed_val.text().strip())


# ------------------------------------------------------------ sample dialog
class SampleDialog(QDialog):
    """Edit a sample: type, material, film fields, parameters."""

    def __init__(self, db: Database, name: str, parent=None):
        super().__init__(parent)
        self.db = db
        self.name = name
        s = db.get_sample(name) or {}
        self._updated = s.get("updated")         # to detect edits by someone else meanwhile
        self.setWindowTitle(f"Sample {name}")
        self.resize(640, 760)
        form = QFormLayout()
        self.ed_name = QLineEdit(name)
        self.cb_type = combo(SAMPLE_TYPES, s.get("sample_type") or "thin film", editable=True)
        self.ed_mat = QLineEdit(s.get("material") or "")
        self.ed_sub = QLineEdit(s.get("substrate") or "")
        self.ed_or = QLineEdit(s.get("orientation") or "")
        self.ed_t = QLineEdit("" if s.get("thickness_nm") is None else fmt(s["thickness_nm"]))
        from evalprog.db.archive import series_of
        self.ed_series = QLineEdit(s.get("series") or "")
        self.ed_series.setPlaceholderText(f"{series_of(name)}  (from the name; sets the archive folder)")
        self.ed_parent = QLineEdit(s.get("parent") or "")
        self.ed_parent.setPlaceholderText("e.g. parent crystal of a lamella")
        self.ed_notes = QPlainTextEdit(s.get("notes") or "")
        self.ed_notes.setMaximumHeight(70)
        for lab, w in (("Name", self.ed_name), ("Type", self.cb_type), ("Material", self.ed_mat),
                       ("Substrate (films)", self.ed_sub), ("Orientation", self.ed_or),
                       ("Thickness (nm)", self.ed_t), ("Sample series", self.ed_series),
                       ("Parent sample", self.ed_parent), ("Notes", self.ed_notes)):
            form.addRow(lab, w)
        self._build_structure(form, s)
        if s.get("elab_id"):
            form.addRow("elabFTW", QLabel(f"{s.get('elab_kind')} #{s['elab_id']}, modified {s.get('elab_modified')}"))
        self.params = QTableWidget(0, 4)
        self.params.setHorizontalHeaderLabels(["Parameter", "Value", "Unit", "Source"])
        self.params.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for _, r in db.get_params(name).iterrows():
            self._add_param(r["key"], r["value"], r["unit"], r["source"])
        b_add = QPushButton("Add parameter")
        b_add.clicked.connect(lambda: self._add_param("", "", "", "manual"))
        b_del = QPushButton("Remove selected")
        b_del.clicked.connect(lambda: [self.params.removeRow(i.row()) for i in
                                       sorted(self.params.selectionModel().selectedRows(), key=lambda i: -i.row())])
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("Parameters (synthesis etc.; elabFTW values are replaced by the next sync)"))
        lay.addWidget(self.params)
        lay.addWidget(hbox(b_add, b_del))
        lay.addWidget(bb)

    # characterization: structure, bulk lattice, growth
    STRUCT_LABELS = [("structure_type", "Structure type"), ("crystal_system", "Crystal system"),
                     ("space_group", "Space group"), ("bulk_a", "Bulk a (Å)"), ("bulk_b", "Bulk b (Å)"),
                     ("bulk_c", "Bulk c (Å)"), ("growth_method", "Growth method"), ("cap_layer", "Capping layer")]

    def _build_structure(self, form, s):
        self.struct_ed = {}
        box = QGroupBox("Structure and growth")
        grid = QGridLayout(box)
        for i, (key, lab) in enumerate(self.STRUCT_LABELS):
            v = s.get(key)
            ed = QLineEdit("" if v is None else (fmt(v) if isinstance(v, float) else str(v)))
            self.struct_ed[key] = ed
            r, c = divmod(i, 2)
            grid.addWidget(QLabel(lab), r, 2 * c)
            grid.addWidget(ed, r, 2 * c + 1)
        b_fill = QPushButton("Fill empty fields from the materials database")
        b_fill.setToolTip("Structure, space group and bulk lattice parameters of the material "
                          "(materials/data/structures.json, extend in ~/.evaluation_program/structures.json). "
                          "Empty fields are shown with these values in the table anyway.")
        b_fill.clicked.connect(self._fill_structure)
        self.lbl_struct = QLabel("")
        self.lbl_struct.setWordWrap(True)
        n = (len(self.STRUCT_LABELS) + 1) // 2
        grid.addWidget(b_fill, n, 0, 1, 4)
        grid.addWidget(self.lbl_struct, n + 1, 0, 1, 4)
        form.addRow(box)
        self.ed_mat.textChanged.connect(self._structure_hints)
        self.ed_sub.textChanged.connect(self._structure_hints)
        self.ed_or.textChanged.connect(self._structure_hints)
        self._structure_hints()

    def _structure_hints(self, *_):
        from evalprog.materials.structure import lattice_mismatch, structure_info
        info = structure_info(self.ed_mat.text())
        for key, ed in self.struct_ed.items():
            v = info.get(key)
            ed.setPlaceholderText("" if v is None else f"{fmt(v) if isinstance(v, float) else v}  (materials database)")
        mm = lattice_mismatch(self.ed_mat.text(), self.ed_sub.text(), self.ed_or.text())
        parts = []
        if mm is not None:
            parts.append(f"lattice mismatch to the substrate: {mm:+.2f} % ({'tensile' if mm > 0 else 'compressive'})")
        if info.get("note"):
            parts.append(info["note"])
        if not info and self.ed_mat.text().strip():
            parts.append("material not in the materials database")
        self.lbl_struct.setText("; ".join(parts))

    def _fill_structure(self):
        from evalprog.materials.structure import structure_info
        info = structure_info(self.ed_mat.text())
        for key, ed in self.struct_ed.items():
            v = info.get(key)
            if v is not None and not ed.text().strip():
                ed.setText(fmt(v) if isinstance(v, float) else str(v))

    def _structure_fields(self) -> dict:
        out = {}
        for key, ed in self.struct_ed.items():
            t = ed.text().strip()
            if key.startswith("bulk_") and t:
                out[key] = float(t.replace(",", "."))
            else:
                out[key] = t or None
        return out

    def _add_param(self, k, v, u, src):
        i = self.params.rowCount()
        self.params.insertRow(i)
        for j, x in enumerate((k, v, u, src)):
            it = QTableWidgetItem("" if x is None else str(x))
            if j == 3:
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.params.setItem(i, j, it)

    def accept(self):
        try:
            t = self.ed_t.text().strip().replace(",", ".")
            fields = dict(sample_type=self.cb_type.currentText(),
                          material=self.ed_mat.text().strip() or None,
                          substrate=self.ed_sub.text().strip() or None,
                          orientation=self.ed_or.text().strip() or None,
                          thickness_nm=float(t) if t else None,
                          series=self.ed_series.text().strip() or None,
                          parent=self.ed_parent.text().strip() or None,
                          notes=self.ed_notes.toPlainText().strip() or None,
                          **self._structure_fields())
            try:
                self.db.update_sample(self.name, expected_updated=self._updated, **fields)
            except ConflictError as exc:
                if QMessageBox.question(self, "Sample changed meanwhile",
                                        f"{exc}\n\nSave your version anyway (overwrites the other changes)? "
                                        "Choose No to keep the other version and close this window.") \
                        != QMessageBox.Yes:
                    super().reject()
                    return
                self.db.update_sample(self.name, **fields)
            old = self.db.get_params(self.name)
            keep = set()
            by_src: dict[str, dict] = {}
            units = {}
            for i in range(self.params.rowCount()):
                k = (self.params.item(i, 0).text() if self.params.item(i, 0) else "").strip()
                if not k:
                    continue
                v = self.params.item(i, 1).text() if self.params.item(i, 1) else ""
                u = self.params.item(i, 2).text() if self.params.item(i, 2) else ""
                src = (self.params.item(i, 3).text() if self.params.item(i, 3) else "") or "manual"
                by_src.setdefault(src, {})[k] = v
                units[k] = u
                keep.add(k)
            removed = {k: None for k in old["key"] if k not in keep}
            if removed:
                self.db.set_params(self.name, removed)
            for src, p in by_src.items():
                self.db.set_params(self.name, p, source=src, units=units)
            new = self.ed_name.text().strip()
            if new and new != self.name:
                if self.db.get_sample(new) and QMessageBox.question(
                        self, "Merge samples", f"{new} exists already. Merge {self.name} into {new}?") \
                        != QMessageBox.Yes:
                    return
                self.db.rename_sample(self.name, new)
        except Exception as exc:
            show_error(self, "Save sample", exc)
            return
        super().accept()


class ElabDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("elabFTW connection")
        cfg = elab.load_config()
        self.ed_url = QLineEdit(cfg["url"])
        self.ed_url.setPlaceholderText("https://elab.example.org")
        self.ed_key = QLineEdit(cfg["api_key"])
        self.ed_key.setEchoMode(QLineEdit.Password)
        self.ed_cats = QLineEdit(", ".join(cfg.get("categories") or []))
        self.ed_cats.setPlaceholderText("empty = all categories")
        self.chk_items = QCheckBox("also read items (resources)")
        self.chk_items.setChecked("items" in (cfg.get("entities") or []))
        self.chk_ssl = QCheckBox("verify SSL certificate")
        self.chk_ssl.setChecked(bool(cfg.get("verify_ssl", True)))
        self.chk_auto = QCheckBox("check automatically once a day")
        self.chk_auto.setChecked(bool(cfg.get("auto_sync", True)))
        form = QFormLayout(self)
        form.addRow("Instance URL", self.ed_url)
        form.addRow("API key", self.ed_key)
        form.addRow("Categories", self.ed_cats)
        form.addRow(self.chk_items)
        form.addRow(self.chk_ssl)
        form.addRow(self.chk_auto)
        form.addRow(info_label(f"Stored in {elab.CONFIG_PATH} (outside the repository)."))
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self.cfg = cfg

    def accept(self):
        self.cfg.update(url=self.ed_url.text().strip(), api_key=self.ed_key.text().strip(),
                        categories=[c.strip() for c in self.ed_cats.text().split(",") if c.strip()],
                        entities=["experiments"] + (["items"] if self.chk_items.isChecked() else []),
                        verify_ssl=self.chk_ssl.isChecked(), auto_sync=self.chk_auto.isChecked())
        elab.save_config(self.cfg)
        super().accept()


# -------------------------------------------------------------- sync thread
class SyncWorker(QObject):
    finished = Signal(str, bool)     # message, ok

    def __init__(self, opener, force=False):
        super().__init__()
        self.opener, self.force = opener, force

    def run(self):
        db = None
        try:
            db = self.opener()            # own connection: sqlite objects are per thread
            if db.readonly:
                raise RuntimeError(db.readonly_reason)
            rep = elab.sync(db, force=self.force, log=None)
            if rep.kept:
                try:        # list of differing values next to the error log
                    from datetime import datetime
                    from evalprog.errlog import LOG_FILE
                    with open(LOG_FILE.with_name("elab_sync_kept.log"), "a", encoding="utf-8") as fh:
                        fh.write(f"{datetime.now():%Y-%m-%d %H:%M} elabFTW sync, hand-set values kept:\n"
                                 + "\n".join("  " + x for x in rep.kept) + "\n")
                except Exception:        # noqa: BLE001
                    pass
            self.finished.emit(f"elabFTW sync: {rep}", True)
        except Exception as exc:
            self.finished.emit(f"elabFTW sync failed: {exc}", False)
        finally:
            if db is not None:
                db.close()


class _SyncRelay(QObject):
    """Receives the end of the sync in the GUI thread (a plain function would run in the worker thread)."""

    def __init__(self, on_done, parent=None):
        super().__init__(parent)
        self._d = on_done

    @Slot(str, bool)
    def done(self, msg, ok):
        self._d(msg, ok)


def start_sync(owner, force=False, on_done=None):
    """Run a sync in a background thread; ``on_done(message, ok)``."""
    if getattr(owner, "_sync_thread", None) is not None:
        return False
    th = QThread(owner)
    w = SyncWorker(current_db().reopen, force)
    w.moveToThread(th)
    th.started.connect(w.run)

    def done(msg, ok):
        th.quit()
        th.wait()
        owner._sync_thread = None
        owner._sync_worker = None
        _THREADS.discard(th)
        relay.deleteLater()
        BUS.changed.emit()
        if on_done:
            on_done(msg, ok)

    relay = _SyncRelay(done, owner)          # 'done' touches widgets: main thread
    w.finished.connect(relay.done)
    owner._sync_thread, owner._sync_worker = th, w
    _THREADS.add(th)              # the program waits for it at its end
    th.start()
    return True


# -------------------------------------------------------------- push thread
class PushWorker(QObject):
    """Pushes samples to the chair drive in a background thread (see evalprog.db.push)."""
    progress = Signal(int, int, str)        # done, total, current item
    finished = Signal(list, str)            # reports, error message ('' if ok)

    def __init__(self, opener, samples, root):
        super().__init__()
        self.opener, self.samples, self.root = opener, list(samples), root
        self.cancel = False

    def run(self):
        from evalprog.db import archive as ar, push
        from .widgets import settings as _settings
        db = None
        reports, err = [], ""
        try:
            from evalprog.core.export import wait_exports
            wait_exports()                # figures still being written belong to the pushed files
            db = self.opener()            # own connection: sqlite objects are per thread
            t = push.FolderTransport(self.root)
            write_loc = str(_settings().value("archive_write_location", "true")).lower() == "true"
            for k, name in enumerate(self.samples):
                if self.cancel:
                    break
                pre = f"{name} ({k + 1}/{len(self.samples)}): " if len(self.samples) > 1 else f"{name}: "
                rep = push.push_sample(db, name, t, progress=lambda i, n, f: self.progress.emit(i, n, pre + f),
                                       cancelled=lambda: self.cancel)
                s = db.get_sample(name) or {}
                if write_loc and s.get("elab_id") and elab.is_configured() and not rep.cancelled:
                    try:
                        folder = ar.sample_folder(self.root, name, s.get("series") or None)
                        para = elab.location_html(ar.unc_path(folder), rep.overview or None, drive_path=folder)
                        changed = elab.Client(elab.load_config()).update_location(
                            s.get("elab_kind") or "experiments", int(s["elab_id"]), para)
                        rep.elab = "data location " + ("written to the top of the entry" if changed
                                                       else "already up to date")
                    except Exception as exc:
                        rep.elab = f"data location not written: {exc}"
                reports.append(rep)
        except Exception as exc:
            err = str(exc)
        finally:
            if db is not None:
                db.close()
        self.finished.emit(reports, err)


class _MainThreadRelay(QObject):
    """Receives worker signals in the GUI thread. Connecting a worker signal straight to a
    Python closure runs the closure in the worker thread (crashes when it touches widgets)."""

    def __init__(self, on_progress, on_done, parent=None):
        super().__init__(parent)
        self._p, self._d = on_progress, on_done

    @Slot(int, int, str)
    def progress(self, i, n, text):
        self._p(i, n, text)

    @Slot(list, str)
    def done(self, reports, err):
        self._d(reports, err)


# --------------------------------------------------------------------- tab
class DatabaseTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.full = pd.DataFrame()
        self.filters: list[FilterRow] = []
        self.only_sample = ""       # measurement view of one sample (double-click in the sample view)
        self._sync_thread = None
        self._push_thread = None
        self._build()
        self._stale = False
        BUS.changed.connect(self._on_db_changed)
        self.reload()

    def _on_db_changed(self):
        """After every save: reload the (large) table only if the tab is visible, otherwise
        when it is opened – saving in another tab must not wait for it."""
        if self.isVisible():
            self.reload()
        else:
            self._stale = True

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._stale:
            self.reload()
        from . import growth_booking      # here: growth_booking imports from the GUI modules
        growth_booking.check(self)

    # ------------------------------------------------------------------ UI
    def _build(self):
        panel, lay = scroll_panel(400)
        self.lbl_db = info_label("")
        b_db = QPushButton("Change database file …")
        b_db.clicked.connect(self.on_change_db)
        b_reload = QPushButton("Reload")
        b_reload.clicked.connect(self.reload)
        b_move = QPushButton("Database location (shared / this computer) …")
        b_move.setToolTip("Use a database shared with others on the chair drive (your database is copied "
                          "or merged there, with a backup), or one only on this computer")
        b_move.clicked.connect(self.on_move_db)
        self.lbl_arch = info_label("")
        b_arch = QPushButton("Change archive folder …")
        b_arch.clicked.connect(self.on_archive_root)
        lay.addWidget(group("Database", [self.lbl_db, hbox(b_db, b_reload), b_move]))
        self.b_push = QPushButton("Push sample to chair drive")
        self.b_push.setToolTip("Copies all measurements of the selected sample(s) to "
                               "<archive>/<series>/<sample>/<method>/: raw files (raw/), every evaluated or "
                               "exported file (evaluated/), results and curves from the database, sample info "
                               "and synthesis parameters. Pushing again only copies what is new or changed; "
                               "nothing on the drive is deleted or overwritten by a different file.")
        self.b_push.clicked.connect(self.on_push)
        self.lbl_push = info_label("")
        lay.addWidget(group("Archive of evaluated data", [self.lbl_arch, b_arch, self.b_push, self.lbl_push]))

        self.cb_view = combo(["per measurement", "per sample"])
        self.cb_view.setToolTip("per sample: one row per sample, results as '<technique>: <quantity>' "
                                "(latest saved value), synthesis parameters once")
        self.cb_view.setCurrentIndex(1)          # start with one row per sample
        self.cb_view.currentIndexChanged.connect(self._on_view)
        self.b_all = QPushButton("← All samples")
        self.b_all.clicked.connect(lambda: self.cb_view.setCurrentIndex(1))
        self.b_all.setVisible(False)
        self.cb_tech = combo(["all"] + TECHNIQUES)
        self.cb_stype = combo(["all"] + SAMPLE_TYPES)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("sample / material / file, e.g. CIO9, CIO12")
        self.chk_empty = QCheckBox("hide empty columns")
        self.chk_empty.setChecked(True)
        self.chk_syn = QCheckBox("all synthesis parameters")
        self.chk_syn.setToolTip("The key ones (T_Dep, T_Shutter, Dep volume, ...) are always shown")
        self.chk_details = QCheckBox("details (single peaks, fit quality, files, dates)")
        self.b_cols = QPushButton("Columns …")
        self.b_cols.setToolTip("Tick which columns to show and set their order (saved for your user)")
        self.b_cols.clicked.connect(self.on_columns)
        for w in (self.cb_tech, self.cb_stype):
            w.currentIndexChanged.connect(self.refilter)
        self.ed_search.textChanged.connect(self.refilter)
        self.chk_empty.toggled.connect(self.refilter)
        self.chk_syn.toggled.connect(self.refilter)
        self.chk_details.toggled.connect(self.refilter)
        self.filter_box = QVBoxLayout()
        self.filter_box.setSpacing(2)
        fw = QWidget()
        fw.setLayout(self.filter_box)
        b_add = QPushButton("+ parameter filter")
        b_add.clicked.connect(self.add_filter)
        lay.addWidget(group("Filter", [("View", self.cb_view), ("Technique", self.cb_tech), ("Sample type", self.cb_stype),
                                       ("Search", self.ed_search), self.b_all, fw, b_add]))
        lay.addWidget(group("Show", [self.chk_details, self.chk_syn, self.chk_empty, self.b_cols]))

        self.cb_curve = combo([])
        self.cb_norm = combo(NORMALISE)
        self.sp_normx = spin(300.0, -1e9, 1e9, 3, 1)
        self.sp_offset = spin(0.0, -1e12, 1e12, 3, 0.1)
        self.chk_logy = QCheckBox("log y")
        b_ov = QPushButton("Overlay curves of selected rows")
        b_ov.clicked.connect(self.on_overlay)
        lay.addWidget(group("Compare curves", [("Curve", self.cb_curve), ("Normalise", self.cb_norm),
                                               ("x for normalising", self.sp_normx),
                                               ("Waterfall offset", self.sp_offset), self.chk_logy, b_ov]))

        self.cb_x = combo([], editable=True)
        self.cb_y = combo([], editable=True)
        self.cb_group = combo(["sample", "technique", "material", "substrate", "sample_type", "none"])
        self.cb_group.setCurrentText("material")
        self.chk_sel = QCheckBox("only selected rows")
        b_sc = QPushButton("Plot y vs x")
        b_sc.clicked.connect(self.on_scatter)
        lay.addWidget(group("Compare parameters", [("x", self.cb_x), ("y", self.cb_y),
                                                   ("Colour by", self.cb_group), self.chk_sel, b_sc]))

        b_tab = QPushButton("Open selected in analysis tab")
        b_tab.setToolTip("Loads the raw file(s) of the selected rows into XRD / RSM / R(T) / R(H) / AFM")
        b_tab.clicked.connect(self.on_open_in_tab)
        b_files = QPushButton("Evaluated files …")
        b_files.clicked.connect(self.on_files)
        b_edit = QPushButton("Edit sample …")
        b_edit.clicked.connect(self.on_edit_sample)
        b_move = QPushButton("Assign to sample …")
        b_move.clicked.connect(self.on_assign)
        b_open = QPushButton("Raw file folder")
        b_open.clicked.connect(self.on_open_raw)
        b_del = QPushButton("Delete selected")
        b_del.clicked.connect(self.on_delete)
        b_csv = QPushButton("Export table (.csv)")
        b_csv.clicked.connect(self.on_export)
        b_lab = QPushButton("Open in eLab")
        b_lab.setToolTip("Opens the elabFTW entry into which the selected measurement was sent "
                         "(else the entry of its sample) in the browser")
        b_lab.clicked.connect(self.on_open_elab)
        b_chk = QPushButton("Check lab book entry …")
        b_chk.setToolTip("Compares the lab book entry of the selected sample with the database: rows nobody "
                         "knows, rows that vanished, rows without figure, newer evaluations, empty summary cells")
        b_chk.clicked.connect(self.on_check_labbook)
        b_thick = QPushButton("Check thicknesses …")
        b_thick.setToolTip("R(H) and R(T) entries evaluated with another thickness than the one of their sample, "
                           "and their conversion to it")
        b_thick.clicked.connect(self.on_check_thickness)
        lay.addWidget(group("Entries", [b_tab, hbox(b_files, b_open), hbox(b_edit, b_move), hbox(b_del, b_csv),
                                        hbox(b_lab, b_chk), b_thick]))
        self.open_in_tab = None     # set by the main window: callable(list of row dicts)

        b_sync = QPushButton("Sync now")
        b_sync.clicked.connect(lambda: self.on_sync(False))
        b_cfg = QPushButton("Connection …")
        b_cfg.clicked.connect(self.on_elab_settings)
        b_imp = QPushButton("Import elabFTW JSON export …")
        b_imp.clicked.connect(self.on_import_json)
        b_prec = QPushButton("Growth parameters / precursors …")
        b_prec.setToolTip("The growth table of the selected sample's elabFTW entry, laid out as in the lab "
                          "book: enter missing precursors (chemical from the elabFTW resources), weighed "
                          "masses, deposition volume, temperatures, ... Double-click a cell of the "
                          "'precursors' column does the same.")
        b_prec.clicked.connect(self.on_precursors)
        self.lbl_sync = info_label("")
        lay.addWidget(group("elabFTW (synthesis parameters)", [hbox(b_sync, b_cfg), b_imp, b_prec,
                                                                self.lbl_sync]))

        self.model = FrameModel()
        self.view = QTableView()
        self.view.horizontalHeader().setResizeContentsPrecision(60)   # widths from 60 rows, not all
        self.view.setModel(self.model)
        self.view.setSortingEnabled(True)
        self.view.horizontalHeader().setResizeContentsPrecision(60)      # column width from the first rows
        self.view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.view.setAlternatingRowColors(True)
        self.view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.view.horizontalHeader().setSectionsMovable(True)
        self.view.doubleClicked.connect(self._on_double_click)
        self.view.selectionModel().selectionChanged.connect(self._update_curve_names)
        self.lbl_count = QLabel("")
        self.plot = PlotWidget(figsize=(8, 5))
        self.ax = self.plot.figure.add_subplot(111)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.lbl_count)
        tl.addWidget(self.view)
        right = QSplitter(Qt.Vertical)
        right.addWidget(top)
        right.addWidget(self.plot)
        right.setSizes([450, 450])
        main = QHBoxLayout(self)
        main.addWidget(panel)
        main.addWidget(right, 1)

    # ---------------------------------------------------------------- data
    def reload(self):
        self._stale = False
        try:
            db = current_db()
            self.full = db.table(all_samples=True)     # lab-book samples without measurements too
            self._add_precursor_status(db)
            try:
                self.unsecured = _not_backed_up(db, self.full)
            except Exception:          # noqa: BLE001 - only a hint
                self.unsecured = set()
            try:
                from evalprog.db.quality import flagged
                self.model.checks = flagged(db)
            except Exception:
                self.model.checks = {}
            where = getattr(db, "shared_path", None) or db.path
            meas = self.full[self.full["id"].notna()]
            gaps = [f"{n} {what}" for n, what in (
                (int(meas["measured_at"].isna().sum()), "measurements without date"),
                (int(self.full.loc[self.full["substrate"].isna() | (self.full["substrate"] == ""), "sample"].nunique()),
                 "samples without substrate")) if n]
            self.lbl_db.setText(f"{where}<br>{db_status(db)}<br>{len(db.sample_names())} samples, "
                                f"{len(meas)} measurements" + (f"<br>Missing: {', '.join(gaps)}" if gaps else ""))
            ar_root = archive_root(self, ask=False)
            self.lbl_arch.setText(ar_root or "not set (asked at the first archiving)")
            last = db.get_meta("elab_last_sync")
            self.lbl_sync.setText(("not configured" if not elab.is_configured() else
                                   f"last sync: {last or 'never'}"))
        except Exception as exc:
            self.full = pd.DataFrame(columns=BASE_COLUMNS)
            self.lbl_db.setText(f"Cannot open database: {exc}")
        cols = list(self.full.columns)
        for f in self.filters:
            f.set_columns(cols)
        self.refilter()

    def per_sample_mode(self) -> bool:
        return self.cb_view.currentIndex() == 1

    def _on_view(self, *_):
        self.only_sample = ""
        self.b_all.setVisible(False)
        self.cb_group.setCurrentText("material" if self.per_sample_mode() else "sample")
        self.refilter()

    def _update_axes(self, df):
        num = [c for c in df.columns if c not in ("id", "files", "measurements", "ids")
               and pd.api.types.is_numeric_dtype(df[c])]
        dates = [] if self.per_sample_mode() else ["measured_at", "saved_at"]
        for cb, default in ((self.cb_x, "syn: T_Dep (°C)"), (self.cb_y, "XRD c mean (Å)")):
            cur = cb.currentText() or default
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(dates + num)
            cb.setCurrentText(cur)
            cb.blockSignals(False)

    def filtered(self) -> pd.DataFrame:
        df = self.full
        if df.empty:
            return df
        df = df.copy(deep=False)
        df.attrs = {}          # pandas copies attrs with every selection; the groups stay in self.full.attrs
        if not self.per_sample_mode():
            df = df[df["id"].notna()]               # rows of samples without measurements
            if self.only_sample:
                df = df[df["sample"].str.lower() == self.only_sample.lower()]
        if self.cb_tech.currentText() != "all":
            df = df[df["technique"] == self.cb_tech.currentText()]
        if self.cb_stype.currentText() != "all":
            df = df[df["sample_type"] == self.cb_stype.currentText()]
        terms = [t.strip().lower() for t in re.split(r"[,;]", self.ed_search.text()) if t.strip()]
        if terms:
            hay = (df["sample"].fillna("") + " " + df["material"].fillna("") + " " + df["substrate"].fillna("")
                   + " " + df["label"].fillna("") + " " + df["raw_path"].fillna("")).str.lower()
            m = pd.Series(False, index=df.index)
            for t in terms:
                m |= hay.str.contains(t, regex=False)
            df = df[m]
        for f in self.filters:
            # per sample: the values of one sample come from several measurements ('Tc > 5' and
            # 'd < 20' never hold in the same row), so these filters act in _frame()
            if not self._sample_filter(f):
                df = f.apply(df)
        return df

    def _sample_filter(self, f) -> bool:
        """Filter that acts on the finished sample rows (not on the single measurements)."""
        return self.per_sample_mode() and f.cb_col.currentText() not in MEASUREMENT_COLUMNS

    def _cols_key(self):
        return "db_columns_sample" if self.per_sample_mode() else "db_columns_measurement"

    def _default_columns(self, df) -> list:
        from evalprog import profile
        return profile.db_columns(default_columns(df, self.full.attrs, self.per_sample_mode(),
                                                  self.chk_details.isChecked(), self.chk_syn.isChecked()))

    def visible_columns(self, df) -> list:
        return column_picker.visible_columns(self._cols_key(), self._default_columns(df), list(df.columns))

    def on_columns(self):
        df = self._frame()
        all_cols = [c for c in df.columns if c not in ("id", "ids")]
        dlg = column_picker.ColumnPicker(all_cols, self.visible_columns(df), self.full.attrs,
                                         self._default_columns(df), self)
        if dlg.exec():
            column_picker.save_choice(self._cols_key(), None if dlg.reset else dlg.columns(), all_cols)
            self.refilter()

    def _frame(self):
        df = self.filtered()
        if self.per_sample_mode():
            df = per_sample(df)
            for f in self.filters:
                if self._sample_filter(f):
                    df = f.apply(df)
        elif "measured_at" in df.columns:
            # one date column: of the measurement, else (marked) of the saved evaluation
            measured = df["measured_at"].fillna("").astype(str).str[:10]
            saved = df["saved_at"].fillna("").astype(str).str[:10] + " (saved)"
            df = df.assign(date=measured.where(measured != "", saved))
        # ❗ raw file only on a USB stick / local disk (None, not '': the column hides if all is safe)
        bad = getattr(self, "unsecured", set())
        if bad and self.per_sample_mode() and "ids" in df.columns:
            def note(ids):
                n = sum(i in bad for i in ids)
                return f"❗ {n} of {len(ids)} not backed up" if n else None
            df = df.assign(backup=df["ids"].map(note))
        elif bad and not self.per_sample_mode() and "id" in df.columns:
            df = df.assign(backup=[NOT_BACKED_UP if i in bad else None for i in df["id"]])
        return df

    def show_sample(self, name: str):
        """All measurements of one sample (double-click in the sample view, '→ Database' of an
        analysis tab)."""
        self.cb_view.setCurrentIndex(0 if name else 1)
        self.cb_tech.setCurrentIndex(0)
        self.cb_stype.setCurrentIndex(0)
        self.ed_search.setText("")
        self.only_sample = name or ""
        self.b_all.setVisible(bool(name))
        self.refilter()

    def _drill_down(self, what: str) -> bool:
        """Sample view: an action on single measurements first shows those of the selected sample."""
        sel = self.selected_rows()
        if not self.per_sample_mode() or len(sel) != 1 or len(sel.iloc[0]["ids"]) < 2:
            return False
        self.show_sample(str(sel.iloc[0]["sample"]))
        self.lbl_count.setText(self.lbl_count.text() + f"<br><b>Select the measurement(s), then “{what}” again.</b>")
        return True

    def refilter(self, *_):
        df = self._frame()
        key = "ids" if self.per_sample_mode() else "id"
        nmeas = sum(len(i) for i in df["ids"]) if key == "ids" and key in df.columns else len(df)
        show = self.visible_columns(df)
        custom = column_picker.load_choice(self._cols_key())[0] is not None
        self.b_cols.setText("Columns … (custom)" if custom else "Columns …")
        if self.chk_empty.isChecked() and len(df):
            fixed = {"sample", "technique", "material", "substrate", "orientation"}
            show = [c for c in show if c in fixed or df[c].notna().any()]
        df = df[show + [key]] if key in df.columns else df[show]
        self.model.set_frame(df)
        self.view.resizeColumnsToContents()
        for i in range(self.model.columnCount()):
            if self.view.columnWidth(i) > 220:
                self.view.setColumnWidth(i, 220)
            self.view.setColumnHidden(i, str(df.columns[i]) in ("id", "ids"))
        if self.per_sample_mode():
            self.lbl_count.setText(f"{len(df)} samples ({nmeas} of {int(self.full['id'].notna().sum())} measurements) — "
                                   f"result columns show the latest saved value, double-click a row for its measurements")
        else:
            self.lbl_count.setText(f"{len(df)} of {int(self.full['id'].notna().sum())} measurements — click a header to sort, "
                                   f"double-click a row to open it"
                                   + (f" — {n0} samples without measurements (e.g. from the lab book) are "
                                      f"listed in the 'per sample' view"
                                      if (n0 := int(self.full.loc[self.full["id"].isna(), "sample"].nunique()))
                                      else ""))
        self._update_axes(df)
        self._update_curve_names()

    def add_filter(self):
        f = FilterRow(list(self.full.columns))
        f.changed.connect(self.refilter)
        f.removed.connect(self.remove_filter)
        self.filters.append(f)
        self.filter_box.addWidget(f)

    def remove_filter(self, f):
        self.filters.remove(f)
        f.setParent(None)
        f.deleteLater()
        self.refilter()

    def selected_rows(self) -> pd.DataFrame:
        """Selected rows as shown (measurements or samples)."""
        rows = sorted({i.row() for i in self.view.selectionModel().selectedRows()})
        return self.model.df.iloc[rows] if rows else self.model.df.iloc[[]]

    def selected(self) -> pd.DataFrame:
        """Selected measurements (in sample view: all filtered measurements of the selected samples)."""
        sel = self.selected_rows()
        if self.per_sample_mode():
            ids = [i for lst in sel.get("ids", []) for i in lst]
        else:
            ids = list(sel["id"]) if "id" in sel else []
        full = self.full.set_index("id", drop=False)
        return full.loc[[i for i in ids if i in full.index]].reset_index(drop=True)

    def _update_curve_names(self, *_):
        sel = self.selected()
        db = current_db()
        names = []
        for mid in sel["id"] if "id" in sel else []:
            for n in db.curve_names(int(mid)):
                if n not in names:
                    names.append(n)
        cur = self.cb_curve.currentText()
        self.cb_curve.clear()
        self.cb_curve.addItems(names)
        if cur in names:
            self.cb_curve.setCurrentText(cur)

    # -------------------------------------------------------------- plots
    def on_overlay(self):
        sel = self.selected()
        if sel.empty:
            QMessageBox.information(self, "Overlay", "Select rows in the table first (Ctrl/Shift-click).")
            return
        name = self.cb_curve.currentText()
        db = current_db()
        ax = self.ax
        self.plot.figure.clear()
        ax = self.ax = self.plot.figure.add_subplot(111)
        n = 0
        xl = yl = ""
        for _, r in sel.iterrows():
            curves = {c.name: c for c in db.curves(int(r["id"]))}
            c = curves.get(name) or (next(iter(curves.values())) if len(curves) == 1 else None)
            if c is None:
                continue
            x, y = np.asarray(c.x, float), np.asarray(c.y, float)
            norm = self.cb_norm.currentText()
            if norm == "max = 1":
                y = y / np.nanmax(np.abs(y))
            elif norm == "min-max":
                y = (y - np.nanmin(y)) / (np.nanmax(y) - np.nanmin(y))
            elif norm.startswith("at x"):
                i = np.nanargmin(np.abs(x - self.sp_normx.value()))
                y = y / y[i]
            y = y + n * self.sp_offset.value()
            lab = f"{r['sample']} {r['technique']}" + (f" {r['label']}" if r.get("label") else "")
            ax.plot(x, y, lw=1.1, color=COLORS[n % len(COLORS)], label=lab)
            xl, yl = c.x_label, c.y_label
            n += 1
        if not n:
            QMessageBox.information(self, "Overlay", f"None of the selected entries has a curve '{name}'.")
            return
        if self.chk_logy.isChecked():
            ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl + ("" if self.cb_norm.currentText() == "none" else " (normalised)"))
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
        self.plot.draw()

    def on_scatter(self):
        xc, yc = self.cb_x.currentText(), self.cb_y.currentText()
        if self.per_sample_mode():
            d = self.selected_rows() if self.chk_sel.isChecked() else self.model.df
            if xc not in d.columns or yc not in d.columns:
                QMessageBox.information(self, "Plot", "Choose existing columns for x and y.")
                return
        else:
            df = self.selected() if self.chk_sel.isChecked() else self.model.df
            if xc not in self.full.columns or yc not in self.full.columns:
                QMessageBox.information(self, "Plot", "Choose existing columns for x and y.")
                return
            # take values from the full table (the column may be hidden in the view)
            d = self.full.set_index("id").loc[df["id"]] if len(df) else self.full.iloc[[]]
        x = pd.to_datetime(d[xc], errors="coerce") if xc in ("measured_at", "saved_at") else \
            pd.to_numeric(d[xc], errors="coerce")
        y = pd.to_numeric(d[yc], errors="coerce")
        ok = x.notna() & y.notna()
        self.plot.figure.clear()
        ax = self.ax = self.plot.figure.add_subplot(111)
        g = self.cb_group.currentText()
        groups = d[g].fillna("–").astype(str) if g in d.columns else pd.Series("all", index=d.index)
        for k, key in enumerate(dict.fromkeys(groups[ok])):
            m = ok & (groups == key)
            ax.plot(x[m], y[m], "o", ms=6, color=COLORS[k % len(COLORS)], label=key)
            for xi, yi, s in zip(x[m], y[m], d.loc[m, "sample"]):
                ax.annotate(s, (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(xc)
        ax.set_ylabel(yc)
        ax.grid(alpha=0.25)
        if ok.any():
            ax.legend(fontsize=7)
        else:
            ax.set_title("no entries with both values")
        self.plot.draw()

    # ------------------------------------------------------------ entries
    def _one(self, what):
        sel = self.selected()
        if sel.empty:
            QMessageBox.information(self, what, "Select a row first.")
            return None
        return sel.iloc[0]

    # ------------------------------------------------------- precursors
    def _add_precursor_status(self, db):
        """Column 'precursors': 'complete' / 'missing: ...' for samples from elabFTW."""
        from evalprog.db import precursors
        try:
            st = precursors.status_by_sample(db)
        except Exception:
            return
        if not st or self.full.empty:
            return
        attrs = dict(self.full.attrs)
        self.full = self.full.copy()                               # in one piece again: faster from here on
        self.full[PRECURSOR_COL] = self.full["sample"].map(st)     # appended: base columns keep their place
        attrs["syn_key"] = [PRECURSOR_COL] + list(attrs.get("syn_key", []))   # shown by default
        self.full.attrs.update(attrs)

    def _on_double_click(self, index):
        col = str(self.model.df.columns[index.column()]) if index.isValid() else ""
        if col == PRECURSOR_COL:
            self.on_precursors()
        elif self.per_sample_mode():
            self.show_sample(str(self.model.df.iloc[index.row()]["sample"]))
        else:
            self.on_open_in_tab()

    def on_precursors(self):
        from .precursor_dialog import open_for
        db = current_db()
        sel = self.selected_rows()
        name = str(sel.iloc[0]["sample"]) if len(sel) else ""
        if not name:
            st = {}
            try:
                from evalprog.db import precursors
                st = precursors.status_by_sample(db)
            except Exception:
                pass
            names = sorted(st, key=lambda n: (st[n] == "complete", n))
            if not names:
                QMessageBox.information(self, "Precursors", "No samples from elabFTW in the database (sync first).")
                return
            items = [f"{n}  —  {st[n]}" for n in names]
            item, ok = QInputDialog.getItem(self, "Precursors", "Sample:", items, 0, False)
            if not ok:
                return
            name = names[items.index(item)]
        open_for(self, db, name)

    def on_check_thickness(self):
        from .thickness import MismatchDialog
        names = self._selected_samples()
        try:
            changed = MismatchDialog(current_db(), names[0] if len(names) == 1 else None, self).exec()
        except Exception as exc:
            show_error(self, "Check thicknesses", exc)
            return
        if changed:
            BUS.changed.emit()

    def on_edit_sample(self):
        names = self._selected_samples()          # also samples without measurements
        if not names:
            QMessageBox.information(self, "Edit sample", "Select a row first.")
        elif SampleDialog(current_db(), names[0], self).exec():
            BUS.changed.emit()

    def on_assign(self):
        sel = self.selected()
        if sel.empty:
            return
        db = current_db()
        name, ok = QInputDialog.getItem(self, "Assign to sample", "Sample (new name creates a sample):",
                                        db.sample_names(), editable=True)
        if not ok or not name.strip():
            return
        if self.per_sample_mode() and QMessageBox.question(
                self, "Assign to sample", f"Move all {len(sel)} measurement(s) of "
                f"{', '.join(self._selected_samples())} to {name.strip()}?") != QMessageBox.Yes:
            return
        try:
            for mid in sel["id"]:
                db.set_measurement_sample(int(mid), name.strip())
        except Exception as exc:
            show_error(self, "Assign to sample", exc)
        BUS.changed.emit()

    def on_open_raw(self):
        if self._drill_down("Raw file folder"):
            return
        r = self._one("Open raw file")
        if r is None:
            return
        p = r.get("raw_path")
        if not p or not real_path(p).exists():
            QMessageBox.information(self, "Open raw file", f"File not found:\n{p}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(p).parent)))

    def on_open_in_tab(self):
        if self._drill_down("Open selected in analysis tab"):
            return
        sel = self.selected()
        if sel.empty:
            QMessageBox.information(self, "Open in tab", "Select rows in the table first.")
            return
        rows = sel.to_dict("records")
        if rows and self.open_in_tab:          # reports missing files, takes chair-drive copies
            self.open_in_tab(rows)

    def on_files(self):
        if self._drill_down("Evaluated files …"):
            return
        r = self._one("Evaluated files")
        if r is None:
            return
        files = current_db().files(int(r["id"]))
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Files of {r['sample']} {r['technique']} {r.get('label') or ''}")
        dlg.resize(760, 320)
        lw = QListWidget()
        raw = r.get("raw_path")
        for role, path in ([("raw data", raw)] if raw else []) + files:
            ok = path.startswith(("http://", "https://")) or real_path(path).exists()
            it = QListWidgetItem(f"{role}:   {path}" + ("" if ok else "   (not found)"))
            it.setData(Qt.UserRole, path)
            lw.addItem(it)

        def open_(folder=False):
            it = lw.currentItem()
            if it is None:
                return
            if str(it.data(Qt.UserRole)).startswith(("http://", "https://")):
                QDesktopServices.openUrl(QUrl(it.data(Qt.UserRole)))
                return
            p = real_path(it.data(Qt.UserRole))
            target = p if (p.is_dir() or not folder) else p.parent
            if target.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

        lw.itemDoubleClicked.connect(lambda *_: open_())
        b1, b2 = QPushButton("Open"), QPushButton("Show in folder")
        b1.clicked.connect(lambda: open_())
        b2.clicked.connect(lambda: open_(True))
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel("Raw file and every file saved from the analysis tabs (double-click opens):"))
        v.addWidget(lw)
        v.addWidget(hbox(b1, b2))
        dlg.exec()

    def _selected_samples(self) -> list:
        rows = self.selected_rows()
        return list(dict.fromkeys(rows["sample"])) if "sample" in rows else []

    def _sample_entry(self, name: str):
        """(kind, id) of the elabFTW entry of a sample, or None."""
        s = current_db().get_sample(name) or {}
        return ((s.get("elab_kind") or "experiments"), int(s["elab_id"])) if s.get("elab_id") else None

    def on_open_elab(self):
        sel = self.selected()
        db = current_db()
        cfg = elab.load_config()
        links = []
        for mid in sel["id"] if "id" in sel else []:
            links += [p.split("#")[0] for role, p in db.files(int(mid)) if role == "elabFTW row"]
        if not links:
            for name in self._selected_samples():
                ent = self._sample_entry(name)
                if ent and cfg.get("url"):
                    links.append(elab.entry_link(cfg, *ent))
        links = list(dict.fromkeys(links))
        if not links:
            QMessageBox.information(self, "Open in eLab", "Select a measurement that was sent to the lab book, "
                                    "or a sample with an elabFTW entry.")
            return
        for u in links[:3]:
            QDesktopServices.openUrl(QUrl(u))

    def on_check_labbook(self):
        from evalprog.db import labbook_check
        names = self._selected_samples()
        if not names:
            QMessageBox.information(self, "Check lab book", "Select a row of the sample first.")
            return
        name = names[0]
        ent = self._sample_entry(name)
        cfg = elab.load_config()
        if ent is None or not elab.is_configured(cfg):
            QMessageBox.information(self, "Check lab book", f"No elabFTW entry linked to {name} "
                                    "(or the elabFTW connection is not set up).")
            return
        try:
            body = elab.Client(cfg).entity(*ent).get("body") or ""
            findings = labbook_check.check_entry(current_db(), name, body, ent[1])
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Check lab book", exc)
            return
        text = "\n".join(("⚠ " if lv == "warn" else "• ") + t for lv, t in findings) or \
            "Everything consistent: every row in the entry is known to the database and vice versa."
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Lab book check: {name}")
        dlg.resize(760, 380)
        box = QPlainTextEdit(text)
        box.setReadOnly(True)
        v = QVBoxLayout(dlg)
        v.addWidget(box)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.exec()

    def on_delete(self):
        sel = self.selected()
        if sel.empty:
            return
        of = f"ALL measurements of {', '.join(self._selected_samples())}: " if self.per_sample_mode() else ""
        if QMessageBox.question(self, "Delete", f"{of}Delete {len(sel)} measurement(s) from the database?\n"
                                "(The raw files are not touched.)") != QMessageBox.Yes:
            return
        db = current_db()
        try:
            for mid in sel["id"]:
                db.delete_measurement(int(mid))
        except Exception as exc:
            show_error(self, "Delete", exc)
        BUS.changed.emit()

    def on_export(self):
        p, _ = QFileDialog.getSaveFileName(self, "Export table", str(Path.home() / "database.csv"), "CSV (*.csv)")
        if p:
            self.model.df.drop(columns=["ids"], errors="ignore").to_csv(p, index=False)

    def on_push(self):
        """Push everything of the selected sample(s) to the chair drive, in the background."""
        if self._push_thread is not None:
            return
        sel = self.selected_rows()
        names = list(dict.fromkeys(str(n) for n in sel["sample"])) if "sample" in sel else []
        db = current_db()
        if not names:
            all_names = db.sample_names()
            if not all_names:
                QMessageBox.information(self, "Push to chair drive", "The database has no samples yet.")
                return
            name, ok = QInputDialog.getItem(self, "Push to chair drive", "Sample:", all_names, editable=False)
            if not ok:
                return
            names = [name]
        root = archive_root(self)
        if not root:
            return
        from evalprog.db import archive as ar
        first = db.get_sample(names[0]) or {}
        dest = ar.unc_path(ar.sample_folder(root, names[0], first.get("series") or None))
        what = names[0] if len(names) == 1 else f"{len(names)} samples ({', '.join(names[:6])}" + \
            (" ..." if len(names) > 6 else "") + ")"
        if QMessageBox.question(
                self, "Push to chair drive",
                f"Copy all measurements and evaluations of {what} to the chair drive?\n\n"
                f"{dest if len(names) == 1 else root}\n\n"
                "Raw files, evaluated/exported files, results and curves, sample info. "
                "Only new or changed files are copied; nothing is deleted.") != QMessageBox.Yes:
            return
        dlg = QProgressDialog("Collecting files …", "Cancel", 0, 0, self)
        dlg.setWindowTitle("Push to chair drive")
        dlg.setMinimumDuration(300)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        th = QThread(self)
        w = PushWorker(db.reopen, names, root)
        w.moveToThread(th)
        th.started.connect(w.run)

        def prog(i, n, text):
            dlg.setMaximum(max(n, 1))
            dlg.setValue(i)
            dlg.setLabelText(f"{text}  ({i}/{n})" if text else f"{i}/{n}")

        def done(reports, err):
            th.quit()
            th.wait()
            self._push_thread = self._push_worker = None
            relay.deleteLater()
            self.b_push.setEnabled(True)
            dlg.close()
            if err:
                self.lbl_push.setText(f"Push failed: {err}")
                QMessageBox.warning(self, "Push to chair drive", f"Push failed:\n{err}")
                return
            ncopied = sum(len(r.copied) for r in reports)
            self.lbl_push.setText(f"{datetime_now()} pushed {', '.join(r.sample for r in reports)}: "
                                  f"{ncopied} file(s) copied")
            box = QMessageBox(QMessageBox.Information, "Push to chair drive",
                              "\n\n".join(r.summary() for r in reports) or "Cancelled.", parent=self)
            b_open = box.addButton("Open folder", QMessageBox.ActionRole) if reports else None
            box.addButton(QMessageBox.Ok)
            box.exec()
            if b_open is not None and box.clickedButton() is b_open:
                QDesktopServices.openUrl(QUrl.fromLocalFile(
                    str(ar.sample_folder(root, reports[0].sample,
                                         (current_db().get_sample(reports[0].sample) or {}).get("series") or None))))

        def cancel():
            w.cancel = True
            dlg.setLabelText("Cancelling after the current file …")

        relay = _MainThreadRelay(prog, done, self)          # GUI updates in the main thread
        w.progress.connect(relay.progress)
        w.finished.connect(relay.done)
        dlg.canceled.connect(cancel)
        self._push_thread, self._push_worker = th, w
        self.b_push.setEnabled(False)
        th.start()
        dlg.show()

    def on_archive_root(self):
        cur = archive_root(self, ask=False) or ("G:\\" if Path("G:\\").exists() else str(Path.home()))
        d = QFileDialog.getExistingDirectory(self, "Archive folder for evaluated data", cur)
        if d:
            settings().setValue("archive_root", d)
            self.reload()

    def on_move_db(self):
        """Choose a shared (chair drive) or local database; copies / merges with a backup."""
        from .db_location import ask_location
        if ask_location(self):
            BUS.changed.emit()

    def on_change_db(self):
        p, _ = QFileDialog.getSaveFileName(self, "Database file (existing or new)", str(current_db().path),
                                           "SQLite (*.sqlite *.db)", options=QFileDialog.DontConfirmOverwrite)
        if p:
            settings().setValue("db_path", p)
            BUS.changed.emit()

    # -------------------------------------------------------------- elab
    def on_elab_settings(self):
        if ElabDialog(self).exec():
            self.reload()

    def on_sync(self, force=False):
        if not elab.is_configured():
            self.on_elab_settings()
            if not elab.is_configured():
                return
        self.lbl_sync.setText("syncing …")
        start_sync(self, force, lambda msg, ok: self.lbl_sync.setText(msg))

    def on_import_json(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "elabFTW JSON export", str(Path.home()), "JSON (*.json)")
        names = []
        try:
            for p in paths:
                names += elab.import_json(p, current_db())
        except Exception as exc:
            show_error(self, "Import elabFTW JSON", exc)
        if paths:
            self.lbl_sync.setText(f"imported: {', '.join(names) or 'no sample name found in the titles'}")
            BUS.changed.emit()
