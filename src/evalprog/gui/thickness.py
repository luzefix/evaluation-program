"""Thickness field of a tab: shows the value of the sample (evalprog.db.thickness).

The tab's spin box stays the place its code reads. It is locked while the sample has a thickness;
'other' unlocks it for this evaluation, 'Sample …' changes the value of the sample for all tabs.
Without a known thickness the field is empty (0) and only resistances are possible.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHeaderView,
                               QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from evalprog import errlog
from evalprog.db import thickness as th

from .widgets import hbox, info_label


class ThicknessDialog(QDialog):
    """Which thickness counts for the sample: a known value, one layer, or typed."""

    def __init__(self, name, options, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Thickness of {name}")
        self.options = options
        form = QFormLayout(self)
        note = QLabel("This value is used for ρ, j, R_H and n in all tabs. Heterostructure: choose the "
                      "conducting layer or the total thickness.")
        note.setWordWrap(True)
        form.addRow(note)
        self.cb = QComboBox()
        for o in options:
            self.cb.addItem(o.text())
        self.cb.addItem("type a value")
        self.sp = QDoubleSpinBox()
        self.sp.setDecimals(4)
        self.sp.setRange(0, 1e7)
        self.cb_unit = QComboBox()
        self.cb_unit.addItems(["nm", "µm"])
        form.addRow("Thickness", self.cb)
        self.row = hbox(self.sp, self.cb_unit)
        form.addRow("Value", self.row)
        self.cb.currentIndexChanged.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self._changed()

    def _changed(self, *_):
        self.row.setEnabled(self.cb.currentIndex() == len(self.options))

    def value(self):
        """(nm, source) or None"""
        i = self.cb.currentIndex()
        if i < len(self.options):
            return self.options[i].nm, self.options[i].source
        nm = self.sp.value() * (1e3 if self.cb_unit.currentText() == "µm" else 1.0)
        return (nm, "set by hand") if nm > 0 else None


class ThicknessField(QObject):
    def __init__(self, tab, sp, nm_per_unit=1.0):
        super().__init__(tab)
        self.tab, self.sp, self.f = tab, sp, nm_per_unit
        self.name, self.known = "", None
        self._own = {}                     # sample -> nm typed for this evaluation
        self._src = {}                     # sample -> origin of that value if it was not typed
        self._cache = {}                   # other samples of the tab, read again when the sample changes
        self._busy = False
        self.chk = QCheckBox("other")
        self.chk.setToolTip("Use another thickness than the one of the sample, only for this evaluation. "
                            "It is noted in the saved entry.")
        self.btn = QPushButton("Sample …")
        self.btn.setToolTip("Set the thickness of the sample for all tabs")
        self.lbl = info_label("")
        self.row = hbox(sp, self.chk, self.btn)
        sp.setSpecialValueText("–")
        self.chk.toggled.connect(self._toggled)
        self.btn.clicked.connect(self.edit)
        sp.valueChanged.connect(self._typed)
        self._put(0.0)
        self._show()

    # ---- sample
    def _lookup(self, name):
        try:
            from .db_widgets import current_db
            return th.of_sample(current_db(), name) if name else None
        except Exception:
            errlog.log.warning("thickness of %s not read", name, exc_info=True)
            return None

    def set_sample(self, name, info=None):
        """Hook of the sample field: value of the new sample, empty if it has none."""
        name = (name or "").strip()
        self._cache.clear()
        same = name.lower() == self.name.lower()
        known = self._lookup(name)
        if same and known == self.known:
            return
        self.name, self.known = name, known
        self._apply()

    def _apply(self):
        own = self._own.get(self.name.lower())
        self._put(own if own else self.known.nm if self.known else 0.0)
        self._show()

    def value_for(self, sample: str) -> float:
        """Thickness (nm) for a file of ``sample``: the field for the sample shown, else that sample's."""
        key = (sample or "").strip().lower()
        if not key or key == self.name.lower():
            return self.sp.value() * self.f
        if key in self._own:
            return self._own[key]
        k = self._cached(sample)
        return k.nm if k else 0.0

    def _cached(self, name):
        key = name.strip().lower()
        if key not in self._cache:
            self._cache[key] = self._lookup(name)
        return self._cache[key]

    def source_for(self, sample: str = "") -> str:
        """For the settings of an evaluation: where its thickness comes from."""
        key = (sample or "").strip().lower() or self.name.lower()
        if key in self._own:
            return self._src.get(key) or f"{th.OWN}, typed for this evaluation"
        k = self.known if key == self.name.lower() else self._cached(sample)
        return k.source if k else ""

    def use(self, sample: str, nm, source: str):
        """Thickness of a saved entry or of a data file for ``sample`` (which need not be the one shown).
        A value that differs from the sample's is kept, but not as chosen on purpose: the warning stays."""
        key = (sample or "").strip().lower()
        if not key or not nm or nm <= 0:
            return
        self._cache.pop(key, None)
        known = self._lookup(sample)
        if known is not None and not th.differs(nm, known.nm):
            self._own.pop(key, None)
            self._src.pop(key, None)
        else:
            self._own[key], self._src[key] = float(nm), source
        if key == self.name.lower():
            self.known = known
            self._apply()

    # ---- field
    def _put(self, nm):
        self._busy = True
        try:
            self.sp.setValue(nm / self.f)
        finally:
            self._busy = False

    def _typed(self, *_):
        if self._busy:
            return
        nm = self.sp.value() * self.f
        self._src.pop(self.name.lower(), None)
        if nm <= 0 or (self.known and abs(nm - self.known.nm) <= 1e-3 * self.known.nm + 0.5 * self.f * 10 ** -self.sp.decimals()):
            self._own.pop(self.name.lower(), None)
        else:
            self._own[self.name.lower()] = nm
        self._show()

    def _toggled(self, on):
        if self._busy:
            return
        if not on:
            self._own.pop(self.name.lower(), None)
            self._apply()
        else:
            self._lock(False)
            self.sp.setFocus()

    def _lock(self, on):
        self.sp.setReadOnly(on)
        self.sp.setButtonSymbols(QDoubleSpinBox.NoButtons if on else QDoubleSpinBox.UpDownArrows)

    def _show(self):
        own = self.name.lower() in self._own
        self._busy = True
        self.chk.setChecked(own and self.known is not None)
        self._busy = False
        self.chk.setVisible(self.known is not None)
        self.btn.setEnabled(bool(self.name))
        self._lock(self.known is not None and not own)
        self.sp.setStyleSheet("QDoubleSpinBox { color: #b35c00; font-weight: bold; }" if own and self.known else "")
        if own and self.known:
            src = self._src.get(self.name.lower(), "")
            t = f"<span style='color:#b35c00'>other thickness{f' ({src})' if src and not src.startswith(th.OWN) else ''}, " \
                f"the sample has {self.known.text()}</span>"
        elif own and self._src.get(self.name.lower()):
            t = f"{self._src[self.name.lower()]}; 'Sample …' keeps it for all tabs"
        elif own:
            t = "typed here only; 'Sample …' keeps it for all tabs"
        elif self.known:
            t = f"{self.known.text()}"
            if self.known.layers > 1:
                t += f", total of {self.known.layers} layers"
        else:
            t = "no thickness known for this sample: only R, no ρ, R_H or n" if self.name else "no sample chosen"
        self.lbl.setText(t)

    def edit(self):
        from .db_widgets import current_db
        from .widgets import show_error
        try:
            db = current_db()
            if db.get_sample(self.name) is None:
                raise ValueError(f"{self.name} is not in the database yet: save a measurement of it first, "
                                 "or type the thickness here for this evaluation.")
            dlg = ThicknessDialog(self.name, th.choices(db, self.name), self.tab)
            if dlg.exec() != QDialog.Accepted or dlg.value() is None:
                return
            th.set_for_sample(db, self.name, *dlg.value())
        except Exception as exc:
            show_error(self.tab, "Thickness", exc)
            return
        self._own.pop(self.name.lower(), None)
        self.known = self._lookup(self.name)
        self._apply()


class MismatchDialog(QDialog):
    """Stored entries whose thickness is not the one of their sample; converts the ticked ones."""

    def __init__(self, db, sample=None, parent=None):
        super().__init__(parent)
        self.db, self.rows = db, th.mismatches(db, sample)
        self.setWindowTitle("Thicknesses" + (f" of {sample}" if sample else ""))
        self.resize(900, 460)
        lay = QVBoxLayout(self)
        lab = QLabel(f"{len(self.rows)} entries were evaluated with another thickness than their sample has. Converting "
                     "changes ρ, R0, dρ_xy/dB and R_H (∝ t), n (∝ 1/t) and the stored curves, and notes it in the entry. "
                     "A copy of the database is saved first. The lab book and exported files are not changed. "
                     "L and w are not checked." if self.rows else
                     "All stored thicknesses fit their samples (as far as known).")
        lab.setWordWrap(True)
        lay.addWidget(lab)
        self.tab = QTableWidget(len(self.rows), 6)
        self.tab.setHorizontalHeaderLabels(["Nr.", "Sample", "File", "used", "sample has", "note"])
        self.tab.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for i, m in enumerate(self.rows):
            note = m.problem or ("" if m.affected else "only voltages stored, no value depends on t")
            for j, t in enumerate((str(m.id), m.sample, m.file, th.length_text(m.used), m.known.text(), note)):
                it = QTableWidgetItem(t)
                it.setFlags(Qt.ItemIsEnabled | (Qt.ItemIsUserCheckable if j == 0 and not m.problem else Qt.NoItemFlags))
                if j == 0 and not m.problem:
                    it.setCheckState(Qt.Checked if m.affected else Qt.Unchecked)
                self.tab.setItem(i, j, it)
        self.tab.resizeColumnsToContents()
        self.tab.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        lay.addWidget(self.tab)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        self.b = bb.addButton("Convert ticked entries", QDialogButtonBox.ActionRole)
        self.b.setEnabled(bool(self.rows) and not db.readonly)
        self.b.clicked.connect(self.convert)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def convert(self):
        from evalprog.db.shared import backup_local

        from .widgets import show_error
        ids = [m.id for i, m in enumerate(self.rows)
               if not m.problem and self.tab.item(i, 0).checkState() == Qt.Checked]
        if not ids or QMessageBox.question(self, "Convert", f"Convert {len(ids)} stored entries?") != QMessageBox.Yes:
            return
        try:
            saved = backup_local(self.db.path)
            if saved is None:
                raise RuntimeError("The database could not be copied, nothing was changed.")
            n = th.rescale(self.db, ids)
        except Exception as exc:
            show_error(self, "Convert", exc)
            return
        QMessageBox.information(self, "Convert", f"{n} entries converted. Copy from before:\n{saved}")
        self.accept()
