"""Dialog for lock-in program files (.h5) in the R(T) tab: per lock-in choose the voltage and the
current demodulator, MR or Hall, and the sample dimensions. Only the resistivity (µΩcm) is loaded.

The last values per lock-in serial number are remembered in the user's settings."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QLabel,
                               QVBoxLayout)

from evalprog.core import zi_lockin

from .widgets import combo, settings, spin

_KEY = "rt_zi_setup"


def _load_saved() -> dict:
    try:
        return json.loads(str(settings().value(_KEY, "{}")) or "{}")
    except Exception:
        return {}


class ZISetupDialog(QDialog):
    def __init__(self, path, parent=None, thickness_nm=0.0, current=None):
        """``current``: {"setups": [...] or None} of an already loaded file (or a saved entry):
        shown instead of the remembered values."""
        super().__init__(parent)
        self.setWindowTitle(f"Lock-in setup – {Path(path).name}")
        self.path = Path(path)
        meta = zi_lockin.read_meta(self.path)
        self.keys = zi_lockin.demod_keys(self.path)
        allkeys = [k for ks in self.keys.values() for k in ks]
        saved = _load_saved()
        thick = {}
        for d in (current or {}).get("setups") or []:
            saved[d["serial"]] = {"enabled": d["enabled"], "measurement": d["measurement"], "voltage": d["voltage"],
                                  "current": d["current"], "w": d["width_um"], "L": d["length_um"]}
            thick[d["serial"]] = d["thickness_nm"]
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Per lock-in: which demodulator measures the voltage and which one the current "
            "(R = Re(U/I)), whether this is a magnetoresistance (ρxx) or a Hall (ρxy) measurement, and "
            "the dimensions of the sample on this lock-in. Defaults: first voltage demodulator and the "
            "current demodulator from the file's configuration; the program does not store which "
            "frequency each demodulator uses, so check the choice."))
        lay.itemAt(0).widget().setWordWrap(True)
        self.rows = []
        for s in zi_lockin.default_rt_setups(self.path):
            sv = saved.get(s.serial, {})
            box = QGroupBox(f"{s.label or s.serial} ({s.serial})")
            form = QFormLayout(box)
            use = QCheckBox("use this lock-in")
            use.setChecked(sv.get("enabled", True))
            kind = combo(zi_lockin.MEASUREMENTS, sv.get("measurement", s.measurement))
            cv = combo(allkeys, s.voltage)
            ckeys = allkeys if s.current else [""] + list(allkeys)     # no current in the file: choose
            cc = combo(ckeys, sv.get("current") if sv.get("current") in allkeys else s.current)
            if sv.get("voltage") in allkeys:
                cv.setCurrentText(sv["voltage"])
            hint = QLabel()
            hint.setWordWrap(True)
            t = spin(thick.get(s.serial) or thickness_nm or 0.0, 0, 1e7, 2, 1, " nm")
            w = spin(sv.get("w", 0.0), 0, 1e6, 2, 1, " µm")
            L = spin(sv.get("L", 0.0), 0, 1e6, 2, 10, " µm")

            def refresh(*_, cv=cv, cc=cc, hint=hint, kind=kind, L=L, meta=meta):
                hint.setText(f"U: {zi_lockin.demod_hint(meta, cv.currentText()) or '–'}\n"
                             f"I: {zi_lockin.demod_hint(meta, cc.currentText()) or '–'}")
                L.setEnabled(kind.currentText() == "MR")
            kind.currentIndexChanged.connect(refresh)
            cv.currentIndexChanged.connect(refresh)
            cc.currentIndexChanged.connect(refresh)
            refresh()
            form.addRow(use)
            form.addRow("Measurement", kind)
            form.addRow("Voltage demodulator", cv)
            form.addRow("Current demodulator", cc)
            form.addRow("Demodulator settings", hint)
            form.addRow("Thickness t", t)
            form.addRow("Width w", w)
            form.addRow("Contact distance L (MR)", L)
            lay.addWidget(box)
            self.rows.append((s, use, kind, cv, cc, t, w, L))
        self.chk_own = QCheckBox("Use the resistances the program computed (all demodulators/harmonics) instead")
        self.chk_own.setChecked(current is not None and current.get("setups") is None)
        lay.addWidget(self.chk_own)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def setups(self):
        """List of RTSetup (None if 'use the program's columns' is ticked)."""
        if self.chk_own.isChecked():
            return None
        out = []
        for s, use, kind, cv, cc, t, w, L in self.rows:
            s.enabled = use.isChecked()
            s.measurement = kind.currentText()
            s.voltage, s.current = cv.currentText(), cc.currentText()
            s.thickness_nm, s.width_um, s.length_um = t.value(), w.value(), L.value()
            out.append(s)
        return out

    def remember(self):
        saved = _load_saved()
        for s, use, kind, cv, cc, t, w, L in self.rows:
            saved[s.serial] = {"enabled": use.isChecked(), "measurement": kind.currentText(),
                               "voltage": cv.currentText(), "current": cc.currentText(),
                               "w": w.value(), "L": L.value()}
        settings().setValue(_KEY, json.dumps(saved))
