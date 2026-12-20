"""Quick scan of a lock-in program file (.h5) when it is added to the R(H) tab: shows what was
measured (number of lock-ins, harmonics, temperature / field range, excitation currents) and lets
the user choose per lock-in how it is converted: MR (rho_xx), Hall (rho_xy) or not at all.

The defaults come from the file (role of the lock-in); the last choice per lock-in serial number is
remembered in the user's settings."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QLabel, QVBoxLayout

from evalprog.core import zi_lockin

from .widgets import combo, settings

_KEY = "rh_zi_scan"
CHOICES = {"MR (ρxx)": "xx", "Hall (ρxy)": "xy", "ignore": "skip"}


def _load_saved() -> dict:
    try:
        return json.loads(str(settings().value(_KEY, "{}")) or "{}")
    except Exception:
        return {}


def _rng(r, unit, fmt=".3g") -> str:
    return f"{r[0]:{fmt}} … {r[1]:{fmt}} {unit}" if r else "–"


class ZIScanDialog(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(f"Quick scan – {self.path.name}")
        self.info = info = zi_lockin.quickscan(self.path)
        saved = _load_saved()
        lay = QVBoxLayout(self)
        n = len(info["devices"])
        cur = ", ".join(f"{i * 1e6:.3g} µA" for i in info["currents"]) or "–"
        head = QLabel(f"<b>{n} lock-in{'s' if n != 1 else ''}</b>, {info['n_points']} points<br>"
                      f"T: {_rng(info['T'], 'K')}; B: {_rng(info['H_T'], 'T')}<br>"
                      f"Excitation current ({len(info['currents'])} level"
                      f"{'s' if len(info['currents']) != 1 else ''}): {cur}"
                      + (f"<br>Sequence: {info['sequence']}" if info["sequence"] else ""))
        lay.addWidget(head)
        self.rows = []
        for d in info["devices"]:
            box = QGroupBox(f"{d['label']} ({d['serial']})" + (f" – role in file: {d['role']}" if d["role"] else ""))
            form = QFormLayout(box)
            txt = []
            for m in d["demods"]:
                h = f"{m['harmonic']}f" if m["harmonic"] else "?"
                tc = f", τ={m['tc'] * 1e3:.3g} ms, order {m['order']}" if m.get("tc") else ""
                txt.append(f"{m['key'].split('_')[-1]}: {h}{tc}")
            lab = QLabel(f"f = {d['frequency']:.4g} Hz<br>" if d["frequency"] else "")
            lab.setText(lab.text() + "<br>".join(txt))
            form.addRow("Voltage demodulators", lab)
            default = d["geometry"]
            sv = saved.get(d["serial"], {})
            if d["role"] == "":              # no role in the file: use the last choice of the user
                default = sv.get("geometry", default)
            cb = combo(list(CHOICES), next(k for k, v in CHOICES.items() if v == default))
            form.addRow("Convert as", cb)
            lay.addWidget(box)
            self.rows.append((d["serial"], cb))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def geometry(self) -> dict:
        """{serial: 'xx' | 'xy' | 'skip'}"""
        return {s: CHOICES[cb.currentText()] for s, cb in self.rows}

    def remember(self):
        saved = _load_saved()
        for s, g in self.geometry().items():
            saved[s] = {"geometry": g}
        settings().setValue(_KEY, json.dumps(saved))
