"""Relaxation tab: lock-in signal against time after a field / temperature step, with fits
(exponential, stretched exponential, double exponential, power laws, logarithmic)."""

from __future__ import annotations

import numpy as np

from evalprog.core import plotstyle as ps
from evalprog.core.lockin import io as lio
from evalprog.core.lockin import relaxation as rx

from .lockin_fit_tab import LockinFitTab
from .widgets import combo, hbox, spin

T0_MODES = {"mark": "target reached (file mark)", "first": "first point", "manual": "first point + offset"}


class RelaxationTab(LockinFitTab):
    KIND = "relaxation"
    TECH = "Relaxation"
    MODELS = rx.MODELS
    DEFAULT_MODEL = rx.DEFAULT
    XUNIT = "s"
    XLOG = False
    FILE_HINT = ("Lock-in program files (.h5 / CSV, Relaxation sequence: t = 0 when the target field is "
                 "reached) or LabVIEW harmonics files. Each lock-in is a separate entry; ticked = 'Fit all'.")

    def signal_rows(self):
        self.cb_t0 = combo(list(T0_MODES.values()))
        self.sp_t0 = spin(0.0, -1e7, 1e7, 2, 10, " s")
        self.sp_t0.setToolTip("Offset of t = 0 after the first point (mode 'first point + offset')")
        self.cb_t0.currentIndexChanged.connect(self.redraw)
        self.sp_t0.valueChanged.connect(self.redraw)
        return [("t = 0 at", hbox(self.cb_t0, self.sp_t0))]

    def _remember_extra(self):
        return {"t0": self.cb_t0, "t0_off": self.sp_t0}

    def t0_mode(self) -> str:
        return list(T0_MODES)[self.cb_t0.currentIndex()]

    def settings_extra(self) -> dict:
        return {"t0": self.t0_mode(), "t0_offset_s": self.sp_t0.value() if self.t0_mode() == "manual" else 0.0}

    def xlabel(self) -> str:
        return "t − t₀ (s)"

    def t0(self, s) -> float:
        t = s.t[np.isfinite(s.t)]
        first = float(t[0]) if t.size else 0.0
        mode = self.t0_mode()
        if mode == "mark" and s.meta.get("t_field_reached") is not None:
            return float(s.meta["t_field_reached"])
        if mode == "manual":
            return first + self.sp_t0.value()
        return first

    def xy(self, s):
        z, ze, unit = lio.complex_signal(s, self.harmonic(), self.signal())
        return s.t - self.t0(s), z, ze, unit

    def on_loaded(self, new):
        if any(s.meta.get("t_field_reached") is not None for s in new) and not self.ed_lo.text() \
                and self.t0_mode() == "mark":
            self.ed_lo.setText("0")       # the ramp to the target field is not part of the relaxation
            self.log("  fit range starts at t = 0 (target field reached); the ramp before is shown grey")
            self.redraw()
        missing = [s.label for s in new if s.meta.get("t_field_reached") is None]
        if missing and self.t0_mode() == "mark":
            self.log("  no 'target reached' mark in " + ", ".join(missing) + " – t = 0 at the first point")

    def draw_overview(self, fig, s, d):
        fig.clear()
        x = d["x"]
        z = d["z"]
        rows = [("X, Y", [(z.real, "X"), (z.imag, "Y")], d["unit"]),
                ("θ", [(np.degrees(np.angle(z)), "θ")], "deg")]
        if np.isfinite(s.T).any():
            rows.append(("T", [(s.T, "T")], "K"))
        if np.isfinite(s.H).any():
            rows.append(("H", [(s.H, "H")], "T"))
        axes = fig.subplots(len(rows), 1, sharex=True, squeeze=False)[:, 0]
        for ax, (name, lines, unit) in zip(axes, rows):
            for y, lab in lines:
                ax.plot(x, y, ".", ms=1.5, label=lab)
            ax.set_ylabel(f"{name} [{unit}]")
            ax.axvline(0, color="C3", ls="--", lw=0.8)
            ax.grid(True, alpha=ps.GRID_ALPHA)
            if len(lines) > 1:
                ax.legend(fontsize=7, loc="best")
        axes[0].set_title(f"{s.label}  –  {lio.HARM_NAMES[self.harmonic()]} harmonic", fontsize=9)
        axes[-1].set_xlabel(self.xlabel())
