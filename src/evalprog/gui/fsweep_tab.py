"""f-Sweep tab: lock-in signal (X, Y, R, θ of V or Z = V/I) against the reference frequency,
with fits (RC low/high-pass, Debye, Cole–Cole, Havriliak–Negami, resonator, Lorentz,
power law). Sources: sweeper scans (``*_Fscan_*.csv``), stepwise R(f) / frequency loops of
the lock-in program, LabVIEW harmonics files with a frequency column."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QCheckBox

from evalprog.core import plotstyle as ps
from evalprog.core.lockin import fitting as lf
from evalprog.core.lockin import fsweep as fs
from evalprog.core.lockin import io as lio

from .lockin_fit_tab import FIT_COLOR, LockinFitTab


class FreqSweepTab(LockinFitTab):
    KIND = "fsweep"
    TECH = "f-Scan"
    MODELS = fs.MODELS
    DEFAULT_MODEL = fs.DEFAULT
    XUNIT = "Hz"
    XLOG = True
    TARGETS = ("shown", "XY")
    FILE_HINT = ("Frequency scans of the lock-in program (*_Fscan_*.csv, Z = V/I), R(f) step files / "
                 "frequency loops (.h5 / CSV) or LabVIEW harmonics files with a frequency column.")

    def signal_rows(self):
        self.chk_steps = QCheckBox("use averaged steps (lock-in program files)")
        self.chk_steps.setChecked(True)
        self.chk_steps.setToolTip("Step files of R(f) sequences carry the mean and standard error per "
                                  "frequency; changing this reads the files again")
        self.chk_steps.toggled.connect(lambda *_: self.reload())
        self.chk_avg = QCheckBox("average rows of equal frequency")
        self.chk_avg.setChecked(True)
        self.chk_avg.setToolTip("Continuous data: mean and standard error per frequency step")
        self.chk_unwrap = QCheckBox("unwrap phase (no ±180° jumps)")
        self.chk_unwrap.setChecked(True)
        for w in (self.chk_avg, self.chk_unwrap):
            w.toggled.connect(self.redraw)
        return [self.chk_steps, self.chk_avg, self.chk_unwrap]

    def _remember_extra(self):
        return {"steps": self.chk_steps, "avg": self.chk_avg, "unwrap": self.chk_unwrap}

    def read_options(self) -> dict:
        return {"steps": self.chk_steps.isChecked()}

    def read(self, path, opts):
        return lio.read_series(path, steps=opts.get("steps", True))

    def settings_extra(self) -> dict:
        return {"average": self.chk_avg.isChecked()}

    def unwrap(self) -> bool:
        return self.chk_unwrap.isChecked()

    def xlabel(self) -> str:
        return "f (Hz)"

    def xy(self, s):
        z, ze, unit = lio.complex_signal(s, self.harmonic(), self.signal())
        f = np.asarray(s.f, float)
        ok = np.isfinite(f) & np.isfinite(z)
        if ok.sum() == 0:
            raise ValueError(f"{s.label}: no frequency values.")
        idx = np.flatnonzero(ok)
        if self.chk_avg.isChecked():
            groups = lio.bin_equal(f[idx])
            if len(groups) < idx.size:
                fm, zm, zerr = lio.average_groups([idx[g] for g in groups], f, z)
                return fm, zm, zerr, unit
        o = idx[np.argsort(f[idx], kind="stable")]
        if np.unique(f[o]).size < 2:
            raise ValueError(f"{s.label}: the frequency does not vary ({f[o][0]:g} Hz).")
        return f[o], z[o], ((ze[0][o], ze[1][o]) if ze is not None else None), unit

    def on_loaded(self, new):
        for s in new:
            if s.meta.get("f_recommended"):
                self.log(f"  {s.label}: frequency recommended by the scan {s.meta['f_recommended']:.5g} Hz")

    def draw_overview(self, fig, s, d):
        """Bode plot (|S| and θ against f) and Nyquist plot (X against −Y), with the fit
        if a complex response function was fitted."""
        for a in fig.axes:                    # matplotlib resets shared axes to 0 ... 1: warning on a log axis
            a.set_xscale("linear")
        fig.clear()
        gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])
        a1 = fig.add_subplot(gs[0, 0])
        a2 = fig.add_subplot(gs[1, 0], sharex=a1)
        a3 = fig.add_subplot(gs[:, 1])
        f, z = d["x"], d["z"]
        ph = lio.project(z, "theta", unwrap=self.unwrap())
        a1.loglog(f, np.abs(z), "o", ms=3)
        a2.semilogx(f, ph, "o", ms=3)
        a3.plot(z.real, -z.imag, "o", ms=3)
        ft = self.fits.get(s.sid)
        m = self.MODELS.get(ft.model) if ft is not None else None
        if ft is not None and m is not None and m.complex and ft.quantity != "theta" and self.fit_curve_ok(ft):
            lo, hi = ft.xlim
            xs = np.geomspace(lo, hi, 400) if lo > 0 else np.linspace(lo, hi, 400)
            zf = lf.evaluate(m, ft.values, xs, "XY")
            a1.loglog(xs, np.abs(zf), "-", color=FIT_COLOR, lw=1.2)
            a2.semilogx(xs, lio.project(zf, "theta", unwrap=True), "-", color=FIT_COLOR, lw=1.2)
            a3.plot(zf.real, -zf.imag, "-", color=FIT_COLOR, lw=1.2, label=f"fit: {ft.model_name}")
            a3.legend(fontsize=7)
        if s.meta.get("f_recommended"):
            for a in (a1, a2):
                a.axvline(s.meta["f_recommended"], color="C2", ls="--", lw=0.8)
        u = d["unit"]
        sym = "Z" if u == "Ω" else "V"
        a1.set_ylabel(f"|{sym}| [{u}]")
        a2.set_ylabel("θ [deg]")
        a2.set_xlabel(self.xlabel())
        a1.tick_params(labelbottom=False)
        a3.set_xlabel(f"X [{u}]")
        a3.set_ylabel(f"−Y [{u}]")
        a3.set_title("Nyquist", fontsize=9)
        a1.set_title(f"{s.label}  –  {lio.HARM_NAMES[self.harmonic()]} harmonic", fontsize=9)
        for a in (a1, a2, a3):
            a.grid(True, which="both", alpha=ps.GRID_ALPHA)
