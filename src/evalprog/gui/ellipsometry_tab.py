"""Ellipsometry tab: in-situ polarisation-modulation log (raw signals, calibration baseline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QPushButton, QSplitter, QWidget
from PySide6.QtCore import Qt

from evalprog.core.ellipsometry import load_log, make_baseline

from .widgets import (PlotWidget, combo, group, hbox, info_label, open_files, save_file,
                      scroll_panel, show_error, spin)

FILTER = "Ellipsometer log (*.txt *.dat);;All files (*)"
STATUS_COLORS = {"Start Deposition": "#cfe8cf", "Change Current": "#fff2c9",
                 "Final Current": "#e3e3e3", "Stop Change Current": "#e3e3e3"}


class EllipsometryTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cal = None        # EllipsometryLog
        self.film = None       # EllipsometryLog
        self.baseline = None
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.btn_film = QPushButton("Load film run …")
        self.btn_film.clicked.connect(self.on_film)
        self.btn_cal = QPushButton("Load calibration (bare substrate) …")
        self.btn_cal.clicked.connect(self.on_cal)
        self.lbl = info_label("")
        lay.addWidget(group("Files", [self.btn_film, self.btn_cal, self.lbl]))

        self.cb_x = combo(["time", "temperature"])
        self.cb_norm = combo(["raw (R / I)", "divided by baseline", "minus baseline"])
        self.chk_base = QCheckBox("Show baseline")
        self.chk_base.setChecked(True)
        self.chk_status = QCheckBox("Shade process status")
        self.chk_status.setChecked(True)
        self.sp_bin = spin(10.0, 1, 200, 0, 5, " K")
        self.sp_tmin = spin(300.0, 0, 1500, 0, 50, " °C")
        for w in (self.cb_x, self.cb_norm):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.chk_base, self.chk_status):
            w.toggled.connect(self.redraw)
        for w in (self.sp_bin, self.sp_tmin):
            w.valueChanged.connect(self.make_baseline)
        lay.addWidget(group("Display", [("x axis", self.cb_x), ("Signals", self.cb_norm),
                                        self.chk_base, self.chk_status]))
        lay.addWidget(group("Calibration baseline", [("Temperature bin", self.sp_bin),
                                                     ("Ignore below", self.sp_tmin)]))
        lay.addWidget(info_label(
            "x = R cosθ / I and y = R sinθ / I are the in-phase / quadrature lock-in signals at "
            "f and 2f, normalised to the DC intensity. Conversion to Ψ/Δ needs the optical "
            "set-up (wavelength, angle, modulator) and is not applied yet."))
        self.btn_csv = QPushButton("Export table (CSV) …")
        self.btn_csv.clicked.connect(self.on_export)
        lay.addWidget(self.btn_csv)

        self.plot = PlotWidget(figsize=(9, 8))
        split = QSplitter(Qt.Horizontal)
        split.addWidget(panel)
        split.addWidget(self.plot)
        split.setStretchFactor(1, 1)
        box = QHBoxLayout(self)
        box.addWidget(split)

    # ---------------------------------------------------------------- loading
    def on_film(self):
        for p in open_files(self, "Film run", FILTER, key="ellips_dir"):
            self.load_film(p)

    def on_cal(self):
        for p in open_files(self, "Calibration run", FILTER, key="ellips_dir"):
            self.load_cal(p)

    def load_film(self, path):
        try:
            self.film = load_log(path)
        except Exception as e:  # noqa: BLE001
            return show_error(self, "Load film run", e)
        self.update_label()
        self.redraw()

    def load_cal(self, path):
        try:
            self.cal = load_log(path)
        except Exception as e:  # noqa: BLE001
            return show_error(self, "Load calibration", e)
        self.update_label()
        self.make_baseline()

    def update_label(self):
        parts = []
        for tag, d in (("Film", self.film), ("Calibration", self.cal)):
            if d is not None:
                df = d.df
                parts.append(f"{tag}: {d.path.name}<br>{len(df)} points, {df['t'].iloc[-1]:.0f} s, "
                             f"T {df['T'].min():.0f}–{df['T'].max():.0f} °C")
        self.lbl.setText("<br>".join(parts))

    def make_baseline(self):
        self.baseline = None
        if self.cal is not None:
            try:
                self.baseline = make_baseline(self.cal.df, self.sp_bin.value(),
                                              self.sp_tmin.value() or None)
            except Exception as e:  # noqa: BLE001
                show_error(self, "Baseline", e)
        self.redraw()

    # ---------------------------------------------------------------- plotting
    def _signal(self, d, name):
        v = d.df[name].to_numpy()
        mode = self.cb_norm.currentText()
        if self.baseline is None or mode.startswith("raw"):
            return v
        b = self.baseline.at(name, d.df["T"].fillna(0))
        b = np.where(d.df["T"].isna(), np.nan, b)
        return v / b if mode.startswith("divided") else v - b

    def redraw(self, *_):
        fig = self.plot.figure
        fig.clear()
        d = self.film or self.cal
        if d is None:
            return self.plot.draw()
        use_T = self.cb_x.currentText() == "temperature"
        ax = fig.subplots(4, 1, sharex=True)
        xs = d.df["T"] if use_T else d.df["t"]
        xlab = "Pyrometer temperature (°C)" if use_T else "Time (s)"
        norm = not self.cb_norm.currentText().startswith("raw") and self.baseline is not None
        suffix = {"divided": " / baseline", "minus": " − baseline"}.get(
            self.cb_norm.currentText().split()[0], "") if norm else ""

        ax[0].plot(xs, self._signal(d, "I"), lw=0.8, color="k")
        ax[0].set_ylabel("I (V)" + suffix)
        for a, k in ((ax[1], "f"), (ax[2], "2f")):
            a.plot(xs, self._signal(d, f"x_{k}"), lw=0.8, label=f"x_{k} (in-phase)")
            a.plot(xs, self._signal(d, f"y_{k}"), lw=0.8, label=f"y_{k} (quadrature)")
            a.set_ylabel(f"R_{k} / I" + suffix)
            a.legend(loc="upper left", ncols=2)
        ax[3].plot(xs, d.df["T"], lw=0.8, color="tab:red", label="pyrometer T (°C)")
        ax[3].set_ylabel("T (°C)")
        ax3b = ax[3].twinx()
        ax3b.plot(xs, d.df["heater_A"], lw=0.8, color="tab:gray", label="heater (A)")
        ax3b.set_ylabel("Heater (A)")
        ax[3].set_xlabel(xlab)
        if self.chk_base.isChecked() and self.baseline is not None and d is self.film \
                and not norm:
            bT = self.baseline.T
            bx = bT if use_T else None
            if bx is not None:
                for a, s in ((ax[0], "I"), (ax[1], "x_f"), (ax[1], "y_f"),
                             (ax[2], "x_2f"), (ax[2], "y_2f")):
                    a.plot(bT, self.baseline.values[s], ls="--", lw=0.8, color="gray")
            else:
                for a, s in ((ax[0], "I"), (ax[1], "x_f"), (ax[1], "y_f"),
                             (ax[2], "x_2f"), (ax[2], "y_2f")):
                    a.plot(xs, self.baseline.at(s, d.df["T"].fillna(0)), ls="--", lw=0.8,
                           color="gray")
        if self.chk_status.isChecked() and not use_T:
            t = d.df["t"].to_numpy()
            for st, i0, i1 in d.segments():
                c = STATUS_COLORS.get(st)
                if c:
                    for a in ax:
                        a.axvspan(t[i0], t[min(i1, len(t) - 1)], color=c, alpha=0.5, lw=0)
        for a in ax:
            a.grid(alpha=0.3)
        ax[0].set_title(d.name + ("  (grey dashed: calibration baseline)"
                                  if self.baseline is not None and d is self.film else ""))
        self.plot.draw()

    def on_export(self):
        d = self.film or self.cal
        if d is None:
            return
        p = save_file(self, "Export table", d.path.with_suffix(".csv").name, "CSV (*.csv)")
        if not p:
            return
        df = d.df.copy()
        if self.baseline is not None:
            for s in ("I", "x_f", "y_f", "x_2f", "y_2f"):
                df[f"{s}_baseline"] = self.baseline.at(s, df["T"].fillna(0))
        df.to_csv(p, index=False)
