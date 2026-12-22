"""Ellipsometry tab: in-situ polarisation-modulation log (raw signals, calibration baseline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from evalprog.core.ellipsometry import (Setup, Substrate, find_fringes, fit_to_reference,
                                        fresnel_psi_delta, fringe_temperature, load_log,
                                        make_baseline, psi_delta, reference_correction)

from .ellipsometry_layers import LayerModelPanel
from evalprog.db.evaluated import step
from evalprog.db.store import Curve

from .common import ComparisonPanel, debounced, flush_debounced, pair
from .widgets import (PlotWidget, combo, group, hbox, info_label, ispin, open_files, save_file,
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
        self.runs = []         # every loaded log (film and calibration runs), for the comparison
        self._build()

    def _build(self):
        panel, lay = scroll_panel()
        self.btn_film = QPushButton("Load film run …")
        self.btn_film.clicked.connect(self.on_film)
        self.btn_cal = QPushButton("Load calibration (bare substrate) …")
        self.btn_cal.clicked.connect(self.on_cal)
        self.lbl = info_label("")
        self.btn_growth = QPushButton("Growth data → lab book …")
        self.btn_growth.setToolTip("Sample, precursors with masses, syringes and layer sequence from the header of a "
                                   "PyraMAD ellipsometry file into the elabFTW entry (with preview). Uses the "
                                   "loaded film run if it has such a header, else asks for a file.")
        self.btn_growth.clicked.connect(self.on_growth_import)
        lay.addWidget(group("Files", [self.btn_film, self.btn_cal, self.lbl, self.btn_growth]))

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
            w.valueChanged.connect(debounced(self, self.make_baseline))   # baseline + all plots
        lay.addWidget(group("Display", [("x axis", self.cb_x), ("Signals", self.cb_norm),
                                        self.chk_base, self.chk_status]))
        lay.addWidget(group("Calibration baseline", [("Temperature bin", self.sp_bin),
                                                     ("Ignore below", self.sp_tmin)]))
        lay.addWidget(info_label(
            "x = R cosθ / I and y = R sinθ / I are the in-phase / quadrature lock-in signals at "
            "f and 2f, normalised to the DC intensity."))

        self.sp_wl = spin(632.8, 200, 2000, 1, 1, " nm")
        self.sp_ang = spin(65.0, 0, 89, 2, 0.5, "°")
        self.sp_d0 = spin(138.0, 1, 360, 1, 1, "°")
        self.chk_rms = QCheckBox("Lock-in amplitudes are RMS (×√2)")
        self.chk_rms.setChecked(True)
        self.sp_pf = spin(0.0, -180, 180, 2, 0.1, "°")
        self.sp_p2 = spin(0.0, -180, 180, 2, 0.1, "°")
        self.sp_gain = spin(1.0, 0.1, 10, 3, 0.01)
        self.sp_gr = spin(1.0, 0.1, 10, 3, 0.01)
        self.sp_perr = spin(0.0, -45, 45, 2, 0.1, "°")
        self.sp_aerr = spin(0.0, -45, 45, 2, 0.1, "°")
        self.sp_doff = spin(0.0, -180, 180, 2, 0.5, "°")
        self.sp_nref = ispin(200, 1, 100000)
        self.sp_rn = spin(2.38, 0.1, 10, 4, 0.01)
        self.sp_rk = spin(0.0, 0, 10, 4, 0.01)
        self.sp_rpsi = spin(0.0, 0, 90, 3, 0.1, "°")
        self.sp_rdel = spin(0.0, -180, 180, 3, 0.1, "°")
        self.cb_fit = combo(["gain", "analyser error", "polariser error"])
        self.btn_fresnel = QPushButton("Ψ0, Δ0 from n, k")
        self.btn_fresnel.clicked.connect(self.on_fresnel)
        self.btn_fit = QPushButton("Fit to reference")
        self.btn_fit.clicked.connect(self.on_fit)
        self.chk_rel = QCheckBox("Relative to start (bare substrate)")
        self.chk_rel.setChecked(True)
        for w in (self.sp_wl, self.sp_ang, self.sp_d0, self.sp_pf, self.sp_p2, self.sp_gain,
                  self.sp_gr, self.sp_nref, self.sp_perr, self.sp_aerr, self.sp_doff):
            w.valueChanged.connect(debounced(self, self.redraw_pd))
        for w in (self.chk_rms, self.chk_rel):
            w.toggled.connect(self.redraw_pd)
        lay.addWidget(group("Ψ / Δ (PMSA, polariser and analyser 45°)", [
            ("Wavelength", self.sp_wl), ("Angle of incidence", self.sp_ang),
            ("PEM amplitude δ0", self.sp_d0), self.chk_rms,
            ("Lock-in phase offset f / 2f", hbox(self.sp_pf, self.sp_p2)),
            ("Gain (both) / f vs 2f", hbox(self.sp_gain, self.sp_gr)),
            ("Polariser / analyser error", hbox(self.sp_perr, self.sp_aerr)),
            ("Static retardation Δ offset", self.sp_doff),
            self.chk_rel, ("Reference: first N points", self.sp_nref)]))
        lay.addWidget(info_label(
            "Polarisers cannot be set perfectly: angle errors (deviation from 45° to the plane of "
            "incidence) change the Ψ scale, not Δ; phase offsets rotate the lock-in signals, the "
            "gains scale them. Adjust until sin2Ψ ≤ 1 and Δ/Ψ of the bare substrate are flat. "
            "'Relative to start' removes constant offsets (Ψ−Ψ0, Δ−Δ0)."))

        lay.addWidget(group("Reference: bare substrate at the start", [
            ("Substrate n, k (at 632.8 nm, hot)", hbox(self.sp_rn, self.sp_rk)),
            self.btn_fresnel, ("Reference Ψ0 / Δ0", hbox(self.sp_rpsi, self.sp_rdel)),
            ("Adjust (plus Δ offset)", self.cb_fit), self.btn_fit]))
        lay.addWidget(info_label(
            "The first N points (set above) must be the bare substrate. The fit sets the Δ offset "
            "and the chosen parameter so that mean Ψ, Δ equal the reference. Gain and angle errors "
            "are not independent: fit only one."))

        self.sp_th = spin(5.0, 0.1, 100, 2, 0.5, " mm")
        self.sp_n = spin(1.766, 1, 4, 3, 0.01)
        self.sp_al = spin(7.5, 0, 100, 2, 0.5, " ppm/K")
        self.sp_dn = spin(13.0, 0, 200, 2, 1, " ppm/K")
        self.sp_T0 = spin(25.0, -50, 500, 1, 5, " °C")
        self.sp_sm = spin(1.0, 0.0, 60, 2, 0.5, " s")
        self.sp_pr = spin(0.01, 0.0001, 1, 4, 0.005, " V")
        for w in (self.sp_th, self.sp_n, self.sp_al, self.sp_dn, self.sp_T0, self.sp_sm,
                  self.sp_pr):
            w.valueChanged.connect(debounced(self, self.redraw_fr))
        lay.addWidget(group("Temperature from fringes (calibration run)", [
            ("Substrate thickness", self.sp_th), ("n (Al2O3)", self.sp_n),
            ("Expansion α", self.sp_al), ("dn/dT", self.sp_dn), ("T at first fringe", self.sp_T0),
            ("Smoothing", self.sp_sm), ("Min. prominence", self.sp_pr)]))
        self.btn_csv = QPushButton("Export table (CSV) …")
        self.btn_csv.clicked.connect(self.on_export)
        lay.addWidget(self.btn_csv)

        self.plot = PlotWidget(figsize=(9, 8))
        self.plot_pd = PlotWidget(figsize=(9, 8))
        self.plot_fr = PlotWidget(figsize=(9, 8))
        self.views = QTabWidget()
        self.views.addTab(self.plot, "Signals")
        self.views.addTab(self.plot_pd, "Ψ / Δ")
        self.views.addTab(self.plot_fr, "Fringes / temperature")
        self.cb_c_what = combo(["Ψ", "Δ", "q / q_max (sin 2Ψ)", "I (DC intensity)"])
        self.btn_c_add = QPushButton("Add run …")
        self.btn_c_add.setToolTip("Load more runs for the comparison only")
        self.btn_c_add.clicked.connect(self.on_add_runs)
        self.cmp = ComparisonPanel(self._cmp_curves, lambda *_: None, lambda: 200, params={},
                                   legend_fields={"file": "run"}, default_param="idx",
                                   name="ellipsometry_comparison", legend_checked=("file",),
                                   data_page=pair([("Show", self.cb_c_what)],
                                                  [("", info_label("x axis, Ψ/Δ settings and 'relative to "
                                                                   "start' as on the left."))]),
                                   extra_buttons=(self.btn_c_add,))
        self.cb_c_what.currentIndexChanged.connect(self.cmp.replot)
        self.views.addTab(self.cmp, "Comparison")
        self.layer_panel = LayerModelPanel(self)
        self.db = self.layer_panel.db           # same name as in every other tab (loading.py, open from DB)
        self.db.host = self
        self.cmp.connect_db(self.db, lambda path: (path, None))
        self.views.addTab(self.layer_panel, "Layer model")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(panel)
        split.addWidget(self.views)
        split.setStretchFactor(1, 1)
        box = QVBoxLayout(self)
        box.addWidget(split, 1)
        box.addWidget(self.layer_panel.db.to_bar())     # 'Database & lab book' bar like the other tabs

    # ---------------------------------------------------------------- loading
    def on_film(self):
        for p in open_files(self, "Film run", FILTER, key="ellips_dir"):
            self.load_film(p)

    def on_cal(self):
        for p in open_files(self, "Calibration run", FILTER, key="ellips_dir"):
            self.load_cal(p)

    def on_growth_import(self):
        """Growth header of the loaded film run (or of a chosen file) -> lab book."""
        from evalprog.core.ellipsometry.header import load_headers
        from .db_widgets import current_db
        from .growth_import_dialog import open_for
        path = self.film.path if self.film is not None else None
        if path is not None:
            try:
                load_headers(path)
            except (ValueError, OSError):       # no growth header in the loaded run
                path = None
        if path is None:
            chosen = open_files(self, "Ellipsometry file with growth header", FILTER, key="ellips_dir")
            if not chosen:
                return
            path = chosen[0]
        open_for(self, current_db(), path)

    def _add_run(self, log):
        self.runs = [r for r in self.runs if str(r.path) != str(log.path)] + [log]
        self.cmp.set_items([(str(r.path), r.name) for r in self.runs])

    def on_add_runs(self):
        for p in open_files(self, "Runs to compare", FILTER, multi=True, key="ellips_dir"):
            try:
                self._add_run(load_log(p))
            except Exception as e:  # noqa: BLE001
                show_error(self, "Load run", e, path=p)

    def _run_steps(self, relative: bool) -> list:
        """How Ψ and Δ were made from the lock-in signals (settings on the left)."""
        s = self.setup()
        out = [step("Ψ/Δ from the lock-in signals", wavelength_nm=self.sp_wl.value(), angle_deg=self.sp_ang.value(),
                    PEM_deg=self.sp_d0.value(), rms=self.chk_rms.isChecked(),
                    phase_f_2f_deg=[self.sp_pf.value(), self.sp_p2.value()],
                    gain=[self.sp_gain.value(), self.sp_gr.value()],
                    polariser_analyser_error_deg=[self.sp_perr.value(), self.sp_aerr.value()],
                    delta_offset_deg=self.sp_doff.value())] if s is not None else []
        if relative:
            out.append(step("relative to the start", first_points=self.sp_nref.value()))
        return out

    def run_curves(self, d) -> list:
        """Ψ(t) and Δ(t) of a run with the settings on the left, for the database."""
        t = d.df["t"].to_numpy(float)
        psi, delta, _ = psi_delta(d.df, self.setup())
        rel = self.chk_rel.isChecked()
        if rel:
            psi, delta = reference_correction(psi, delta, self.sp_nref.value())
            delta = np.degrees(np.unwrap(np.radians(delta)))
        yl = ("Ψ − Ψ0 (°)", "Δ − Δ0 (°)") if rel else ("Ψ (°)", "Δ (°)")
        return [Curve(n, t, np.asarray(y, float), "t (s)", lab, single=True, kind=lab, steps=self._run_steps(rel))
                for n, y, lab in (("Psi(t)", psi, yl[0]), ("Delta(t)", delta, yl[1]))]

    def _cmp_curves(self, keys, param, right_sig):
        """One quantity of several runs against time or temperature."""
        what = self.cb_c_what.currentText()
        use_T = self.cb_x.currentText() == "temperature"
        rel = self.chk_rel.isChecked()
        curves, path = [], None
        for d in self.runs:
            if str(d.path) not in keys:
                continue
            x = (d.df["T"] if use_T else d.df["t"]).to_numpy(float)
            if what.startswith("I"):
                y = d.df["I"].to_numpy(float)
            else:
                psi, delta, s2p = psi_delta(d.df, self.setup())
                if rel and not what.startswith("q"):
                    psi, delta = reference_correction(psi, delta, self.sp_nref.value())
                    delta = np.degrees(np.unwrap(np.radians(delta)))
                y = np.asarray({"Ψ": psi, "Δ": delta}.get(what, s2p), float)
            path = path or d.path
            curves.append({"x": x, "y": y, "p": None, "err": None, "fit": None,
                           "parts": {"file": d.name}, "name": d.name,
                           "steps": [] if what.startswith("I") else
                           self._run_steps(rel and not what.startswith("q"))})
        if not curves:
            raise ValueError("No run marked.")
        ylab = {"Ψ": "Ψ − Ψ0 (°)" if rel else "Ψ (°)", "Δ": "Δ − Δ0 (°)" if rel else "Δ (°)",
                "I (DC intensity)": "I (V)"}.get(what, "q / q_max")
        xlab = "Pyrometer temperature (°C)" if use_T else "Time (s)"
        return {"curves": curves, "xlabel": xlab, "ylabel": ylab, "path": path,
                "columns": ("T" if use_T else "t", "C" if use_T else "s", what.split()[0], "")}

    def load_film(self, path):
        try:
            self.film = load_log(path)
            self._add_run(self.film)
        except Exception as e:  # noqa: BLE001
            return show_error(self, "Load film run", e, path=path)
        self.layer_panel.db.set_source(path)
        self.update_label()
        self.redraw()

    def load_cal(self, path):
        try:
            self.cal = load_log(path)
            self._add_run(self.cal)
        except Exception as e:  # noqa: BLE001
            return show_error(self, "Load calibration", e, path=path)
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

    def setup(self):
        return Setup(self.sp_wl.value(), self.sp_ang.value(), self.sp_d0.value(),
                     self.chk_rms.isChecked(), self.sp_pf.value(), self.sp_p2.value(),
                     self.sp_gain.value(), self.sp_gr.value(), self.sp_perr.value(),
                     self.sp_aerr.value(), self.sp_doff.value())

    def on_fresnel(self):
        psi, dl = fresnel_psi_delta(complex(self.sp_rn.value(), self.sp_rk.value()),
                                    self.sp_ang.value())
        self.sp_rpsi.setValue(psi)
        self.sp_rdel.setValue(dl)

    def on_fit(self):
        if self.film is None:
            return
        key = {"gain": "gain", "analyser error": "ana_err_deg",
               "polariser error": "pol_err_deg"}[self.cb_fit.currentText()]
        try:
            s = fit_to_reference(self.film.df, self.setup(), self.sp_rpsi.value(),
                                 self.sp_rdel.value(), self.sp_nref.value(), key)
        except Exception as e:  # noqa: BLE001
            return show_error(self, "Fit to reference", e)
        for w, v in ((self.sp_gain, s.gain), (self.sp_aerr, s.ana_err_deg),
                     (self.sp_perr, s.pol_err_deg), (self.sp_doff, s.delta_offset_deg)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.chk_rel.setChecked(False)
        self.redraw_pd()

    def pd_arrays(self):
        d = self.film
        if d is None:
            return None
        psi, delta, s2p = psi_delta(d.df, self.setup())
        if self.chk_rel.isChecked():
            psi, delta = reference_correction(psi, delta, self.sp_nref.value())
            delta = np.degrees(np.unwrap(np.radians(delta)))
        return psi, delta, s2p

    def redraw_pd(self, *_):
        fig = self.plot_pd.figure
        fig.clear()
        r = self.pd_arrays()
        if r is None:
            return self.plot_pd.draw()
        psi, delta, s2p = r
        t = self.film.df["t"]
        ax = fig.subplots(3, 1, sharex=True)
        rel = self.chk_rel.isChecked()
        ax[0].plot(t, psi, lw=0.8)
        ax[0].set_ylabel("Ψ − Ψ0 (°)" if rel else "Ψ (°)")
        ax[1].plot(t, delta, lw=0.8, color="tab:red")
        ax[1].set_ylabel("Δ − Δ0 (°, unwrapped)" if rel else "Δ (°)")
        ax[2].plot(t, s2p, lw=0.8, color="k")
        ax[2].axhline(1, color="gray", ls=":")
        ax[2].set_ylabel("q / q_max (= sin 2Ψ at 45°/45°, must be ≤ 1)")
        ax[2].set_xlabel("Time (s)")
        tt = t.to_numpy()
        if self.chk_status.isChecked():
            for st, i0, i1 in self.film.segments():
                c = STATUS_COLORS.get(st)
                if c:
                    for a in ax:
                        a.axvspan(tt[i0], tt[min(i1, len(tt) - 1)], color=c, alpha=0.5, lw=0)
        for a in ax:
            a.grid(alpha=0.3)
        ax[0].set_title(f"{self.film.name}: λ = {self.sp_wl.value():g} nm, "
                        f"θ = {self.sp_ang.value():g}°, δ0 = {self.sp_d0.value():g}°")
        self.plot_pd.draw()

    def redraw_fr(self, *_):
        fig = self.plot_fr.figure
        fig.clear()
        d = self.cal
        if d is None:
            return self.plot_fr.draw()
        t, I = d.df["t"].to_numpy(), d.df["I"].to_numpy()
        mx, mn, y = find_fringes(t, I, self.sp_sm.value(), self.sp_pr.value())
        sub = Substrate(self.sp_th.value(), self.sp_n.value(), self.sp_al.value() * 1e-6,
                        self.sp_dn.value() * 1e-6, self.sp_T0.value())
        ext, T_ext, T_t, dT = fringe_temperature(t, mx, mn, sub, self.sp_wl.value(),
                                                 self.sp_ang.value())
        ax = fig.subplots(2, 1, sharex=True)
        ax[0].plot(t, I, lw=0.5, color="0.6")
        ax[0].plot(t, y, lw=0.8, color="k")
        ax[0].plot(t[mx], y[mx], "r^", ms=3)
        ax[0].plot(t[mn], y[mn], "bv", ms=3)
        ax[0].set_ylabel("I (V)")
        ax[0].set_title(f"{d.name}: {len(mx)} maxima, {len(mn)} minima, "
                        f"ΔT per fringe ≈ {dT:.2f} K")
        if T_t is not None:
            ax[1].plot(t, T_t, lw=1, label="from fringes")
        ax[1].plot(t, d.df["T"], lw=1, label="pyrometer")
        ax[1].set_ylabel("T (°C)")
        ax[1].set_xlabel("Time (s)")
        ax[1].legend()
        ax1b = ax[1].twinx()
        ax1b.plot(t, d.df["heater_A"], lw=0.6, color="tab:gray")
        ax1b.set_ylabel("Heater (A)")
        for a in ax:
            a.grid(alpha=0.3)
        self.plot_fr.draw()

    def redraw(self, *_):
        self.redraw_pd()
        self.redraw_fr()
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
        flush_debounced(self)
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
        r = self.pd_arrays() if d is self.film else None
        if r is not None:
            df["psi_deg"], df["delta_deg"], df["sin2psi"] = r
        df.to_csv(p, index=False)
