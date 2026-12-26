"""Method 'MR / two-band' of the page 'Hall, MR & Inductance': two-band (Drude) fit of ρxx and ρxy together,
HLN fit of weak (anti-)localisation and the Kohler plot (core: :mod:`evalprog.core.mr_fit`).

Data are the evaluated, symmetrised sweeps of the tab (``tab.sweeps``) converted to resistivity, so
the sample geometry of group 2 must be set. A phase φ set in the phase bar of the page for a
sweep (per harmonic) is applied to the Re/Im signal before it enters the fit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from evalprog.core import boot as bt
from evalprog.core import harmonics as hh
from evalprog.core import mr_fit as mf

from evalprog.db.quality import OUTDATED

from .common import run_async
from .widgets import PlotWidget, ResultsTable, combo, hbox, info_label, show_error, spin

MODELS = ["Two-band (ρxx + ρxy)", "HLN (weak (anti-)localisation)", "Kohler plot"]
BANDS = {"1 band, holes": ("h",), "1 band, electrons": ("e",), "holes + electrons": ("h", "e"),
         "2 hole bands": ("h", "h"), "2 electron bands": ("e", "e")}
HELP = {
    MODELS[0]: "σxx = Σ nᵢeμᵢ/(1+μᵢ²B²), σxy = Σ sᵢnᵢeμᵢ²B/(1+μᵢ²B²) (s = +1 holes); fitted to ρxx "
               "(symmetrised, longitudinal sweep) and ρxy (antisymmetrised, Hall sweep) at the same "
               "temperature, both as resistivity. 'Fix ρxx(0)' ties Σ neμ to the zero-field conductivity.",
    MODELS[1]: "Δσ□ = α·e²/(2π²ħ)·[ψ(½ + Bφ/B) − ln(Bφ/B)] + βB², Bφ = ħ/(4e·lφ²). α ≈ −½ per channel "
               "for weak antilocalisation, +1 for weak localisation. Fit only the low-field cusp (B max).",
    MODELS[2]: "MR = (ρ(B) − ρ₀)/ρ₀ against B/ρ₀ for all longitudinal sweeps: curves fall on one line if "
               "a single scattering time sets the MR (Kohler's rule).",
}


_LABEL = {"two_band": "Two-band fit", "hln": "HLN fit"}


def _rho_curve(res, col, comp):
    """(B in T, ρ in Ω m) of one evaluated sweep: comp 'sym' or 'antisym', both branches.
    The phase rotation φ of the sweep (phase bar) is applied to Re/Im signals."""
    if f"{col}_{comp}" not in res.vloop.columns:
        raise ValueError(f"Signal {col} not present in {res.path.name}.")
    B_oe, _br, y, _unit = hh.get_curve(res, col, comp, "rho")
    B = B_oe / hh.OE_PER_T
    y = y * mf.UOHMCM_TO_OHMM
    ok = np.isfinite(B) & np.isfinite(y)
    return B[ok], y[ok]


# ------------------------------------------------------------------ drawing (screen and export)
def draw_two_band(fig, fit: mf.TwoBandFit, title=""):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    k = 1e8          # Ω m -> µΩ cm
    ax1.plot(fit.B, fit.rxx * k, ".", ms=3, color="0.3", label="ρxx data")
    ax1.plot(fit.B, fit.rxx_fit * k, "-", color="C1", lw=1.5, label="two-band fit")
    ax2.plot(fit.B, fit.rxy * k, ".", ms=3, color="0.3", label="ρxy data")
    ax2.plot(fit.B, fit.rxy_fit * k, "-", color="C1", lw=1.5, label="two-band fit")
    ax1.set_ylabel("ρxx (µΩ cm)")
    ax2.set_ylabel("ρxy (µΩ cm)")
    ax2.set_xlabel("B (T)")
    for a in (ax1, ax2):
        a.legend(loc="best")
    ax1.set_title(title)


def draw_hln(fig, fit: mf.HLNFit, title=""):
    fig.clear()
    ax = fig.subplots()
    ax.plot(fit.B, fit.dsigma, ".", ms=3, color="0.3", label="Δσ□ data")
    ax.plot(fit.B, fit.model, "-", color="C1", lw=1.5,
            label=f"HLN: α = {fit.alpha:.3g}, l_φ = {fit.l_phi_nm:.3g} nm")
    ax.set_xlabel("B (T)")
    ax.set_ylabel("Δσ□ (e²/(2π²ħ))")
    ax.legend(loc="best")
    ax.set_title(title)


def draw_kohler(fig, curves, loglog=False):
    fig.clear()
    ax = fig.subplots()
    temps = [c["T"] for c in curves if c["T"] is not None]
    import matplotlib
    cmap = matplotlib.colormaps["viridis"]
    lo, hi = (min(temps), max(temps)) if temps else (0, 1)
    for c in curves:
        col = cmap((c["T"] - lo) / (hi - lo)) if c["T"] is not None and hi > lo else None
        x, y = c["x"], c["mr"] * 100
        if loglog:
            m = (x > 0) & (y > 0)
            x, y = x[m], y[m]
        ax.plot(x, y, "-", lw=1.3, color=col, label=c["name"])
    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("B / ρ₀ (T / µΩ cm)")
    ax.set_ylabel("MR = Δρ/ρ₀ (%)")
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Kohler plot")


# ------------------------------------------------------------------ panel
class MRFitPanel(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.last = None          # (kind, result, title, meta)
        self.runs: dict = {}      # (kind, path of the longitudinal sweep) -> (fit, title)
        self.run_cfg: dict = {}   # same key -> settings of the fit (stored in the database)
        self.inputs: dict = {}    # same key -> data the fit was made with (see outdated())
        self._build()

    def _build(self):
        self.cb_model = combo(MODELS)
        self.cb_sig = combo(hh.VOLTAGE_COLS, hh.RE1)
        self.cb_model.currentIndexChanged.connect(self._on_model)
        self.cb_xx = combo([])
        self.cb_xx.currentIndexChanged.connect(self._pair_hall)
        self.cb_xy = combo([])
        self.cb_hln = combo([])
        self.cb_hln.currentIndexChanged.connect(self._sample_thickness)
        for cb in (self.cb_xx, self.cb_xy, self.cb_hln, self.cb_sig):
            cb.currentIndexChanged.connect(self.show_phi)
        # the sweeps are chosen in lists (ρxx in the list of the page, ρxy here); the combos only hold the choice
        self.lb_xy = QLabel("–")
        self.lb_xx = QLabel("–")
        self.cb_bands = combo(BANDS, "holes + electrons")
        self.chk_rho0 = QCheckBox("fix ρxx(0)")
        self.sp_t = spin(0.0, 0, 1e6, 2, 1, " nm")
        self.sp_t.setToolTip("Film thickness for the sheet conductance (taken from group 2 if set there)")
        self.chk_bg = QCheckBox("quadratic background βB²")
        self.chk_bg.setChecked(True)
        self.chk_log = QCheckBox("log-log")
        self.chk_log.toggled.connect(lambda *_: self.on_fit() if self.cb_model.currentIndex() == 2 else None)
        self.sp_bmax = spin(0.0, 0, 100, 2, 0.5, " T")
        self.sp_bmax.setSpecialValueText("all")
        self.sp_bmax.setToolTip("Fit range |B| ≤ B max (0 = the whole sweep)")
        b_fit = QPushButton("▶  Fit")
        b_fit.clicked.connect(self.on_fit)
        self.b_boot = QPushButton("Robust errors")
        self.b_boot.setToolTip("Errors from 200 repeated fits to synthetic data with the noise of this measurement "
                              "(bootstrap). Unlike the covariance errors they are right for correlated parameters and "
                              "for residuals that are correlated along the curve. Not included: a wrong model, other "
                              "minima far away, geometry and phase. Runs in the background.")
        self.b_boot.clicked.connect(lambda: self.on_errors())
        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)

        self.row_tb = hbox("ρxx sweep (left column):", self.lb_xx, "ρxy sweep (select the Hall measurement too, else nearest T):", self.lb_xy, "Bands",
                           self.cb_bands, self.chk_rho0)
        self.row_hln = hbox("ρxx sweep (left column):", self.lb_xx, "Thickness", self.sp_t, self.chk_bg)
        self.row_k = hbox(self.chk_log, info_label("all longitudinal sweeps"))
        self.help = info_label("")
        self.lb_phi = info_label("")
        self.lb_old = info_label("")
        self.lb_old.setStyleSheet("color: #b35c00; font-weight: bold;")
        self.lb_old.setVisible(False)
        self.plot = PlotWidget()
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit", "68 % range", "Errors from"])
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([560, 150])
        v = QVBoxLayout(self)
        v.addWidget(hbox("Model", self.cb_model, "Signal", self.cb_sig, "B max", self.sp_bmax, b_fit, self.b_boot, b_save))
        for w in (self.row_tb, self.row_hln, self.row_k, self.help, self.lb_phi, self.lb_old):
            v.addWidget(w)
        v.addWidget(split, 1)
        self._on_model()

    # ------------------------------------------------------------ state
    def _on_model(self, *_):
        m = self.cb_model.currentIndex()
        self.row_tb.setVisible(m == 0)
        self.row_hln.setVisible(m == 1)
        self.row_k.setVisible(m == 2)
        self.b_boot.setVisible(m == 0)
        self.help.setText(HELP[self.cb_model.currentText()])
        self.show_phi()

    def refresh(self):
        sweeps = self.tab._sorted_sweeps()
        xx = [r.label for r in sweeps if r.geometry != "xy"]
        xy = [r.label for r in sweeps if r.geometry == "xy"] or [r.label for r in sweeps]
        for cb, items in ((self.cb_xx, xx or [r.label for r in sweeps]), (self.cb_xy, xy),
                          (self.cb_hln, xx or [r.label for r in sweeps])):
            keep = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            if keep in items:
                cb.setCurrentText(keep)
            cb.blockSignals(False)
        self._sample_thickness()
        self._pair_hall()
        self._show_outdated()

    # ------------------------------------------------------------ fits of older data
    def _remember(self, key, col, ry, data):
        self.inputs[key] = {"col": col, "ry": str(ry.path) if ry is not None else None, "data": data,
                            "t_nm": self.sp_t.value()}

    def outdated(self, key) -> bool:
        """Were the data of this fit evaluated differently since (thickness, geometry, field grid, φ)?"""
        inp, rx = self.inputs.get(key), self.tab.sweeps.get(key[1])
        if inp is None or rx is None:
            return False
        try:
            now = list(_rho_curve(rx, inp["col"], "sym"))
            if inp["ry"] is not None:
                ry = self.tab.sweeps.get(inp["ry"])
                if ry is None:                      # Hall sweep not loaded any more: nothing to compare with
                    now += inp["data"][2:]
                else:
                    now += _rho_curve(ry, inp["col"], "antisym")
        except ValueError:
            return True
        if key[0] == "hln":
            t = self.tab._t_um(rx)
            if t and abs(t * 1e3 - inp["t_nm"]) > 0.006:         # the field has two decimals
                return True
        return not all(hh.same_data(a, b) for a, b in zip(inp["data"], now))

    def outdated_of(self, res) -> list:
        """Names of the outdated fits of a sweep."""
        return [_LABEL[k[0]] for k in self.runs if k[1] == str(res.path) and self.outdated(k)]

    def fits_changed(self):
        self._show_outdated()
        self.tab.refresh_marks()

    def forget(self, path: str):
        for d in (self.runs, self.run_cfg, self.inputs):
            for k in [k for k in d if k[1] == path]:
                del d[k]
        self._show_outdated()

    def _show_outdated(self):
        old = False
        if self.last is not None and self.last[3] is not None:
            key = (self.last[0], str(self.last[3].path))
            old = self.runs.get(key, (None,))[0] is self.last[1] and self.outdated(key)
        self.lb_old.setText("⚠ Outdated: the measurement was evaluated differently after this fit (thickness, geometry, "
                            "field grid or φ). Press Fit to renew it." if old else "")
        self.lb_old.setVisible(old)

    def _sample_thickness(self, *_):
        """Thickness of the sweep's sample (group 2); free to type only if none is known."""
        r = self.tab._sweep_by_label(self.cb_hln.currentText()) if self.cb_hln.count() else None
        t = self.tab._t_um(r) if r is not None else None
        self.sp_t.setReadOnly(bool(t))
        if t:
            self.sp_t.setValue(t * 1e3)

    def show_phi(self, *_):
        """Which φ enters the fit (set per sweep and harmonic in the phase page)."""
        self._show_outdated()
        self.lb_xy.setText(self.cb_xy.currentText() or "–")
        self.lb_xx.setText(self.cb_hln.currentText() if self.cb_model.currentIndex() == 1 else self.cb_xx.currentText() or "–")
        col = self.cb_sig.currentText()
        key = hh.pair_key(col)
        if key is None:
            self.lb_phi.setText("")
            return
        m = self.cb_model.currentIndex()
        labels = {0: [("ρxx", self.cb_xx), ("ρxy", self.cb_xy)], 1: [("ρxx", self.cb_hln)]}.get(m, [])
        parts = []
        for name, cb in labels:
            r = self.tab._sweep_by_label(cb.currentText())
            if r is not None:
                parts.append(f"{name}: {r.hall_phi.get(key, 0.0):g}°")
        self.lb_phi.setText(f"Phase φ ({key}) used for this signal – " + ", ".join(parts)
                            + ". Change it in the phase bar (choose the sweep and signal there)." if parts else "")

    def _pair_hall(self, *_):
        """Choose the Hall sweep at the temperature closest to the ρxx sweep."""
        rx = self.tab._sweep_by_label(self.cb_xx.currentText())
        if rx is None or rx.T_K is None:
            return
        cands = [r for r in self.tab._sorted_sweeps() if r.geometry == "xy" and r.T_K is not None]
        if cands:
            best = min(cands, key=lambda r: abs(r.T_K - rx.T_K))
            self.cb_xy.setCurrentText(best.label)

    # ------------------------------------------------------------ fitting
    def on_fit(self):
        try:
            self._fit()
        except Exception as exc:  # noqa: BLE001
            show_error(self, "MR fit", exc)
        self.fits_changed()

    def _fit(self):
        m = self.cb_model.currentIndex()
        col = self.cb_sig.currentText()
        bmax = self.sp_bmax.value() or None
        if m == 0:
            rx = self.tab._sweep_by_label(self.cb_xx.currentText())
            ry = self.tab._sweep_by_label(self.cb_xy.currentText())
            if rx is None or ry is None:
                raise ValueError("Evaluate a longitudinal and a Hall sweep first (group 3, Run).")
            Bx, yx = _rho_curve(rx, col, "sym")
            By, yy = _rho_curve(ry, col, "antisym")
            fit = mf.fit_two_band(Bx, yx, By, yy, BANDS[self.cb_bands.currentText()], bmax,
                                  self.chk_rho0.isChecked())
            title = f"Two-band fit: {rx.path.stem} / {ry.path.stem}" + (f", {rx.T_K:.3g} K" if rx.T_K else "")
            draw_two_band(self.plot.figure, fit, title)
            self._show_two_band(fit)
            for line in fit.log:
                self.tab.log(f"  {line}")
            self.tab.log(title + ": " + "; ".join(f"{q} = {v:.4g} ± {e:.2g} {u}" for q, v, e, u in fit.table()[:-1]))
            self.last = ("two_band", fit, title, rx)
            self.runs[("two_band", str(rx.path))] = (fit, title)
            self.run_cfg[("two_band", str(rx.path))] = self._cfg("two_band", ry=ry.label)
            self._remember(("two_band", str(rx.path)), col, ry, [Bx, yx, By, yy])
        elif m == 1:
            rx = self.tab._sweep_by_label(self.cb_hln.currentText())
            if rx is None:
                raise ValueError("Evaluate a longitudinal sweep first (group 3, Run).")
            if not self.sp_t.value():
                raise ValueError("Set the film thickness.")
            B, y = _rho_curve(rx, col, "sym")
            fit = mf.fit_hln(B, y, self.sp_t.value() * 1e-9, bmax, self.chk_bg.isChecked())
            title = f"HLN fit: {rx.path.stem}" + (f", {rx.T_K:.3g} K" if rx.T_K else "")
            draw_hln(self.plot.figure, fit, title)
            self.table.set_rows([(*r, "", "covariance matrix") for r in fit.table()])
            self.tab.log(f"{title}: α = {fit.alpha:.4g} ± {fit.alpha_err:.2g}, "
                         f"l_φ = {fit.l_phi_nm:.4g} ± {fit.l_phi_err_nm:.2g} nm")
            self.last = ("hln", fit, title, rx)
            self.runs[("hln", str(rx.path))] = (fit, title)
            self.run_cfg[("hln", str(rx.path))] = self._cfg("hln")
            self._remember(("hln", str(rx.path)), col, None, [B, y])
        else:
            curves, rows = [], []
            for r in self.tab._sorted_sweeps():
                if r.geometry == "xy":
                    continue
                try:
                    B, y = _rho_curve(r, col, "sym")
                except ValueError as exc:
                    self.tab.log(f"  Kohler: skipped {r.path.name}: {exc}")
                    continue
                if bmax:
                    keep = np.abs(B) <= bmax
                    B, y = B[keep], y[keep]
                x, mr, rho0 = mf.kohler(B, y)
                curves.append({"x": x / 1e8, "mr": mr, "T": r.T_K,      # B/ρ0: T/(Ω m) -> T/(µΩ cm)
                               "name": f"{r.T_K:.3g} K" if r.T_K is not None else r.path.stem, "path": r.path})
                rows.append((curves[-1]["name"] + ": ρ₀", rho0 * 1e8, float("nan"), "µΩ cm"))
            if not curves:
                raise ValueError("No longitudinal sweep with resistivity (set the sample geometry).")
            draw_kohler(self.plot.figure, curves, self.chk_log.isChecked())
            self.table.set_rows([(*r, "", "") for r in rows])
            self.last = ("kohler", curves, "Kohler plot", None)
        self._show_outdated()
        self.plot.draw()

    def _show_two_band(self, fit):
        rng = fit.ranges()
        src = "repeated fits" if fit.boot is not None else "covariance matrix"
        self.table.set_rows([(q, v, e, u, f"{rng[q][0]:.4g} … {rng[q][1]:.4g}" if q in rng else "",
                              src if np.isfinite(e) else "") for q, v, e, u in fit.table()])

    def on_errors(self, wait=False):
        """Errors of the two-band fit on screen from repeated fits, in the background."""
        if self.last is None or self.last[0] != "two_band":
            show_error(self, "MR fit", ValueError("Make a two-band fit first."))
            return
        _kind, fit, title, rx = self.last
        key = ("two_band", str(rx.path))
        self.tab.log(f"{title}: robust errors …")

        def robust_errors():
            return mf.two_band_errors(fit)

        def done(b):
            if self.runs.get(key, (None,))[0] is not fit:
                self.tab.log("Robust errors discarded: the fit was repeated or removed meanwhile.")
                return
            cov = [e for _q, _v, e, _u in fit.table()]
            fit.set_boot(b)
            self.run_cfg[key]["errors"] = b.state()
            self.tab.log(f"{title}, robust errors: {b.method()}")
            for (q, v, e, u), c in zip(fit.table()[:-1], cov):
                lo, hi = fit.ranges()[q]
                self.tab.log(f"  {q} = {v:.4g} ± {e:.2g} {u}, 68 %: {lo:.4g} … {hi:.4g} (covariance ± {c:.2g})")
            for w in b.warnings():
                self.tab.log(f"  WARNING: {w}")
            if self.last is not None and self.last[1] is fit:
                self._show_two_band(fit)

        if wait:
            done(robust_errors())
        else:
            run_async(self, robust_errors, done, buttons=[self.b_boot], busy_cursor=False)

    def _cfg(self, kind, **extra) -> dict:
        return {"kind": kind, "signal": self.cb_sig.currentText(), "bmax": self.sp_bmax.value(),
                "bands": self.cb_bands.currentText(), "rho0": self.chk_rho0.isChecked(),
                "t_nm": self.sp_t.value(), "bg": self.chk_bg.isChecked(), **extra}

    def state(self, res) -> list:
        """Settings of the two-band / HLN fits of this sweep for the database (see :meth:`restore`)."""
        return [dict(c, **({"outdated": True} if self.outdated(k) else {}))
                for k, c in self.run_cfg.items() if k[1] == str(res.path)]

    def restore(self, res, states: list) -> int:
        """Run the stored fits of a sweep again with their settings (after 'Open' from the database)."""
        n = 0
        for c in states or []:
            if c.get("outdated"):
                self.tab.log(f"MR fit: the {c.get('kind')} fit of {res.path.name} was outdated when it was saved: "
                             "not restored, fit again.")
                continue
            try:
                self.cb_sig.setCurrentText(c["signal"])
                self.sp_bmax.setValue(float(c.get("bmax", 0)))
                self.cb_bands.setCurrentText(c.get("bands", self.cb_bands.currentText()))
                self.chk_rho0.setChecked(bool(c.get("rho0")))
                self.sp_t.setValue(float(c.get("t_nm", 0)))
                self.chk_bg.setChecked(bool(c.get("bg", True)))
                if c["kind"] == "two_band":
                    self.cb_model.setCurrentIndex(0)
                    self.cb_xx.setCurrentText(res.label)
                    self.cb_xy.setCurrentText(c.get("ry", self.cb_xy.currentText()))
                else:
                    self.cb_model.setCurrentIndex(1)
                    self.cb_hln.setCurrentText(res.label)
                self._fit()
                if c.get("errors") and self.last[0] == "two_band":
                    self.last[1].set_boot(bt.Boot.from_state(c["errors"]))
                    self.run_cfg[("two_band", str(res.path))]["errors"] = c["errors"]
                    self._show_two_band(self.last[1])
                n += 1
            except Exception as exc:  # noqa: BLE001
                self.tab.log(f"MR fit: stored {c.get('kind')} fit of {res.path.name} could not be redone: {exc}")
        return n

    def db_results(self, res) -> list:
        """Two-band / HLN parameters of the fits made for this (longitudinal) sweep."""
        from evalprog.db.store import Result
        out = []
        for (kind, path), (fit, _title) in self.runs.items():
            if path != str(res.path):
                continue
            label = _LABEL[kind]
            mark = OUTDATED if self.outdated((kind, path)) else ""
            for q, v, e, u in fit.table():
                if v is not None and np.isfinite(v):
                    out.append(Result(mark + q, float(v), float(e) if np.isfinite(e) else None, u, label))
        return out

    # ------------------------------------------------------------ saving
    def on_save(self):
        if self.last is None:
            show_error(self, "MR fit", ValueError("Fit first."))
            return
        kind, fit, title, res = self.last
        path = res.path if res is not None else fit[0]["path"]
        base = f"{hh.safe_name(kind)}_{hh.stamp()}"
        meta = {"Content": title, "Evaluated": hh.now()}
        if res is not None and self.outdated((kind, str(res.path))):
            meta["Outdated"] = "the measurement was evaluated differently after this fit"
        try:
            if kind == "two_band":
                meta["Errors from"] = fit.boot.method() if fit.boot is not None else "covariance matrix"
                meta.update({q: f"{v:.6g} ± {e:.3g} {u}" for q, v, e, u in fit.table()})
                cols = [("B", "T", "", fit.B), ("rho_xx", "uOhm cm", "data", fit.rxx * 1e8),
                        ("rho_xx fit", "uOhm cm", "", fit.rxx_fit * 1e8), ("rho_xy", "uOhm cm", "data", fit.rxy * 1e8),
                        ("rho_xy fit", "uOhm cm", "", fit.rxy_fit * 1e8)]
                draw, args = draw_two_band, (fit, title)
            elif kind == "hln":
                meta.update({q: f"{v:.6g} ± {e:.3g} {u}" for q, v, e, u in fit.table()})
                cols = [("B", "T", "", fit.B), ("dsigma", "e^2/(2 pi^2 hbar)", "data", fit.dsigma),
                        ("dsigma fit", "e^2/(2 pi^2 hbar)", "HLN", fit.model)]
                draw, args = draw_hln, (fit, title)
            else:
                cols = []
                for c in fit:
                    cols += [(f"B/rho0 {c['name']}", "T/(uOhm cm)", "", c["x"]), (f"MR {c['name']}", "%", "", c["mr"] * 100)]
                draw, args = draw_kohler, (fit, self.chk_log.isChecked())
            csv = hh.out_dir(Path(path)) / f"{base}.csv"
            hh.write_origin(csv, meta, cols)
            png = hh.img_dir(Path(path), "mr_fit") / f"{base}.png"
            hh.save_figure(png, 200, draw, *args)
        except Exception as exc:  # noqa: BLE001
            show_error(self, "MR fit", exc)
            return
        self.tab.log(f"MR fit saved: output/{csv.name}, figure output/figures/mr_fit/{png.name}")
