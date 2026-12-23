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
from PySide6.QtWidgets import QCheckBox, QLabel, QListWidget, QPushButton, QSplitter, QVBoxLayout, QWidget

from evalprog.core import harmonics as hh
from evalprog.core import mr_fit as mf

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
        self._build()

    def _build(self):
        self.cb_model = combo(MODELS)
        self.cb_sig = combo(hh.VOLTAGE_COLS, hh.RE1)
        self.cb_model.currentIndexChanged.connect(self._on_model)
        self.cb_xx = combo([])
        self.cb_xx.currentIndexChanged.connect(self._pair_hall)
        self.cb_xy = combo([])
        self.cb_hln = combo([])
        for cb in (self.cb_xx, self.cb_xy, self.cb_hln, self.cb_sig):
            cb.currentIndexChanged.connect(self.show_phi)
        # the sweeps are chosen in lists (ρxx in the list of the page, ρxy here); the combos only hold the choice
        self.ls_xy = QListWidget()
        self.ls_xy.setMaximumHeight(90)
        self.ls_xy.currentTextChanged.connect(lambda t: t and self.cb_xy.setCurrentText(t.split("   [")[0]))
        self.cb_xy.currentIndexChanged.connect(self._sel_xy)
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
        b_save = QPushButton("Save CSV + PNG")
        b_save.clicked.connect(self.on_save)

        self.row_tb = hbox("ρxx sweep (list on the left):", self.lb_xx, "ρxy sweep (list):", self.ls_xy, "Bands",
                           self.cb_bands, self.chk_rho0)
        self.row_hln = hbox("ρxx sweep (list on the left):", self.lb_xx, "Thickness", self.sp_t, self.chk_bg)
        self.row_k = hbox(self.chk_log, info_label("all longitudinal sweeps"))
        self.help = info_label("")
        self.lb_phi = info_label("")
        self.plot = PlotWidget()
        self.table = ResultsTable(["Quantity", "Value", "±", "Unit"])
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([560, 150])
        v = QVBoxLayout(self)
        v.addWidget(hbox("Model", self.cb_model, "Signal", self.cb_sig, "B max", self.sp_bmax, b_fit, b_save))
        for w in (self.row_tb, self.row_hln, self.row_k, self.help, self.lb_phi):
            v.addWidget(w)
        v.addWidget(split, 1)
        self._on_model()

    # ------------------------------------------------------------ state
    def _on_model(self, *_):
        m = self.cb_model.currentIndex()
        self.row_tb.setVisible(m == 0)
        self.row_hln.setVisible(m == 1)
        self.row_k.setVisible(m == 2)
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
        self.ls_xy.blockSignals(True)
        self.ls_xy.clear()
        self.ls_xy.addItems(xy)
        self.ls_xy.blockSignals(False)
        self._sel_xy()
        t_um = getattr(self.tab, "sp_t", None)
        if t_um is not None and t_um.value() and not self.sp_t.value():
            self.sp_t.setValue(t_um.value() * 1e3)
        self._pair_hall()

    def _sel_xy(self, *_):
        t = self.cb_xy.currentText()
        for i in range(self.ls_xy.count()):
            if self.ls_xy.item(i).text() == t:
                self.ls_xy.blockSignals(True)
                self.ls_xy.setCurrentRow(i)
                self.ls_xy.blockSignals(False)

    def show_phi(self, *_):
        """Which φ enters the fit (set per sweep and harmonic in the phase page)."""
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
            self.table.set_rows(fit.table())
            for line in fit.log:
                self.tab.log(f"  {line}")
            self.tab.log(title + ": " + "; ".join(f"{q} = {v:.4g} ± {e:.2g} {u}" for q, v, e, u in fit.table()[:-1]))
            self.last = ("two_band", fit, title, rx)
            self.runs[("two_band", str(rx.path))] = (fit, title)
            self.run_cfg[("two_band", str(rx.path))] = self._cfg("two_band", ry=ry.label)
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
            self.table.set_rows(fit.table())
            self.tab.log(f"{title}: α = {fit.alpha:.4g} ± {fit.alpha_err:.2g}, "
                         f"l_φ = {fit.l_phi_nm:.4g} ± {fit.l_phi_err_nm:.2g} nm")
            self.last = ("hln", fit, title, rx)
            self.runs[("hln", str(rx.path))] = (fit, title)
            self.run_cfg[("hln", str(rx.path))] = self._cfg("hln")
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
                curves.append({"x": x / 1e8, "mr": mr,      # B/ρ0: T/(Ω m) -> T/(µΩ cm) "T": r.T_K,
                               "name": f"{r.T_K:.3g} K" if r.T_K is not None else r.path.stem, "path": r.path})
                rows.append((curves[-1]["name"] + ": ρ₀", rho0 * 1e8, float("nan"), "µΩ cm"))
            if not curves:
                raise ValueError("No longitudinal sweep with resistivity (set the sample geometry).")
            draw_kohler(self.plot.figure, curves, self.chk_log.isChecked())
            self.table.set_rows(rows)
            self.last = ("kohler", curves, "Kohler plot", None)
        self.plot.draw()

    def _cfg(self, kind, **extra) -> dict:
        return {"kind": kind, "signal": self.cb_sig.currentText(), "bmax": self.sp_bmax.value(),
                "bands": self.cb_bands.currentText(), "rho0": self.chk_rho0.isChecked(),
                "t_nm": self.sp_t.value(), "bg": self.chk_bg.isChecked(), **extra}

    def state(self, res) -> list:
        """Settings of the two-band / HLN fits of this sweep for the database (see :meth:`restore`)."""
        return [dict(c) for (kind, path), c in self.run_cfg.items() if path == str(res.path)]

    def restore(self, res, states: list) -> int:
        """Run the stored fits of a sweep again with their settings (after 'Open' from the database)."""
        n = 0
        for c in states or []:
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
            label = "Two-band fit" if kind == "two_band" else "HLN fit"
            for q, v, e, u in fit.table():
                if v is not None and np.isfinite(v):
                    out.append(Result(q, float(v), float(e) if np.isfinite(e) else None, u, label))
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
        try:
            if kind == "two_band":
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
