"""AC susceptibility page of the MPMS tab (MPMS3 AC option).

chi'(T), chi''(T) for several frequencies, chi(f) isotherms, chi(H_dc); peak position vs
frequency (Mydosh parameter, Arrhenius, Vogel–Fulcher), Cole–Cole plots / fits and unit
conversion (emu/Oe -> per volume / mass / mol, CGS and SI). The numerics live in
:mod:`evalprog.core.mpms.ac`; this widget only uses the owning :class:`MPMSTab` for the loaded
files, the sample geometry, the log and the result list.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget

from evalprog.core.export import now, save_canvas, write_frame
from evalprog.core.mpms import ac

from .common import tab_page
from .widgets import PlotWidget, combo, hbox, ispin, show_error, spin

MODE_ITEMS = {"χ(T) – one curve per frequency": "T",
              "χ(f) – one curve per temperature": "f",
              "χ(H_dc) – one curve per frequency": "H"}
SHORT = {"T": "T", "f": "f", "H": "H_dc"}


def _fmt_list(v, n=8):
    return ", ".join(f"{x:g}" for x in v[:n]) + (" …" if len(v) > n else "")


class ACPanel(QWidget):
    def __init__(self, tab):
        super().__init__()
        self.tab = tab
        self.peaks = None            # dict(f, tp, value) of the last peak search
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self):
        self.cb_file = combo([])
        self.cb_mode = combo(list(MODE_ITEMS))
        self.cb_field = combo([])
        self.cb_temp = combo([])
        self.cb_qty = combo(list(ac.CHI_QUANTITIES), "chi (emu/Oe)")
        self.sp_amp = spin(0.0, 0, 1e4, 3, 0.5, " Oe")
        self.sp_amp.setSpecialValueText("from file")
        self.chk_err = QCheckBox("error bars")
        self.chk_both = QCheckBox("χ' and χ''")
        self.chk_both.setChecked(True)
        for w in (self.cb_file, self.cb_mode, self.cb_field, self.cb_temp, self.cb_qty):
            w.currentIndexChanged.connect(self._on_select)
        self.sp_amp.valueChanged.connect(self.replot)
        self.chk_err.toggled.connect(self.replot)
        self.chk_both.toggled.connect(self.replot)
        self.cb_file.currentIndexChanged.connect(self._fill_fields)

        # series page
        self.plot_s = PlotWidget(figsize=(9, 7))
        # peak page
        self.cb_peak = combo(["χ' (maximum)", "χ'' (maximum)"])
        self.sp_tmin = spin(0.0, 0, 2000, 2, 1, " K")
        self.sp_tmax = spin(0.0, 0, 2000, 2, 1, " K")
        self.sp_tmin.setSpecialValueText("auto")
        self.sp_tmax.setSpecialValueText("auto")
        self.sp_smooth = ispin(3, 1, 25)
        self.btn_peaks = QPushButton("Find peaks + Mydosh / Arrhenius / Vogel–Fulcher")
        self.btn_peaks.clicked.connect(self.on_peaks)
        self.plot_p = PlotWidget(figsize=(10, 5))
        # Cole-Cole page
        self.ed_cc_t = QLineEdit()
        self.ed_cc_t.setPlaceholderText("temperatures in K, e.g. 12, 14, 16 (empty: measured isotherms)")
        self.chk_cc_fit = QCheckBox("fit Cole–Cole function")
        self.chk_cc_fit.setChecked(True)
        self.btn_cc = QPushButton("Cole–Cole plot / fit")
        self.btn_cc.clicked.connect(self.on_cole_cole)
        self.plot_c = PlotWidget(figsize=(7, 6))
        # export
        self.btn_csv = QPushButton("Save χ data (.csv)")
        self.btn_csv.clicked.connect(self.on_save_csv)
        self.btn_fig = QPushButton("Save figure (.png)")
        self.btn_fig.clicked.connect(self.on_save_fig)

        pages = QTabWidget()
        self.pages = pages
        pages.addTab(self.plot_s, "χ' / χ''")
        pages.addTab(tab_page([hbox("Peak of", self.cb_peak, "T window", self.sp_tmin, "…", self.sp_tmax,
                                    "smoothing (points)", self.sp_smooth), self.btn_peaks], self.plot_p),
                     "T_p vs frequency")
        pages.addTab(tab_page([hbox("T", self.ed_cc_t), hbox(self.chk_cc_fit, self.btn_cc)], self.plot_c),
                     "Cole–Cole")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(hbox("File", self.cb_file, "Plot", self.cb_mode))
        lay.addWidget(hbox("DC field", self.cb_field, "Temperature (H_dc plot)", self.cb_temp, self.chk_both,
                           self.chk_err))
        lay.addWidget(hbox("Quantity", self.cb_qty, "AC amplitude", self.sp_amp, self.btn_csv, self.btn_fig))
        lay.addWidget(pages, 1)

    # ------------------------------------------------------------------ data access
    def refresh(self):
        """Called by the tab whenever the list of loaded files changes."""
        old = self.cb_file.currentText()
        files = [d for d, _ in self.tab.datasets if ac.has_ac(d)]
        self._files = {d.path.name: d for d in files}
        self.cb_file.blockSignals(True)
        self.cb_file.clear()
        self.cb_file.addItems(list(self._files))
        i = self.cb_file.findText(old)
        self.cb_file.setCurrentIndex(max(i, 0))
        self.cb_file.blockSignals(False)
        self._fill_fields()

    def _data(self):
        return getattr(self, "_files", {}).get(self.cb_file.currentText())

    def _fill_fields(self):
        d = self._data()
        for cb, role in ((self.cb_field, "field"), (self.cb_temp, "temperature")):
            old = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            if d is not None:
                v = ac.distinct(d, role)
                if role == "temperature" and len(v) > 60:
                    v = np.round(np.linspace(v.min(), v.max(), 60), 2)
                cb.addItems([f"{x:g}" for x in v])
            i = cb.findText(old)
            cb.setCurrentIndex(max(i, 0))
            cb.blockSignals(False)
        self._on_select()

    def _on_select(self, *_):
        mode = MODE_ITEMS[self.cb_mode.currentText()]
        self.cb_temp.setEnabled(mode == "H")
        self.cb_field.setEnabled(mode != "H")
        self.replot()

    def _mode(self):
        return MODE_ITEMS[self.cb_mode.currentText()]

    @staticmethod
    def _val(cb):
        try:
            return float(cb.currentText())
        except ValueError:
            return None

    def series(self, mode=None, filt="auto"):
        d = self._data()
        if d is None:
            return []
        mode = mode or self._mode()
        if filt == "auto":
            filt = self._val(self.cb_temp if mode == "H" else self.cb_field)
        return ac.build_series(d, mode, filt)

    def _chi(self, s):
        g = self.tab.geometry()
        return ac.chi_convert(s, self.cb_qty.currentText(), g, self.tab.sp_molar.value(), self.sp_amp.value())

    def _ylabels(self):
        u = ac.chi_unit(self.cb_qty.currentText())
        return f"χ' ({u})", f"χ'' ({u})"

    # ------------------------------------------------------------------ plots
    def replot(self):
        fig = self.plot_s.figure
        fig.clear()
        if self._data() is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Load an MPMS3 AC measurement file (columns Frequency, M', M'').",
                    ha="center", va="center", transform=ax.transAxes)
            self.plot_s.draw()
            return
        try:
            series = self.series()
            conv = [self._chi(s) for s in series]
        except ValueError as exc:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", transform=ax.transAxes, wrap=True)
            self.plot_s.draw()
            return
        both = self.chk_both.isChecked()
        axes = fig.subplots(2 if both else 1, 1, sharex=True, squeeze=False)[:, 0]
        mode = self._mode()
        yl = self._ylabels()
        cm = __import__("matplotlib").colormaps["viridis"]
        for k, (s, (cr, ci, er, ei)) in enumerate(zip(series, conv)):
            col = cm(k / max(len(series) - 1, 1))
            for ax, y, e in zip(axes, (cr, ci), (er, ei)) if both else zip(axes, (cr,), (er,)):
                if self.chk_err.isChecked() and e is not None:
                    ax.errorbar(s.x, y, yerr=e, color=col, lw=1, ms=3, marker="o", label=s.label)
                else:
                    ax.plot(s.x, y, color=col, lw=1, ms=3, marker="o", label=s.label)
        if not both:
            axes[0].set_ylabel(yl[0])
        else:
            axes[0].set_ylabel(yl[0])
            axes[1].set_ylabel(yl[1])
        axes[-1].set_xlabel({"T": "T (K)", "f": "f (Hz)", "H": "H_dc (Oe)"}[mode])
        if mode == "f":
            axes[-1].set_xscale("log")
        for ax in axes:
            ax.grid(alpha=0.25)
        if series:
            axes[0].legend(fontsize=7, title={"T": "f", "f": "T", "H": "f"}[mode], ncol=2 if len(series) > 8 else 1)
        axes[0].set_title(self._title(), fontsize=9)
        self.plot_s.draw()

    def _title(self):
        d = self._data()
        mode = self._mode()
        extra = (f"T = {self.cb_temp.currentText()} K" if mode == "H"
                 else f"H_dc = {self.cb_field.currentText()} Oe")
        return f"{d.path.name} | {extra}"

    # ------------------------------------------------------------------ peaks
    def on_peaks(self):
        try:
            d = self._data()
            if d is None:
                raise ValueError("No AC file loaded.")
            series = self.series("T", self._val(self.cb_field))
            if len(series) < 2:
                raise ValueError("Need χ(T) at two or more frequencies (DC field selected above).")
            comp = 0 if self.cb_peak.currentIndex() == 0 else 1
            lo, hi = self.sp_tmin.value(), self.sp_tmax.value()
            rng = (lo, hi if hi > 0 else 1e9) if (lo > 0 or hi > 0) else None
            f, tp, val, skipped = [], [], [], []
            for s in series:
                y = self._chi(s)[comp]
                try:
                    pk = ac.find_peak(s.x, y, rng, smooth=self.sp_smooth.value())
                except ValueError as exc:
                    skipped.append(f"{s.label}: {exc}")
                    continue
                f.append(s.group)
                tp.append(pk.t_peak)
                val.append(pk.value)
            for m in skipped:
                self.tab.log("AC peak skipped – " + m)
            f, tp = np.array(f), np.array(tp)
            self.peaks = {"f": f, "tp": tp, "value": np.array(val)}
            res = {}
            try:
                res["mydosh"] = ac.mydosh(f, tp)
            except ValueError as exc:
                self.tab.log(f"AC Mydosh: {exc}")
            for name, fn in (("arrhenius", ac.arrhenius_fit), ("vf", ac.vogel_fulcher_fit)):
                try:
                    res[name] = fn(f, tp)
                except (ValueError, RuntimeError) as exc:
                    self.tab.log(f"AC {name}: {exc}")
            if not res:
                raise ValueError("Not enough peaks found for any fit.")
        except ValueError as exc:
            show_error(self, "AC peaks", exc)
            return
        self._plot_peaks(f, tp, res)
        name = f"AC {d.path.stem} @ {self.cb_field.currentText()} Oe"
        rows = [(f"T_p({fi:g} Hz)", t, "K") for fi, t in zip(f, tp)]
        if "mydosh" in res:
            m = res["mydosh"]
            rows += [("Mydosh phi", m.phi, ""), ("dTp/dlog10(f)", m.slope, "K/decade")]
        if "arrhenius" in res:
            a = res["arrhenius"]
            rows += [("Arrhenius Ea/kB", a.ea_k, "K"), ("Arrhenius Ea", a.ea_ev, "eV"),
                     ("Arrhenius f0", a.f0, "Hz"), ("Arrhenius tau0", a.tau0, "s"), ("Arrhenius R2", a.r2, "")]
        if "vf" in res:
            v = res["vf"]
            rows += [("VF T0", v.t0, "K"), ("VF Ea/kB", v.ea_k, "K"), ("VF f0", v.f0, "Hz"),
                     ("VF tau0", v.tau0, "s"), ("VF R2", v.r2, "")]
        self.tab._add_results(name, rows)

    def _plot_peaks(self, f, tp, res):
        fig = self.plot_p.figure
        fig.clear()
        a1, a2 = fig.subplots(1, 2)
        a1.plot(np.log10(f), tp, "o", label="peak positions")
        if "mydosh" in res:
            m = res["mydosh"]
            xs = np.linspace(np.log10(f).min(), np.log10(f).max(), 50)
            a1.plot(xs, np.polyval(np.polyfit(np.log10(f), tp, 1), xs), "-", lw=1,
                    label=f"φ = {m.phi:.4f}")
        a1.set_xlabel("log10 (f / Hz)")
        a1.set_ylabel("T_p (K)")
        a1.legend(fontsize=8)
        a1.grid(alpha=0.25)
        a2.plot(1.0 / tp, np.log(f), "o", label="peak positions")
        ts = np.linspace(tp.min() * 0.97, tp.max() * 1.03, 100)
        if "arrhenius" in res:
            a = res["arrhenius"]
            a2.plot(1.0 / ts, np.log(a.freq(ts)), "-", lw=1,
                    label=f"Arrhenius: Ea/kB = {a.ea_k:.0f} K, τ0 = {a.tau0:.2g} s, R² = {a.r2:.4f}")
        if "vf" in res:
            v = res["vf"]
            tt = ts[ts > v.t0 + 1e-3]
            a2.plot(1.0 / tt, np.log(v.freq(tt)), "--", lw=1,
                    label=f"VF: T0 = {v.t0:.2f} K, Ea/kB = {v.ea_k:.1f} K, τ0 = {v.tau0:.2g} s, R² = {v.r2:.4f}")
        a2.set_xlabel("1 / T_p (1/K)")
        a2.set_ylabel("ln (f / Hz)")
        a2.legend(fontsize=7)
        a2.grid(alpha=0.25)
        self.plot_p.draw()
        self.pages.setCurrentIndex(1)

    # ------------------------------------------------------------------ Cole-Cole
    def _isotherms(self):
        """List of (T, f, chi', chi'') for the Cole–Cole plot."""
        out = []
        txt = self.ed_cc_t.text().strip()
        if txt:
            try:
                temps = [float(x) for x in txt.replace(";", ",").split(",") if x.strip()]
            except ValueError:
                raise ValueError("Temperatures must be numbers separated by commas.") from None
            tser = self.series("T", self._val(self.cb_field))
            for T in temps:
                f, cr, ci = ac.at_temperature(tser, T, self._chi)
                if f.size >= 3:
                    out.append((T, f, cr, ci))
            return out
        for s in self.series("f", self._val(self.cb_field)):
            if s.n >= 3:
                cr, ci = self._chi(s)[:2]
                out.append((s.group, s.x, cr, ci))
        return out

    def on_cole_cole(self):
        try:
            iso = self._isotherms()
            if not iso:
                raise ValueError("No isotherm with at least 3 frequencies. Measure χ(f) at fixed T or "
                                 "enter temperatures (interpolated from χ(T) sweeps).")
            if len(iso) > 12:
                step = int(np.ceil(len(iso) / 12))
                iso = iso[::step]
        except ValueError as exc:
            show_error(self, "Cole–Cole", exc)
            return
        fig = self.plot_c.figure
        fig.clear()
        ax = fig.add_subplot(111)
        cm = __import__("matplotlib").colormaps["viridis"]
        rows = []
        name = f"ColeCole {self._data().path.stem} @ {self.cb_field.currentText()} Oe"
        for k, (T, f, cr, ci) in enumerate(iso):
            col = cm(k / max(len(iso) - 1, 1))
            ax.plot(cr, ci, "o", color=col, ms=4, label=f"{T:.3g} K")
            if self.chk_cc_fit.isChecked():
                try:
                    r = ac.cole_cole_fit(f, cr, ci)
                except (ValueError, RuntimeError) as exc:
                    self.tab.log(f"Cole–Cole {T:.3g} K: {exc}")
                    continue
                fs = np.logspace(np.log10(f.min()) - 1, np.log10(f.max()) + 1, 300)
                ax.plot(*ac.cole_cole_curve(r, fs), "-", color=col, lw=1)
                self.tab.log(f"Cole-Cole {T:.4g} K: τ = {r.tau:.3g} s, α = {r.alpha:.3f}, "
                             f"χ_T = {r.chi_t:.4g}, χ_S = {r.chi_s:.4g}, rms = {r.rms:.2g}")
                rows += [(f"tau({T:.3g} K)", r.tau, "s"), (f"alpha({T:.3g} K)", r.alpha, ""),
                         (f"chiT({T:.3g} K)", r.chi_t, ""), (f"chiS({T:.3g} K)", r.chi_s, "")]
        yl = self._ylabels()
        ax.set_xlabel(yl[0])
        ax.set_ylabel(yl[1])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2 if len(iso) > 6 else 1)
        self.plot_c.draw()
        self.pages.setCurrentIndex(2)
        if rows:
            self.tab._add_results(name, rows)

    # ------------------------------------------------------------------ export
    def _base(self):
        return f"{self.tab._base()}_AC"

    def on_save_csv(self):
        try:
            series = self.series()
            frames = []
            ylab = self._ylabels()
            for s in series:
                cr, ci, er, ei = self._chi(s)
                frames.append(pd.DataFrame({
                    "series": s.label, "T (K)": s.T, "H_dc (Oe)": s.H, "f (Hz)": s.f, "h_ac (Oe)": s.amp,
                    ylab[0]: cr, ylab[1]: ci,
                    "chi' error": er if er is not None else np.nan,
                    "chi'' error": ei if ei is not None else np.nan}))
        except ValueError as exc:
            show_error(self, "Export", exc)
            return
        if not frames:
            return
        p = f"{self._base()}_{self._mode()}.csv"
        g = self.tab.geometry()
        meta = {"Content": "MPMS3 AC susceptibility", "Evaluated": now(), "Source": str(self._data().path),
                "Quantity": self.cb_qty.currentText(), "Plot": self.cb_mode.currentText(),
                "Selection": self._title(),
                "Geometry": f"volume {g.volume_cm3_eff():.6g} cm3, mass {g.mass_mg} mg, "
                            f"molar mass {self.tab.sp_molar.value()} g/mol"}
        write_frame(p, meta, pd.concat(frames, ignore_index=True))
        self.tab.log(f"Saved: {p}")
        self.tab.db.attach(p, "AC chi csv")

    def on_save_fig(self):
        w = self.pages.currentWidget()
        plot = {0: self.plot_s, 1: self.plot_p, 2: self.plot_c}[self.pages.currentIndex()]
        p = f"{self._base()}_{['chi', 'Tp', 'ColeCole'][self.pages.currentIndex()]}.png"
        save_canvas(plot.figure, p, self.tab.export.dpi())
        self.tab.log(f"Figure saved: {p}")
        self.tab.db.attach(p, "figure")
