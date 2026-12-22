"""XRD sub-page: Laue (thickness) fringes and superlattice satellites.

Self-contained: the XRD tab creates :class:`FringePanel`, adds it as a page of its
plot tabs, calls :meth:`FringePanel.refresh` when the current scan / correction
changes and asks :meth:`db_results` / :meth:`db_curves` when it builds the database
record. The panel reads ``tab.scan``, ``tab.correction``, ``tab.sub_result`` and
``tab.span_range`` and keeps its results per scan (keyed by the scan object).
All physics is in :mod:`evalprog.core.xrd.fringes`.
"""

from __future__ import annotations

import numpy as np
from matplotlib.ticker import MaxNLocator
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QMessageBox, QPushButton, QWidget

from evalprog import materials
from evalprog.core.xrd import fringes as fr
from evalprog.core.xrd import io as xio
from evalprog.core.xrd.peaks import ka2_position
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Result

from .common import run_async
from .widgets import PlotWidget, combo, group, hbox, info_label, ispin, scroll_panel, show_error, spin


def _pm(v, e, fmt=".4f"):
    if e is None or not np.isfinite(e):
        return f"{v:{fmt}}"
    return f"{v:{fmt}} ± {e:{fmt}}"


class FringePanel(QWidget):
    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.results: dict[int, dict] = {}       # id(scan) -> {"laue", "laue_fit", "sat", "sl_fit"}

        panel, lay = scroll_panel(330)
        # ---------------------------------------------------------- range
        self.sp_lo = spin(0.0, 0, 180, 3, 0.1, " °")
        self.sp_hi = spin(0.0, 0, 180, 3, 0.1, " °")
        self.btn_range = QPushButton("Use range dragged in Preview")
        self.btn_range.clicked.connect(self.on_take_range)
        self.chk_sub = QCheckBox("exclude substrate peaks (± 4 FWHM, incl. Kα2)")
        self.chk_sub.setChecked(True)
        self.chk_ka2 = QCheckBox("Kα2 (strip for positions, model it in fits)")
        self.chk_ka2.setChecked(True)
        self.sp_l = ispin(1, 1, 12)
        self.sp_res = spin(0.02, 0.0005, 0.5, 4, 0.005, " °")
        self.chk_res = QCheckBox("fit resolution")
        btn_ass = QPushButton("Assumptions …")
        btn_ass.clicked.connect(self.on_assumptions)
        lay.addWidget(group("Range (corrected 2θ)", [
            ("from", self.sp_lo), ("to", self.sp_hi), self.btn_range, self.chk_sub, self.chk_ka2,
            ("Reflection (0 0 l), l =", self.sp_l), ("Resolution FWHM", hbox(self.sp_res, self.chk_res)),
            btn_ass]))

        # ---------------------------------------------------------- Laue
        self.sp_c = spin(0.0, 0, 50, 4, 0.01, " Å")
        self.sp_c.setSpecialValueText("from peak")
        self.sp_prom = spin(0.05, 0.005, 2, 3, 0.01, " dec")
        self.chk_sigma = QCheckBox("fit thickness spread σ_N")
        self.chk_sigma.setChecked(True)
        self.btn_find = QPushButton("Fringe spacing → thickness")
        self.btn_find.clicked.connect(self.on_fringes)
        self.btn_laue = QPushButton("▶  Fit Laue model")
        self.btn_laue.clicked.connect(self.on_fit_laue)
        self.lbl_laue = info_label("")
        lay.addWidget(group("Laue fringes (single film)", [
            ("c start", self.sp_c), ("Min. prominence", self.sp_prom), self.chk_sigma,
            self.btn_find, self.btn_laue, self.lbl_laue]))

        # ---------------------------------------------------------- superlattice
        films = materials.film_names()
        self.cb_a = combo(films, "SrTiO3" if "SrTiO3" in films else None, editable=True)
        self.cb_b = combo(films, "SrRuO3" if "SrRuO3" in films else None, editable=True)
        self.sp_da = spin(3.905, 1, 50, 4, 0.001, " Å")
        self.sp_db = spin(3.95, 1, 50, 4, 0.001, " Å")
        self.cb_a.currentTextChanged.connect(lambda t: self._bulk(t, self.sp_da))
        self.cb_b.currentTextChanged.connect(lambda t: self._bulk(t, self.sp_db))
        self.sp_na, self.sp_nb, self.sp_nrep = ispin(5, 1, 500), ispin(5, 1, 500), ispin(10, 1, 1000)
        self.sp_f = spin(1.0, 0.0, 10, 3, 0.1)
        self.sp_nsat = ispin(4, 1, 20)
        self.btn_sat = QPushButton("Satellites → period, SL0")
        self.btn_sat.setToolTip("Searches satellites near the nominal period nA·dA + nB·dB, fits "
                                "s_n = s_SL0 + n/Λ")
        self.btn_sat.clicked.connect(self.on_satellites)
        self.btn_suggest = QPushButton("Suggest nA / nB from Λ")
        self.btn_suggest.clicked.connect(self.on_suggest)
        self.btn_sl = QPushButton("▶  Fit superlattice model")
        self.btn_sl.clicked.connect(self.on_fit_sl)
        self.lbl_sl = info_label("")
        lay.addWidget(group("Superlattice [A_nA / B_nB] × N", [
            ("Layer A", hbox(self.cb_a, self.sp_da)), ("Layer B", hbox(self.cb_b, self.sp_db)),
            ("nA, nB (u.c.)", hbox(self.sp_na, self.sp_nb)), ("Periods N", self.sp_nrep),
            ("f_B/f_A start", self.sp_f), ("Satellite orders ±", self.sp_nsat),
            self.btn_sat, self.btn_suggest, self.btn_sl, self.lbl_sl]))
        self.btn_clear = QPushButton("Clear results of this scan")
        self.btn_clear.clicked.connect(self.on_clear)
        lay.addWidget(self.btn_clear)
        lay.addStretch(1)

        self.plot = PlotWidget(figsize=(9, 6))
        gs = self.plot.figure.add_gridspec(2, 1, height_ratios=[3, 1])
        self.ax = self.plot.figure.add_subplot(gs[0])
        self.ax_res = self.plot.figure.add_subplot(gs[1], sharex=self.ax)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(panel)
        h.addWidget(self.plot, 1)

    # ------------------------------------------------------------ helpers
    def _bulk(self, name, sp):
        if name in materials.film_names():
            try:
                sp.setValue(float(materials.get_film(name).c))
            except Exception:
                pass

    def _res(self) -> dict:
        sc = self.tab.scan
        return self.results.setdefault(id(sc), {}) if sc is not None else {}

    def _data(self):
        """Corrected 2theta, intensity, window, exclusion ranges and common kwargs."""
        sc = self.tab.scan
        if sc is None:
            raise ValueError("Load a scan first.")
        x = np.asarray(self.tab.correction.apply(sc.two_theta), float)
        y = np.asarray(sc.intensity, float)
        lo, hi = self.sp_lo.value(), self.sp_hi.value()
        if hi <= lo:
            if self.tab.span_range:
                lo, hi = self.tab.span_range
                self.sp_lo.setValue(lo)
                self.sp_hi.setValue(hi)
            else:
                raise ValueError("Set a 2θ range (or drag one in the Preview and press 'Use range').")
        exclude = []
        wl2 = sc.wavelength2 or xio.CU_KA2
        if self.chk_sub.isChecked() and self.tab.sub_result is not None:
            for sp in self.tab.sub_result.peaks:
                c = float(self.tab.correction.apply(sp.tt_meas))
                w = max(4 * sp.fit.main.fwhm, 0.05)
                c2 = float(ka2_position(c, sc.wavelength, wl2))
                exclude.append((c - w, c2 + w))
        kw = dict(wavelength=sc.wavelength, wavelength2=wl2, ka2_ratio=sc.ka2_ratio)
        return x, y, (lo, hi), exclude, kw

    # ------------------------------------------------------------ actions
    def on_take_range(self):
        if not self.tab.span_range:
            show_error(self, "No range", ValueError("Drag a range in the upper plot of the Preview first."))
            return
        lo, hi = self.tab.span_range
        self.sp_lo.setValue(lo)
        self.sp_hi.setValue(hi)
        self.refresh()

    def on_assumptions(self):
        QMessageBox.information(self, "Fringe / superlattice analysis",
                                "Physical assumptions:\n\n• " + "\n• ".join(fr.ASSUMPTIONS))

    def on_clear(self):
        if self.tab.scan is not None:
            self.results.pop(id(self.tab.scan), None)
        self.refresh()
        self.tab.db.auto()

    def on_fringes(self):
        try:
            x, y, win, exc, kw = self._data()
            c = self.sp_c.value() or None
            la = fr.laue_fringe_analysis(x, y, window=win, exclude=exc, prominence=self.sp_prom.value(),
                                         lattice=c, ka2=self.chk_ka2.isChecked(), **kw)
            if la.lattice is None:
                c_pk = self.sp_l.value() / float(fr.s_from_tt(la.center, kw["wavelength"]))
                la.lattice, la.n_cells = c_pk, la.thickness / c_pk
        except Exception as exc_:
            show_error(self, "Fringe analysis failed", exc_)
            return
        self._res()["laue"] = la
        self.tab.log(f"Laue fringes: {la.describe()}")
        self.refresh()
        self.tab.db.auto()

    def _run(self, name, job, done, button):
        def wrapped():
            return job()
        wrapped.__name__ = name
        run_async(self, wrapped, done, buttons=[button])

    def on_fit_laue(self):
        try:
            x, y, win, exc, kw = self._data()
        except Exception as exc_:
            show_error(self, "Laue fit", exc_)
            return
        scan = self.tab.scan
        la = self._res().get("laue")
        args = dict(l=self.sp_l.value(), c0=self.sp_c.value() or None, window=win, exclude=exc,
                    resolution=self.sp_res.value(), fit_resolution=self.chk_res.isChecked(),
                    fit_sigma=self.chk_sigma.isChecked(), fit_ka2=self.chk_ka2.isChecked(), **kw)
        if la is not None and la.lattice:
            args["n0"] = la.thickness / (args["c0"] or la.lattice)

        def done(fit):
            self.results.setdefault(id(scan), {})["laue_fit"] = fit
            self.tab.log(f"Laue fit: {fit.describe()}")
            if scan is self.tab.scan:
                self.refresh()
                self.tab.db.auto()

        self._run("fit_laue", lambda: fr.fit_laue(x, y, **args), done, self.btn_laue)

    def _period_nominal(self):
        return self.sp_na.value() * self.sp_da.value() + self.sp_nb.value() * self.sp_db.value()

    def on_satellites(self):
        try:
            x, y, win, exc, kw = self._data()
            m = (x >= win[0]) & (x <= win[1])
            pos, lh = fr.find_satellites(x[m], y[m], period=self._period_nominal(), exclude=exc,
                                         n_max=self.sp_nsat.value(), ka2=self.chk_ka2.isChecked(), **kw)
            sat = fr.satellite_analysis(pos, heights=lh, l=self.sp_l.value(), wavelength=kw["wavelength"],
                                        spacing=1.0 / self._period_nominal())
        except Exception as exc_:
            show_error(self, "Satellite analysis failed", exc_)
            return
        self._res()["sat"] = sat
        self.tab.log(f"Superlattice satellites: {sat.describe()}")
        self.refresh()
        self.tab.db.auto()

    def on_suggest(self):
        sat = self._res().get("sat")
        period = sat.period if sat is not None else None
        if period is None:
            show_error(self, "No period", ValueError("Run 'Satellites → period' first."))
            return
        sug = fr.suggest_layer_numbers(period, self.sp_da.value(), self.sp_db.value(), tol=0.02)
        if not sug:
            self.tab.log(f"No integer nA/nB within 2 % of Λ = {period:.2f} Å")
            return
        self.tab.log("nA/nB candidates for Λ = %.2f Å: " % period +
                     ", ".join(f"{a}/{b} ({dev * 100:+.2f} %)" for a, b, _, dev in sug[:6]))
        # prefer the candidate closest to the current numbers among the good ones
        good = [s for s in sug if abs(s[3]) <= 2 * abs(sug[0][3]) + 0.003]
        cur = (self.sp_na.value(), self.sp_nb.value())
        a, b, _, _ = min(good, key=lambda s: abs(s[0] - cur[0]) + abs(s[1] - cur[1]))
        self.sp_na.setValue(a)
        self.sp_nb.setValue(b)

    def on_fit_sl(self):
        try:
            x, y, win, exc, kw = self._data()
        except Exception as exc_:
            show_error(self, "Superlattice fit", exc_)
            return
        scan = self.tab.scan
        args = dict(n_a=self.sp_na.value(), n_b=self.sp_nb.value(), n_rep=self.sp_nrep.value(),
                    d_a=self.sp_da.value(), d_b=self.sp_db.value(), l=self.sp_l.value(),
                    f_ratio0=self.sp_f.value(), window=win, exclude=exc, resolution=self.sp_res.value(),
                    fit_resolution=self.chk_res.isChecked(), fit_ka2=self.chk_ka2.isChecked(), **kw)
        names = (self.cb_a.currentText().strip() or "A", self.cb_b.currentText().strip() or "B")

        def done(fit):
            fit.fixed["names"] = names
            self.results.setdefault(id(scan), {})["sl_fit"] = fit
            self.tab.log(f"Superlattice fit {names[0]}/{names[1]}: {fit.describe()}")
            if scan is self.tab.scan:
                self.refresh()
                self.tab.db.auto()

        self._run("fit_superlattice", lambda: fr.fit_superlattice(x, y, **args), done, self.btn_sl)

    # ------------------------------------------------------------ plot
    def refresh(self):
        ax, axr = self.ax, self.ax_res
        ax.clear()
        axr.clear()
        sc = self.tab.scan
        if sc is None:
            ax.set_title("Load a scan")
            self.lbl_laue.setText("")
            self.lbl_sl.setText("")
            self.plot.draw()
            return
        x = np.asarray(self.tab.correction.apply(sc.two_theta), float)
        y = np.asarray(sc.intensity, float)
        lo, hi = self.sp_lo.value(), self.sp_hi.value()
        if hi <= lo:
            lo, hi = (self.tab.span_range or (x.min(), x.max()))
        m = (x >= lo) & (x <= hi)
        ax.semilogy(x[m], np.clip(y[m], 0.5, None), ".", ms=2, color="0.35", label="data")
        r = self.results.get(id(sc), {})
        lines_laue, lines_sl = [], []
        for key, color, label in (("laue_fit", "tab:red", "Laue model"), ("sl_fit", "tab:blue", "SL model")):
            fit = r.get(key)
            if fit is None:
                continue
            ax.semilogy(fit.x, np.clip(fit.y_fit, 0.5, None), "-", color=color, lw=1.2, label=label)
            res = np.log10(np.clip(fit.y, 0.5, None)) - np.log10(np.clip(fit.y_fit, 0.5, None))
            axr.plot(fit.x[fit.mask], res[fit.mask], "-", color=color, lw=0.7)
            (lines_laue if key == "laue_fit" else lines_sl).append(f"<b>{label}</b>: {fit.describe()}")
        la = r.get("laue")
        if la is not None:
            for p, k in zip(la.positions, la.orders):
                ax.axvline(p, color="tab:orange", lw=0.6, alpha=0.7)
                ax.text(p, 0.02, f"{k:+d}", fontsize=7, color="tab:orange", ha="center", va="bottom",
                        transform=ax.get_xaxis_transform())
            lines_laue.insert(0, f"<b>Fringe spacing</b>: {la.describe()}")
        sat = r.get("sat")
        if sat is not None:
            for p, n in zip(sat.positions, sat.orders):
                ax.axvline(p, color="tab:green", lw=0.8, ls="--")
                ax.text(p, 0.97, f" SL{n:+d}" if n else " SL0", fontsize=7, color="tab:green",
                        ha="left", va="top", transform=ax.get_xaxis_transform())
            lines_sl.insert(0, f"<b>Satellites</b>: {sat.describe()}")
        if self.chk_sub.isChecked() and self.tab.sub_result is not None:
            try:
                _, _, _, exc, _ = self._data()
                for a, b in exc:
                    ax.axvspan(a, b, color="tab:cyan", alpha=0.12, lw=0)
            except Exception:
                pass
        ax.set_xlim(lo, hi)
        ax.set_ylabel("Intensity (counts)")
        ax.grid(alpha=0.25)
        ax.set_title("Laue fringes / superlattice satellites (kinematic, symmetric 2θ/ω, Cu Kα1)", fontsize=9)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper right")
        axr.axhline(0, color="k", lw=0.5)
        axr.set_ylabel("Δ log₁₀ I")
        axr.set_xlabel("2θ (°)" + (" corrected" if self.tab.correction.model != "none" else ""))
        axr.yaxis.set_major_locator(MaxNLocator(3))
        self.lbl_laue.setText("<br>".join(lines_laue))
        self.lbl_sl.setText("<br>".join(lines_sl))
        self.plot.draw()

    # ------------------------------------------------------------ database
    def db_results(self) -> list:
        r = self.results.get(id(self.tab.scan), {}) if self.tab.scan is not None else {}
        out = []
        la = r.get("laue")
        if la is not None:
            out.append(Result("thickness (Laue fringes)", la.thickness / 10, la.thickness_err / 10, "nm"))
            if la.n_cells:
                out.append(Result("unit cells (Laue fringes)", la.n_cells, None, ""))
        f = r.get("laue_fit")
        if f is not None:
            p, e = f.params, f.errors
            out += [Result("thickness (Laue fit)", p["t"] / 10, e["t"] / 10, "nm"),
                    Result("c (Laue fit)", p["c"], e["c"], "Å"),
                    Result("N (Laue fit)", p["N"], e["N"], ""),
                    Result("sigma_N (Laue fit)", p["sigma_N"], e["sigma_N"], "")]
        sat = r.get("sat")
        if sat is not None:
            out += [Result("SL period (satellites)", sat.period / 10, sat.period_err / 10, "nm"),
                    Result("SL0 2theta", sat.tt0, None, "deg"),
                    Result("c mean (SL0)", sat.mean_spacing, None, "Å")]
        f = r.get("sl_fit")
        if f is not None:
            p, e = f.params, f.errors
            na, nb = f.fixed.get("names", ("A", "B"))
            lab = f"[{na}{f.fixed['n_a']}/{nb}{f.fixed['n_b']}]x{f.fixed['n_rep']}"
            out += [Result("SL period (fit)", p["period"] / 10, e["period"] / 10, "nm", lab),
                    Result("d_A (SL fit)", p["d_a"], e["d_a"], "Å", lab),
                    Result("d_B (SL fit)", p["d_b"], e["d_b"], "Å", lab),
                    Result("f_B/f_A (SL fit)", p["f_ratio"], e["f_ratio"], "", lab),
                    Result("thickness (SL fit)", p["thickness"] / 10, None, "nm", lab)]
        return out

    def db_steps(self) -> list:
        r = self.results.get(id(self.tab.scan), {}) if self.tab.scan is not None else {}
        out = []
        if r.get("laue") is not None:
            out.append(step("Laue fringes", kind="positions of the maxima"))
        for key, name in (("laue_fit", "Laue fit"), ("sl_fit", "superlattice fit")):
            f = r.get(key)
            if f is not None and len(f.x):
                out.append(step(name, two_theta_min=float(min(f.x)), two_theta_max=float(max(f.x)),
                                **{str(k): v for k, v in f.fixed.items()}))
        if r.get("sat") is not None:
            out.append(step("superlattice satellites", SL0_deg=r["sat"].tt0))
        return out

    def db_curves(self, fit_of: str = "") -> list:
        r = self.results.get(id(self.tab.scan), {}) if self.tab.scan is not None else {}
        out = []
        for key, name in (("laue_fit", "Laue model"), ("sl_fit", "superlattice model")):
            f = r.get(key)
            if f is not None:
                out.append(Curve(name, f.x, f.y_fit, "2θ (°)", "Intensity (counts)", fit_of=fit_of))
        return out
