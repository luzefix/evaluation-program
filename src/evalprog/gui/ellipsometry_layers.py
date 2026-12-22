"""Layer-model panel of the ellipsometry tab: stack (substrate + films + roughness), Ψ/Δ by transfer
matrix, fits of d, n, k to an in-situ run or a Ψ/Δ spectrum, results to the database / lab book.

All numerics are in :mod:`evalprog.core.ellipsometry.layers` (usable without the GUI).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from evalprog.core.ellipsometry import psi_delta
from evalprog.core.ellipsometry import layers as L
from evalprog.db.evaluated import step
from evalprog.db.store import Measurement, Result, Curve

from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, open_files,
                      save_file, scroll_panel, show_error, spin)

COLS = ["Layer", "d (nm)", "n  (or A)", "k", "B", "C", "Cauchy", "fit d", "fit n/A", "fit k"]
MODES = ["Growth trajectory (rate, t0, n, k of the top film)",
         "Static fit to mean Ψ, Δ of a time window",
         "Thickness trace d(t) (n, k fixed)",
         "Spectrum / data table (all points)"]
SPEC_FILTER = "Ψ/Δ table (*.txt *.dat *.csv *.ell);;All files (*)"


class LayerModelPanel(QWidget):
    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host                 # EllipsometryTab: .film, .setup(), .sp_rn / .sp_rk
        self.spec = None                 # PsiDeltaData loaded from a table
        self.spec_path = None
        self.result = None               # last FitResult / GrowthResult dict
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        panel, lay = scroll_panel()
        self.table = QTableWidget(3, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setMinimumHeight(130)
        rows = [("film 1", 0.0, 2.0, 0.0), ("film 2", 0.0, 2.0, 0.0), ("substrate", None, 1.766, 0.0)]
        for i, (name, d, n, k) in enumerate(rows):
            self._set(i, 0, name, editable=False)
            self._set(i, 1, "" if d is None else f"{d:g}", editable=d is not None)
            self._set(i, 2, f"{n:g}")
            self._set(i, 3, f"{k:g}")
            self._set(i, 4, "0")
            self._set(i, 5, "0")
            for c in (6, 7, 8, 9):
                it = QTableWidgetItem()
                it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                it.setCheckState(Qt.Unchecked)
                if i == 2 and c == 7:
                    it.setFlags(Qt.NoItemFlags)
                self.table.setItem(i, c, it)
        self.table.item(0, 7).setCheckState(Qt.Checked)
        self.table.resizeColumnsToContents()
        lay.addWidget(group("Layer stack (top film first)", [self.table]))
        self.sp_rough = spin(0.0, 0, 100, 2, 0.5, " nm")
        self.chk_rough = QCheckBox("fit")
        self.sp_void = spin(0.5, 0, 1, 2, 0.05)
        b_sub = QPushButton("Substrate = reference n, k")
        b_sub.clicked.connect(self.on_sub_from_reference)
        lay.addWidget(group("Surface roughness", [
            ("EMA layer thickness", hbox(self.sp_rough, self.chk_rough)),
            ("Void fraction (Bruggeman)", self.sp_void), b_sub]))
        lay.addWidget(info_label(
            "Rows with d = 0 and no fit flag are ignored. Constant n, k per layer, or Cauchy "
            "n = A + B/λ² + C/λ⁴ (λ in µm; 'fit n/A' then fits A only, B and C stay fixed). "
            "Roughness is an effective-medium layer of 50 % film material and 50 % void (default)."))

        self.cb_mode = combo(MODES)
        self.sp_t1 = spin(0.0, 0, 1e7, 1, 10, " s")
        self.sp_t2 = spin(600.0, 0, 1e7, 1, 10, " s")
        self.sp_rate = spin(0.02, 0, 10, 4, 0.005, " nm/s")
        self.sp_dmax = spin(300.0, 1, 1e5, 0, 50, " nm")
        self.cb_free = combo(["n, k", "n only", "k only", "none (rate, t0 only)"])
        b_spec = QPushButton("Load Ψ/Δ table (spectrum) …")
        b_spec.clicked.connect(self.on_load_spec)
        self.lbl_src = info_label("Data: in-situ film run of the tab (absolute Ψ, Δ with the Ψ/Δ "
                                  "settings of the tab; 'relative to start' is not used here).")
        b_model = QPushButton("Calculate model")
        b_model.clicked.connect(self.on_model)
        b_fit = QPushButton("Fit")
        b_fit.clicked.connect(self.on_fit)
        lay.addWidget(group("Data and fit", [
            ("Mode", self.cb_mode), ("Time window", hbox(self.sp_t1, "–", self.sp_t2)),
            ("Rate start value", self.sp_rate), ("Max. thickness for scan", self.sp_dmax),
            ("Film optics free (growth)", self.cb_free), b_spec, self.lbl_src,
            hbox(b_model, b_fit)]))
        lay.addWidget(info_label(
            "Each time point gives two numbers (Ψ, Δ), so a single point fixes at most two "
            "unknowns. Growth trajectory: the whole run is fitted with d = rate·(t − t0), "
            "which determines n and k of the film from the shape of the Ψ–Δ curve. Thickness is "
            "ambiguous by one period λ/(2·n·cosθ_f): use a start value / scan range that "
            "excludes the others. The film must be known to be homogeneous and flat."))
        self.table_res = ResultsTable(["Quantity", "Value", "±", "Unit"])
        self.db = SaveToDB("Ellipsometry", self.db_record, self, figure=lambda: self.plot.figure,
                           main_axes=lambda: self.plot.figure.axes[0] if self.plot.figure.axes else None)
        b_csv = QPushButton("Export model / fit (CSV) …")
        b_csv.clicked.connect(self.on_export)
        lay.addWidget(b_csv)

        self.plot = PlotWidget(figsize=(9, 8))
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.plot)
        sp.addWidget(self.table_res)
        sp.setStretchFactor(0, 3)
        rl.addWidget(sp)
        box = QHBoxLayout(self)
        s2 = QSplitter(Qt.Horizontal)
        s2.addWidget(panel)
        s2.addWidget(right)
        s2.setStretchFactor(1, 1)
        box.addWidget(s2)

    def _set(self, r, c, text, editable=True):
        it = QTableWidgetItem(text)
        if not editable:
            it.setFlags(Qt.ItemIsEnabled)
        self.table.setItem(r, c, it)

    # ------------------------------------------------------------------ model from the UI
    def _num(self, r, c, default=0.0):
        it = self.table.item(r, c)
        try:
            return float(it.text().replace(",", "."))
        except (AttributeError, ValueError):
            return default

    def _checked(self, r, c):
        return self.table.item(r, c).checkState() == Qt.Checked

    def build_stack(self):
        """(Stack, free keys, names of the layers used)."""
        used, free, layers = [], [], []
        for r in (0, 1):
            d = self._num(r, 1)
            fit_flags = [self._checked(r, c) for c in (7, 8, 9)]
            if d <= 0 and not any(fit_flags):
                continue
            name = f"film{r + 1}"
            cau = self._checked(r, 6)
            mat = (L.cauchy(self._num(r, 2), self._num(r, 4), self._num(r, 5), self._num(r, 3)) if cau
                   else L.const(self._num(r, 2), self._num(r, 3)))
            layers.append(L.Layer(name, d, mat))
            used.append(name)
            if fit_flags[0]:
                free.append(f"{name}.d")
            if fit_flags[1]:
                free.append(f"{name}.{'A' if cau else 'n'}")
            if fit_flags[2]:
                free.append(f"{name}.k")
        cau = self._checked(2, 6)
        sub = (L.cauchy(self._num(2, 2), self._num(2, 4), self._num(2, 5), self._num(2, 3)) if cau
               else L.const(self._num(2, 2), self._num(2, 3)))
        if self._checked(2, 8):
            free.append(f"sub.{'A' if cau else 'n'}")
        if self._checked(2, 9):
            free.append("sub.k")
        st = L.Stack(sub, layers, self.sp_rough.value(), self.sp_void.value())
        if self.chk_rough.isChecked():
            free.append("rough")
        return st, free, used

    def on_sub_from_reference(self):
        self._set(2, 2, f"{self.host.sp_rn.value():g}")
        self._set(2, 3, f"{self.host.sp_rk.value():g}")

    def _write_back(self, stack):
        for name, r in (("film1", 0), ("film2", 1)):
            for Ly in stack.layers:
                if Ly.name == name:
                    m = Ly.mat
                    self._set(r, 1, f"{Ly.d:.4g}")
                    self._set(r, 2, f"{m.A if m.kind == 'cauchy' else m.n:.5g}")
                    self._set(r, 3, f"{m.k:.5g}")
        m = stack.substrate
        self._set(2, 2, f"{m.A if m.kind == 'cauchy' else m.n:.5g}")
        self._set(2, 3, f"{m.k:.5g}")
        self.sp_rough.setValue(stack.rough_nm)

    # ------------------------------------------------------------------ data
    def on_load_spec(self):
        for p in open_files(self, "Ψ/Δ table", SPEC_FILTER, key="ellips_dir"):
            try:
                self.spec = L.load_psi_delta_table(p, self.host.sp_wl.value(), self.host.sp_ang.value())
            except Exception as e:  # noqa: BLE001
                return show_error(self, "Load Ψ/Δ table", e, path=p)
            self.spec_path = p
            self.lbl_src.setText(f"Table: {p}<br>{len(self.spec.psi)} points, "
                                 f"λ {self.spec.wl_nm.min():g}–{self.spec.wl_nm.max():g} nm, "
                                 f"θ {self.spec.angle_deg.min():g}–{self.spec.angle_deg.max():g}°")
            self.cb_mode.setCurrentIndex(3)

    def _run_data(self):
        """Absolute (t, Ψ, Δ) of the film run inside the time window."""
        d = self.host.film
        if d is None:
            raise ValueError("Load a film run in the tab first (or a Ψ/Δ table).")
        psi, delta, _ = psi_delta(d.df, self.host.setup())
        t = d.df["t"].to_numpy(float)
        m = (t >= self.sp_t1.value()) & (t <= self.sp_t2.value()) & np.isfinite(psi) & np.isfinite(delta)
        if m.sum() < 2:
            raise ValueError("Fewer than 2 points in the time window.")
        delta = np.degrees(np.unwrap(np.radians(delta)))
        return t[m], psi[m], delta[m]

    # ------------------------------------------------------------------ actions
    def on_model(self):
        try:
            st, _, _ = self.build_stack()
            self.result = {"mode": "model", "stack": st}
            self._plot_model_only(st)
        except Exception as e:  # noqa: BLE001
            show_error(self, "Model", e)

    def _plot_model_only(self, st):
        wl, ang = self.host.sp_wl.value(), self.host.sp_ang.value()
        fig = self.plot.figure
        fig.clear()
        ax = fig.subplots(2, 1, sharex=True)
        if self.spec is not None and self.cb_mode.currentIndex() == 3:
            o = np.argsort(self.spec.wl_nm)
            w, a = self.spec.wl_nm[o], self.spec.angle_deg[o]
            p, dl = st.psi_delta(w, a)
            ax[0].plot(w, self.spec.psi[o], "k.", ms=3, label="data")
            ax[1].plot(w, self.spec.delta[o], "k.", ms=3)
            ax[0].plot(w, p, "r-", lw=1, label="model")
            ax[1].plot(w, dl, "r-", lw=1)
            ax[1].set_xlabel("Wavelength (nm)")
        else:
            d0 = st.total_thickness
            top = st.layers[0].name if st.layers else None
            ds = np.linspace(0, max(d0, 1.0) * 1.5 if d0 > 0 else 300, 400)
            p, dl = [], []
            w = st.copy()
            for x in ds:
                if top:
                    w.set(f"{top}.d", x)
                a, b = w.psi_delta(wl, ang)
                p.append(float(a))
                dl.append(float(b))
            ax[0].plot(ds, p, "r-")
            ax[1].plot(ds, np.degrees(np.unwrap(np.radians(dl))), "r-")
            ax[1].set_xlabel("Thickness of top film (nm)")
        ax[0].set_ylabel("Ψ (°)")
        ax[1].set_ylabel("Δ (°)")
        ax[0].set_title(f"Model, λ = {wl:g} nm, θ = {ang:g}°" if self.cb_mode.currentIndex() != 3
                        else "Model vs data")
        for a in ax:
            a.grid(alpha=0.3)
        ax[0].legend()
        self.plot.draw()
        self._fill_table(st, {}, {})

    def on_fit(self):
        try:
            st, free, used = self.build_stack()
            mode = self.cb_mode.currentIndex()
            wl, ang = self.host.sp_wl.value(), self.host.sp_ang.value()
            if mode == 3:
                if self.spec is None:
                    raise ValueError("Load a Ψ/Δ table first.")
                if not free:
                    raise ValueError("Mark at least one parameter to fit.")
                dkeys = [k for k in free if k.endswith(".d")]
                r = (L.fit_global(st, self.spec, free, dkeys[0], (0.0, self.sp_dmax.value()))
                     if dkeys else L.fit(st, self.spec, free))
                self.result = {"mode": "spectrum", "fit": r, "stack": r.stack}
            elif mode == 1:
                t, psi, delta = self._run_data()
                dmean = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(delta))))))
                data = L.PsiDeltaData(wl, ang, [float(np.mean(psi))], [dmean])
                if len(free) > 2:
                    raise ValueError("A single (Ψ, Δ) pair fixes at most 2 parameters; "
                                     f"{len(free)} are marked.")
                dkeys = [k for k in free if k.endswith(".d")]
                r = (L.fit_global(st, data, free, dkeys[0], (0.0, self.sp_dmax.value()))
                     if dkeys else L.fit(st, data, free))
                self.result = {"mode": "static", "fit": r, "stack": r.stack, "t": t, "psi": psi,
                               "delta": delta}
            else:
                t, psi, delta = self._run_data()
                if not used:
                    raise ValueError("Give the film a start thickness or mark 'fit d' (film 1 grows).")
                layer = used[0]
                if mode == 0:
                    opt = {"n, k": ("n", "k"), "n only": ("n",), "k only": ("k",),
                           "none (rate, t0 only)": ()}[self.cb_free.currentText()]
                    cau = st.layers[0].mat.kind == "cauchy"
                    opt = tuple("A" if (o == "n" and cau) else o for o in opt)
                    g = L.fit_growth(st, t, psi, delta, wl, ang, layer, opt, self.sp_rate.value())
                else:
                    g = L.thickness_trace(st, t, psi, delta, wl, ang, layer, self.sp_dmax.value())
                self.result = {"mode": "growth" if mode == 0 else "trace", "growth": g,
                               "stack": g.fit.stack if g.fit else st, "t": t, "psi": psi,
                               "delta": delta, "layer": layer}
            self._write_back(self.result["stack"])
            self._plot_result()
        except Exception as e:  # noqa: BLE001
            show_error(self, "Layer-model fit", e)

    # ------------------------------------------------------------------ results
    def _fill_table(self, st, values, errors):
        rows = []
        for Ly in st.layers:
            rows.append([f"{Ly.name} thickness", Ly.d, errors.get(f"{Ly.name}.d", float("nan")), "nm"])
            m = Ly.mat
            if m.kind == "cauchy":
                rows.append([f"{Ly.name} A", m.A, errors.get(f"{Ly.name}.A", float("nan")), ""])
            else:
                rows.append([f"{Ly.name} n", m.n, errors.get(f"{Ly.name}.n", float("nan")), ""])
            rows.append([f"{Ly.name} k", m.k, errors.get(f"{Ly.name}.k", float("nan")), ""])
        rows.append(["roughness", st.rough_nm, errors.get("rough", float("nan")), "nm"])
        for k, v in values.items():
            if k in ("rate", "t0"):
                rows.append([k, v, errors.get(k, float("nan")), "nm/s" if k == "rate" else "s"])
        res = self.result or {}
        fit = res.get("fit") or (res.get("growth").fit if res.get("growth") else None)
        if fit is not None:
            rows.append(["reduced χ²", fit.chi2, float("nan"), ""])
            rows.append(["RMSE Ψ", fit.rmse_psi, float("nan"), "°"])
            rows.append(["RMSE Δ", fit.rmse_delta, float("nan"), "°"])
        self.table_res.set_rows(rows)

    def _plot_result(self):
        r = self.result
        fig = self.plot.figure
        fig.clear()
        st = r["stack"]
        wl, ang = self.host.sp_wl.value(), self.host.sp_ang.value()
        if r["mode"] == "spectrum":
            fit = r["fit"]
            o = np.argsort(self.spec.wl_nm)
            w, a = self.spec.wl_nm[o], self.spec.angle_deg[o]
            p, dl = st.psi_delta(w, a)
            ax = fig.subplots(2, 1, sharex=True)
            ax[0].plot(w, self.spec.psi[o], "k.", ms=3, label="data")
            ax[0].plot(w, p, "r-", label="fit")
            ax[1].plot(w, self.spec.delta[o], "k.", ms=3)
            ax[1].plot(w, dl, "r-")
            ax[0].set_ylabel("Ψ (°)")
            ax[1].set_ylabel("Δ (°)")
            ax[1].set_xlabel("Wavelength (nm)")
            ax[0].legend()
            ax[0].set_title(f"Layer fit, d = {st.total_thickness:.2f} nm, χ² = {fit.chi2:.3g}")
            r["curves"] = (w, p, dl)
            self._fill_table(st, fit.values, fit.errors)
        elif r["mode"] == "static":
            fit = r["fit"]
            ax = fig.subplots(1, 1)
            ax.plot(r["delta"], r["psi"], "k.", ms=3, label="data in window")
            top = st.layers[0].name if st.layers else None
            ds = np.linspace(0, max(st.total_thickness, 1) * 1.5, 300)
            w = st.copy()
            pp, dd = [], []
            for x in ds:
                if top:
                    w.set(f"{top}.d", x)
                a, b = w.psi_delta(wl, ang)
                pp.append(float(a))
                dd.append(float(b))
            ax.plot(np.degrees(np.unwrap(np.radians(dd))), pp, "r-", lw=0.8, label="model trajectory")
            p0, d0 = st.psi_delta(wl, ang)
            ax.plot(float(d0), float(p0), "bo", label=f"fit: d = {st.total_thickness:.2f} nm")
            ax.set_xlabel("Δ (°)")
            ax.set_ylabel("Ψ (°)")
            ax.legend()
            self._fill_table(st, fit.values, fit.errors)
        else:
            g = r["growth"]
            ax = fig.subplots(3, 1, sharex=True)
            ax[0].plot(r["t"], r["psi"], "k.", ms=2, label="data")
            ax[0].plot(g.t, g.psi_model, "r-", lw=1, label="model")
            ax[1].plot(r["t"], r["delta"], "k.", ms=2)
            ax[1].plot(g.t, _unwrap_to(r["delta"], g.delta_model), "r-", lw=1)
            ax[2].plot(g.t, g.d, "b-")
            ax[0].set_ylabel("Ψ (°)")
            ax[1].set_ylabel("Δ (°, unwrapped)")
            ax[2].set_ylabel(f"{r['layer']} thickness (nm)")
            ax[2].set_xlabel("Time (s)")
            ax[0].legend()
            ax[0].set_title(f"{self.host.film.name}: rate = {g.rate_nm_s * 60:.3g} nm/min")
            fit = g.fit
            self._fill_table(st, fit.values if fit else {}, fit.errors if fit else {})
        for a in np.atleast_1d(fig.axes):
            a.grid(alpha=0.3)
        self.plot.draw()
        self.db.auto()

    # ------------------------------------------------------------------ DB / export
    def db_record(self) -> Measurement:
        r = self.result
        if not r or r.get("mode") == "model":
            if self.host.film is None:
                raise ValueError("Load a film run or fit first.")
            raw = str(self.host.film.path)          # no layer fit: the Ψ/Δ run itself
            curves = self.host.run_curves(self.host.film)
            curves[0].main = True
            return Measurement(sample="", technique="Ellipsometry", raw_path=raw, measured_at=file_date(raw),
                               settings={"wavelength_nm": self.host.sp_wl.value(), "angle_deg": self.host.sp_ang.value()},
                               results=[], curves=curves)
        st = r["stack"]
        fit = r.get("fit") or (r["growth"].fit if r.get("growth") else None)
        err = fit.errors if fit else {}
        res = []
        for Ly in st.layers:
            e = err.get(f"{Ly.name}.d")
            res.append(Result("thickness", float(Ly.d), _f(e), "nm", Ly.name))
            m = Ly.mat
            if m.kind == "cauchy":
                res += [Result("A", float(m.A), _f(err.get(f"{Ly.name}.A")), "", Ly.name),
                        Result("B", float(m.B), None, "um^2", Ly.name),
                        Result("C", float(m.C), None, "um^4", Ly.name)]
            else:
                res.append(Result("n", float(m.n), _f(err.get(f"{Ly.name}.n")), "", Ly.name))
            res.append(Result("k", float(m.k), _f(err.get(f"{Ly.name}.k")), "", Ly.name))
        if st.layers:
            res.append(Result("total thickness", st.total_thickness, None, "nm"))
        if st.rough_nm > 0:
            res.append(Result("roughness", float(st.rough_nm), _f(err.get("rough")), "nm"))
        if r.get("growth") is not None:
            res.append(Result("growth rate", float(r["growth"].rate_nm_s), _f(err.get("rate")), "nm/s"))
        if fit is not None:
            res += [Result("chi2 (reduced)", fit.chi2, None, ""), Result("RMSE psi", fit.rmse_psi, None, "deg"),
                    Result("RMSE delta", fit.rmse_delta, None, "deg")]
        curves = []
        if r["mode"] == "spectrum":
            w, p, dl = r["curves"]
            psi_l, dl_l = "psi (deg)", "delta (deg)"
            o = np.argsort(self.spec.wl_nm)
            curves = [Curve("psi data", w, self.spec.psi[o], "wavelength (nm)", psi_l, kind="Ψ(λ)", main=True),
                      Curve("psi model", w, p, "wavelength (nm)", psi_l, fit_of="psi data"),
                      Curve("delta data", w, self.spec.delta[o], "wavelength (nm)", dl_l, kind="Δ(λ)"),
                      Curve("delta model", w, dl, "wavelength (nm)", dl_l, fit_of="delta data")]
            raw = str(self.spec_path)
        else:
            raw = str(self.host.film.path)
            curves = self.host.run_curves(self.host.film)
            if r.get("growth") is not None:
                curves.insert(0, Curve("thickness", r["growth"].t, r["growth"].d, "t (s)", "d (nm)", kind="thickness d(t)",
                                       steps=curves[0].steps + [step("layer model", model=_stack_desc(st))]))
            curves[0].main = True
        steps = [step("layer fit", mode=MODES[self.cb_mode.currentIndex()], model=_stack_desc(st),
                      free=list(fit.free) if fit else [],
                      t_min_s=self.sp_t1.value() if r["mode"] != "spectrum" else None,
                      t_max_s=self.sp_t2.value() if r["mode"] != "spectrum" else None)]
        settings = {"mode": MODES[self.cb_mode.currentIndex()], "wavelength_nm": self.host.sp_wl.value(),
                    "angle_deg": self.host.sp_ang.value(), "model": _stack_desc(st),
                    "free": list(fit.free) if fit else [], "window_s": [self.sp_t1.value(), self.sp_t2.value()]}
        return Measurement(sample="", technique="Ellipsometry", raw_path=raw, measured_at=file_date(raw),
                           settings=settings, results=res, curves=curves, steps=steps)

    def on_export(self):
        r = self.result
        if not r or r.get("mode") in (None, "model"):
            return
        p = save_file(self, "Export fit", "ellipsometry_fit.csv", "CSV (*.csv)")
        if not p:
            return
        import pandas as pd
        if r["mode"] == "spectrum":
            w, pm, dm = r["curves"]
            o = np.argsort(self.spec.wl_nm)
            df = pd.DataFrame({"wavelength_nm": w, "psi_data": self.spec.psi[o], "delta_data": self.spec.delta[o],
                               "psi_model": pm, "delta_model": dm})
        elif r.get("growth") is not None:
            g = r["growth"]
            df = pd.DataFrame({"t_s": g.t, "psi_data": r["psi"], "delta_data": r["delta"],
                               "psi_model": g.psi_model, "delta_model": g.delta_model, "d_nm": g.d})
        else:
            return
        df.to_csv(p, index=False)


def _unwrap_to(ref, model):
    """Unwrap ``model`` (Δ in deg, may contain NaN) and shift by 360° multiples to the data."""
    m = np.asarray(model, float).copy()
    ok = np.isfinite(m)
    if ok.any():
        m[ok] = np.degrees(np.unwrap(np.radians(m[ok])))
        ref = np.asarray(ref, float)
        m += 360.0 * np.round((np.nanmean(ref) - np.nanmean(m)) / 360.0)
    return m


def _f(v):
    return float(v) if v is not None and np.isfinite(v) else None


def _stack_desc(st):
    return {"layers": [{"name": Ly.name, "d_nm": Ly.d, "material": Ly.mat.kind,
                        "n": Ly.mat.n, "k": Ly.mat.k, "A": Ly.mat.A, "B": Ly.mat.B, "C": Ly.mat.C}
                       for Ly in st.layers],
            "substrate": {"n": st.substrate.n, "k": st.substrate.k, "material": st.substrate.kind},
            "roughness_nm": st.rough_nm, "void_fraction": st.rough_void}
