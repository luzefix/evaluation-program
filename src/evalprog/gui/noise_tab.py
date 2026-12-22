"""Noise tab: PSD of lock-in time series (large files, background thread)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QCheckBox, QProgressBar, QPushButton, QSplitter, QTabWidget, QWidget

from evalprog.core import noise as nz
from evalprog.core.export import EXPORT_SIZE, save_canvas
from evalprog.db.evaluated import step
from evalprog.db.store import Curve, Measurement, Result

from .common import (ComparisonPanel, ExportGroup, FileListGroup, LogPanel, analysis_layout, debounced,
                     flush_debounced, pair, remember, tab_page)
from .db_widgets import SaveToDB, file_date
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, ispin, open_files,
                      scroll_panel, show_error, spin)

MAX_FILES = 3


class Worker(QObject):
    progress = Signal(int, str)
    finished = Signal(object, str)      # list of Spectrum or None, error text

    def __init__(self, jobs, kw):
        super().__init__()
        self.jobs, self.kw = jobs, kw
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        out = []
        try:
            for i, (nf, ch) in enumerate(self.jobs):
                def prog(fr, msg, i=i, name=nf.path.name):
                    self.progress.emit(int(100 * (i + fr) / len(self.jobs)), f"{name}: {msg}")
                out.append(nz.analyse(nf.path, ch, nf=nf, progress=prog, cancel=lambda: self._cancel,
                                      **self.kw))
            self.finished.emit(out, "")
        except nz.Cancelled:
            self.finished.emit(None, "cancelled")
        except Exception as exc:  # report in the GUI thread
            self.finished.emit(None, f"{type(exc).__name__}: {exc}")


class NoiseTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.files: list = []          # NoiseFile
        self.spectra: list = []        # Spectrum (same order as the analysed files)
        self.fits: dict = {}
        self.comparisons: list = []
        self.rows: list = []
        self._thread = None
        self._worker = None
        self._build()

    # ------------------------------------------------------------ layout
    def _build(self):
        panel, lay = scroll_panel()
        self.log_box = LogPanel()
        self.log = self.log_box.log
        self.filegrp = FileListGroup(self.on_add, self.on_remove, self.clear, min_height=90,
                                     title="1  Measurement files (first = measurement)",
                                     hint=f"HDF5 files of the lock-in program (kind noise_spectrum) or CSV time "
                                          f"series, at most {MAX_FILES}. Files are read in blocks – any size works.")
        self.list = self.filegrp.list
        self.btn_add, self.btn_clear = self.filegrp.b_add, self.filegrp.b_clr
        self.cb_ref = combo([])
        self.filegrp.group.layout().addRow("Reference for ratio / test", self.cb_ref)
        lay.addWidget(self.filegrp.group)

        self.cb_channel = combo([])
        self.cb_signal = combo(list(nz.SIGNALS.values()))
        self.sp_seg = spin(60.0, 0.01, 1e5, 2, 10, " s")
        self.cb_detrend = combo(["constant", "linear"])
        self.sp_max = spin(0.0, 0, 1e5, 1, 1, " M samples")
        self.sp_max.setSpecialValueText("all")
        self.sp_start = spin(0.0, 0, 1e7, 1, 10, " s")
        self.btn_run = QPushButton("▶  Compute spectra")
        self.btn_run.clicked.connect(self.on_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.bar = QProgressBar()
        self.lbl_prog = info_label("")
        lay.addWidget(group("2  Analysis (PSD)", [
            ("Channel (demodulator)", self.cb_channel), ("Signal", self.cb_signal),
            ("Segment length", self.sp_seg), ("Detrend per segment", self.cb_detrend),
            ("Start at", self.sp_start), ("Use only first", self.sp_max),
            hbox(self.btn_run, self.btn_cancel), self.bar, self.lbl_prog]))

        self.chk_norm = QCheckBox("Normalise S / ⟨signal⟩² (relative noise, = S_R/R²)")
        self.chk_filter = QCheckBox("Correct lock-in filter (up to 20 dB attenuation)")
        self.sp_bins = ispin(60, 5, 1000)
        self.sp_f1 = spin(0.01, 1e-6, 1e6, 4, 0.01, " Hz")
        self.sp_f2 = spin(1.0, 1e-6, 1e6, 4, 0.1, " Hz")
        self.chk_white = QCheckBox("Fit with white floor W")
        self.chk_white.setChecked(True)
        self.sp_line = spin(10.0, 2, 1e6, 1, 1, " ×")
        for w in (self.chk_norm, self.chk_filter, self.chk_white):
            w.toggled.connect(self.update_results)
        later = debounced(self, self.update_results)     # power-law fits of all spectra
        for w in (self.sp_bins, self.sp_f1, self.sp_f2, self.sp_line):
            w.valueChanged.connect(later)
        self.cb_ref.currentIndexChanged.connect(self.update_results)
        lay.addWidget(group("3  Evaluation", [
            self.chk_norm, self.chk_filter, ("Log bins", self.sp_bins),
            ("Band f₁ … f₂", hbox(self.sp_f1, self.sp_f2)), self.chk_white,
            ("Line detection: above median ×", self.sp_line),
            info_label("Band: used for the 1/f^α fit, the integrated noise and the comparison "
                       "(χ² test of the difference). Keep f₂ below the lock-in bandwidth (dotted line) "
                       "unless the filter is corrected.")]))
        self.btn_save = QPushButton("Save results (CSV + PNG)")
        self.btn_save.clicked.connect(self.on_save)
        self.export = ExportGroup(lambda: Path(self.files[0].path).parent / "output" if self.files else None,
                                  [self.btn_save])
        lay.addWidget(self.export.group)
        self.db = SaveToDB("Noise", self.db_record, self, figure=lambda: self.plot.figure,
                           title=lambda: f"Noise: {Path(self.spectra[0].path).name}" if self.spectra else "Noise")
        lay.addWidget(self.db.group)
        self.lbl_info = info_label("")
        lay.addWidget(self.lbl_info)

        self.tabs = QTabWidget()
        self.plot = PlotWidget(figsize=(8, 9))
        self.table = ResultsTable(["File", "Quantity", "Value", "±", "Unit", "Note"])
        spec = QSplitter(Qt.Vertical)
        spec.addWidget(self.plot)
        spec.addWidget(self.table)
        spec.setSizes([800, 150])
        spec.setStretchFactor(0, 10)    # the plot gets the height, tables stay small
        self.tabs.addTab(spec, "Spectra")
        self.plot_sg = PlotWidget()
        self.cb_sg = combo([])
        self.cb_sg.currentIndexChanged.connect(self.draw_spectrogram)
        self.tabs.addTab(tab_page([hbox("Spectrum", self.cb_sg)], self.plot_sg), "Spectrogram")
        self.chk_c_err = QCheckBox("error bars (±1σ)")
        self.chk_c_err.setChecked(True)
        self.chk_c_fit = QCheckBox("1/f^α fit as dashed line")
        self.cmp = ComparisonPanel(self._cmp_curves, self.log, self.export.dpi, params={},
                                   legend_fields={"file": "file / label", "channel": "channel", "signal": "signal"},
                                   default_param="idx", name="noise_comparison", legend_checked=("file",),
                                   data_page=pair([("", info_label("Log-binned PSD; normalisation, filter "
                                                                   "correction and bins as in 3 Evaluation."))],
                                                  [("", self.chk_c_err), ("", self.chk_c_fit)]))
        self.cmp.controls.cb_marker.setCurrentText("circles")
        for w in (self.chk_c_err, self.chk_c_fit):
            w.toggled.connect(self.cmp.replot)
        self.tabs.addTab(self.cmp, "Comparison")
        analysis_layout(self, panel, self.tabs, self.log_box)
        self.db.marks.add(self.list, lambda r, _k, _t: (self.files[r].path, None) if r < len(self.files) else None)
        remember("noise", {"seg": self.sp_seg, "detrend": self.cb_detrend, "bins": self.sp_bins,
                           "white": self.chk_white, "line": self.sp_line})

    def _cmp_file(self, i):
        return (self.spectra[i].path, None) if 0 <= i < len(self.spectra) else None

    def _data_steps(self) -> list:
        """How the spectra were made from the time series (settings of group 3)."""
        out = [step("power spectrum", segment_s=self.sp_seg.value(), detrend=self.cb_detrend.currentText())]
        if self.chk_filter.isChecked():
            out.append(step("lock-in filter correction"))
        if self.chk_norm.isChecked():
            out.append(step("normalised to the mean signal"))
        return out + [step("log binning", bins=self.sp_bins.value())]

    def _cmp_curves(self, keys, param, right_sig):
        if not self.spectra:
            raise ValueError("Compute the spectra first.")
        norm, filt, nb = self.chk_norm.isChecked(), self.chk_filter.isChecked(), self.sp_bins.value()
        curves, marks = [], []
        for i in keys:
            if not (0 <= i < len(self.spectra)):
                continue
            sp = self.spectra[i]
            f, S, e = nz.view(sp, norm, filt)
            fb, Sb, eb, _ = nz.log_bin(f, S, e, nb)
            parts = {"file": sp.label, "channel": str(sp.channel), "signal": str(sp.signal)}
            ft = self.fits.get(i, {}) if self.chk_c_fit.isChecked() else {}
            curves.append({"x": fb, "y": Sb, "err": eb if self.chk_c_err.isChecked() else None, "p": None,
                           "parts": parts, "name": f"{sp.label} [{sp.channel} {sp.signal}]",
                           "fit": (ft["f_fit"], ft["S_fit"]) if ft.get("ok") else None,
                           "steps": self._data_steps()})
            if np.isfinite(sp.bandwidth):
                marks.append(sp.bandwidth)
        if not curves:
            raise ValueError("No spectra marked.")
        spec = {"curves": curves, "xlabel": "f (Hz)", "ylabel": f"S ({'1/Hz' if norm else 'V²/Hz'})",
                "xlog": True, "ylog": True, "errorbars": self.chk_c_err.isChecked(), "marks": marks,
                "path": self.spectra[0].path, "columns": ("f", "Hz", "S", "1/Hz" if norm else "V^2/Hz")}
        return spec

    # ------------------------------------------------------------ files
    def on_add(self):
        paths = open_files(self, "Add noise files", "Noise data (*.h5 *.hdf5 *.csv);;All files (*)",
                           multi=True, key="noise_dir")
        for p in paths:
            self.add_file(p)

    def add_file(self, path):
        if len(self.files) >= MAX_FILES:
            show_error(self, "Noise", ValueError(f"At most {MAX_FILES} files can be compared."))
            return
        try:
            nf = nz.open_noise(path)
        except Exception as exc:
            show_error(self, "Open noise file", exc, path=path)
            return
        if not nf.channels:
            show_error(self, "Open noise file", ValueError("No time-series channels found."))
            return
        self.files.append(nf)
        ch = next(iter(nf.channels.values()))
        self.log(f"Loaded {nf.describe()} ({nf.size_bytes / 1e6:.0f} MB, {ch.duration:.0f} s, "
                 f"channels {', '.join(nf.channels)})")
        self._refresh_files()
        self.db.set_source(nf.path)       # also for drag & drop, sessions and 'open from database'
        if not self.spectra:
            self.plot.hint("Files loaded – press  ▶ Compute spectra  to calculate the noise spectra.")

    def on_remove(self, rows):
        for r in rows:
            if 0 <= r < len(self.files):
                self.log(f"Removed {self.files[r].path.name}")
                del self.files[r]
        self.spectra.clear()          # spectra belong to the old file list
        self._refresh_files()
        self.update_results()

    def clear(self):
        self.files.clear()
        self.spectra.clear()
        self._refresh_files()
        self.update_results()

    def _refresh_files(self):
        self.filegrp.clear()
        for nf in self.files:
            ch = next(iter(nf.channels.values()))
            est = "≈" if nf.n_estimated else ""
            self.filegrp.add_item(f"{Path(nf.path).name}  –  {nf.describe()}  "
                                  f"[{nf.size_bytes / 1e6:.0f} MB, {est}{ch.duration:.0f} s]",
                                  tip=str(nf.path))
        cur = self.cb_channel.currentText()
        names = list(dict.fromkeys(c for nf in self.files for c in nf.channels))
        self.cb_channel.blockSignals(True)
        self.cb_channel.clear()
        self.cb_channel.addItems(names)
        if cur in names:
            self.cb_channel.setCurrentText(cur)
        self.cb_channel.blockSignals(False)
        self.cb_ref.blockSignals(True)
        self.cb_ref.clear()
        self.cb_ref.addItems(["none"] + [f"{i + 1}: {nf.label or nf.path.stem}" for i, nf in enumerate(self.files)])
        ref = next((i for i, nf in enumerate(self.files) if nf.reference), None)
        if ref is None and len(self.files) > 1:
            ref = 1
        self.cb_ref.setCurrentIndex(0 if ref is None else ref + 1)
        self.cb_ref.blockSignals(False)

    # ------------------------------------------------------------ run
    def kwargs(self) -> dict:
        sig = list(nz.SIGNALS)[self.cb_signal.currentIndex()]
        return {"which": sig, "segment_s": self.sp_seg.value(), "detrend": self.cb_detrend.currentText(),
                "max_samples": int(self.sp_max.value() * 1e6) or None, "start_s": self.sp_start.value()}

    def on_run(self):
        if not self.files or self._thread is not None:
            return
        ch = self.cb_channel.currentText()
        jobs = [(nf, ch) for nf in self.files if ch in nf.channels]
        if not jobs:
            return
        self._thread = QThread(self)
        self._worker = Worker(jobs, self.kwargs())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.bar.setValue(0)
        self._thread.start()

    def run_blocking(self):
        """Synchronous variant (tests, scripts)."""
        ch = self.cb_channel.currentText()
        self.spectra = [nz.analyse(nf.path, ch, nf=nf, **self.kwargs()) for nf in self.files if ch in nf.channels]
        self._after_run()

    def on_cancel(self):
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, pct, msg):
        self.bar.setValue(pct)
        self.lbl_prog.setText(msg)

    def _on_done(self, spectra, err):
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if err:
            self.lbl_prog.setText(err)
            self.log(f"  ✗ noise analysis: {err}")
            if err != "cancelled":
                show_error(self, "Noise analysis", RuntimeError(err))
            return
        self.bar.setValue(100)
        self.spectra = spectra
        self._after_run()

    def _after_run(self):
        txt = []
        for sp in self.spectra:
            txt.append(f"{sp.label}: {sp.n_samples / 1e6:.1f} M samples in {sp.seconds:.1f} s "
                       f"({sp.mb_read / max(sp.seconds, 1e-9):.0f} MB/s), {sp.n_seg} segments, "
                       f"{sp.gaps} gaps" + (", jitter %.1e" % sp.jitter if sp.jitter > 1e-6 else ""))
        self.lbl_prog.setText("\n".join(txt))
        for t in txt:
            self.log(t)
        self.cmp.set_items([(i, f"{sp.label} [{sp.channel} {sp.signal}]") for i, sp in enumerate(self.spectra)])
        self.cb_sg.blockSignals(True)
        self.cb_sg.clear()
        self.cb_sg.addItems([sp.label for sp in self.spectra])
        self.cb_sg.blockSignals(False)
        f2 = min((sp.bandwidth for sp in self.spectra if np.isfinite(sp.bandwidth)), default=np.nan)
        if np.isfinite(f2) and not self.chk_filter.isChecked():
            self.sp_f2.blockSignals(True)
            self.sp_f2.setValue(round(f2, 4))
            self.sp_f2.blockSignals(False)
        if self.spectra:
            lo = max(sp.df for sp in self.spectra)
            if self.sp_f1.value() < 2 * lo:
                self.sp_f1.blockSignals(True)
                self.sp_f1.setValue(round(2 * lo, 5))
                self.sp_f1.blockSignals(False)
        self.update_results()
        self.draw_spectrogram()

    # ------------------------------------------------------------ evaluation
    def _views(self):
        return [nz.view(sp, self.chk_norm.isChecked(), self.chk_filter.isChecked()) for sp in self.spectra]

    def update_results(self, *_):
        if not self.spectra:
            self.table.set_rows([])
            if self.files:
                self.plot.hint("Press  ▶ Compute spectra  to calculate the noise spectra.")
            else:
                self.plot.figure.clear()
                self.plot.draw()
            return
        f1, f2 = sorted((self.sp_f1.value(), self.sp_f2.value()))
        norm = self.chk_norm.isChecked()
        unit = "1/Hz" if norm else "V²/Hz"
        views = self._views()
        rows = []
        self.fits = {}
        for i, (sp, v) in enumerate(zip(self.spectra, views)):
            name = sp.label
            I = nz.integrate(*v, f1, f2)
            ft = nz.fit_power_law(*v, f1, f2, white=self.chk_white.isChecked(), nbins=self.sp_bins.value())
            self.fits[i] = ft
            rows.append((name, "Mean of signal", sp.mean, "", "V", nz.SIGNALS.get(sp.signal, sp.signal)))
            rows.append((name, "Segments (K_eff)", float(sp.n_seg), "", "", f"K_eff = {sp.k_eff:.1f}, "
                         f"Δf = {sp.df:.3g} Hz, rel. error per bin {1 / np.sqrt(sp.k_eff):.1%}"))
            if np.isfinite(sp.bandwidth):
                rows.append((name, "Lock-in −3 dB bandwidth", sp.bandwidth, "", "Hz",
                             f"τ = {sp.settings.get('timeconstant'):.4g} s, order {sp.settings.get('order')}"))
            rows.append((name, f"∫S df ({f1:g}–{f2:g} Hz)", I["P"], I["P_err"], "1" if norm else "V²",
                         f"rms = {I['rms']:.4g} ± {I['rms_err']:.2g}"))
            if ft.get("ok"):
                rows.append((name, "α (S ∝ 1/f^α)", ft["alpha"], ft["alpha_err"], "",
                             f"χ²_red = {ft['chi2_red']:.2g}" + (f"; {ft['note']}" if ft.get("note") else "")))
                rows.append((name, "A (1/f part at 1 Hz)", ft["A"], ft["A_err"], unit, ""))
                if "W" in ft:
                    rows.append((name, "White floor W", ft["W"], ft["W_err"], unit,
                                 f"corner f = {ft['f_corner']:.3g} Hz"))
            else:
                rows.append((name, "Fit", np.nan, "", "", ft.get("msg", "")))
            if sp.gaps or sp.jitter > 1e-3:
                rows.append((name, "Time gaps", float(sp.gaps), "", "", f"{sp.gap_time_s:.3g} s missing, "
                             f"jitter {sp.jitter:.2g}"))
            for ln in nz.find_lines(sp, self.sp_line.value())[:8]:
                rows.append((name, "Line", ln["f"], "", "Hz", f"{ln['ratio']:.0f}× median {ln['label']}"))
        self.comparisons = []
        ri = self.cb_ref.currentIndex() - 1
        if 0 <= ri < len(self.spectra):
            ref = self.spectra[ri]
            for i, sp in enumerate(self.spectra):
                if i == ri:
                    continue
                cr = nz.compare(views[i], views[ri], f1, f2, max(5, self.sp_bins.value() // 2))
                lab = f"{sp.label} / {ref.label}"
                self.comparisons.append((lab, cr))
                if cr.get("ok"):
                    rows.append((lab, "Mean ratio (geometric)", cr["mean_ratio"], "", "", f"{f1:g}–{f2:g} Hz"))
                    rows.append((lab, "χ² of difference", cr["chi2"], "", "", f"dof = {cr['dof']}, p = {cr['p']:.3g}"))
                    rows.append((lab, "Δ∫S df", cr["dP"], cr["dP_err"], "1" if norm else "V²",
                                 f"{cr['sigma']:.1f} σ"))
        self.table.set_rows(rows)
        self.rows = rows
        nz.plot_overview(self.spectra, self.plot.figure, norm, self.chk_filter.isChecked(),
                         self.sp_bins.value(), self.fits, (f1, f2), self.comparisons)
        self.plot.draw()

    def draw_spectrogram(self, *_):
        i = self.cb_sg.currentIndex()
        if 0 <= i < len(self.spectra):
            nz.plot_spectrogram(self.spectra[i], self.plot_sg.figure, self.chk_norm.isChecked())
        else:
            self.plot_sg.figure.clear()
        self.plot_sg.draw()

    # ------------------------------------------------------------ export
    def on_save(self):
        if not self.spectra:
            return
        try:
            paths = self.save()
        except Exception as exc:
            show_error(self, "Save noise results", exc)
            return
        self.lbl_info.setText("Saved:\n" + "\n".join(p.name for p in paths))
        for q in paths:
            if q.suffix == ".png" and "spectrogram" not in q.name:
                self.db.attach(str(q), "figure")
            elif q.name.endswith("_results.csv"):
                self.db.attach(str(q), "results csv")
        self.db.auto()
        self.log("Saved to output/: " + ", ".join(p.name for p in paths))

    # ------------------------------------------------------------ database
    _KEYS = (("α", "alpha"), ("A (", "A_1Hz"), ("White floor", "W"), ("∫S df", "P_band"),
             ("Mean of signal", "mean"))

    def db_record(self) -> Measurement:
        if not self.spectra:
            raise ValueError("Compute the spectra first.")
        norm, filt = self.chk_norm.isChecked(), self.chk_filter.isChecked()
        f1, f2 = sorted((self.sp_f1.value(), self.sp_f2.value()))
        multi = len(self.spectra) > 1
        res, names = [], {sp.label: sp for sp in self.spectra}
        for row in self.rows:
            name, quantity, value, err, unit, _note = row
            key = next((k for pre, k in self._KEYS if quantity.startswith(pre)), None)
            if key is None or name not in names or not isinstance(value, (int, float)) or not np.isfinite(value):
                continue
            e = float(err) if isinstance(err, (int, float)) and np.isfinite(err) else None
            res.append(Result(key, float(value), e, unit, name if multi else ""))
            if key == "P_band":
                res.append(Result("rms", float(np.sqrt(value)) if value > 0 else float("nan"), None,
                                  "" if norm else "V", name if multi else ""))
        curves = []
        yl = "S (1/Hz)" if norm else "S (V²/Hz)"
        for i, sp in enumerate(self.spectra):
            fb, Sb, _eb, _ = nz.log_bin(*nz.view(sp, norm, filt), self.sp_bins.value())
            n = f"PSD {sp.label}" + (f" #{i + 1}" if any(c.name == f"PSD {sp.label}" for c in curves) else "")
            curves.append(Curve(n, fb, Sb, "f (Hz)", yl, kind=yl, part=sp.label if multi else "", main=True,
                                axes="loglog", steps=self._data_steps()))
            ft = self.fits.get(i, {})
            if ft.get("ok"):
                curves.append(Curve(f"1/f fit {n}", ft["f_fit"], ft["S_fit"], "f (Hz)", yl, fit_of=n))
        steps = [step("1/f^α fit and band power", f_min_Hz=f1, f_max_Hz=f2, white_floor=self.chk_white.isChecked())]
        sp0 = self.spectra[0]
        settings = {"channel": sp0.channel, "signal": sp0.signal, "segment_s": self.sp_seg.value(),
                    "detrend": self.cb_detrend.currentText(), "band_Hz": [f1, f2], "normalised": norm,
                    "filter_corrected": filt, "bins": self.sp_bins.value(), "white_floor": self.chk_white.isChecked(),
                    "files": [str(sp.path) for sp in self.spectra]}
        return Measurement(sample="", technique="Noise", raw_path=str(sp0.path), label=str(sp0.channel),
                           measured_at=file_date(sp0.path), settings=settings, results=res, curves=curves,
                           steps=steps)

    def save(self) -> list:
        flush_debounced(self)
        from evalprog.core.export import write_origin
        norm, filt = self.chk_norm.isChecked(), self.chk_filter.isChecked()
        out = Path(self.spectra[0].path).parent / "output"
        out.mkdir(exist_ok=True)
        saved = []
        for sp in self.spectra:
            base = f"{Path(sp.path).stem}_{sp.channel}_{sp.signal}_noise"
            nz.save_spectrum(sp, out, base, norm, filt, self.sp_bins.value())
            saved += [out / f"{base}_psd.csv", out / f"{base}_psd_logbinned.csv", out / f"{base}_drift.csv"]
        base = f"{Path(self.spectra[0].path).stem}_{self.spectra[0].channel}_{self.spectra[0].signal}_noise"
        f1, f2 = sorted((self.sp_f1.value(), self.sp_f2.value()))
        meta = {"Files": "; ".join(Path(sp.path).name for sp in self.spectra), "Band [Hz]": f"{f1:g} - {f2:g}",
                "Normalised": "yes" if norm else "no", "Filter corrected": "yes" if filt else "no"}
        cols = list(zip(*self.rows)) if self.rows else [[]] * 6
        write_origin(out / f"{base}_results.csv", meta,
                     [(n, "", "", list(c)) for n, c in zip(["File", "Quantity", "Value", "Error", "Unit", "Note"], cols)])
        saved.append(out / f"{base}_results.csv")
        for lab, cr in self.comparisons:
            if not cr.get("ok"):
                continue
            safe = "".join(ch if ch.isalnum() else "_" for ch in lab)[:80]
            write_origin(out / f"{base}_ratio_{safe}.csv", {**meta, "Comparison": lab,
                                                            "chi2/dof": f"{cr['chi2']:.3g}/{cr['dof']}",
                                                            "p": f"{cr['p']:.3g}"},
                         [("f", "Hz", "", cr["f"]), ("ratio", "", lab, cr["ratio"]), ("dratio", "", "", cr["ratio_err"]),
                          ("diff", "1/Hz" if norm else "V^2/Hz", "", cr["diff"]), ("ddiff", "", "", cr["diff_err"])])
            saved.append(out / f"{base}_ratio_{safe}.csv")
        save_canvas(self.plot.figure, out / f"{base}.png", self.export.dpi())
        saved.append(out / f"{base}.png")
        for sp in self.spectra:
            from evalprog.core.plotstyle import FontFigure
            fig = FontFigure(figsize=EXPORT_SIZE, layout="constrained")
            nz.plot_spectrogram(sp, fig, norm)
            p = out / f"{Path(sp.path).stem}_{sp.channel}_{sp.signal}_spectrogram.png"
            fig.savefig(p, dpi=120)
            saved.append(p)
        return saved
