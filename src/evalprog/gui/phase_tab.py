"""Page 'Phase diagram': H–T diagram of one or several samples from the results saved in the
database (core: :mod:`evalprog.core.phase_diagram`). Nothing is evaluated here: transitions
come from the R(T), R(H) (Hall fit), MPMS … pages once they are saved to the database;
manual points can be added for features without a stored result."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QListWidget, QListWidgetItem,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QWidget)

from evalprog.core import export as ex
from evalprog.core import phase_diagram as pdg

from .common import LogPanel, analysis_layout, debounced
from .db_widgets import NavBar, current_db
from .widgets import PlotWidget, ResultsTable, group, hbox, info_label, save_file, scroll_panel, settings, show_error

MARKERS = "osD^v<>ph*"


class PhaseDiagramTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.points: list[pdg.Point] = []
        self._loaded = False
        self._pcache = {}           # (sample id, zero-field R(T)) -> points; emptied on reload / show
        self.log_panel = LogPanel()
        self.log = self.log_panel.log
        panel, lay = scroll_panel(360)

        self.l_samples = QListWidget()
        self.l_samples.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.l_samples.setMinimumHeight(150)
        self.l_samples.itemSelectionChanged.connect(debounced(self, self.reload_points, 150))
        b_reload = QPushButton("Reload from database")
        b_reload.clicked.connect(self.reload)
        self.chk_rt0 = QCheckBox("R(T) without stored field: 0 T")
        self.chk_rt0.setChecked(True)
        self.chk_rt0.toggled.connect(self.reload_points)
        lay.addWidget(group("1  Samples", [self.l_samples, info_label(
            "Select one sample, or several to overlay them (colour = sample)."), b_reload, self.chk_rt0]))
        self.db = NavBar(self, self._first_sample_name)       # bottom bar (analysis_layout)

        self.l_series = QListWidget()
        self.l_series.setMinimumHeight(170)
        self.l_series.itemChanged.connect(lambda *_: self.redraw())
        b_all, b_none = QPushButton("All"), QPushButton("None")
        b_all.clicked.connect(lambda: self._check_all(True))
        b_none.clicked.connect(lambda: self._check_all(False))
        lay.addWidget(group("2  Transitions", [self.l_series, hbox(b_all, b_none), info_label(
            "Temperature results (Tc, T_MI, T_C …) at the field of their measurement, and field results "
            "(Hall-fit Hc, THE onset / peak / end, coercive fields …) at its temperature. Saved with "
            "'Save to database' on each page.")]))

        self.tbl_manual = QTableWidget(0, 3)
        self.tbl_manual.setHorizontalHeaderLabels(["T (K)", "μ₀H (T)", "Label"])
        self.tbl_manual.horizontalHeader().setStretchLastSection(True)
        self.tbl_manual.setMinimumHeight(110)
        self.tbl_manual.itemChanged.connect(lambda *_: self.redraw())
        b_add, b_del = QPushButton("Add point"), QPushButton("Remove")
        b_add.clicked.connect(self._add_manual)
        b_del.clicked.connect(self._del_manual)
        lay.addWidget(group("3  Manual points", [self.tbl_manual, hbox(b_add, b_del)]))

        self.chk_connect = QCheckBox("Connect points of a series")
        self.chk_connect.setChecked(True)
        self.chk_swap = QCheckBox("T on the vertical axis")
        for c in (self.chk_connect, self.chk_swap):
            c.toggled.connect(lambda *_: self.redraw())
        self.cb_map = QComboBox()
        self.cb_map.addItem("none")
        self.cb_map.setToolTip("Colour map of the topological Hall residual ρxy^unc(T, H) of the selected "
                               "sample: from the Hall fits (R(H) → Hall fit) saved to the database.")
        self.cb_map.currentIndexChanged.connect(lambda *_: self.redraw())
        self._maps: dict[str, list] = {}
        b_save = QPushButton("Save CSV + PNG …")
        b_save.clicked.connect(self.on_save)
        lay.addWidget(group("4  Plot and export", [self.chk_connect, self.chk_swap,
                                                   hbox("THE map", self.cb_map), b_save]))

        self.plot = PlotWidget()
        self.table = ResultsTable(["Series", "T (K)", "μ₀H (T)", "±", "Measurement", "Measured", "Sample"])
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setSizes([800, 100])
        split.setStretchFactor(0, 10)    # the plot gets the height, tables stay small
        self.tabs = QTabWidget()
        self.tabs.addTab(split, "Diagram")
        analysis_layout(self, panel, self.tabs, self.log_panel)

    # ------------------------------------------------------------ data
    def showEvent(self, ev):
        super().showEvent(ev)
        self._pcache.clear()          # results may have been saved on other pages meanwhile
        if not self._loaded:
            self._loaded = True
            self.reload()

    def _first_sample_name(self) -> str:
        """Name of the first selected sample ('' if none)."""
        its = self.l_samples.selectedItems()
        return its[0].text().split("   (")[0].strip() if its else ""

    def reload(self):
        self._pcache.clear()
        try:
            rows = pdg.samples_with_points(current_db())
        except Exception as exc:  # noqa: BLE001
            self.log(f"Phase diagram: database not readable: {exc}")
            return
        keep = {it.data(Qt.UserRole) for it in self.l_samples.selectedItems()}
        if not keep:
            last = settings().value("phase_samples", "")
            keep = {int(x) for x in str(last).split(",") if x.strip().isdigit()}
        self.l_samples.blockSignals(True)
        self.l_samples.clear()
        for sid, name, n in rows:
            it = QListWidgetItem(f"{name}   ({n} evaluations)")
            it.setData(Qt.UserRole, sid)
            self.l_samples.addItem(it)
            it.setSelected(sid in keep)
        self.l_samples.blockSignals(False)
        self.reload_points()

    def _sample_ids(self):
        return [it.data(Qt.UserRole) for it in self.l_samples.selectedItems()]

    def reload_points(self):
        ids = self._sample_ids()
        settings().setValue("phase_samples", ",".join(str(i) for i in ids))
        self.points = []
        db = current_db()
        for sid in ids:
            key = (sid, self.chk_rt0.isChecked())
            if key not in self._pcache:
                self._pcache[key] = pdg.collect(db, sid, key[1])
            self.points += self._pcache[key]
        checked = {self.l_series.item(i).text() for i in range(self.l_series.count())
                   if self.l_series.item(i).checkState() == Qt.Checked}
        first = self.l_series.count() == 0
        names = sorted({p.series for p in self.points})
        self.l_series.blockSignals(True)
        self.l_series.clear()
        for s in names:
            n = sum(p.series == s for p in self.points)
            it = QListWidgetItem(s)
            it.setToolTip(f"{n} point(s)")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if first or s in checked or not checked else Qt.Unchecked)
            self.l_series.addItem(it)
        self.l_series.blockSignals(False)
        if ids and not self.points:
            self.log("Phase diagram: no transition results saved for this sample yet.")
        self._fill_maps(ids)
        self.redraw()

    def _fill_maps(self, ids):
        """Hall-fit THE residuals of the (first) selected sample for the colour map."""
        try:
            self._maps = pdg.the_maps(current_db(), ids[0]) if len(ids) == 1 else {}
            if len(ids) == 1:
                self._maps.update(pdg.fit_maps(current_db(), ids[0]))
        except Exception as exc:  # noqa: BLE001
            self._maps = {}
            self.log(f"Phase diagram: THE residuals not readable: {exc}")
        cur = self.cb_map.currentText()
        self.cb_map.blockSignals(True)
        self.cb_map.clear()
        self.cb_map.addItem("none")
        for k, v in self._maps.items():
            self.cb_map.addItem(k, k)
            self.cb_map.setItemData(self.cb_map.count() - 1, f"{len(v)} {'field(s)' if isinstance(v, pdg.FitMap) else 'temperature(s)'}", Qt.ToolTipRole)
        self.cb_map.setCurrentText(cur if cur in self._maps else "none")
        self.cb_map.setEnabled(bool(self._maps))
        self.cb_map.blockSignals(False)

    def _check_all(self, on):
        self.l_series.blockSignals(True)
        for i in range(self.l_series.count()):
            self.l_series.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.l_series.blockSignals(False)
        self.redraw()

    def _series(self):
        return [self.l_series.item(i).text() for i in range(self.l_series.count())
                if self.l_series.item(i).checkState() == Qt.Checked]

    # ------------------------------------------------------------ manual points
    def _add_manual(self):
        r = self.tbl_manual.rowCount()
        self.tbl_manual.blockSignals(True)
        self.tbl_manual.insertRow(r)
        for c, v in enumerate(("", "0", f"P{r + 1}")):
            self.tbl_manual.setItem(r, c, QTableWidgetItem(v))
        self.tbl_manual.blockSignals(False)
        self.tbl_manual.editItem(self.tbl_manual.item(r, 0))

    def _del_manual(self):
        for r in sorted({i.row() for i in self.tbl_manual.selectedIndexes()}, reverse=True):
            self.tbl_manual.removeRow(r)
        self.redraw()

    def _manual(self):
        out = []
        for r in range(self.tbl_manual.rowCount()):
            try:
                T = float(self.tbl_manual.item(r, 0).text().replace(",", "."))
                H = float(self.tbl_manual.item(r, 1).text().replace(",", "."))
            except (AttributeError, ValueError):
                continue
            lab = self.tbl_manual.item(r, 2)
            out.append((T, H, lab.text() if lab else ""))
        return out

    # ------------------------------------------------------------ plot
    def _shown(self):
        series = self._series()
        return [p for p in self.points if p.series in series], series

    def _draw(self, fig, points, series, samples, manual, connect, swap):
        if len(samples) <= 1:
            pdg.draw(fig, points, series, samples[0] if samples else "", connect, swap, manual)
            key = self.cb_map.currentData()
            if key and self._maps.get(key) and fig.axes:
                ax = fig.axes[0]
                if isinstance(self._maps[key], pdg.FitMap):
                    pdg.draw_fit_map(ax, self._maps[key], swap)
                    ax.set_title(f"{samples[0] if samples else ''}   colour: {key} (R(T) fit series)")
                else:
                    pdg.draw_map(ax, self._maps[key], swap)
                    ax.set_title(f"{samples[0] if samples else ''}   colour: {key} residual ρxy^unc (THE)")
            return
        # several samples: colour = sample, marker = series
        fig.clear()
        ax = fig.subplots()
        for i, smp in enumerate(samples):
            for j, s in enumerate(series):
                ps = sorted((p for p in points if p.series == s and p.sample == smp), key=lambda p: (p.T, p.H))
                if not ps:
                    continue
                T, H = np.array([p.T for p in ps]), np.array([p.H for p in ps])
                x, y = (H, T) if swap else (T, H)
                ax.plot(x, y, marker=MARKERS[j % len(MARKERS)], ls="-" if connect and len(ps) > 1 else "none",
                        color=f"C{i % 10}", ms=6, lw=1.2, label=f"{smp}: {s}")
        for T, H, nm in manual:
            x, y = (H, T) if swap else (T, H)
            ax.plot([x], [y], "x", ms=8, mew=2, color="k")
            ax.annotate(nm, (x, y), textcoords="offset points", xytext=(5, 5), fontsize="small")
        ax.set_xlabel("μ₀H (T)" if swap else "T (K)")
        ax.set_ylabel("T (K)" if swap else "μ₀H (T)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc="best", fontsize="small")
        ax.set_title("Phase diagram: " + ", ".join(samples))

    def _args(self):
        points, series = self._shown()
        samples = sorted({p.sample for p in self.points}) or [it.text().split("   (")[0]
                                                              for it in self.l_samples.selectedItems()]
        return points, series, samples, self._manual(), self.chk_connect.isChecked(), self.chk_swap.isChecked()

    def redraw(self):
        args = self._args()
        points = args[0]
        if not self.l_samples.selectedItems() and not args[3]:
            self.plot.hint("Select a sample on the left: its transitions saved in the database are drawn here.")
        else:
            self._draw(self.plot.figure, *args)
            self.plot.draw()
        self.table.set_rows([(p.series, p.T, p.H, p.err if p.err is not None else float("nan"), p.measurement,
                              p.measured_at, p.sample) for p in points])

    def on_save(self):
        args = self._args()
        if not args[0] and not args[3]:
            show_error(self, "Phase diagram", ValueError("Nothing to save: select a sample with saved transitions."))
            return
        name = ex.safe_name("_".join(args[2]) or "phase") + "_phase_diagram"
        start = Path(str(settings().value("phase_dir", str(Path.home())))) / f"{name}.csv"
        p = save_file(self, "Save phase diagram", start, "CSV (*.csv)")
        if not p:
            return
        p = Path(p)
        settings().setValue("phase_dir", str(p.parent))
        try:
            df = pdg.frame(args[0])
            for T, H, nm in args[3]:
                df.loc[len(df)] = {"series": f"manual · {nm}", "T [K]": T, "H [T]": H, "from": "manual"}
            df.to_csv(ex.fit_path(p), index=False, encoding="utf-8-sig")
            png = p.with_suffix(".png")
            ex.save_figure(png, 200, self._draw, *args)
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Phase diagram", exc)
            return
        self.log(f"Phase diagram saved: {p} and {png.name}")
