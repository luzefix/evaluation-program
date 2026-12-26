"""Page 'Sample explorer': search over all samples of the database and plot one quantity against
another, e.g. Tc against thickness, strain or growth temperature (core: :mod:`evalprog.db.explore`).
Nothing is evaluated or written here."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QLabel, QPushButton, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from evalprog.core import export as ex
from evalprog.db import explore

from .common import LogPanel, analysis_layout, debounced
from .db_tab import COLORS, FilterRow
from .db_widgets import BUS, NavBar, current_db, goto_database
from .widgets import (PlotWidget, ResultsTable, combo, group, hbox, info_label, save_file, scroll_panel,
                      settings, show_error)

CATEGORIES = ["material", "series", "substrate", "orientation", "sample_type", "none"]
MARKERS = "osD^v<>ph*"
DEFAULTS = {"x": "Thickness (nm)", "y": "Tc mid (K)", "colour": "material"}
NUMERIC_OPS = ("=", "≠", "<", "≤", ">", "≥")


class SampleExplorerTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: explore.Samples | None = None
        self.filters: list[FilterRow] = []
        self._stale = True
        self._shown = pd.DataFrame()          # samples in the table, in row order
        self._picks = {}                      # artist -> sample names of its points
        self.log_panel = LogPanel()
        self.log = self.log_panel.log
        panel, lay = scroll_panel(380)

        self.cb_x, self.cb_y, self.cb_col = combo([]), combo([]), combo([])
        for c in (self.cb_x, self.cb_y, self.cb_col):
            c.setMinimumWidth(150)
            c.setMaxVisibleItems(30)
            c.currentIndexChanged.connect(lambda *_: self.refresh())
        self.cb_col.setToolTip("A text column gives one colour and marker per value, a number a colour scale")
        b_swap = QPushButton("Swap x and y")
        b_swap.clicked.connect(self.on_swap)
        lay.addWidget(group("1  Quantities", [("x", self.cb_x), ("y", self.cb_y), ("Colour", self.cb_col), b_swap,
                                              info_label("The first entries (Tc, thickness, strain …) combine several "
                                                         "methods: the table shows where each value came from. Open "
                                                         "symbols: value from the lab book or typed in.")]))

        self.filter_box = QVBoxLayout()
        self.filter_box.setSpacing(2)
        fw = QWidget()
        fw.setLayout(self.filter_box)
        b_add, b_clear = QPushButton("+ filter"), QPushButton("Clear filters")
        b_add.clicked.connect(lambda: self.add_filter())
        b_clear.clicked.connect(self.clear_filters)
        lay.addWidget(group("2  Filters (all must be met)", [fw, hbox(b_add, b_clear), info_label(
            "e.g. Tc mid (K) > 5 and Thickness (nm) < 20. A sample without the value does not meet the filter.")]))

        self.chk_names, self.chk_err = QCheckBox("Sample names"), QCheckBox("Error bars (where stored)")
        self.chk_logx, self.chk_logy = QCheckBox("log x"), QCheckBox("log y")
        self.chk_names.setChecked(True)
        self.chk_err.setChecked(True)
        for c in (self.chk_names, self.chk_err, self.chk_logx, self.chk_logy):
            c.toggled.connect(lambda *_: self.redraw())
        b_save, b_reload = QPushButton("Save CSV + PNG …"), QPushButton("Reload from database")
        b_save.clicked.connect(self.on_save)
        b_reload.clicked.connect(self.reload)
        lay.addWidget(group("3  Plot and export", [self.chk_names, self.chk_err, hbox(self.chk_logx, self.chk_logy),
                                                   b_save, b_reload]))
        self.db = NavBar(self, self._selected_sample)          # bottom bar (analysis_layout)

        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.plot = PlotWidget()
        self.plot.canvas.mpl_connect("pick_event", self._on_pick)
        self.table = ResultsTable(["Sample", "Material", "x", "± x", "x from", "y", "± y", "y from"])
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.doubleClicked.connect(lambda *_: goto_database(self, self._selected_sample()))
        self.table.setToolTip("Double-click: measurements of this sample in the Database tab")
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.lbl)
        tl.addWidget(self.plot, 1)
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.table)
        split.setSizes([650, 250])
        split.setStretchFactor(0, 5)

        self.lbl_par = info_label("")
        self.tbl_par = ResultsTable(["Parameter", "Samples with y", "Samples without y", "Min", "Max",
                                     "Different values", "Rank correlation ρ"])
        self.tbl_par.doubleClicked.connect(self._on_parameter)
        par = QWidget()
        pl = QVBoxLayout(par)
        pl.addWidget(self.lbl_par)
        pl.addWidget(self.tbl_par, 1)
        self.tabs = QTabWidget()
        self.tabs.addTab(split, "Plot")
        self.tabs.addTab(par, "Which parameter next?")
        self.later = debounced(self, self.refresh, 200)
        analysis_layout(self, panel, self.tabs, self.log_panel)
        self._restore()
        BUS.changed.connect(self._on_db_changed)

    # ------------------------------------------------------------ data
    def showEvent(self, ev):
        super().showEvent(ev)
        if self._stale:
            self.reload()

    def _on_db_changed(self):
        self._stale = True
        if self.isVisible():
            self.reload()

    def reload(self):
        self._stale = False
        try:
            self.data = explore.build(current_db())
        except Exception as exc:  # noqa: BLE001
            self.data = None
            self.log(f"Sample explorer: database not readable: {exc}")
            self.plot.hint("The database could not be read (see the log).")
            return
        if self.data.ignored:
            self.log("Strain values above 10 % left out (wrong peak assignment?): "
                     + "; ".join(dict.fromkeys(self.data.ignored)))
        num = self.data.numeric
        for cb, key, items in ((self.cb_x, "x", num), (self.cb_y, "y", num), (self.cb_col, "colour", CATEGORIES + num)):
            want = cb.currentText() or str(settings().value(f"explore_{key}", "")) or DEFAULTS[key]
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            i = cb.findText(want)
            cb.setCurrentIndex(i if i >= 0 else max(cb.findText(DEFAULTS[key]), 0))
            cb.blockSignals(False)
        for f in self.filters:
            f.set_columns(self._filter_columns())
        self.refresh()

    def _filter_columns(self) -> list:
        if self.data is None:
            return []
        rest = [c for c in self.data.values.columns if c not in self.data.numeric]
        return self.data.numeric + rest

    # ------------------------------------------------------------ filters
    def add_filter(self, col="", op=">", value=""):
        f = FilterRow(self._filter_columns())
        f.cb_col.setCurrentText(col or self.cb_y.currentText())
        f.cb_op.setCurrentText(op)
        f.ed_val.setText(value)
        f.changed.connect(self.later)
        f.removed.connect(self.remove_filter)
        self.filters.append(f)
        self.filter_box.addWidget(f)
        return f

    def remove_filter(self, f):
        self.filters.remove(f)
        f.setParent(None)
        f.deleteLater()
        self.refresh()

    def clear_filters(self):
        for f in list(self.filters):
            self.filters.remove(f)
            f.setParent(None)
            f.deleteLater()
        self.refresh()

    def _active(self):
        """(column, op, value) of the complete filter rows."""
        out = []
        for f in self.filters:
            c, op, v = f.cb_col.currentText(), f.cb_op.currentText(), f.ed_val.text().strip()
            if c and (v or op in ("is set", "is empty")):
                out.append((f, c, op, v))
        return out

    def filtered(self) -> tuple[pd.DataFrame, list]:
        """Samples that meet all filters, and texts about samples that lack a filtered value."""
        df, notes = self.data.values, []
        for f, c, op, _v in self._active():
            if c not in df.columns:
                notes.append(f"filter on unknown column '{c}' not used")
                continue
            if op in NUMERIC_OPS:
                missing = int(df[c].isna().sum())
                if missing:
                    notes.append(f"{missing} left out by the filter because {c} is not known")
                df = df[df[c].notna()]
            df = f.apply(df)
        return df, notes

    def _restore(self):
        try:
            for c, op, v in json.loads(str(settings().value("explore_filters", "[]"))):
                self.add_filter(c, op, v)
        except (ValueError, TypeError):
            pass

    def _remember(self):
        s = settings()
        s.setValue("explore_x", self.cb_x.currentText())
        s.setValue("explore_y", self.cb_y.currentText())
        s.setValue("explore_colour", self.cb_col.currentText())
        s.setValue("explore_filters", json.dumps([(c, op, v) for _f, c, op, v in self._active()]))

    # ------------------------------------------------------------ view
    def refresh(self):
        if self.data is None or not self.cb_x.currentText() or not self.cb_y.currentText():
            return
        self._remember()
        xc, yc = self.cb_x.currentText(), self.cb_y.currentText()
        df, notes = self.filtered()
        x, y = (pd.to_numeric(df[c], errors="coerce") for c in (xc, yc))
        both = x.notna() & y.notna()
        order = pd.DataFrame({"n": -(x.notna().astype(int) + y.notna().astype(int)), "x": x}).sort_values(
            ["n", "x"], kind="stable").index
        self._shown = df.loc[order]
        text = [f"<b>{int(both.sum())} of {len(df)} matching samples have both values</b> "
                f"({len(self.data.values)} samples in the database)"]
        for c, other, v, w in ((yc, xc, y, x), (xc, yc, x, y)):
            names = list(df.loc[v.isna() & w.notna(), "sample"].astype(str))
            if names and xc != yc:
                more = f" … (+{len(names) - 8})" if len(names) > 8 else ""
                text.append(f"{len(names)} with {other} but without {c}: {', '.join(names[:8])}{more}")
        self.lbl.setText("<br>".join(text + notes))
        self.table.setHorizontalHeaderLabels(["Sample", "Material", xc, "±", "from", yc, "±", "from"])
        rows = []
        for i in self._shown.index:
            r = [str(df.at[i, "sample"]), df.at[i, "material"] if pd.notna(df.at[i, "material"]) else "–"]
            for c, v in ((xc, x), (yc, y)):
                r += [float(v[i]), self._error(c, i), self._source(c, i) if pd.notna(v[i]) else ""]
            rows.append(r)
        self.table.set_rows(rows)
        self._fill_parameters(yc, df)
        self.redraw()

    def _error(self, col, i) -> float:
        e = self.data.errors.get(col)
        return float(e[i]) if e is not None else float("nan")

    def _source(self, col, i) -> str:
        s = self.data.sources.get(col)
        if s is not None:
            return s[i]
        return explore.LAB if col.startswith("syn: ") else "Database"

    def _fill_parameters(self, yc, df):
        ov = explore.parameter_overview(self.data, yc, df.index)
        self.lbl_par.setText(
            f"y = <b>{yc}</b>, {len(df)} samples that meet the filters. “Different values” = 1: the parameter has "
            "never been varied. “Samples without y”: grown with a known parameter, y still to be measured. "
            "ρ (Spearman, from 5 samples on): ±1 = strictly rising / falling, 0 = no trend. It is only a hint, "
            "as several parameters often change from one growth to the next; filter to one material first. "
            "Double-click a row to plot it.")
        self.tbl_par.set_rows([(r.parameter, r.both, r.only, float(r.min), float(r.max), r.distinct,
                                f"{r.rho:+.2f}" if np.isfinite(r.rho) else "–") for r in ov.itertuples()])

    def _on_parameter(self, index):
        it = self.tbl_par.item(index.row(), 0)
        if it is not None:
            self.cb_x.setCurrentText(it.text())
            self.tabs.setCurrentIndex(0)

    def on_swap(self):
        x, y = self.cb_x.currentText(), self.cb_y.currentText()
        self.cb_x.blockSignals(True)
        self.cb_x.setCurrentText(y)
        self.cb_x.blockSignals(False)
        self.cb_y.blockSignals(True)
        self.cb_y.setCurrentText(x)
        self.cb_y.blockSignals(False)
        self.refresh()

    def _selected_sample(self) -> str:
        r = self.table.selected_row()
        it = self.table.item(r, 0) if r is not None else None
        return it.text() if it is not None else ""

    def _on_pick(self, ev):
        names = self._picks.get(ev.artist)
        if names is None or not len(ev.ind):
            return
        name = names[ev.ind[0]]
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).text() == name:
                self.table.selectRow(r)
                self.table.scrollToItem(self.table.item(r, 0))
                return

    # ------------------------------------------------------------ plot
    def _args(self):
        """Everything the plot needs, so that the export draws the same picture."""
        xc, yc, cc = self.cb_x.currentText(), self.cb_y.currentText(), self.cb_col.currentText()
        d = self._shown
        p = pd.DataFrame({"sample": d["sample"].astype(str), "x": pd.to_numeric(d[xc], errors="coerce"),
                          "y": pd.to_numeric(d[yc], errors="coerce")})
        p["dx"] = [self._error(xc, i) for i in d.index]
        p["dy"] = [self._error(yc, i) for i in d.index]
        weak = (explore.LAB, "typed in for the sample")
        # growth parameters always come from the lab book: only results from there are marked
        p["open"] = [any(c in self.data.sources and not c.startswith("Growth") and self.data.sources[c][i] in weak
                         for c in (xc, yc)) for i in d.index]
        numeric = cc in self.data.numeric
        p["c"] = pd.to_numeric(d[cc], errors="coerce") if numeric else (
            d[cc].fillna("–").astype(str) if cc in d.columns else "")
        return (p.dropna(subset=["x", "y"]), xc, yc, cc, numeric, self.chk_names.isChecked(),
                self.chk_err.isChecked(), self.chk_logx.isChecked(), self.chk_logy.isChecked())

    @staticmethod
    def _draw(fig, p, xc, yc, cc, numeric, names, errors, logx, logy):
        """Scatter plot; returns {artist: sample names}."""
        fig.clear()
        ax = fig.subplots()
        picks, legend = {}, []
        if logx:
            p = p[p["x"] > 0]
        if logy:
            p = p[p["y"] > 0]
        if numeric:
            v = p["c"].dropna()
            norm = Normalize(v.min(), v.max() if v.max() > v.min() else v.min() + 1) if len(v) else Normalize(0, 1)
            cmap = colormaps["viridis"]
            col = [cmap(norm(c)) if pd.notna(c) else "0.6" for c in p["c"]]
            parts = [(p, col, "o")]
            if len(v):
                fig.colorbar(ScalarMappable(norm, cmap), ax=ax, label=cc)
        else:
            parts = []
            for k, name in enumerate(sorted(p["c"].unique())):
                g, colour, mk = p[p["c"] == name], COLORS[k % len(COLORS)], MARKERS[k % len(MARKERS)]
                parts.append((g, [colour] * len(g), mk))
                if name:
                    legend.append(Line2D([], [], ls="", marker=mk, color=colour, label=name))
        for g, col, mk in parts:
            if errors:
                for xi, yi, dx, dy, c in zip(g["x"], g["y"], g["dx"], g["dy"], col):
                    if np.isfinite(dx) or np.isfinite(dy):
                        ax.errorbar([xi], [yi], xerr=None if not np.isfinite(dx) else [dx],
                                    yerr=None if not np.isfinite(dy) else [dy], fmt="none", ecolor=c, elinewidth=1,
                                    capsize=2, zorder=1)
            sc = ax.scatter(g["x"], g["y"], s=45, marker=mk, edgecolors=col, linewidths=1.5, zorder=2, picker=5,
                            facecolors=["none" if o else c for o, c in zip(g["open"], col)])
            picks[sc] = list(g["sample"])
        if names:
            for xi, yi, s in zip(p["x"], p["y"], p["sample"]):
                ax.annotate(s, (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize="x-small")
        if p["open"].any():
            legend.append(Line2D([], [], ls="", marker="o", mfc="none", color="0.4", label="open: lab book / typed in"))
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xc)
        ax.set_ylabel(yc)
        ax.grid(alpha=0.25)
        if legend:
            ax.legend(handles=legend, loc="best", fontsize="small")
        return picks

    def redraw(self):
        if self.data is None or "sample" not in self._shown.columns:
            return
        args = self._args()
        self._picks = {}
        if args[0].empty:
            self.plot.hint(f"No sample has both {args[1]} and {args[2]} (with these filters).\n"
                           "The table below shows which values are missing.")
            return
        self._picks = self._draw(self.plot.figure, *args)
        self.plot.draw()

    def on_save(self):
        if self.data is None or self._shown.empty:
            show_error(self, "Sample explorer", ValueError("Nothing to save: no sample meets the filters."))
            return
        args = self._args()
        name = ex.safe_name(f"samples_{args[2]}_vs_{args[1]}")
        start = Path(str(settings().value("explore_dir", str(Path.home())))) / f"{name}.csv"
        p = save_file(self, "Save sample comparison", start, "CSV (*.csv)")
        if not p:
            return
        p = Path(p)
        settings().setValue("explore_dir", str(p.parent))
        xc, yc = args[1], args[2]
        try:
            d = self._shown
            out = d[[c for c in explore.SAMPLE_COLS if c in d.columns]].copy()
            for c in dict.fromkeys((xc, yc)):
                out[c] = d[c]
                out[f"error of {c}"] = [self._error(c, i) for i in d.index]
                out[f"source of {c}"] = [self._source(c, i) if pd.notna(d.at[i, c]) else "" for i in d.index]
            out.to_csv(ex.fit_path(p), index=False, encoding="utf-8-sig")
            note = f"{p}"
            if len(args[0]):
                ex.save_figure(p.with_suffix(".png"), 200, self._draw, *args)
                note += f" and {p.with_suffix('.png').name}"
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Sample explorer", exc)
            return
        self.log(f"Sample comparison saved: {note}")
