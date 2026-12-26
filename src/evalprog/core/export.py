"""Shared output helpers of all analysis tabs: Origin-friendly CSV, output folders,
long-path handling, thread lock for matplotlib, figure saving."""

from __future__ import annotations

import hashlib
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure  # noqa: F401  (type hints / re-export)

from .plotstyle import MPL_LOCK, FontFigure, apply_fonts


def safe_name(s: str) -> str:
    s = s.replace("µ", "u").replace("°", "deg").replace("ρ", "rho").replace("Δ", "d")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


MAX_PATH_LEN = 240      # Windows: 260 characters for the whole path (incl. drive and folders)


def _shorten(name: str, limit: int, tail: int = 45) -> str:
    """Shorten a file/folder name to ``limit`` characters: beginning + hash of the whole
    name + end (the end carries e.g. the signal and the suffix; the hash keeps it unique)."""
    if len(name) <= limit:
        return name
    h = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    tail = min(tail, max(limit // 2, 8))
    return f"{name[:max(limit - tail - 8, 1)]}~{h}~{name[-tail:]}"


def fit_path(path) -> Path:
    """Path with a file name shortened so that the whole path stays below the Windows limit
    (long measurement names + folders on a network drive otherwise fail with FileNotFoundError)."""
    path = Path(path)
    room = MAX_PATH_LEN - len(str(path.parent)) - 1
    if len(path.name) <= room:
        return path
    return path.with_name(_shorten(path.name, max(room, 40)))


def out_dir(path: Path) -> Path:
    d = Path(path).parent / "output"
    d.mkdir(exist_ok=True)
    return d


def img_dir(path: Path, name: str | None = None) -> Path:
    d = Path(path).parent / "output" / "figures"
    d = d / _shorten(name or Path(path).stem, max(MAX_PATH_LEN - len(str(d)) - 1 - 70, 30), 20)
    d.mkdir(parents=True, exist_ok=True)
    return d


ORIGIN_NOTE = ("Column headers (Origin): row 1 = long name; row 2 = unit; row 3 = comment "
               "(used as legend in Origin). Comma separated; decimal point.")


def _clean(s) -> str:
    return str(s).replace(",", ";").replace("\r", " ").replace("\n", " ")


def split_unit(name: str):
    """'ReZ 1st Harm [µOhm cm]_sym' -> ('ReZ 1st Harm sym', 'µOhm cm')"""
    m = re.match(r"^(.*?)\s*\[(.*?)\](.*)$", str(name))
    if not m:
        return str(name).strip(), ""
    return (m.group(1).strip() + " " + m.group(3).replace("_", " ").strip()).strip(), m.group(2).strip()


def write_origin(path: Path, meta: dict, columns: list):
    """CSV with a metadata block (# key: value) and three header lines (long name,
    unit, comment). ``columns``: list of (name, unit, comment, values); columns of
    different length are padded with empty cells."""
    from evalprog import provenance
    meta = {**meta, **{k: v for k, v in provenance.meta().items() if k not in meta}}
    lines = [f"# {_clean(k)}: {_clean(v)}" for k, v in meta.items() if v not in (None, "")]
    lines.append(f"# {ORIGIN_NOTE}")
    for row in range(3):
        lines.append(",".join(_clean(c[row]) for c in columns))
    data = pd.concat([pd.Series(np.asarray(c[3])) for c in columns], axis=1, ignore_index=True)
    if all(t.kind in "fi" for t in data.dtypes):        # the same text as to_csv, 5 x faster
        row = ",".join("%.10g" if t.kind == "f" else "%d" for t in data.dtypes) + "\n"
        cells = zip(*(data[c].tolist() for c in data.columns))
        body = "".join([row % r for r in cells]).replace("nan", "")
    else:
        body = data.to_csv(header=False, index=False, na_rep="", float_format="%.10g")
    text = "\n".join(lines) + "\n" + body.replace("\r\n", "\n")
    with open(fit_path(path), "w", encoding="utf-8-sig", newline="") as f:
        f.write(text.replace("\n", "\r\n"))


# Size of exported figures (files in output/, archive, eLab upload), independent of the window:
# one panel 8 x 6 in (4:3, 1200 x 900 px at 150 dpi, shown 600 px wide in the labbook).
# Stacked / side-by-side panels get more height / width; the aspect ratio stays within
# EXPORT_ASPECT (width / height), so no figure ends up as a long strip.
EXPORT_SIZE = (8.0, 6.0)
EXPORT_ASPECT = (0.8, 1.6)
MAP_SIZE = (8.0, 8.0)       # RSM: map + two line cuts
AFM_SIZE = (7.0, 8.5)       # AFM: height image (with colour bar) + profile


def _grid_extent(fig) -> tuple[float, float]:
    """Effective number of panel rows and columns of ``fig`` (height/width ratios
    weighted, e.g. plot + residual with ratios 3:1 -> 1.33 rows). Colour bars and inset
    axes do not count; twin axes share the grid of their parent."""
    rows = cols = 1.0
    for ax in fig.axes:
        ss = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
        if ss is None:
            continue
        gs = ss.get_topmost_subplotspec().get_gridspec()
        hr = list(gs.get_height_ratios() or [1] * gs.nrows)
        wr = list(gs.get_width_ratios() or [1] * gs.ncols)
        rows = max(rows, sum(hr) / max(hr))
        cols = max(cols, sum(wr) / max(wr))
    return rows, cols


def export_size(fig) -> tuple[float, float]:
    """Figure size in inches for export (see EXPORT_SIZE)."""
    rows, cols = _grid_extent(fig)
    w = EXPORT_SIZE[0] * (1 + 0.5 * (cols - 1))
    h = EXPORT_SIZE[1] * (1 + 0.5 * (rows - 1))
    lo, hi = EXPORT_ASPECT
    if w / h > hi:
        h = w / hi
    elif w / h < lo:
        h = w / lo
    return round(w, 2), round(h, 2)


def _png_meta(path, kw: dict) -> dict:
    """PNG files carry program version and settings as text chunks (Software, Comment)."""
    if Path(path).suffix.lower() != ".png" or "metadata" in kw:
        return kw
    from evalprog import provenance
    md = {"Software": provenance.program()}
    s = provenance.settings_json()
    if s:
        md["Comment"] = "Settings: " + s
    return {**kw, "metadata": md}


def save_canvas(fig, path, dpi: int, size=None, **kw) -> Path:
    """Save a figure shown in the GUI with a fixed export size (``size`` in inches; default:
    the figure attribute ``evalprog_export_size`` if set, else :func:`export_size`) instead of the current window size; the on-screen figure is
    restored afterwards."""
    path = fit_path(path)
    size = size or getattr(fig, "evalprog_export_size", None) or export_size(fig)
    old = fig.get_size_inches().copy()
    fig.set_size_inches(*size, forward=False)
    try:
        apply_fonts(fig)
        fig.savefig(path, dpi=dpi, **_png_meta(path, kw))
    finally:
        fig.set_size_inches(*old, forward=False)
        if fig.canvas is not None:
            fig.canvas.draw_idle()
    return path


def save_main_axes(fig, ax, path, dpi: int, lines=(), size=None, **kw) -> Path:
    """Save only the main panel ``ax`` of a figure shown in the GUI (other panels such as zoom,
    residual or derivative plots are hidden for the export), optionally with the text ``lines``
    (key results) as a label in the panel. The on-screen figure is restored afterwards."""
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    spec = ax.get_subplotspec()
    keep = [a for a in fig.axes if a is ax or (spec is not None and a.get_subplotspec() == spec)]
    others = [(a, a.get_visible()) for a in fig.axes if a not in keep]
    specs = [(a, a.get_subplotspec()) for a in keep]
    tick = [t.label1.get_visible() for t in ax.xaxis.get_major_ticks()[:1]]
    xlabel = ax.get_xlabel()
    label = hidden_leg = None
    try:
        if others and spec is not None:
            full = fig.add_gridspec(1, 1)[0]
            for a in keep:
                a.set_subplotspec(full)
            for a, _ in others:
                a.set_visible(False)
            ax.tick_params(axis="x", labelbottom=True)
            if not xlabel:      # x label shown only under the lowest panel: take it from there
                below = [a.get_xlabel() for a, _ in others if a.get_xlabel()
                         and a in ax.get_shared_x_axes().get_siblings(ax)]
                if below:
                    ax.set_xlabel(below[-1])
        lines = [str(x) for x in lines if x]
        if lines:
            handles = [Line2D([], [], ls="none") for _ in lines]
            old_leg = ax.get_legend()
            if old_leg is not None and old_leg.get_visible():
                # one box: the curve legend of the panel with the key results below it
                old_h = list(getattr(old_leg, "legend_handles", None) or old_leg.legendHandles)
                old_t = [t.get_text() for t in old_leg.get_texts()]
                label = Legend(ax, old_h + handles, old_t + lines, loc=old_leg._loc,
                               fontsize="small", framealpha=0.85)
                old_leg.set_visible(False)
                hidden_leg = old_leg
            else:
                label = Legend(ax, handles, lines, loc="best", handlelength=0, handletextpad=0,
                               fontsize="small", framealpha=0.85)
            ax.add_artist(label)
        return save_canvas(fig, path, dpi, size=size or EXPORT_SIZE, **kw)
    finally:
        if label is not None:
            label.remove()
        if hidden_leg is not None:
            hidden_leg.set_visible(True)
        for a, sp in specs:
            if sp is not None:
                a.set_subplotspec(sp)
        for a, vis in others:
            a.set_visible(vis)
        if tick:
            ax.tick_params(axis="x", labelbottom=tick[0])
        ax.set_xlabel(xlabel)
        if fig.canvas is not None:
            fig.canvas.draw_idle()


def save_figure(path: Path, dpi: int, draw, *args, figsize=None, png_meta: dict | None = None, **kw):
    """Draw ``draw(fig, *args, **kw)`` into an off-screen figure and save it; the size is
    ``figsize`` or, by default, :func:`export_size` of the drawn layout. ``png_meta``: text
    chunks of the PNG if they were collected before (see :func:`save_figure_later`)."""
    fig = FontFigure(figsize=figsize or EXPORT_SIZE, layout="constrained")
    FigureCanvasAgg(fig)
    with MPL_LOCK:
        draw(fig, *args, **kw)
        if figsize is None:
            fig.set_size_inches(*export_size(fig), forward=False)
        path = fit_path(path)
        fig.savefig(path, dpi=dpi, bbox_inches="tight",
                    **(_png_meta(path, kw={}) if png_meta is None else png_meta))


# ------------------------------------------------------------- figures in the background
_EXPORTER = None            # one worker thread: the figures are written one after the other
_EXPORTS: list = []         # (path, future) that nobody has collected yet
_HURRY = threading.Event()  # somebody waits for the figures: no pauses for the user interface


def _save_in_pause(*args, **kw):
    MPL_LOCK.wait_for_pause(hurry=_HURRY)
    save_figure(*args, **kw)


def save_figure_later(path: Path, dpi: int, draw, *args, **kw):
    """:func:`save_figure` in a background thread. The data must not be changed afterwards. The
    program does not end before all figures are written; errors: :func:`finished_exports`."""
    from concurrent.futures import ThreadPoolExecutor
    global _EXPORTER
    if _EXPORTER is None:
        _EXPORTER = ThreadPoolExecutor(1, thread_name_prefix="figure-export")
    meta = _png_meta(path, kw={})         # reads the widgets: here, not in the thread
    MPL_LOCK.touch()
    _EXPORTS.append((Path(path), _EXPORTER.submit(_save_in_pause, path, dpi, draw, *args, png_meta=meta, **kw)))


def finished_exports() -> tuple[int, list, int]:
    """(figures written, [(path, exception)] of failed ones, still waiting) since the last call."""
    done = [e for e in _EXPORTS if e[1].done()]
    for e in done:
        _EXPORTS.remove(e)
    bad = [(p, f.exception()) for p, f in done if f.exception() is not None]
    return len(done) - len(bad), bad, len(_EXPORTS)


def wait_exports():
    """Wait until all background figures are written (e.g. before the output folder is copied)."""
    from concurrent.futures import wait
    _HURRY.set()
    try:
        wait([f for _p, f in list(_EXPORTS)])
    finally:
        _HURRY.clear()




def write_frame(path: Path, meta: dict, df: pd.DataFrame, units: dict | None = None, comment: str = ""):
    """DataFrame as Origin CSV (same layout as :func:`write_origin`). Units come from
    ``units`` (column -> unit) or from a '[unit]' / '(unit)' suffix of the column name."""
    cols = []
    for c in df.columns:
        name, unit = split_unit(c)
        if not unit:
            m = re.match(r"^(.*?)\s*\((.*?)\)\s*$", str(c))
            if m:
                name, unit = m.group(1).strip(), m.group(2).strip()
        unit = (units or {}).get(c, unit)
        cols.append((name, unit, comment, df[c].to_numpy()))
    write_origin(path, meta, cols)
    return Path(path)
