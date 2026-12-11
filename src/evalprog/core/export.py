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

from .plotstyle import FontFigure, apply_fonts

# matplotlib is not thread-safe: background plotting and GUI drawing are serialised.
MPL_LOCK = threading.Lock()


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


def save_figure(path: Path, dpi: int, draw, *args, figsize=None, **kw):
    """Draw ``draw(fig, *args, **kw)`` into an off-screen figure and save it; the size is
    ``figsize`` or, by default, :func:`export_size` of the drawn layout."""
    fig = FontFigure(figsize=figsize or EXPORT_SIZE, layout="constrained")
    FigureCanvasAgg(fig)
    with MPL_LOCK:
        draw(fig, *args, **kw)
        if figsize is None:
            fig.set_size_inches(*export_size(fig), forward=False)
        path = fit_path(path)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", **_png_meta(path, kw={}))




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
