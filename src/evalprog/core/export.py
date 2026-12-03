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
from matplotlib.figure import Figure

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
    lines = [f"# {_clean(k)}: {_clean(v)}" for k, v in meta.items() if v not in (None, "")]
    lines.append(f"# {ORIGIN_NOTE}")
    for row in range(3):
        lines.append(",".join(_clean(c[row]) for c in columns))
    data = pd.concat([pd.Series(np.asarray(c[3])) for c in columns], axis=1, ignore_index=True)
    body = data.to_csv(header=False, index=False, na_rep="", float_format="%.10g")
    text = "\n".join(lines) + "\n" + body.replace("\r\n", "\n")
    with open(fit_path(path), "w", encoding="utf-8-sig", newline="") as f:
        f.write(text.replace("\n", "\r\n"))


def save_figure(path: Path, dpi: int, draw, *args, figsize=(8, 7), **kw):
    fig = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(fig)
    with MPL_LOCK:
        draw(fig, *args, **kw)
        fig.savefig(fit_path(path), dpi=dpi, bbox_inches="tight")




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
