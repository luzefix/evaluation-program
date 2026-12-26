"""Archive of evaluated data on a shared drive (e.g. the chair drive).

Layout::

    <root>/<series>/<sample>/<method>/<raw file>_results.csv        first evaluation
                                      <raw file>_results_v2.csv     second evaluation, ...
                                      <raw file>_curves.csv / _curves_v2.csv, <raw file>_figure.png
    <root>/<series>/<series>_overview.csv  (+ .xlsx if openpyxl is installed)

Nothing is ever overwritten: evaluating the same file again writes ``_v2``, ``_v3`` ...
(unless the results are identical to the latest version). The *series* of a sample is the
letter part of its name (``CIO27`` -> ``CIO``) unless set explicitly.
"""

from __future__ import annotations

import csv
import io
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from . import columns as cols_mod
from .overview import default_columns, per_sample
from .store import Database, Measurement

def _file_stem(path) -> str:
    """File stem that also handles Windows paths (stored in the DB) when running on Linux/macOS."""
    p = str(path)
    return PureWindowsPath(p).stem if "\\" in p else Path(p).stem


METHOD_DIR = {"XRD": "XRD", "XRC": "XRC", "RSM": "RSM", "AFM": "AFM", "TEM": "TEM", "EBSD": "EBSD", "R(T)": "RT", "R(H)": "RH", "R(φ)": "Rphi", "MPMS": "MPMS", "Heat capacity": "HC", "Noise": "Noise", "Relaxation": "Relaxation",
              "f-Scan": "fScan", "IV": "IV",
              "other": "other"}


def safe(name: str, default: str = "x") -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name)).strip(" .")
    return s[:100] or default


def series_of(sample: str, series: str | None = None) -> str:
    """Series folder name: explicit value, else the leading letters of the sample name."""
    if series and series.strip():
        return safe(series.strip())
    m = re.match(r"^[A-Za-z]+", sample.strip())
    return safe(m.group(0).upper() if m else sample.strip() or "other")


def method_dir(technique: str) -> str:
    return METHOD_DIR.get(technique, safe(technique))


def unc_path(path) -> str:
    """UNC form of a path on a mapped network drive (Windows); otherwise the path itself."""
    s = str(path)
    if sys.platform != "win32" or len(s) < 2 or s[1] != ":":
        return s
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(1024)
        n = wintypes.DWORD(1024)
        if ctypes.windll.mpr.WNetGetConnectionW(s[:2], buf, ctypes.byref(n)) == 0 and buf.value:
            return buf.value.rstrip("\\") + s[2:]
    except Exception:
        pass
    return s


def next_version(folder: Path, base: str, suffix: str) -> int:
    """Number the next file ``<base><suffix>`` (version 1) / ``<base><name>_v2.<ext>`` gets."""
    stem, ext = os.path.splitext(suffix)
    pat = re.compile("^" + re.escape(base + stem) + r"(?:_v(\d+))?" + re.escape(ext) + "$")
    best = 0
    if folder.is_dir():
        for f in folder.iterdir():
            m = pat.match(f.name)
            if m:
                best = max(best, int(m.group(1) or 1))
    return best + 1


def versioned(folder: Path, base: str, suffix: str, version: int) -> Path:
    stem, ext = os.path.splitext(suffix)
    return folder / (f"{base}{suffix}" if version <= 1 else f"{base}{stem}_v{version}{ext}")


def latest(folder: Path, base: str, suffix: str) -> Path | None:
    v = next_version(folder, base, suffix) - 1
    return versioned(folder, base, suffix, v) if v >= 1 else None


@dataclass
class Archived:
    folder: Path
    files: list = field(default_factory=list)        # (role, Path)
    versions: dict = field(default_factory=dict)     # measurement label -> version
    unchanged: int = 0                               # measurements skipped (identical to latest)


# ------------------------------------------------------------------ writing
def _results_text(m: Measurement, series: str) -> str:
    out = io.StringIO()
    out.write(f"# sample: {m.sample}\n# series: {series}\n# technique: {m.technique}\n")
    if m.raw_path:
        out.write(f"# raw file: {m.raw_path}\n")
    if m.label:
        out.write(f"# label: {m.label}\n")
    if m.measured_at:
        out.write(f"# measured: {m.measured_at}\n")
    for k, v in (m.settings or {}).items():
        if v is not None and v != "" and not str(k).startswith("_"):     # '_controls': GUI state only
            out.write(f"# {k}: {str(v).replace(chr(10), ' ')}\n")
    if m.notes:
        out.write(f"# note: {m.notes}\n")
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["quantity", "label", "value", "error", "unit"])
    for r in m.results:
        w.writerow([r.key, r.label, "" if r.value is None else r.value, "" if r.error is None else r.error,
                    r.unit])
    return out.getvalue()


def _curve_groups(curves):
    groups = []
    for c in curves:
        for g in groups:
            if len(g[0].x) == len(c.x) and np.array_equal(g[0].x, c.x):
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def curve_columns(g) -> dict:
    """{column name: values} of curves on the same x axis: the axis label, with the curve name
    where several curves share one label (XRR: measured data and model)."""
    x = g[0].x_label
    labels = [c.y_label for c in g]
    out = {x: g[0].x}
    for c in g:
        name = c.name if c.y_label == x else c.y_label if labels.count(c.y_label) == 1 else f"{c.y_label} {c.name}"
        base, n = name, 2
        while name in out:
            name, n = f"{base} ({n})", n + 1
        out[name] = c.y
    return out


def _write(path: Path, text: str | bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(text, str):
        tmp.write_text(text, encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8", newline="")
    else:
        tmp.write_bytes(text)
    os.replace(tmp, path)


def sample_folder(root, sample: str, series: str | None = None) -> Path:
    return Path(root) / series_of(sample, series) / safe(sample)


def archive(root, ms: list[Measurement], figure=None, series: str | None = None) -> Archived:
    """Write results (+ curves) of the measurements and the figure below ``root``.

    ``figure``: path of a PNG to copy, or None. Returns what was written."""
    res = Archived(folder=Path(root))
    first = True
    for m in ms:
        ser = series_of(m.sample, series)
        folder = sample_folder(root, m.sample, series) / method_dir(m.technique)
        res.folder = folder.parent
        stem = safe(_file_stem(m.raw_path)) if m.raw_path else safe(f"{m.sample}_{m.technique}")
        base = stem + (f"_{safe(m.label)}" if m.label and m.technique != "RSM" else "")
        text = _results_text(m, ser)
        last = latest(folder, base, "_results.csv")
        if last is not None and last.read_text(encoding="utf-8-sig") == text:
            res.unchanged += 1
            res.files.append(("results csv", last))
            res.versions[m.label or stem] = next_version(folder, base, "_results.csv") - 1
            continue
        v = next_version(folder, base, "_results.csv")
        res.versions[m.label or stem] = v
        p = versioned(folder, base, "_results.csv", v)
        _write(p, text)
        res.files.append(("results csv", p))
        for i, g in enumerate(_curve_groups(m.curves)):
            df = pd.DataFrame(curve_columns(g))
            body = df.to_csv(index=False, lineterminator="\n")
            suffix = "_curves.csv" if i == 0 else f"_curves{i + 1}.csv"
            cp = versioned(folder, base, suffix, v)
            _write(cp, body)
            res.files.append(("curves csv", cp))
    if figure is not None and ms:
        m0 = ms[0]
        folder = sample_folder(root, m0.sample, series) / method_dir(m0.technique)
        if len(ms) == 1:
            stem = safe(_file_stem(m0.raw_path)) if m0.raw_path else safe(f"{m0.sample}_{m0.technique}")
            fbase = stem + (f"_{safe(m0.label)}" if m0.label and m0.technique != "RSM" else "")
        else:
            fbase = safe(f"{m0.sample}_{m0.technique}")
        data = Path(figure).read_bytes()
        last = latest(folder, fbase, "_figure.png")
        if last is None or last.read_bytes() != data:
            fp = versioned(folder, fbase, "_figure.png", next_version(folder, fbase, "_figure.png"))
            _write(fp, data)
            res.files.append(("figure", fp))
        else:
            res.files.append(("figure", last))
    return res


# ---------------------------------------------------------------- overview
def _natkey(name: str):
    m = re.match(r"^([A-Za-z]*)(\d*)(.*)$", name)
    return (m.group(1).lower(), int(m.group(2) or 0), m.group(3))


def series_overview(db: Database, root, sample: str, series: str | None = None) -> list[Path]:
    """(Re)write the overview file of the series of ``sample``: one row per sample with sample
    info, key synthesis parameters and the main results. Returns the written paths."""
    ser = series_of(sample, series)
    t = db.table()
    names = []
    for n in db.sample_names():
        s = db.get_sample(n) or {}
        if series_of(n, s.get("series")) == ser:
            names.append(n)
    df = t[t["sample"].isin(names)]
    ps = per_sample(df)
    cols = default_columns(ps, t.attrs, True, False, False)
    extra = [c for c in ("series", "elab: link") if c in ps.columns]
    out = ps[cols + extra]
    # samples with synthesis data (e.g. from elabFTW) but no measurement yet
    rows = []
    for n in names:
        if n in set(out["sample"]):
            continue
        s = db.get_sample(n) or {}
        row = {"sample": n, "material": s.get("material"), "substrate": s.get("substrate"),
               "orientation": s.get("orientation"), "thickness_nm": s.get("thickness_nm"),
               "measurements": 0, "techniques": ""}
        for _, r in db.get_params(n).iterrows():
            unit = r["unit"] if isinstance(r["unit"], str) else ""
            row[cols_mod.syn_column(r["key"], unit)] = r["value"]
        rows.append(row)
    if rows:
        add = pd.DataFrame(rows)
        add = add[[c for c in out.columns if c in add.columns]]
        out = pd.concat([out, add], ignore_index=True)
    out = out.iloc[sorted(range(len(out)), key=lambda i: _natkey(out["sample"].iloc[i]))].reset_index(drop=True)
    folder = Path(root) / ser
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    csv_path = folder / f"{ser}_overview.csv"
    try:
        _write(csv_path, out.to_csv(index=False, lineterminator="\n"))
        written.append(csv_path)
    except PermissionError:
        alt = folder / f"{ser}_overview_{datetime.now():%Y%m%d_%H%M%S}.csv"
        _write(alt, out.to_csv(index=False, lineterminator="\n"))
        written.append(alt)
    try:
        import openpyxl  # noqa: F401
        xp = folder / f"{ser}_overview.xlsx"
        tmp = xp.with_name(xp.name + ".tmp")
        out.to_excel(tmp, index=False, engine="openpyxl")
        os.replace(tmp, xp)
        written.append(xp)
    except ImportError:
        pass
    except PermissionError:
        pass            # open in Excel: the csv is current anyway
    return written
