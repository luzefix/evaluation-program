"""Files of the Python lock-in measurement program (Zurich Instruments MFLI + PPMS).

The program writes every measurement as HDF5 (``.h5``) and optionally as a CSV copy
with the same columns. Columns (SI units)::

    time [unix s], t_rel [s], T_K, H_T [T], T_set_K, H_set_T, angle_deg, angle_set_deg,
    f_Hz, ppms_age_s, step, phase,
    <DEV>_d<k>_x, _y, _x_std, _y_std        demodulator k of lock-in <DEV> (V or A)
    <DEV>_R<n>_x, _y, <DEV>_rho<n>_x, _y     n-th harmonic as resistance (Ohm) and
                                             resistivity (Ohm m), computed by the program
    <DEV>_sigin_lvl, <DEV>_currin_lvl        input levels

HDF5 layout: group ``data`` (all rows), group ``steps`` (averages per field/temperature
step) and root attributes ``config`` (JSON: devices, which demodulators are the 1st–3rd
harmonic voltage and which one measures the current), ``lockin_settings`` (JSON:
time constant, filter order, harmonic, rate per demodulator), ``mode``, ``sequence_text``.

``phase`` (stepwise sequences): 0 = idle (before the sequence), 1 = ramp / continuous
sweep, 2 = settling after a step, 3 = averaging. Rows with phase 0 and 2 are dropped.

Noise spectra (``kind = noise_spectrum``) are separate HDF5 files, see ``noise.py``.
"""

from __future__ import annotations

from evalprog import errlog

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OE_PER_T = 1e4
SET_FIELD_COL = "Field set [Oe]"
_DEMOD = re.compile(r"^(DEV\d+)_d(\d+)_x$")
CSV_CHUNK_ROWS = 200_000


def _h5py():
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading .h5 files needs the package h5py (pip install h5py).") from e
    return h5py


def _first_line(path: Path) -> str:
    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        return f.readline(65536)


def is_zi_file(path) -> bool:
    """HDF5 from the lock-in program (group 'data') or its CSV copy."""
    path = Path(path)
    try:
        if path.suffix.lower() in (".h5", ".hdf5"):
            h5py = _h5py()
            with h5py.File(path, "r") as f:
                return "data" in f and ("config" in f.attrs or "lockin_settings" in f.attrs)
        head = _first_line(path)
    except Exception:
        return False
    cols = [c.strip() for c in head.split(",")]
    return "H_T" in cols and "T_K" in cols and any(_DEMOD.match(c) for c in cols)


def _json_attr(attrs, key):
    try:
        v = attrs.get(key)
        if isinstance(v, bytes):
            v = v.decode()
        return json.loads(v) if v else None
    except Exception:
        return None


def read_meta(path) -> dict:
    """Root attributes of the HDF5 file (for a CSV copy: of the .h5 file next to it)."""
    path = Path(path)
    h5 = path if path.suffix.lower() in (".h5", ".hdf5") else path.with_suffix(".h5")
    if not h5.exists() and path.stem.endswith("_steps"):
        h5 = path.with_name(path.stem[:-6] + ".h5")
    if not h5.exists():
        return {}
    h5py = _h5py()
    with h5py.File(h5, "r") as f:
        meta = {k: _json_attr(f.attrs, k) for k in ("config", "lockin_settings", "step", "sample",
                                                   "conditions", "settings")}
        for k in ("mode", "sequence_name", "sequence_text", "created", "label", "kind"):
            if k in f.attrs:
                v = f.attrs[k]
                meta[k] = v.decode() if isinstance(v, bytes) else str(v)
    return {k: v for k, v in meta.items() if v is not None}


def read_table(path, columns=None) -> pd.DataFrame:
    """All rows (group 'data' / the CSV). ``columns``: only these (saves memory).
    The CSV is read in chunks, so only the selected columns are ever held in memory."""
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            g = f["data"]
            names = [c for c in (columns or list(g.keys())) if c in g]
            return pd.DataFrame({c: g[c][:] for c in names})
    head = [c.strip() for c in _first_line(path).split(",")]
    use = [c for c in columns if c in head] if columns else None
    parts = [ch for ch in pd.read_csv(path, usecols=use, chunksize=CSV_CHUNK_ROWS,
                                      dtype=np.float64, na_values=["nan", "NaN", ""])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use or head)


def column_names(path) -> list:
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            return list(f["data"].keys())
    return [c.strip() for c in _first_line(path).split(",")]


def devices(path, meta: dict | None = None) -> list:
    """Lock-ins with harmonic channels: list of dicts serial, role, label,
    voltage (demodulator indices of the 1st, 2nd, 3rd harmonic), current (serial, demod).
    From the configuration in the HDF5 file; without it: demodulators 0, 1, 2 = voltage,
    current from demodulator 3 of the first lock-in that records one."""
    meta = read_meta(path) if meta is None else meta
    cols = column_names(path)
    present = {}
    for c in cols:
        m = _DEMOD.match(c)
        if m:
            present.setdefault(m.group(1), set()).add(int(m.group(2)))
    out = []
    cfg = (meta.get("config") or {}).get("lockins", {}).get("devices", [])
    for d in cfg:
        ser = d.get("serial")
        h = d.get("harmonics") or {}
        if not d.get("enabled", True) or ser not in present or not h:
            continue
        cur = None
        if "current_demod" in h:
            cur = (ser, int(h["current_demod"]))
        elif h.get("current_from"):
            m = re.match(r"(DEV\d+)_d(\d+)", h["current_from"])
            if m:
                cur = (m.group(1), int(m.group(2)))
        out.append({"serial": ser, "role": h.get("role", ""), "label": d.get("label", ser),
                    "voltage": [int(k) for k in h.get("voltage_demods", [0, 1, 2])], "current": cur})
    if out:
        return out
    serials = sorted(present, key=lambda s: cols.index(f"{s}_d{min(present[s])}_x"))
    cur = next(((s, 3) for s in serials if 3 in present[s]), None)
    for s in serials:
        volt = [k for k in (0, 1, 2) if k in present[s]]
        if volt:
            out.append({"serial": s, "role": "", "label": s, "voltage": volt, "current": cur})
    return out


def _keep_rows(df: pd.DataFrame) -> np.ndarray:
    keep = np.ones(len(df), bool)
    if "phase" in df.columns:
        ph = df["phase"].to_numpy(float)
        if np.any(ph == 3):     # stepwise sequence: ramp + averaging, no idle / settling
            keep &= np.isin(ph, (1, 3))
    if "H_T" in df.columns:
        keep &= np.isfinite(df["H_T"].to_numpy(float))
    return keep


def sem_name(col: str) -> str:
    """'ReZ 1st Harm [V]' -> 'ReZ 1st Harm sem [V]'"""
    return re.sub(r"\s*\[", " sem [", col, count=1)


def steps_path(path):
    """Where the averaged steps of a measurement are: the file itself if it is a steps file
    (``*_steps.csv``), the HDF5 with a group 'steps', or a ``<stem>_steps.csv`` next to the
    data file. None if there are none."""
    path = Path(path)
    if is_steps_file(path):
        return path
    cand = path.with_name(path.stem + "_steps.csv")
    if cand.exists():
        return cand
    h5 = path if path.suffix.lower() in (".h5", ".hdf5") else path.with_suffix(".h5")
    if h5.exists():
        try:
            with _h5py().File(h5, "r") as f:
                if "steps" in f and "H_T" in f["steps"]:
                    return h5
        except Exception:
            errlog.log.warning("could not open %s", h5, exc_info=True)
    return None


def is_steps_file(path) -> bool:
    """CSV with only the averaged steps (one row per step: columns n_rows, *_sem)."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        return False
    try:
        cols = [c.strip() for c in _first_line(path).split(",")]
    except Exception:
        return False
    return "n_rows" in cols and "step" in cols and "H_T" in cols


def read_steps_table(path, columns=None) -> pd.DataFrame:
    """Averaged steps as a table with the column names of the continuous data (x, y per
    demodulator, H_T, T_K ...). ``path``: see ``steps_path``."""
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        with _h5py().File(path, "r") as f:
            g = f["steps"]
            names = [c for c in (columns or list(g.keys())) if c in g]
            return pd.DataFrame({c: g[c][:] for c in names})
    head = [c.strip() for c in _first_line(path).split(",")]
    use = [c for c in columns if c in head] if columns else None
    return pd.read_csv(path, usecols=use, dtype=np.float64, na_values=["nan", "NaN", ""])


def harmonics_frames(path, all_columns: list, log=print, steps: bool = False) -> list:
    """One table per lock-in in the column layout of the LabVIEW harmonics files
    (``all_columns`` = harmonics.ALL_COLUMNS): time, T, field (Oe), angle, frequency,
    ReZ/ImZ 1st..3rd harmonic (V), Re I / Im I (A). Returns a list of
    (device dict, DataFrame, header dict)."""
    path = Path(path)
    meta = read_meta(path)
    devs = devices(path, meta)
    if not devs:
        raise ValueError(f"{path.name}: no lock-in demodulator columns found.")
    need = ["time", "t_rel", "T_K", "H_T", "H_set_T", "angle_deg", "f_Hz", "phase", "step"]
    is_steps = steps or is_steps_file(path)
    for d in devs:
        for k in d["voltage"]:
            need += [f"{d['serial']}_d{k}_x", f"{d['serial']}_d{k}_y"]
            if is_steps:
                need += [f"{d['serial']}_d{k}_x_sem", f"{d['serial']}_d{k}_y_sem"]
        if d["current"]:
            need += [f"{d['current'][0]}_d{d['current'][1]}_x", f"{d['current'][0]}_d{d['current'][1]}_y"]
    need = list(dict.fromkeys(need))
    if steps:
        sp = steps_path(path)
        if sp is None:
            return []
        df = read_steps_table(sp, need)
    else:
        df = read_table(path, need)
    keep = _keep_rows(df)
    df = df[keep].reset_index(drop=True)
    if "phase" in df.columns and keep.size and not keep.all():
        log(f"  lock-in program file: {int((~keep).sum())} rows while idle/settling dropped")
    (time_c, temp_c, field_c, angle_c, freq_c) = all_columns[:5]
    out = []
    for d in devs:
        t = df["time"] if "time" in df.columns else df.get("t_rel")
        nan = pd.Series(np.nan, index=df.index)
        f = pd.DataFrame({time_c: t if t is not None else nan, temp_c: df.get("T_K", nan),
                          field_c: df["H_T"] * OE_PER_T, angle_c: df.get("angle_deg", nan),
                          freq_c: df.get("f_Hz", nan)})
        for i, k in enumerate(d["voltage"][:3]):
            f[all_columns[5 + 2 * i]] = df[f"{d['serial']}_d{k}_x"]
            f[all_columns[6 + 2 * i]] = df[f"{d['serial']}_d{k}_y"]
            for j, ax in ((5 + 2 * i, "x"), (6 + 2 * i, "y")):   # standard error of the step average
                if f"{d['serial']}_d{k}_{ax}_sem" in df.columns:
                    f[sem_name(all_columns[j])] = df[f"{d['serial']}_d{k}_{ax}_sem"]
        if d["current"]:
            s, k = d["current"]
            f[all_columns[11]] = df[f"{s}_d{k}_x"]
            f[all_columns[12]] = df[f"{s}_d{k}_y"]
        if is_steps and "H_set_T" in df.columns:     # set field of each step (grid without interpolation)
            f[SET_FIELD_COL] = df["H_set_T"] * OE_PER_T
        fr = f[freq_c].to_numpy(float)
        hdr = {"raw": f"lock-in program, {d['label']} ({d['serial']}, {d['role'] or 'role ?'})",
               "device": d["serial"], "role": d["role"], "format": "zi", "steps": is_steps}
        if np.isfinite(fr).any():
            hdr["f_Hz"] = float(np.nanmedian(fr))
        out.append((d, f, hdr))
    return out


def split_by_current(df: pd.DataFrame, current_cols: list, rel_change=0.05, min_rows=10) -> list:
    """Split where the measured current changes by more than ``rel_change`` (a new
    'set_amplitude' in the sequence). Returns a list of (start_index, stop_index)."""
    if not all(c in df.columns for c in current_cols) or len(df) < 2 * min_rows:
        return [(0, len(df))]
    I = np.hypot(df[current_cols[0]].to_numpy(float), df[current_cols[1]].to_numpy(float))
    # median over a short window so single outliers do not split
    Is = pd.Series(I).rolling(min_rows, center=True, min_periods=1).median().to_numpy()
    bounds, ref = [0], Is[0]
    for i in range(1, len(Is)):
        if np.isfinite(Is[i]) and np.isfinite(ref) and ref > 0 and abs(Is[i] / ref - 1) > rel_change \
                and i - bounds[-1] >= min_rows:
            bounds.append(i)
            ref = float(np.nanmedian(I[i:i + min_rows]))   # level after the change
        elif not np.isfinite(ref):
            ref = Is[i]
    bounds.append(len(df))
    return list(zip(bounds[:-1], bounds[1:]))


def rt_channels(path) -> dict:
    """For the R(T) tab: temperature, field (Oe), time and the resistance (Ohm) /
    resistivity (Ohm m) columns that the program computed per lock-in and harmonic."""
    path = Path(path)
    cols = column_names(path)
    rcols = [c for c in cols if re.match(r"^DEV\d+_(R|rho)\d+_x$", c)]
    if not rcols:   # older files: voltage of demodulator 0 only
        rcols = [c for c in cols if re.match(r"^DEV\d+_d0_x$", c)]
    df = read_table(path, ["time", "T_K", "H_T", "phase"] + rcols)
    df = df[_keep_rows(df)].reset_index(drop=True)
    return {"df": df, "rcols": rcols, "meta": read_meta(path)}
