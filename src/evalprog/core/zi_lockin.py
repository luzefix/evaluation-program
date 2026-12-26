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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OE_PER_T = 1e4
SET_FIELD_COL = "Field set [Oe]"
_DEMOD = re.compile(r"^(DEV\d+)_d(\d+)_x$")
VIRTUAL_DEMOD = 99          # channel number of a current that no demodulator recorded
_VIRTUAL_COL = re.compile(r"^(DEV\d+)_d99_([xy])$")
CSV_CHUNK_ROWS = 200_000


def _h5py():
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading .h5 files needs the package h5py (pip install h5py).") from e
    return h5py


def _first_line(path: Path) -> str:
    """Column line of a CSV (comment lines '# ...' before it are skipped)."""
    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        for _ in range(10000):
            line = f.readline(65536)
            if not line or not line.startswith("#"):
                return line
    return ""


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
                                                   "conditions", "settings", "wiring",
                                                   "current_measured")}
        for k in ("mode", "sequence_name", "sequence_text", "created", "label", "kind"):
            if k in f.attrs:
                v = f.attrs[k]
                meta[k] = v.decode() if isinstance(v, bytes) else str(v)
    return {k: v for k, v in meta.items() if v is not None}


def read_table(path, columns=None) -> pd.DataFrame:
    """All rows (group 'data' / the CSV). ``columns``: only these (saves memory).
    The CSV is read in chunks, so only the selected columns are ever held in memory.
    Requested '<SERIAL>_d99_x/_y' (current without a demodulator) are computed, see
    ``virtual_currents``."""
    path = Path(path)
    wanted = [c for c in (columns or []) if _VIRTUAL_COL.match(c)]
    if not wanted:
        return _read_raw(path, columns)
    src = virtual_currents(path)
    need = [c for c in columns if c not in wanted]
    need += [v for k, v in src.items() if isinstance(v, str) and any(w.startswith(k + "_d") for w in wanted)]
    if len(need) == 0:
        need = ["T_K"]
    df = _read_raw(path, list(dict.fromkeys(need)))
    for c in wanted:
        m = _VIRTUAL_COL.match(c)
        v = src.get(m.group(1))
        if v is None:
            continue
        if isinstance(v, str):      # series resistor: I_rms from the output voltage, phase 0
            df[c] = df[v].to_numpy(float) if m.group(2) == "x" else np.where(np.isfinite(df[v]), 0.0, np.nan)
        else:                       # one measure_current value for the whole file
            df[c] = np.full(len(df), v[0] if m.group(2) == "x" else v[1])
    return df


def virtual_currents(path, meta: dict | None = None, columns: list | None = None) -> dict:
    """Currents that are not on a demodulator (lock-ins with one demodulator): {serial: column
    '<SERIAL>_I_ser_A' (series resistor) or (Re I, Im I) from the sequence step
    'measure_current' (header 'current_measured')}."""
    columns = _raw_column_names(path) if columns is None else columns
    meta = read_meta(path) if meta is None else meta
    out = {}
    for ser, v in (meta.get("current_measured") or {}).items():
        try:
            I, phi = float(v["I_rms_A"]), np.deg2rad(float(v.get("phase_deg") or 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if I > 0:
            out[ser.upper()] = (float(I * np.cos(phi)), float(I * np.sin(phi)))
    for c in columns:
        m = re.match(r"^(DEV\d+)_I_ser_A$", c)
        if m:
            out[m.group(1)] = c
    return out


def _read_raw(path: Path, columns=None) -> pd.DataFrame:
    if path.suffix.lower() in (".h5", ".hdf5"):
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            g = f["data"]
            names = [c for c in (columns or list(g.keys())) if c in g]
            return pd.DataFrame({c: g[c][:] for c in names})
    head = [c.strip() for c in _first_line(path).split(",")]
    use = [c for c in columns if c in head] if columns else None
    parts = [ch for ch in pd.read_csv(path, usecols=use, chunksize=CSV_CHUNK_ROWS, comment="#",
                                      dtype=np.float64, na_values=["nan", "NaN", ""])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use or head)


def column_names(path) -> list:
    """Columns of the file plus the computed current columns (``virtual_currents``)."""
    cols = _raw_column_names(path)
    extra = [f"{s}_d{VIRTUAL_DEMOD}_{ax}" for s in virtual_currents(path, columns=cols) for ax in ("x", "y")]
    return cols + extra


def _raw_column_names(path) -> list:
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            return list(f["data"].keys())
    return [c.strip() for c in _first_line(path).split(",")]


def devices(path, meta: dict | None = None) -> list:
    """Lock-ins with harmonic channels: list of dicts serial, role, label, voltage (demodulator
    indices), harmonics (n of each of them), slots ({position in the configuration: demodulator},
    the numbering of the program's R1..R3), assumed (no harmonic stored in the file, the position
    was taken), current (serial, demod; demod 99 = ``virtual_currents``). Lock-ins may have any
    number of demodulators: channels that are not in the file are left out, never filled with 0.
    Without a configuration: demodulators 0, 1, 2 = voltage, 3 = current."""
    meta = read_meta(path) if meta is None else meta
    cols = _raw_column_names(path)
    present = {}
    for c in cols:
        m = _DEMOD.match(c)
        if m:
            present.setdefault(m.group(1), set()).add(int(m.group(2)))
    virtual = virtual_currents(path, meta, cols)

    def channels(ser, slots):
        volt, harm, assumed = [], [], False
        for pos, k in slots.items():
            n = demod_harmonic(meta, ser, k, 0)
            if not n:
                n, assumed = pos, True
            if n <= 3 and n not in harm:
                volt.append(k)
                harm.append(n)
        return {"voltage": volt, "harmonics": harm, "slots": slots, "assumed": assumed}

    out = []
    cfg = (meta.get("config") or {}).get("lockins", {}).get("devices", [])
    configured = any(d.get("harmonics") for d in cfg)
    for d in cfg:
        ser = d.get("serial")
        h = d.get("harmonics") or {}
        single = "harmonics" not in d and d.get("n_demods") == 1
        if not d.get("enabled", True) or ser not in present or not (h or (single and configured)):
            continue
        src, k = ser, None
        if "current_demod" in h:
            k = int(h["current_demod"])
        elif h.get("current_from"):
            m = re.match(r"(DEV\d+)_d(\d+)", h["current_from"])
            if m:
                src, k = m.group(1), int(m.group(2))
        slots = {i + 1: int(v) for i, v in enumerate(h.get("voltage_demods", [0, 1, 2]))
                 if int(v) in present[ser] and (src, k) != (ser, int(v))}
        on_demod = k in present.get(src, ())
        if src in virtual and (isinstance(virtual[src], str) or not on_demod):
            cur = (src, VIRTUAL_DEMOD)      # like the program: series resistor before Curr In
        else:
            cur = (src, k) if on_demod else None
        ch = channels(ser, slots)
        if ch["voltage"]:
            out.append({"serial": ser, "role": h.get("role", ""), "label": d.get("label", ser),
                        "current": cur, **ch})
    if out:
        return out
    serials = sorted(present, key=lambda s: cols.index(f"{s}_d{min(present[s])}_x"))
    cur = next(((s, 3) for s in serials if 3 in present[s]), None)
    if cur is None:
        cur = next(((s, VIRTUAL_DEMOD) for s in serials if s in virtual), None)
    for s in serials:
        ch = channels(s, {k + 1: k for k in (0, 1, 2) if k in present[s]})
        if ch["voltage"]:
            out.append({"serial": s, "role": "", "label": s, "current": cur, **ch})
    return out


def rotate_to_current(df: pd.DataFrame, voltage_pairs: list, current_cols: list, harmonics: list) -> pd.DataFrame:
    """Rotate the complex lock-in voltages into the phase of the excitation current, so that
    ``x`` = in-phase part and R = x / |I| = Re(V/I) (the quadrature goes to ``y``). A harmonic
    n of the voltage turns with n times the phase of the current. ``voltage_pairs``: [(x_col, y_col)],
    ``harmonics``: n of each pair. Returns a copy; rows without current phase become NaN."""
    out = df.copy()
    phi = np.arctan2(df[current_cols[1]].to_numpy(float), df[current_cols[0]].to_numpy(float))
    for (cx, cy), n in zip(voltage_pairs, harmonics):
        if cx not in df.columns or cy not in df.columns:
            continue
        z = (df[cx].to_numpy(float) + 1j * df[cy].to_numpy(float)) * np.exp(-1j * n * phi)
        out[cx], out[cy] = z.real, z.imag
    return out


def demod_harmonic(meta: dict, serial: str, k: int, default: int) -> int:
    """Harmonic of demodulator k of a lock-in from the file's settings (else ``default``)."""
    try:
        v = int((meta.get("lockin_settings") or {})[serial][k]["harmonic"])
        return v if v >= 1 else default
    except Exception:
        return default


def quickscan(path) -> dict:
    """Quick overview of a lock-in program file for the load dialog (reads only a few columns).
    Returns {'devices': [{serial, label, role, geometry ('xx'/'xy'), frequency, demods: [{key,
    harmonic, tc, order}], current_key}], 'n_points', 'T', 'H_T', 'currents': [A, ...],
    'sequence'}. ``role`` comes from the lock-in configuration, otherwise from the wiring record
    ('xx' longitudinal = MR, 'xy' transverse = Hall)."""
    path = Path(path)
    meta = read_meta(path)
    devs = devices(path, meta)
    wiring = {m.get("device"): m.get("role", "") for m in (meta.get("wiring") or {}).get("measurements", [])
              if isinstance(m, dict)}
    sets = meta.get("lockin_settings") or {}
    out_dev, need = [], ["T_K", "H_T", "f_Hz", "phase"]
    cur_cols = None
    for d in devs:
        ser = d["serial"]
        role = d["role"] or wiring.get(ser, "")
        lst = sets.get(ser) or []
        demods = []
        for k in d["voltage"]:
            v = lst[k] if k < len(lst) and isinstance(lst[k], dict) else {}
            demods.append({"key": f"{ser}_d{k}", "harmonic": v.get("harmonic"), "tc": v.get("timeconstant"),
                           "order": v.get("order")})
            need += [f"{ser}_d{k}_x"]
        ck = f"{d['current'][0]}_d{d['current'][1]}" if d["current"] else ""
        if ck and cur_cols is None:
            cur_cols = [ck + "_x", ck + "_y"]
            need += cur_cols
        out_dev.append({"serial": ser, "label": d["label"], "role": role,
                        "geometry": "xy" if role == "xy" else "xx", "demods": demods, "current_key": ck})
    df = read_table(path, list(dict.fromkeys(need)))
    keep = _keep_rows(df)
    df = df[keep].reset_index(drop=True)

    def rng(c):
        if c not in df.columns or not len(df):
            return None
        a = df[c].to_numpy(float)
        a = a[np.isfinite(a)]
        return (float(a.min()), float(a.max())) if a.size else None
    cur = []
    if cur_cols and all(c in df.columns for c in cur_cols):
        for a, b in split_by_current(df, cur_cols):
            I = np.hypot(df[cur_cols[0]].to_numpy(float)[a:b], df[cur_cols[1]].to_numpy(float)[a:b])
            cur.append(float(np.nanmedian(I)))
    f = df["f_Hz"].to_numpy(float) if "f_Hz" in df.columns else np.array([])
    f = f[np.isfinite(f)]
    for d in out_dev:
        d["frequency"] = float(np.median(f)) if f.size else None
    smp = ((meta.get("wiring") or {}).get("samples") or [{}])[0] or {}
    dims = {k: float(smp[k]) for k in ("length_um", "width_um", "thickness_nm") if smp.get(k)}
    return {"dims": dims, "devices": out_dev, "n_points": int(len(df)), "T": rng("T_K"), "H_T": rng("H_T"),
            "currents": cur, "sequence": meta.get("sequence_name", ""), "mode": meta.get("mode", "")}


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
    return pd.read_csv(path, usecols=use, dtype=np.float64, comment="#", na_values=["nan", "NaN", ""])


def harmonics_frames(path, all_columns: list, log=print, steps: bool = False,
                     delay: bool = False) -> list:
    """One table per lock-in in the column layout of the LabVIEW harmonics files
    (``all_columns`` = harmonics.ALL_COLUMNS): time, T, field (Oe), angle, frequency,
    ReZ/ImZ 1st..3rd harmonic (V), Re I / Im I (A). ``delay``: correct the lock-in filter
    delay (continuous data only, see ``correct_delay``). Returns a list of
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
    full = df
    df = df[keep].reset_index(drop=True)
    if "phase" in df.columns and keep.size and not keep.all():
        log(f"  lock-in program file: {int((~keep).sum())} rows while idle/settling dropped")
    (time_c, temp_c, field_c, angle_c, freq_c) = all_columns[:5]
    info = filter_info(path) if delay and not is_steps else None
    out = []
    for d in devs:
        used = {}
        if info is not None:    # before dropping rows, so that the interpolation sees every row
            chans = {f"{d['serial']}_d{k}": [f"{d['serial']}_d{k}_x", f"{d['serial']}_d{k}_y"]
                     for k in d["voltage"]}
            if d["current"] and d["current"][1] != VIRTUAL_DEMOD:
                ck = f"{d['current'][0]}_d{d['current'][1]}"
                chans.setdefault(ck, [ck + "_x", ck + "_y"])
            fc, used = correct_delay(full, chans, info, log)
            df = fc[keep].reset_index(drop=True)
            if used:
                log(f"  {d['serial']}: filter delay corrected ({delay_text(used)}; from {info['source']})")
        t = df["time"] if "time" in df.columns else df.get("t_rel")
        nan = pd.Series(np.nan, index=df.index)
        f = pd.DataFrame({time_c: t if t is not None else nan, temp_c: df.get("T_K", nan),
                          field_c: df["H_T"] * OE_PER_T, angle_c: df.get("angle_deg", nan),
                          freq_c: df.get("f_Hz", nan)})
        for k, n in zip(d["voltage"], d["harmonics"]):
            i = n - 1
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
        if used:
            hdr["filter_delay"] = delay_text(used)
        log(f"  {d['serial']}: harmonic(s) {', '.join(f'{n}f' for n in sorted(d['harmonics']))}"
            + (" (not stored in the file, assumed from the demodulator order)" if d["assumed"] else ""))
        if not d["current"]:
            log(f"  WARNING: {d['serial']}: no excitation current in the file (no current demodulator, "
                f"series resistor or measure_current) - no resistance")
        elif d["current"][1] == VIRTUAL_DEMOD:
            how = "series resistor" if isinstance(virtual_currents(path, meta).get(d["current"][0]), str) \
                else "one measure_current value, assumed constant"
            log(f"  {d['serial']}: current from {how}")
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


def rt_channels(path, delay: bool = False, log=print) -> dict:
    """For the R(T) tab: temperature, field (Oe), time and the resistance (Ohm) /
    resistivity (Ohm m) columns that the program computed per lock-in and harmonic.
    ``delay``: correct the lock-in filter delay (see ``correct_delay``); R = V/I of the
    program is corrected for different voltage/current delays with |I| at both times."""
    path = Path(path)
    cols = column_names(path)
    rcols = [c for c in cols if re.match(r"^DEV\d+_(R|rho)\d+_x$", c)]
    if not rcols:   # older files: voltage of demodulator 0 only
        rcols = [c for c in cols if re.match(r"^DEV\d+_d0_x$", c)]
    meta = read_meta(path)
    # channel key of the voltage (and current) behind every column
    src = {}
    devs = {d["serial"]: d for d in devices(path, meta)} if delay else {}
    for c in rcols:
        m = re.match(r"^(DEV\d+)_(?:(R|rho)(\d+)|d(\d+))_x$", c)
        dv = devs.get(m.group(1))
        if m.group(4) is not None:
            src[c] = (f"{m.group(1)}_d{m.group(4)}", None)
        elif dv and int(m.group(3)) in dv["slots"]:
            cur = f"{dv['current'][0]}_d{dv['current'][1]}" if dv["current"] else None
            src[c] = (f"{m.group(1)}_d{dv['slots'][int(m.group(3))]}", cur)
    icols = sorted({k + ax for _, k in src.values() if k for ax in ("_x", "_y")})
    df = read_table(path, ["time", "T_K", "H_T", "phase"] + rcols + icols)
    keep = _keep_rows(df)
    used = {}
    if delay:
        info = filter_info(path)
        chans = {}
        for c, (kv, _) in src.items():
            chans.setdefault(kv, []).append(c)
        if not chans:
            log("  WARNING: channels of the R columns unknown, filter delay not corrected")
        else:
            df0 = df
            df, used = correct_delay(df0, chans, info, log)
            dl = info.get("delays") or {}
            if used and "time" in df0.columns:
                t = df0["time"].to_numpy(float)
                ref = next(iter(used.values()))
                for c, (kv, ki) in src.items():   # R = V/I: bring I to the time of V
                    if ki and kv in dl and ki in dl and abs(dl[ki] - dl[kv]) > 1e-9:
                        I = np.hypot(df0[ki + "_x"].to_numpy(float), df0[ki + "_y"].to_numpy(float))
                        df[c] = df[c] * (shift_in_time(t, I, dl[kv] - ref) / shift_in_time(t, I, dl[ki] - ref))
                        used.setdefault(ki, dl[ki])
                log(f"  filter delay corrected ({delay_text(used)}; from {info['source']})")
                if "T_K" in df.columns:     # ramp ends: no T at t - delay
                    keep &= np.isfinite(df["T_K"].to_numpy(float))
    df = df[keep].reset_index(drop=True)
    return {"df": df, "rcols": rcols, "meta": meta, "filter_delay": delay_text(used)}


# ------------------------------------------------------------------ R(T) with chosen demodulators
# Several lock-ins can sit in one file (e.g. one holds the virtual ground, both drive voltage at
# different frequencies, the current is measured on demodulators of the grounded lock-in). Per
# lock-in the user chooses the voltage and the current demodulator and the sample geometry.
MEASUREMENTS = ("MR", "Hall")
RHO_UOHM_CM = 1e8           # Ohm m -> µOhm cm


@dataclass
class RTSetup:
    """One lock-in -> one R(T) channel. ``voltage``/``current``: channel keys '<SERIAL>_d<k>'."""
    serial: str
    label: str = ""
    enabled: bool = True
    measurement: str = "MR"         # 'MR': rho_xx = R w t / L;  'Hall': rho_xy = R t
    voltage: str = ""
    current: str = ""
    thickness_nm: float = 0.0
    width_um: float = 0.0
    length_um: float = 0.0          # distance between the voltage contacts (MR only)

    def factor_ohm_m(self) -> float:
        """k with rho [Ohm m] = R [Ohm] * k; raises ValueError if dimensions are missing."""
        t = self.thickness_nm * 1e-9
        if t <= 0:
            raise ValueError("thickness must be > 0")
        if self.measurement == "Hall":      # transverse voltage: rho_xy = R_xy * t
            return t
        if self.width_um <= 0 or self.length_um <= 0:
            raise ValueError("width and contact distance must be > 0")
        return self.width_um * 1e-6 * t / (self.length_um * 1e-6)

    def title(self) -> str:
        return f"{self.label or self.serial} {self.measurement}"


def demod_keys(path, meta: dict | None = None) -> dict:
    """{serial: [channel keys '<SERIAL>_d<k>' that have x and y columns]} in file order."""
    cols = column_names(path)
    out = {}
    for c in cols:
        m = _DEMOD.match(c)
        if m and f"{m.group(1)}_d{m.group(2)}_y" in cols:
            out.setdefault(m.group(1), []).append(f"{m.group(1)}_d{int(m.group(2))}")
    return out


def demod_hint(meta: dict, key: str) -> str:
    """Scalar settings of a demodulator from the file ('lockin_settings'), e.g. 'timeconstant=0.03,
    order=4'; empty if the file has none."""
    if key.endswith(f"_d{VIRTUAL_DEMOD}"):
        return "current from series resistor / measure_current (no demodulator)"
    m = re.match(r"^(DEV\d+)_d(\d+)$", key)
    lst = ((meta.get("lockin_settings") or {}).get(m.group(1)) or (meta.get("lockin_settings") or {}).get(
        m.group(1).lower())) if m else None
    try:
        v = lst[int(m.group(2))]
    except Exception:
        return ""
    return ", ".join(f"{k}={val:.6g}" if isinstance(val, float) else f"{k}={val}"
                     for k, val in v.items() if isinstance(val, (int, float, str)) and not isinstance(val, bool))


def default_rt_setups(path) -> list:
    """One setup per lock-in: first voltage demodulator, current demodulator from the file's
    configuration; role 'xy' (transverse) -> Hall, otherwise MR. Dimensions 0 = unknown."""
    meta = read_meta(path)
    out = []
    for d in devices(path, meta):
        cur = f"{d['current'][0]}_d{d['current'][1]}" if d["current"] else ""
        out.append(RTSetup(serial=d["serial"], label=d["label"],
                           measurement="Hall" if d["role"] == "xy" else "MR",
                           voltage=f"{d['serial']}_d{d['voltage'][0]}", current=cur))
    return out


def resistance_ohm(vx, vy, ix, iy) -> np.ndarray:
    """In-phase resistance Re(V/I) with the complex lock-in values V = vx + i vy, I = ix + i iy
    (the phase of the current is taken out, so a phase offset does not matter)."""
    vx, vy, ix, iy = (np.asarray(a, float) for a in (vx, vy, ix, iy))
    den = ix * ix + iy * iy
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (vx * ix + vy * iy) / den, np.nan)


def rt_resistivity(path, setups: list, delay: bool = False, log=print) -> dict:
    """For the R(T) tab: R = Re(V/I) of the chosen demodulators per lock-in and, if the
    dimensions are given, rho in µOhm cm (MR: rho_xx = R w t / L, Hall: rho_xy = R t).
    Returns {'df' (T_K, H_T, time), 'channels': [(name, values, unit, kind)], 'meta',
    'filter_delay'}. ``delay``: filter-delay correction as in ``rt_channels`` – all selected
    voltage and current demodulators are brought to the same time."""
    path = Path(path)
    setups = [s for s in setups if s.enabled]
    if not setups:
        raise ValueError("No lock-in selected.")
    cols = set(column_names(path))
    cand = {}
    for s in setups:
        for k in (s.voltage, s.current):
            if not k or f"{k}_x" not in cols or f"{k}_y" not in cols:
                raise ValueError(f"{s.title()}: demodulator '{k or '?'}' is not in the file.")
            cand[k] = [k + "_x", k + "_y"]
    if any(s.voltage == s.current for s in setups):
        raise ValueError("Voltage and current must be different channels.")
    meta = read_meta(path)
    df = read_table(path, ["time", "T_K", "H_T", "phase"] + [c for v in cand.values() for c in v])
    keep = _keep_rows(df)
    used = {}
    if delay:
        info = filter_info(path)
        df, used = correct_delay(df, {k: v for k, v in cand.items() if not k.endswith(f"_d{VIRTUAL_DEMOD}")},
                                 info, log)
        if used:
            log(f"  filter delay corrected ({delay_text(used)}; from {info['source']})")
            if "T_K" in df.columns:
                keep &= np.isfinite(df["T_K"].to_numpy(float))
    df = df[keep].reset_index(drop=True)
    chans, used_t = [], {}         # used_t: thickness of each rho channel (nm)
    for s in setups:
        R = resistance_ohm(df[s.voltage + "_x"], df[s.voltage + "_y"], df[s.current + "_x"], df[s.current + "_y"])
        tag = f"{s.title()} ({s.voltage.split('_')[-1]}/{s.current.split('_')[-1]})"
        try:
            k = s.factor_ohm_m()
        except ValueError as e:
            log(f"  {s.title()}: {e} - showing R in Ohm instead of rho")
            chans.append((f"{tag} R [Ohm]", R, "Ohm", "R"))
            continue
        sym = "ρxy" if s.measurement == "Hall" else "ρxx"
        chans.append((f"{tag} {sym} [µΩcm]", R * k * RHO_UOHM_CM, "uOhm cm", "rho"))
        used_t[chans[-1][0]] = float(s.thickness_nm)
    return {"df": df, "channels": chans, "meta": meta, "filter_delay": delay_text(used), "thickness_nm": used_t}


# ------------------------------------------------------------------ lock-in filter delay
# The low-pass filter of a demodulator delays its signal by the group delay n·tau (filter
# order n, time constant tau). Lock-in values and the PPMS values T_K, H_T are already
# referred to the block centre by the program, so on a slow ramp (ramp time >> n·tau) the
# signal of channel k belongs to X(t - delay_k). Not covered: transfer latency device -> PC
# and the latency of the PPMS query (small, but not zero).
_CSV_FILTER = re.compile(r"^# (\w+_d\d+): (.*)$")


def _h5_for(path: Path):
    h5 = path if path.suffix.lower() in (".h5", ".hdf5") else path.with_suffix(".h5")
    if not h5.exists() and path.stem.endswith("_steps"):
        h5 = path.with_name(path.stem[:-6] + ".h5")
    return h5 if h5.exists() else None


def _delay_of(v) -> float | None:
    try:
        if v.get("delay_s") is not None:
            return float(v["delay_s"])
        return float(v["order"]) * float(v["tc_s"] if "tc_s" in v else v["timeconstant"])
    except Exception:
        return None


def filter_info(path) -> dict:
    """Filter delays per demodulator channel ('<SERIAL>_d<i>', the column prefix):
    {'delays': {key: s}, 'changed': {key: s at the end} (TC/order changed during the
    recording, only HDF5), 'block_s', 'source'}. Sources in this order: the '# key: ...'
    comment lines of the CSV, HDF5 attribute ``demod_filter``, fallback ``lockin_settings``
    (old files: delay = order * timeconstant)."""
    path = Path(path)
    out = {"delays": {}, "changed": {}, "block_s": None, "source": ""}
    if path.suffix.lower() == ".csv":
        with open(path, "r", encoding="latin-1", errors="ignore") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                line = line.rstrip()
                m = _CSV_FILTER.match(line)
                if m:
                    d = _delay_of(dict(re.findall(r"(\w+)=(\S+)", m.group(2))))
                    if d is not None:
                        out["delays"][m.group(1)] = d
                elif line.startswith("# block_s:"):
                    try:
                        out["block_s"] = float(line.split(":", 1)[1])
                    except ValueError:
                        pass
        if out["delays"]:
            out["source"] = "CSV header"
    h5 = _h5_for(path)
    if h5 is None:
        return out
    try:
        with _h5py().File(h5, "r") as f:
            a = f.attrs
            if not out["delays"]:
                for k, v in (_json_attr(a, "demod_filter") or {}).items():
                    d = _delay_of(v or {})
                    if d is not None:
                        out["delays"][k] = d
                if out["delays"]:
                    out["source"] = "demod_filter"
            for k, v in (_json_attr(a, "demod_filter_end") or {}).items():
                out["changed"][k] = _delay_of(v or {})
            if out["block_s"] is None and "block_s" in a:
                out["block_s"] = float(a["block_s"])
            if not out["delays"]:
                for ser, lst in (_json_attr(a, "lockin_settings") or {}).items():
                    for i, v in enumerate(lst or []):
                        d = _delay_of(v or {})
                        if d is not None:
                            out["delays"][f"{ser.upper()}_d{i}"] = d
                if out["delays"]:
                    out["source"] = "lockin_settings (old file: order x timeconstant)"
    except Exception:
        pass
    return out


def _runs(t: np.ndarray) -> list:
    """Index ranges in which the time stamps increase strictly (a restart splits)."""
    cuts = np.flatnonzero(~(np.diff(t) > 0)) + 1
    b = [0] + list(cuts) + [len(t)]
    return list(zip(b[:-1], b[1:]))


def shift_in_time(t: np.ndarray, y: np.ndarray, dt: float, runs=None) -> np.ndarray:
    """y at the times t + dt (linear interpolation over t, NaN outside the measured range)."""
    y = np.asarray(y, float)
    out = np.full(y.shape, np.nan)
    for a, b in runs or _runs(t):
        tt, yy = t[a:b], y[a:b]
        ok = np.isfinite(yy) & np.isfinite(tt)
        if ok.sum() < 2:
            continue
        tgt = tt + dt
        ins = (tgt >= tt[ok][0]) & (tgt <= tt[ok][-1])
        seg = out[a:b]
        seg[ins] = np.interp(tgt[ins], tt[ok], yy[ok])
    return out


def correct_delay(df: pd.DataFrame, channels: dict, info: dict, log=print, ramp=("T_K", "H_T")):
    """Filter-delay correction of one set of lock-in channels that share the x axis.
    ``channels``: {'<SERIAL>_d<i>': [columns of this channel]}. The first channel is the
    reference: the ramp quantities become X(t - delay_ref); every other channel k is brought
    to the same time by interpolating its signal to t + (delay_k - delay_ref). With equal
    filters this is X_corr,k(t) = X(t - delay_k) for all k. Derived quantities (V/I) are
    then computed from signals at the same time. Returns (corrected copy, {key: delay})."""
    tcol = "time" if "time" in df.columns else "t_rel"
    delays = info.get("delays") or {}
    used = {k: delays[k] for k in channels if k in delays}
    missing = [k for k in channels if k not in delays]
    if not used or tcol not in df.columns:
        log("  WARNING: no lock-in filter settings in the file, filter delay not corrected")
        return df, {}
    if missing:
        log(f"  WARNING: no filter settings for {', '.join(missing)} – these are not shifted")
    for k in channels:
        if k in (info.get("changed") or {}):
            log(f"  WARNING: {k}: time constant/order changed during the recording "
                f"(start {delays.get(k, float('nan')):.3g} s, end {info['changed'][k]:.3g} s) – "
                f"delay correction ambiguous, start value used")
    ref = next(k for k in channels if k in used)
    d_ref = used[ref]
    t = df[tcol].to_numpy(float)
    runs = _runs(t)
    out = df.copy()
    for c in ramp:
        if c in out.columns:
            out[c] = shift_in_time(t, df[c].to_numpy(float), -d_ref, runs)
    for k, cols in channels.items():
        dk = used.get(k, d_ref) - d_ref
        if abs(dk) > 1e-9:
            for c in cols:
                if c in out.columns:
                    out[c] = shift_in_time(t, df[c].to_numpy(float), dk, runs)
    return out, used


def delay_text(used: dict) -> str:
    """'DEV30985_d0 0.3 s, _d1 0.3 s ...' compact for titles and export headers."""
    return ", ".join(f"{k} {v:.3g} s" for k, v in used.items())
