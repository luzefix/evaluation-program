"""Reader for the in-situ ellipsometer / MAD log files.

Format (tab separated, decimal comma, usually UTF-16 with BOM; the header line may be repeated
at the top of the file)::

    Time[s]  Intensity[V]  R_f  Theta_f  f_SEN  f_factor  R_2f  Theta_2f  2f_SEN  2f_factor
    Heater Current [A]  Pyrometer Temperature [°C]  Syringe1..4  Status

``R_f`` / ``R_2f`` are the lock-in amplitudes at the modulation frequency f and 2f (already
scaled with the sensitivity, ``*_SEN`` / ``*_factor`` are the lock-in settings), ``Theta_*`` the
lock-in phases in degrees.

PyraMAD can write comment lines (``# ...``: sample, precursors, recipe) before every column line; they
are skipped here and read by :mod:`evalprog.core.ellipsometry.header`.

Also read: processed exports (``time (s)  R_1f (V) ...``, with or without the column line) and the
output of the EllipsometryConverter (``Time [s]  Intensity [a.u.]  Delta [deg] ...``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {
    "Time[s]": "t", "Intensity[V]": "I", "R_f": "R_f", "Theta_f": "theta_f", "f_SEN": "sen_f",
    "f_factor": "fac_f", "R_2f": "R_2f", "Theta_2f": "theta_2f", "2f_SEN": "sen_2f",
    "2f_factor": "fac_2f", "Heater Current [A]": "heater_A",
    "Pyrometer Temperature [°C]": "T_pyro", "Syringe1": "syringe1", "Syringe2": "syringe2",
    "Syringe3": "syringe3", "Syringe4": "syringe4", "Status": "status",
}
# below this the pyrometer reads its lower range limit, not a temperature
PYRO_FLOOR = 99.0
# EllipsometryConverter ("...ConvWithoutDeposition.txt"): Intf = CONV_F * R_f / I, Int2f = CONV_2F * R_2f / I.
# Found by comparison with the original logs, the same in all pairs checked.
CONV_F, CONV_2F = 0.961196, 1.16014653
# export without a column line: only numbers with decimal comma, tab separated
NO_HEADER = re.compile(r"\s*-?\d+,\d+(?:\t-?\d+,\d+){4,5}\s*\n")


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-16", "utf-8-sig", "latin-1"):
        try:
            txt = raw.decode(enc)
        except UnicodeError:
            continue
        if "Time[s]" in txt[:400] or txt[:400].lower().lstrip("\ufeff").startswith(("time (s)", "time [s]")):
            return txt
        if NO_HEADER.match(txt.lstrip("\ufeff")):
            return txt
        if txt.lstrip("\ufeff").startswith("#") and "\nTime[s]" in txt:      # long comment header
            return txt
    raise ValueError(f"{path.name}: not an ellipsometer log (no 'Time[s]' / 'time (s)' header)")


def _load_processed(lines: list[str], path: Path) -> "EllipsometryLog":
    """Processed export: ``time (s), R_1f (V), R_2f (V), V_DC, Delta (°), Phi (°)`` (decimal comma).

    No lock-in phases, heater or status are stored; they are filled with 0 / NaN / "" so the
    rest of the program (x_f = R_f / I, ...) keeps working. ``Delta``/``Phi`` are kept as columns.
    """
    cols = [c.strip() for c in lines[0].split("\t")]
    rows = [(l.split("\t") + [""] * len(cols))[:len(cols)] for l in lines[1:]]
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
    ren = {}
    for c in df.columns:
        k = c.lower().replace(" ", "")
        ren[c] = ("t" if k.startswith("time") else "R_f" if k.startswith("r_1f") else
                  "R_2f" if k.startswith("r_2f") else "I" if k.startswith("v_dc") else
                  "delta_deg" if k.startswith("delta") else "phi_deg" if k.startswith("phi") else c)
    df = df.rename(columns=ren).dropna(subset=["t"]).reset_index(drop=True)
    df["theta_f"] = 0.0
    df["theta_2f"] = 0.0
    df["heater_A"] = np.nan
    df["T_pyro"] = np.nan
    df["T"] = np.nan
    df["status"] = ""
    df = add_derived(df)
    meta = {"n_header_lines": 1, "format": "processed",
            "dt_median_s": float(np.median(np.diff(df["t"]))) if len(df) > 1 else np.nan}
    return EllipsometryLog(path, df, meta)


def _load_converted(lines: list[str], path: Path) -> "EllipsometryLog":
    """Output of the EllipsometryConverter: the lock-in amplitudes are recovered from Intf / Int2f.
    Its own Delta / Psi (other conventions than here) are kept as ``delta_conv`` / ``psi_conv``."""
    def key(c):
        k = c.lower().replace(" ", "")
        for start, name in (("time", "t"), ("intensity", "I"), ("delta", "delta_conv"), ("psi", "psi_conv"),
                            ("phase_f", "theta_f"), ("phase_2f", "theta_2f"), ("intf", "Intf"), ("int2f", "Int2f"),
                            ("current", "heater_A"), ("pyrometer", "T_pyro"), ("syringe", k[:8])):
            if k.startswith(start):
                return name
        return c.strip()
    cols = [key(c) for c in lines[0].split("\t")]
    missing = {"t", "I", "theta_f", "theta_2f", "Intf", "Int2f"} - set(cols)
    if missing:
        raise ValueError(f"{path.name}: columns missing in the converted file: {', '.join(sorted(missing))}")
    rows = [(l.split("\t") + [""] * len(cols))[:len(cols)] for l in lines[1:]]
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
    df = df.dropna(subset=["t"]).reset_index(drop=True)
    df["R_f"] = df["Intf"] * df["I"] / CONV_F
    df["R_2f"] = df["Int2f"] * df["I"] / CONV_2F
    for c in ("heater_A", "T_pyro"):
        if c not in df:
            df[c] = np.nan
    df["T"] = df["T_pyro"].where(df["T_pyro"] > PYRO_FLOOR)
    df["status"] = ""
    meta = {"n_header_lines": 1, "format": "converted",
            "dt_median_s": float(np.median(np.diff(df["t"]))) if len(df) > 1 else np.nan}
    return EllipsometryLog(path, add_derived(df), meta)


def _add_header(lines: list[str], path: Path) -> list[str]:
    """Export without column line: time, two unidentified columns, R_1f, R_2f, V_DC (identified by
    comparison with the original log). Without the last one nothing can be normalised."""
    if len(lines[0].split("\t")) < 6:
        raise ValueError(f"{path.name}: export without column names and without the DC intensity (V_DC); "
                         "open the original log of this growth instead")
    keep = [0, 3, 4, 5]
    out = ["\t".join(p[i] for i in keep) for p in (l.split("\t") for l in lines) if len(p) >= 6]
    return ["time (s)\tR_1f (V)\tR_2f (V)\tV_DC"] + out


@dataclass
class EllipsometryLog:
    path: Path
    df: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem

    def segments(self):
        """Contiguous runs of equal ``status``: list of (status, i0, i1) with i1 exclusive."""
        s = self.df["status"].fillna("").to_numpy()
        if len(s) == 0:
            return []
        cuts = np.flatnonzero(s[1:] != s[:-1]) + 1
        b = np.r_[0, cuts, len(s)]
        return [(s[i], int(i), int(j)) for i, j in zip(b[:-1], b[1:])]


def load_log(path) -> EllipsometryLog:
    path = Path(path)
    lines = [l for l in _read_text(path).replace("\r", "").split("\n") if l.strip()]
    if lines and lines[0].lstrip("\ufeff").lower().startswith("time (s)"):
        return _load_processed([lines[0].lstrip("\ufeff")] + lines[1:], path)
    if lines and lines[0].lstrip("\ufeff").lower().startswith("time [s]"):
        return _load_converted([lines[0].lstrip("\ufeff")] + lines[1:], path)
    if lines and not any(l.startswith("Time[s]") for l in lines):
        return _load_processed(_add_header([lines[0].lstrip("\ufeff")] + lines[1:], path), path)
    header = next(i for i, l in enumerate(lines) if l.startswith("Time[s]"))
    cols = [c.strip() for c in lines[header].split("\t")]
    rows = [l.split("\t") for l in lines[header + 1:] if not l.startswith(("Time[s]", "#"))]
    n = len(cols)
    rows = [(r + [""] * n)[:n] for r in rows]
    df = pd.DataFrame(rows, columns=cols).rename(columns=RENAME)
    for c in df.columns:
        if c != "status":
            df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
    df["status"] = df["status"].fillna("").str.strip()
    df = df.dropna(subset=["t"]).reset_index(drop=True)
    df["T"] = df["T_pyro"].where(df["T_pyro"] > PYRO_FLOOR)
    df = add_derived(df)
    meta = {"n_header_lines": sum(1 for l in lines[:header + 10] if l.startswith("Time[s]")),
            "dt_median_s": float(np.median(np.diff(df["t"]))) if len(df) > 1 else np.nan}
    return EllipsometryLog(path, df, meta)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Normalised, phase-resolved lock-in signals.

    ``x_f = R_f cosθ_f / I`` is the in-phase component (sign-resolved, the raw phase jumps by
    180° when the signal changes sign), ``y_f = R_f sinθ_f / I`` the quadrature component.
    Same for 2f. No optical model is assumed here.
    """
    I = df["I"].replace(0, np.nan)
    for k in ("f", "2f"):
        R, th = df[f"R_{k}"], np.deg2rad(df[f"theta_{k}"])
        df[f"r_{k}"] = R / I
        df[f"x_{k}"] = R * np.cos(th) / I
        df[f"y_{k}"] = R * np.sin(th) / I
    return df
