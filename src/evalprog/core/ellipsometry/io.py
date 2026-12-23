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
"""

from __future__ import annotations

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


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-16", "utf-8-sig", "latin-1"):
        try:
            txt = raw.decode(enc)
        except UnicodeError:
            continue
        if "Time[s]" in txt[:400] or txt[:400].lower().lstrip("\ufeff").startswith("time (s)"):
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
