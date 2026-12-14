"""Reader for Quantum Design PPMS heat-capacity ``.dat`` files (MultiVu, relaxation method).

Assumed layout (same container as the MPMS files)::

    [Header]
    ; comment lines
    INFO,<value>,<KEY>            e.g. INFO,12.3,SAMPLE_MASS
    [Data]
    Time Stamp (sec),Temperature (K),Magnetic Field (Oe),Sample Temp (Kelvin),
    Samp HC (µJ/K),Samp HC Err (µJ/K),Addenda HC (µJ/K),Total HC (µJ/K),Total HC Err (µJ/K),...
    <rows>

* All heat-capacity columns are converted to J/K (the prefix of the unit in the column name is
  read: ``µJ/K``, ``mJ/K``, ``nJ/K``, ``J/K``); ``unit_override`` forces a unit for all of them.
* ``Samp HC`` is the sample heat capacity with the addenda already subtracted by MultiVu,
  ``Total HC`` is sample + addenda. Whichever is missing is derived from the other two.
* The temperature is the mean sample temperature (``Sample Temp``) of the measurement point,
  the puck temperature (``Temperature (K)``) is used when it is missing.
* Plain text tables (``.csv`` / ``.txt``, no [Data] line) are accepted when a header line with a
  temperature and a heat-capacity column can be found; otherwise the first two numeric columns
  are used (T in K, C in the unit given by ``unit_override``, default µJ/K).
"""

from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from evalprog.core.mpms.io import parse_header

OE_PER_T = 1.0e4
UNIT_FACTORS = {"J/K": 1.0, "mJ/K": 1e-3, "µJ/K": 1e-6, "nJ/K": 1e-9}

# role -> regex patterns (lower case column name), tried in order
COLUMN_PATTERNS = {
    "time": [r"^time stamp", r"^time\b"],
    "T_puck": [r"^temperature\b"],
    "T_sample": [r"^sample temp\b(?!.*rise)", r"^average temp"],
    "field": [r"^magnetic field", r"^field"],
    "C_sample": [r"^samp hc\b(?!.*err)", r"^sample hc\b(?!.*err)"],
    "C_sample_err": [r"^samp hc err", r"^sample hc err"],
    "C_addenda": [r"^addenda hc\b(?!.*err)"],
    "C_total": [r"^total hc\b(?!.*err)"],
    "C_total_err": [r"^total hc err"],
}


@dataclass
class SampleInfo:
    material: str = ""
    comment: str = ""
    mass_mg: float | None = None
    molecular_weight: float | None = None


@dataclass
class HCData:
    path: Path
    T: np.ndarray                         # K
    B_T: np.ndarray                       # field in tesla (zeros if the file has none)
    C_total: np.ndarray | None            # J/K, sample + addenda (None if not available)
    C_sample: np.ndarray | None           # J/K, sample with the file's own addenda subtracted
    C_addenda: np.ndarray | None          # J/K, addenda used by MultiVu
    C_total_err: np.ndarray | None = None
    C_sample_err: np.ndarray | None = None
    table: pd.DataFrame | None = None     # all numeric columns of the file (unchanged units)
    meta: dict = field(default_factory=dict)
    sample: SampleInfo = field(default_factory=SampleInfo)
    unit: str = "µJ/K"                    # unit written in the file (for information)
    columns: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.T)

    @property
    def has_field(self) -> bool:
        return bool(np.any(np.abs(self.B_T) > 0))

    def best_C(self) -> np.ndarray:
        """Sample heat capacity as stored (sample column, else total)."""
        return self.C_sample if self.C_sample is not None else self.C_total

    def best_err(self) -> np.ndarray | None:
        return self.C_sample_err if self.C_sample is not None else self.C_total_err


def _find(names, role):
    for pat in COLUMN_PATTERNS[role]:
        for c in names:
            if re.search(pat, c.strip().lower()):
                return c
    return None


def unit_factor(colname: str) -> tuple[float, str]:
    """Factor to J/K and the unit text of a column like ``Samp HC (µJ/K)``."""
    m = re.search(r"\(\s*([^()/]*?)\s*J\s*/\s*K\s*\)", colname)
    if not m:
        return 1e-6, "µJ/K"          # PPMS default
    p = m.group(1)
    if p == "":
        return 1.0, "J/K"
    if any(ch in p for ch in "µμu"):
        return 1e-6, "µJ/K"
    if p.lower() == "m":
        return 1e-3, "mJ/K"
    if p.lower() == "n":
        return 1e-9, "nJ/K"
    return 1e-6, "µJ/K"


def _decode(path: Path) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("Âµ", "µ")


def _sample_info(info: dict) -> SampleInfo:
    def f(*keys):
        for k in keys:
            v = info.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        return None

    mass = f("SAMPLE_MASS", "SAMPLEMASS", "MASS")
    return SampleInfo(material=str(info.get("SAMPLE_MATERIAL", "") or ""),
                      comment=str(info.get("SAMPLE_COMMENT", "") or ""),
                      mass_mg=mass, molecular_weight=f("SAMPLE_MOLECULAR_WEIGHT", "MOLECULAR_WEIGHT"))


def _numeric_frame(names, rows) -> pd.DataFrame:
    n = len(names)
    raw = pd.DataFrame([(r + [""] * n)[:n] for r in rows], columns=names)
    df = pd.DataFrame(index=raw.index)
    for c in names:
        v = pd.to_numeric(raw[c].astype(str).str.strip(), errors="coerce")
        if v.notna().any():
            df[c] = v
    return df


def _table_from_text(lines, unit_override):
    """Plain table without [Data]: header line = first line that has non-numeric fields and
    at least two fields."""
    sep = "\t" if any("\t" in l for l in lines[:20]) else (";" if any(";" in l for l in lines[:20]) else ",")
    start = 0
    for k, l in enumerate(lines):
        parts = [p.strip() for p in l.split(sep)]
        if len(parts) >= 2 and not all(re.fullmatch(r"[-+0-9.eE]*", p) for p in parts):
            start = k
            break
    names = [c.strip() for c in lines[start].split(sep)]
    rows = [l.split(sep) for l in lines[start + 1:] if l.strip() and not l.lstrip().startswith("#")]
    return names, rows


def read_hc_dat(path, unit_override: str | None = None) -> HCData:
    """Read a heat-capacity file. ``unit_override``: one of :data:`UNIT_FACTORS` to force the unit
    of all heat-capacity columns."""
    path = Path(path)
    text = _decode(path)
    lines = text.splitlines()
    meta = {"info": {}}
    idx = next((k for k, l in enumerate(lines) if l.strip().lower().startswith("[data]")), None)
    if idx is not None:
        meta = parse_header(lines[:idx])
        if idx + 1 >= len(lines):
            raise ValueError("File has no column header after [Data]")
        names = [c.strip() for c in lines[idx + 1].split(",")]
        rows = [l.split(",") for l in lines[idx + 2:] if l.strip()]
    else:
        names, rows = _table_from_text(lines, unit_override)
    df = _numeric_frame(names, rows)
    if df.empty:
        raise ValueError("No numeric data found")
    cols = {role: _find(list(df.columns), role) for role in COLUMN_PATTERNS}
    # --- plain table fallback: look for generic names, else first two numeric columns
    if cols["T_sample"] is None and cols["T_puck"] is None:
        cols["T_puck"] = next((c for c in df.columns if re.match(r"^(t|temp\w*|temperature)\b", c.strip().lower())),
                              df.columns[0])
    if cols["C_sample"] is None and cols["C_total"] is None:
        cand = next((c for c in df.columns if c != (cols["T_sample"] or cols["T_puck"])
                     and re.match(r"^(c|cp|hc|heat|c_p)\b", c.strip().lower())), None)
        if cand is None:
            others = [c for c in df.columns if c != (cols["T_sample"] or cols["T_puck"])]
            if not others:
                raise ValueError("No heat-capacity column found")
            cand = others[0]
        cols["C_sample"] = cand
    # --- units
    first = cols["C_sample"] or cols["C_total"]
    fac_file, unit = unit_factor(first)
    if unit_override:
        fac_file, unit = UNIT_FACTORS[unit_override], unit_override

    def get(role, scale=True):
        c = cols.get(role)
        if c is None or c not in df:
            return None
        v = df[c].to_numpy(float)
        return v * (unit_factor(c)[0] if not unit_override else fac_file) if scale else v

    tcol = cols["T_sample"] or cols["T_puck"]
    T = df[tcol].to_numpy(float)
    if cols["T_sample"] is not None and cols["T_puck"] is not None:
        # sample temperature can be missing in single rows: fall back to the puck temperature
        Tp = df[cols["T_puck"]].to_numpy(float)
        T = np.where(np.isfinite(T), T, Tp)
    B = get("field", scale=False)
    B_T = np.zeros(len(T)) if B is None else np.nan_to_num(B / OE_PER_T)
    Cs, Ca, Ct = get("C_sample"), get("C_addenda"), get("C_total")
    Cse, Cte = get("C_sample_err"), get("C_total_err")
    if Ct is None and Cs is not None and Ca is not None:
        Ct = Cs + Ca
    if Cs is None and Ct is not None and Ca is not None:
        Cs = Ct - Ca
    ok = np.isfinite(T) & np.isfinite(Cs if Cs is not None else Ct)
    if not ok.any():
        raise ValueError("No valid (T, C) rows")

    def sel(a):
        return None if a is None else a[ok]

    return HCData(path=path, T=T[ok], B_T=B_T[ok], C_total=sel(Ct), C_sample=sel(Cs), C_addenda=sel(Ca),
                  C_total_err=sel(Cte), C_sample_err=sel(Cse), table=df[ok].reset_index(drop=True), meta=meta,
                  sample=_sample_info(meta.get("info", {})), unit=unit, columns=cols)


def split_by_field(B_T: np.ndarray, tol_T: float = 0.002, rel: float = 0.01) -> list:
    """Group points by magnetic field. Returns a list of ``(B_mean_T, index_array)`` sorted by field;
    points belong to the same group when their fields differ by less than ``tol_T`` or ``rel·|B|``."""
    B = np.asarray(B_T, float)
    order = np.argsort(B, kind="stable")
    groups, cur = [], [order[0]] if len(B) else []
    for i in order[1:]:
        ref = np.mean(B[cur])
        if abs(B[i] - ref) <= max(tol_T, rel * abs(ref)):
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    if cur:
        groups.append(cur)
    return [(float(np.mean(B[g])), np.array(sorted(g))) for g in groups]
