"""Reader for Quantum Design MPMS3 ``.dat`` files (MultiVu, VSM and DC scan).

File layout::

    [Header]
    ; comment lines
    TITLE,...
    BYAPP,MPMS3,1.0.x
    INFO,<value>,<KEY>          e.g. INFO,1.23,SAMPLE_MASS
    DATATYPE,COMMENT,1
    FILEOPENTIME,...
    [Data]
    Comment,Time Stamp (sec),Temperature (K),Magnetic Field (Oe),Moment (emu),...
    <rows>

* Columns without any numeric value are dropped (MPMS3 files carry many unused
  columns); the ``Comment`` column is kept as text.
* ``INFO`` lines are stored as ``meta["info"][KEY] = value`` (strings; numbers
  converted where possible). Common keys are mapped to :class:`SampleInfo`.
  The units of the header values are those MultiVu wrote (mass in mg, volume in
  cm³ for MPMS3 by default); the GUI only uses them as a pre-fill.
* Raw-data files (``*.rw.dat``, VSM/DC scan voltage traces) are recognised and
  refused with :class:`RawFileError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class RawFileError(ValueError):
    """The file is an MPMS3 raw-data file (``.rw.dat``), not a measurement file."""


# role -> regex patterns tried in order (case-insensitive) on the column names
COLUMN_PATTERNS = {
    "time": [r"^time stamp", r"^time\b"],
    "temperature": [r"^temperature \(k\)", r"^temperature", r"^average temp"],
    "field": [r"^magnetic field \(oe\)", r"^magnetic field", r"^field"],
    "moment": [r"^moment \(emu\)", r"^dc moment free ctr", r"^dc moment fixed ctr", r"^dc moment",
               r"^moment", r"^long moment"],
    "moment_err": [r"^m\. std\. err", r"^dc moment err free ctr", r"^dc moment err fixed ctr",
                   r"moment err", r"std\. err"],
    "comment": [r"^comment"],
    # AC susceptibility option (see core/mpms/ac.py)
    "freq": [r"^(ac )?frequency", r"^freq"],
    "ac_amp": [r"^(ac )?(drive )?amplitude", r"^ac drive", r"^drive"],
    "m_real": [r"^m'(?!')", r"^ac moment'(?!')", r"^moment'(?!')"],
    "m_imag": [r"^m''", r"^ac moment''", r"^moment''"],
    "m_real_err": [r"^m' std", r"^m'(?!').*err"],
    "m_imag_err": [r"^m'' std", r"^m''.*err"],
    "chi_real": [r"^(chi|χ)'(?!')"],
    "chi_imag": [r"^(chi|χ)''"],
    "phase": [r"^phase"],
}

# all known moment columns (VSM and DC scan), in order of preference
MOMENT_COLUMNS = ["Moment (emu)", "DC Moment Free Ctr (emu)", "DC Moment Fixed Ctr (emu)"]
# error column belonging to each moment column
MOMENT_ERR_COLUMNS = {"Moment (emu)": ["M. Std. Err. (emu)"],
                      "DC Moment Free Ctr (emu)": ["DC Moment Err Free Ctr (emu)"],
                      "DC Moment Fixed Ctr (emu)": ["DC Moment Err Fixed Ctr (emu)"]}

_RAW_HINTS = ("raw voltage", "fixed c fitted", "free c fitted", "processed voltage", "scan time")


@dataclass
class SampleInfo:
    """Sample description from the header (values as written by MultiVu, may be empty)."""

    material: str = ""
    comment: str = ""
    mass_mg: float | None = None
    volume_cm3: float | None = None
    molecular_weight: float | None = None
    size: str = ""
    shape: str = ""
    holder: str = ""
    holder_detail: str = ""
    offset_mm: float | None = None


@dataclass
class MPMSData:
    path: Path
    table: pd.DataFrame                    # numeric columns (+ 'Comment' as text), empty columns dropped
    columns: dict                          # role -> column name (or None), see COLUMN_PATTERNS
    meta: dict = field(default_factory=dict)
    sample: SampleInfo = field(default_factory=SampleInfo)
    app: str = ""                          # e.g. 'MPMS3'
    option: str = ""                       # 'VSM', 'DC scan' or '' (unknown)

    # convenience accessors (NaN-filled arrays of len(table) or None)
    def col(self, role) -> np.ndarray | None:
        c = self.columns.get(role)
        if c is None or c not in self.table:
            return None
        return self.table[c].to_numpy(float)

    @property
    def temperature(self):
        return self.col("temperature")

    @property
    def field_oe(self):
        return self.col("field")

    @property
    def moment_emu(self):
        return self.col("moment")

    @property
    def time(self):
        return self.col("time")

    @property
    def numeric_columns(self) -> list[str]:
        return [c for c in self.table.columns if c != self.columns.get("comment")]

    @property
    def moment_columns(self) -> list[str]:
        """All columns holding a magnetic moment in emu (for the y selector)."""
        return [c for c in self.numeric_columns
                if "moment" in c.lower() and "emu" in c.lower() and "err" not in c.lower()]

    def error_column_for(self, moment_col: str) -> str | None:
        for c in MOMENT_ERR_COLUMNS.get(moment_col, []):
            if c in self.table:
                return c
        if moment_col == self.columns.get("moment"):
            return self.columns.get("moment_err")
        return None

    def comments(self) -> np.ndarray:
        c = self.columns.get("comment")
        if c is None or c not in self.table:
            return np.full(len(self.table), "", dtype=object)
        return self.table[c].fillna("").astype(str).to_numpy(object)


def find_column(names, role) -> str | None:
    for pat in COLUMN_PATTERNS[role]:
        for c in names:
            if re.search(pat, c.strip().lower()):
                return c
    return None


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_header(lines) -> dict:
    """Header lines (between [Header] and [Data]) -> dict with 'info', 'byapp', 'title',
    'datatype', 'fileopentime', 'comments' and 'raw'."""
    meta = {"info": {}, "byapp": "", "title": "", "datatype": {}, "fileopentime": "", "comments": [],
            "raw": "\n".join(lines)}
    for line in lines:
        s = line.strip()
        if not s or s.startswith("[Header]"):
            continue
        if s.startswith(";"):
            meta["comments"].append(s[1:].strip())
            continue
        parts = [p.strip() for p in s.split(",")]
        tag = parts[0].upper()
        if tag == "INFO" and len(parts) >= 3:
            key = parts[-1]
            val = ",".join(parts[1:-1]).strip()
            v = _num(val)
            meta["info"][key] = v if v is not None else val
        elif tag == "INFO" and len(parts) == 2:
            meta["info"][parts[1]] = ""
        elif tag == "BYAPP":
            meta["byapp"] = ",".join(parts[1:])
        elif tag == "TITLE":
            meta["title"] = ",".join(parts[1:])
        elif tag == "DATATYPE" and len(parts) >= 3:
            meta["datatype"][parts[1]] = parts[2]
        elif tag == "FILEOPENTIME":
            meta["fileopentime"] = ",".join(parts[1:])
        else:
            meta.setdefault("other", []).append(s)
    return meta


def _sample_info(info: dict) -> SampleInfo:
    def f(*keys):
        for k in keys:
            v = info.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        return None

    def t(*keys):
        for k in keys:
            v = info.get(k)
            if v not in (None, ""):
                return str(v)
        return ""

    return SampleInfo(material=t("SAMPLE_MATERIAL"), comment=t("SAMPLE_COMMENT"),
                      mass_mg=f("SAMPLE_MASS"), volume_cm3=f("SAMPLE_VOLUME"),
                      molecular_weight=f("SAMPLE_MOLECULAR_WEIGHT"), size=t("SAMPLE_SIZE"),
                      shape=t("SAMPLE_SHAPE"), holder=t("SAMPLE_HOLDER"),
                      holder_detail=t("SAMPLE_HOLDER_DETAIL"), offset_mm=f("SAMPLE_OFFSET"))


def is_raw_file(path, names=None) -> bool:
    p = str(path).lower()
    if p.endswith(".rw.dat"):
        return True
    if names is not None:
        low = " ".join(n.lower() for n in names)
        return any(h in low for h in _RAW_HINTS) and "moment (emu)" not in low
    return False


def read_mpms_dat(path) -> MPMSData:
    path = Path(path)
    if is_raw_file(path):
        raise RawFileError(f"{path.name} is an MPMS3 raw-data file (.rw.dat). "
                           "Load the corresponding .dat file instead.")
    lines = path.read_text(encoding="latin-1").splitlines()
    try:
        i = next(k for k, l in enumerate(lines) if l.strip().startswith("[Data]"))
    except StopIteration:
        raise ValueError("No [Data] section: not a Quantum Design MultiVu file") from None
    if i + 1 >= len(lines):
        raise ValueError("File has no column header after [Data]")
    meta = parse_header(lines[:i])
    names = [c.strip() for c in lines[i + 1].split(",")]
    if is_raw_file(path, names):
        raise RawFileError(f"{path.name} looks like an MPMS3 raw-data file (voltage traces). "
                           "Load the measurement .dat file instead.")
    n = len(names)
    # Comment fields may contain commas only if quoted; MultiVu does not quote, so cut to n fields
    rows = [(l.split(",") + [""] * n)[:n] for l in lines[i + 2:] if l.strip()]
    raw = pd.DataFrame(rows, columns=names)
    ccol = find_column(names, "comment")
    df = pd.DataFrame(index=raw.index)
    for c in names:
        if c == ccol:
            df[c] = raw[c].str.strip()
            continue
        v = pd.to_numeric(raw[c].str.strip(), errors="coerce")
        if v.notna().any():
            df[c] = v
    if ccol is not None and not df[ccol].astype(bool).any():
        df = df.drop(columns=ccol)
        ccol = None
    cols = {role: find_column([c for c in df.columns], role) for role in COLUMN_PATTERNS}
    cols["comment"] = ccol
    # prefer a moment column that actually has data (VSM file: 'Moment (emu)', DC scan: free/fixed ctr)
    for c in MOMENT_COLUMNS:
        if c in df:
            cols["moment"] = c
            break
    if cols["moment"] is None and cols.get("m_real"):
        cols["moment"] = cols["m_real"]                # AC file without DC moment: show M' in the preview
    if cols["moment"] is None:
        raise ValueError("No magnetic moment column with data found")
    app = (meta["byapp"].split(",")[0].strip() if meta["byapp"] else "") or \
        str(meta["info"].get("APPNAME", ""))
    if cols.get("freq") and (cols.get("m_real") or cols.get("chi_real")):
        option = "AC"
    elif "Moment (emu)" in df:
        option = "VSM"
    elif any(c.startswith("DC Moment") for c in df.columns):
        option = "DC scan"
    else:
        option = ""
    meta["dropped_columns"] = [c for c in names if c not in df.columns]
    return MPMSData(path=path, table=df, columns=cols, meta=meta, sample=_sample_info(meta["info"]),
                    app=app, option=option)
