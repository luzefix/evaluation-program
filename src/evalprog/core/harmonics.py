"""Hall and magnetoresistance with higher harmonics (lock-in 1f, 2f, 3f).

Port of the stand-alone higher-harmonics program. Each file is classified
automatically as a field sweep (large field range) or an R(T) curve (field fixed,
temperature varies).

Symmetrisation (Onsager, with hysteresis)::

    sym_down(B)  = [S_down(B) + S_up(-B)] / 2
    anti_down(B) = [S_down(B) - S_up(-B)] / 2
    sym_up(B)    =  sym_down(-B),   anti_up(B) = -anti_down(-B)

Heating from the 3rd harmonic::

    dT_2w(B) = 2 |V_3f| / (I |dR/dT|)

with dR/dT from a matching R(T) curve (covers T, same resistance -> same
contacts, same angle, smallest field).

Hall: the normal Hall effect is fitted to the antisymmetric part for
|B| >= B_min with ``R0*B + A*sgn(B)`` (saturated anomalous Hall) or ``R0*B`` only;
outputs dRxy/dB, R_H = t * dRxy/dB and n = 1/(e |R_H|).

Output: all CSV files go to ``<measurement folder>/output/``, figures to
``output/figures/<measurement>/`` (comparisons: ``output/figures/comparison/``).
Each CSV starts with ``# key: value`` lines followed by three column header lines
for Origin: long name, unit, comment (= legend text).

Everything here is GUI-independent (matplotlib Figure API only, no pyplot).
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from .export import (MAX_PATH_LEN, MPL_LOCK, ORIGIN_NOTE, _clean, fit_path, img_dir, now, out_dir,  # noqa: F401
                     safe_name, save_figure, save_figure_later, split_unit, stamp, write_origin)

# colour maps, line styles, legend and right axis: shared with all tabs (core/plotstyle.py)
from . import plotstyle as ps
from .plotstyle import (CMAP, COLORMAPS, DEFAULT_STYLE, LEGEND_POSITIONS, LINESTYLES, RIGHT_COLORS,  # noqa: F401
                        add_colorbar, color_for, draw_legend, get_cmap, legend_from_parts, legend_head,
                        param_norm, right_colors, style_of, style_right_axis)

LEGEND_FIELDS = {"param": "colour/x parameter", "orientation": "orientation (H, j)", "T": "temperature",
                 "I": "current", "f": "frequency", "angle": "angle", "file": "file name",
                 "phi": "phase rotation φ"}


def curve_label(c: dict, param: str, fields) -> str:
    """Legend text of one curve from the chosen fields (see LEGEND_FIELDS)."""
    return ", ".join(curve_parts(c, param, fields).values()) or c["res"].path.stem


def legend_labels(curves: list, param: str, fields, common_on_top: bool = True, params: dict | None = None):
    """Legend entries of all curves and the header line. With ``common_on_top`` a field that
    has the same value for every curve (e.g. one orientation) is shown once in the header
    instead of in every entry. Returns (labels, header)."""
    parts = [curve_parts(c, param, fields, params) for c in curves]
    return legend_from_parts(parts, fields, common_on_top, [c["res"].path.stem for c in curves])


def curve_parts(c: dict, param: str, fields, params: dict | None = None) -> dict:
    """Texts of the chosen legend fields of one curve: field -> text (missing values left out)."""
    res = c["res"]
    parts = {}
    for f in fields:
        if f == "param" and c.get("p") is not None and param != "idx":
            name, unit = (params or PARAMS)[param]
            parts[f] = f"{c['p']:g} {unit}".strip()
        elif f == "orientation":
            o = getattr(res, "orientation", None)
            if o is not None and o.label():
                parts[f] = o.label()
        elif f == "T" and getattr(res, "T_K", None) is not None:
            parts[f] = f"{res.T_K:.3g} K"
        elif f == "I" and getattr(res, "current_A", None):
            parts[f] = f"{res.current_A * 1e6:.3g} µA"
        elif f == "f" and getattr(res, "f_Hz", None):
            parts[f] = f"{res.f_Hz:g} Hz"
        elif f == "angle" and getattr(res, "angle", None) is not None:
            parts[f] = f"{res.angle:g}°"
        elif f == "file":
            parts[f] = res.path.stem
        elif f == "phi" and c.get("phi_txt"):
            parts[f] = c["phi_txt"]
    return parts

# ============================================================
# Constants
# ============================================================
TIME_COL = "Timestamp VI [s]"
TEMP_COL = "Temperature [K]"
FIELD_COL = "Field [Oe]"
ANGLE_COL = "Angle [deg]"
FREQ_COL = "Frequency [Hz]"
BRANCH = "branch"

ALL_COLUMNS = [
    TIME_COL, TEMP_COL, FIELD_COL, ANGLE_COL, FREQ_COL,
    "ReZ 1st Harm [V]", "ImZ 1st Harm [V]",
    "ReZ 2nd Harm [V]", "ImZ 2nd Harm [V]",
    "ReZ 3rd Harm [V]", "ImZ 3rd Harm [V]",
    "Re I [A]", "Im I [A]",
]
# lock-in program files: 1st harmonic in the phase of the excitation current (R = ROT_R / I = Re(V/I));
# Re/Im stay available unchanged
ROT_R, ROT_Q = "In-phase (R) 1st Harm [V]", "Quadrature 1st Harm [V]"
# polar form of each harmonic: magnitude |Z| = sqrt(Re² + Im²) [V] (scales like a voltage) and phase Phi [deg]
MAG_COLS = [f"|Z| {k} Harm [V]" for k in ("1st", "2nd", "3rd")]
PHI_COLS = [f"Phi {k} Harm [deg]" for k in ("1st", "2nd", "3rd")]
VOLTAGE_COLS = ALL_COLUMNS[5:11] + [ROT_R, ROT_Q] + MAG_COLS
CURRENT_COLS = ALL_COLUMNS[11:13]
RE1, RE3, IM3 = "ReZ 1st Harm [V]", "ReZ 3rd Harm [V]", "ImZ 3rd Harm [V]"
HARMONIC_ORDER = {"1st": 1, "2nd": 2, "3rd": 3}

OE_PER_T = 1e4
RHO_OHM_M_TO_UOHM_CM = 1e8
E_CHARGE = 1.602176634e-19

METHODS = {"interp": "Interpolation", "bin": "Bin average (stepwise)"}
RESTART_MODES = {"last": "use last section", "each": "evaluate sections separately",
                 "all": "evaluate everything together"}
COMPONENTS = {"raw": "raw", "sym": "sym", "antisym": "antisym", "hall": "antisym − normal Hall"}
QUANTITIES = {"V": "Voltage [V]", "R": "Resistance [Ω]", "rho": "Resistivity [µΩ cm]",
              "dT": "ΔT₂ω [K] (from heating)"}
HALL_QUANT = {k: QUANTITIES[k] for k in ("V", "R", "rho")}
NORMS = {"none": "none", "In": "÷ Iⁿ", "mr": "MR: (S − S₀)/S₀ in %", "rel": "÷ S(B = 0)"}
PARAMS = {"T": ("Temperature", "K"), "I": ("Current", "µA"), "f": ("Frequency", "Hz"),
          "angle": ("Angle", "°"), "idx": ("Order", "")}
PARAM_LABELS = {k: v[0] for k, v in PARAMS.items()}
SERIES_LABELS = {k: v for k, v in PARAM_LABELS.items() if k != "idx"}
HALL_MODELS = {"sat": "R₀·B + A·sgn(B)", "lin": "R₀·B only"}
RT_QUANT = {"R": "R [Ω]", "rho": "ρ [µΩ cm]"}
QUANTITIES_RT = {"V": "Voltage [V]", "R": "Resistance [Ω] (V / I)", "rho": "Resistivity [µΩ cm]"}
BRANCHES = ("both", "down", "up")

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def add_polar(df: pd.DataFrame) -> pd.DataFrame:
    """Add |Z| and Phi (deg) of every harmonic that has both Re and Im columns (in place)."""
    for k, mag, phi in zip(("1st", "2nd", "3rd"), MAG_COLS, PHI_COLS):
        re_c, im_c = f"ReZ {k} Harm [V]", f"ImZ {k} Harm [V]"
        if re_c in df.columns and im_c in df.columns:
            x, y = df[re_c].to_numpy(float), df[im_c].to_numpy(float)
            df[mag] = np.hypot(x, y)
            df[phi] = np.degrees(np.arctan2(y, x))
    return df


def add_polar_loop(loop: pd.DataFrame, cols: list):
    """|Z| and Phi of the raw, sym and antisym parts of a loop, formed from the Re and Im parts of
    the same kind (never from a symmetrised |Z|: that is not the symmetric part of the signal).
    Adds the columns to ``loop`` (in place); returns (names of |Z| columns, names of Phi columns)."""
    mags, phis = [], []
    for k, phi in zip(("1st", "2nd", "3rd"), PHI_COLS):
        re_c = next((c for c in cols if c.startswith("ReZ") and k in c), None)
        im_c = next((c for c in cols if c.startswith("ImZ") and k in c), None)
        if re_c is None or im_c is None:
            continue
        unit = re.search(r"\[(.*?)\]", re_c).group(1)
        mag = f"|Z| {k} Harm [{unit}]"
        for comp in ("raw", "sym", "antisym"):
            x, y = loop[f"{re_c}_{comp}"].to_numpy(float), loop[f"{im_c}_{comp}"].to_numpy(float)
            loop[f"{mag}_{comp}"] = np.hypot(x, y)
            loop[f"{phi}_{comp}"] = np.degrees(np.arctan2(y, x))
        mags.append(mag)
        phis.append(phi)
    return mags, phis


def col_unit(res, col: str) -> str:
    """Unit of a signal column of a result (the phase is always in degrees)."""
    return "°" if col in PHI_COLS else res.unit


def fmt(v, spec: str) -> str:
    if v is None:
        return "–"
    try:
        if not np.isfinite(v):
            return "–"
    except TypeError:
        pass
    return format(v, spec)


def short_name(col: str) -> str:
    return re.sub(r"\s*\[.*?\]", "", col).strip()


def harmonic_of(col: str) -> int:
    return next((n for k, n in HARMONIC_ORDER.items() if k in col), 1)


# ============================================================
# Output (Origin-friendly CSV files)
# ============================================================
def df_columns(df: pd.DataFrame, comment: str = "") -> list:
    cols = []
    for c in df.columns:
        n, u = split_unit(c)
        cols.append((n, u, comment if u and c != FIELD_COL else "", df[c].to_numpy()))
    return cols


def field_columns(B_oe: np.ndarray) -> list:
    return [("B", "T", "", np.asarray(B_oe, float) / OE_PER_T)]


def current_density(I, header: dict, s):
    """j = I / (w·t), otherwise from the instrument header (scaled to the current used)."""
    if not I:
        return None, ""
    if s.w_um > 0 and s.t_um > 0:
        return I / (s.w_um * 1e-6 * s.t_um * 1e-6), "I / (w·t)"
    j_h, I_h = header.get("j"), header.get("I")
    if j_h and I_h:
        return j_h * I / I_h, "from instrument header"
    return None, ""


# ============================================================
# Settings / results
# ============================================================
@dataclass
class Settings:
    mode: str = "voltage"           # output of the single files: "voltage" or "rho"
    geometry: str = "xx"            # "xx" (longitudinal) or "xy" (Hall)
    current_source: str = "header"  # "header" or "measured"
    values: str = "auto"            # signal in the file: "auto" (old LabVIEW files: Ohm), "voltage" or "resistance"
                                    # (already R = V / I in Ohm: not divided by the current again)
    L_um: float = 0.0
    w_um: float = 0.0
    t_um: float = 0.0
    field_step: float = 50.0        # Oe
    method: str = "interp"          # "interp" or "bin"
    min_points: int = 20
    restart: str = "last"           # restart within one file: "last", "each" or "all"
    correct_delay: bool = True      # lock-in program: shift H/T by the filter delay n·tau (continuous data)
    make_plots: bool = True
    write_files: bool = True
    dpi: int = 200
    plots_later: bool = False       # write the figures in a background thread (GUI)
    orientation: "Orientation | None" = None    # crystal axes along j and H (this file)
    # lock-in program files: chosen conversion per lock-in {serial: "xx" (MR) | "xy" (Hall) | "skip"};
    # lock-ins not listed use the role from the file, else ``geometry``
    device_geometry: "dict | None" = None


def rho_factor_from(s: Settings):
    """Factor k with rho [Ohm m] = R [Ohm] * k. None if dimensions are missing."""
    t = s.t_um * 1e-6
    if t <= 0:
        return None
    if s.geometry == "xx":
        if s.L_um > 0 and s.w_um > 0:
            return (s.w_um * 1e-6) * t / (s.L_um * 1e-6)
        return None
    return t


@dataclass
class FileResult:
    path: Path
    unit: str
    value_cols: list
    loop: pd.DataFrame        # symmetrised loop of the output quantities (column "branch")
    vloop: pd.DataFrame       # the same, always in volt (basis for all further analysis)
    down_raw: pd.DataFrame
    up_raw: pd.DataFrame
    csv_path: Path | None
    current_A: float | None
    T_K: float | None
    f_Hz: float | None
    angle: float | None
    field_step: float
    geometry: str
    rho_factor: float | None
    hall: dict = field(default_factory=dict)      # signal -> normal Hall fit
    heating: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)
    j_Am2: float | None = None
    steps: "FileResult | None" = None   # averaged steps of the same measurement (lock-in program)
    is_steps: bool = False               # this result itself consists of averaged steps
    orientation: "Orientation | None" = None
    induction: dict = field(default_factory=dict)   # phase / C / NHE settings of the Inductance tab
    hall_phi: dict = field(default_factory=dict)   # Hall-fit phase rotation φ [deg] (Z·e^(−iφ)) per harmonic pair ("1st", "2nd", "3rd", "R/Q")
    label_suffix: str = ""    # folder name, set by the tab when two sweeps would have the same label
    resistive: bool = False   # old LabVIEW file: the "voltage" columns are already resistance (Ω), current unknown

    the_resid: list | None = None        # Hall fit residual (THE) for the comparison: (B_Oe, branch, y, unit)
    h_max_T: float | None = None          # points above this |µ0H| are left out (lock-in drift at high field)
    loop_full: "pd.DataFrame | None" = None
    vloop_full: "pd.DataFrame | None" = None

    def cut_field(self, h_max_T: float | None):
        """Leave out the points with |µ0H| > h_max_T (None / 0: all points again). Sym/antisym values at
        ±H belong together, so the cut is symmetric in the field. Raw data are not touched."""
        if self.vloop_full is None:
            self.loop_full, self.vloop_full = self.loop, self.vloop
        if h_max_T:
            parts = []
            for d in (self.loop_full, self.vloop_full):
                parts.append(d[np.abs(d[FIELD_COL].to_numpy(float)) <= h_max_T * OE_PER_T + 1.0].reset_index(drop=True))
            if len(parts[1]) < 10:
                raise ValueError(f"Fewer than 10 points are left below |µ0H| = {h_max_T:g} T.")
            self.loop, self.vloop = parts
        else:
            self.loop, self.vloop = self.loop_full, self.vloop_full
        self.h_max_T = h_max_T or None
        self.heating, self.hall = None, {}          # belong to the old set of points

    @property
    def tag(self) -> str:
        return tag_of(self.T_K, self.current_A, self.f_Hz, self.angle)

    @property
    def label(self) -> str:
        T = f"{self.T_K:.2f} K" if self.T_K is not None else "T ?"
        I = f"{self.current_A * 1e6:.3g} µA" if self.current_A else "I ?"
        return f"{self.path.stem}   ({T}, {I}){self.label_suffix}"


@dataclass
class RTCurve:
    path: Path
    T: np.ndarray
    R: np.ndarray             # Ohm, sorted by T
    source: str
    B_oe: float | None = None
    angle: float | None = None
    current_A: float | None = None
    rho_factor: float | None = None
    f_Hz: float | None = None
    table: bool = False
    meta: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)   # harmonic voltages [V] (column -> array, same order as T)
    orientation: "Orientation | None" = None

    @property
    def key(self) -> str:
        return str(self.path) + ("|table" if self.table else "")

    @property
    def label(self) -> str:
        return self.path.stem + (" [table]" if self.table else "")


# ============================================================
# Reading
# ============================================================
def parse_header_line(line: str) -> dict:
    """Instrument header line, e.g.
    1.000,_Harm_,317.000,_Hz_,0.30000000,_V_,j= ,4102844.639,_Orders=_,,0.000,°,A=,8.0,I=,0.00003282,R=,9140.000
    """
    info: dict = {"raw": line.strip()}
    for key, val in re.findall(rf"([A-Za-z_]+)\s*=\s*_?\s*,\s*({_NUM})", line):
        info[key.strip("_")] = float(val)
    if "Zeitkonstante" in info:                    # old LabVIEW program: lock-in time constant
        info["tau_s"] = info["Zeitkonstante"]
    m = re.match(rf"\s*({_NUM})\s*,\s*_Harm_", line)
    if m:
        info["harm"] = float(m.group(1))
    m = re.search(rf"({_NUM})\s*,\s*_Hz_", line)
    if m:
        info["f_Hz"] = float(m.group(1))
    m = re.search(rf"({_NUM})\s*,\s*_V_", line)
    if m:
        info["U_V"] = float(m.group(1))
    m = re.search(rf"({_NUM})\s*,\s*°", line)
    if m:
        info["angle"] = float(m.group(1))
    return info


_TEXT_RE = re.compile(r"[A-DF-Za-df-z_=°]")


def is_text_line(line: str) -> bool:
    """Header or column-name line (contains letters other than e/E of numbers and 'nan')."""
    return bool(_TEXT_RE.search(re.sub(r"(?i)\bnan\b", "", line)))


def legacy_columns(cline: str | None, harm: int = 1):
    """Column names of an old LabVIEW file from its column-name line, e.g.
    ``Feld [Oe],ReZ [V],ImZ [V],Tempertur [K]`` (no time stamp, one harmonic per file, given by
    the ``Harm`` of the header line) or ``Feld, ReZ, ImZ, Frequenz, Spannung, ...`` (evaluated export,
    values in Ohm). Unknown columns are kept under their own name. None if the line is not of that kind."""
    if not cline or not re.match(r"\s*Feld\b", cline, re.I):
        return None
    key = {1: "1st", 2: "2nd", 3: "3rd"}.get(harm, "1st")
    known = {"feld": FIELD_COL, "rez": f"ReZ {key} Harm [V]", "imz": f"ImZ {key} Harm [V]",
             "winkel": ANGLE_COL, "angle": ANGLE_COL, "zeit": TIME_COL, "time": TIME_COL,
             "frequenz": FREQ_COL, "frequency": FREQ_COL}
    sep = "\t" if "\t" in cline else (";" if ";" in cline else ",")
    names = []
    for tok in cline.strip().strip(sep).split(sep):
        raw = tok.strip()
        base = re.sub(r"\s*\[.*?\]", "", raw).strip().lower()
        name = TEMP_COL if base.startswith("temp") else known.get(base, raw)
        while name in names:
            name += "'"
        names.append(name)
    return names


def _legacy_meta(b: dict) -> dict:
    """Extra information of an old LabVIEW block: field unit from the unit line and values of the
    comment line of an evaluated export (``,90000.00Hz _j=25.0e6_0.00°_2.0K,...``)."""
    info: dict = {}
    for x in b.get("xlines", []):
        first = x.split(",")[0].strip()
        if re.fullmatch(r"T|mT|Oe|G", first) and "field_unit" not in info:
            info["field_unit"] = first
            continue
        tok = x.strip().split(",")
        if len(tok) >= 16 and re.match(r"[A-Za-z]", tok[0]) and "I_A" not in info:
            try:        # settings line: offsets once in Ohm (12, 13) and once in V (14, 15) -> I = U / R
                r_re, r_im, u_re, u_im = (float(tok[k]) for k in (12, 13, 14, 15))
                i_re, i_im = u_re / r_re, u_im / r_im
                if i_re > 0 and abs(i_re - i_im) <= 0.02 * i_re:
                    info["I_A"] = i_re
            except (ValueError, ZeroDivisionError):
                pass
        m = re.search(rf"Hz\s*_j=\s*({_NUM})_({_NUM})\D*_({_NUM})K", x)
        if m and "j" not in info:
            info["j"], info["angle"], info["T_K"] = (float(m.group(k)) for k in (1, 2, 3))
    return info


def parse_data_lines(lines: list, names: list | None = None) -> pd.DataFrame:
    """``names``: column names of the file if known (old LabVIEW files); without a time column
    the row number is used as time stamp."""
    sample = lines[0]
    sep = "\t" if "\t" in sample else (";" if ";" in sample else ",")
    rows = [ln.strip().strip(sep).split(sep) for ln in lines]
    ncol = Counter(len(r) for r in rows).most_common(1)[0][0]
    if names and ncol == len(names):
        df = pd.DataFrame([r for r in rows if len(r) == ncol], columns=names).apply(pd.to_numeric, errors="coerce")
        if TIME_COL not in df.columns:
            df.insert(0, TIME_COL, np.arange(len(df), dtype=float))
        return df.dropna(subset=[TIME_COL, FIELD_COL]).reset_index(drop=True)
    if ncol < 3:
        raise ValueError(f"Only {ncol} column(s) found – wrong separator '{sep}'?")
    n = min(ncol, len(ALL_COLUMNS))
    rows = [(r + [""] * n)[:n] for r in rows]
    df = pd.DataFrame(rows, columns=ALL_COLUMNS[:n]).apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=[TIME_COL, FIELD_COL]).reset_index(drop=True)


def read_segments(path: Path, delay: bool = False, log=print) -> list:
    """Read a measurement file and split it into sections.

    A new section starts when the measurement was restarted in the same file:
    a header/column-name line appears again inside the data, or the time stamp
    jumps back. Large time gaps are only reported. Row order is kept (no sorting
    by time, otherwise two measurements would mix).
    Returns a list of dicts with header, df, start (line number), reason, gap_note.

    Files of the Python lock-in program (.h5 or its .csv copy, see ``zi_lockin``) give
    one section per lock-in (key 'device') and per excitation current; ``delay``: correct
    their lock-in filter delay (see ``zi_lockin.correct_delay``).
    """
    from . import zi_lockin
    if zi_lockin.is_zi_file(path):
        return _zi_segments(path, delay=delay, log=log)
    with open(path, "r", encoding="latin1") as f:
        lines = f.readlines()

    blocks = []
    cur = {"hline": None, "cline": None, "xlines": [], "lines": [], "start": None, "reason": "start of file"}
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if is_text_line(line):
            if cur["lines"]:
                blocks.append(cur)
                cur = {"hline": None, "cline": None, "xlines": [], "lines": [], "start": None,
                       "reason": "header line repeated"}
            if "_Harm_" in line or "I=" in line:
                cur["hline"] = line
            elif re.match(r"\s*Feld\b", line, re.I):
                cur["cline"] = line
                if re.search(r"_(a?sym|asym)\b|ausgewertet", line, re.I):
                    raise ValueError("This file is an already evaluated export (sym/antisym columns), not raw "
                                     "data – load the raw file instead.")
            elif cur["cline"]:          # unit line / comment line after the column names
                cur["xlines"].append(line)
            continue
        if cur["start"] is None:
            cur["start"] = no
        cur["lines"].append(line)
    if cur["lines"]:
        blocks.append(cur)
    if not blocks:
        raise ValueError("No measurement data found.")

    segs, hline = [], next((b["hline"] for b in blocks if b["hline"]), "")
    for b in blocks:
        hline = b["hline"] or hline
        hd = parse_header_line(hline)
        names = legacy_columns(b["cline"], int(hd.get("harm") or 1))
        df = parse_data_lines(b["lines"], names)
        if df.empty:
            continue
        if names:       # old LabVIEW file: values are resistances [Ohm], no current in the header
            lm = _legacy_meta(b)
            hd = {**hd, **{k: v for k, v in lm.items() if k in ("j", "angle") and hd.get(k) is None}}
            if ANGLE_COL not in df.columns and hd.get("angle") is not None:
                df[ANGLE_COL] = hd["angle"]
            if TEMP_COL not in df.columns and lm.get("T_K") is not None:
                df[TEMP_COL] = lm["T_K"]
            df[FIELD_COL] *= {"T": OE_PER_T, "mT": 10.0}.get(lm.get("field_unit"), 1.0)
            hd["resistance"] = True   # values are already R = V / I in Ohm (assumed)
            if lm.get("I_A"):         # current from the offsets of the settings line (Ohm and V)
                hd["I"] = lm["I_A"]
                hd["I_derived"] = True
        t = df[TIME_COL].to_numpy(float)
        dt = np.diff(t)
        cuts = list(np.flatnonzero(dt < 0) + 1)
        pos = dt[dt > 0]
        gap = max(600.0, 100.0 * float(np.median(pos))) if pos.size else np.inf
        bounds = [0] + cuts + [len(df)]
        for k in range(len(bounds) - 1):
            part = df.iloc[bounds[k]:bounds[k + 1]].reset_index(drop=True)
            if part.empty:
                continue
            pdt = np.diff(part[TIME_COL].to_numpy(float))
            big = pdt[pdt > gap]
            segs.append({
                "header": hd, "df": part,
                "start": b["start"] + bounds[k] if k else b["start"],
                "reason": b["reason"] if k == 0 else "time stamp jumps back",
                "gap_note": f"{big.size} time gap(s) up to {big.max():.0f} s" if big.size else None,
            })
    return segs


def _zi_segments(path: Path, steps: bool = False, delay: bool = False, log=print) -> list:
    from . import zi_lockin
    segs = []
    for dev, df, hdr in zi_lockin.harmonics_frames(path, ALL_COLUMNS, log=log, steps=steps, delay=delay):
        df = df.dropna(subset=[TIME_COL, FIELD_COL]).reset_index(drop=True)
        parts = zi_lockin.split_by_current(df, CURRENT_COLS)
        for k, (a, b) in enumerate(parts):
            part = df.iloc[a:b].reset_index(drop=True)
            if part.empty:
                continue
            pdt = np.diff(part[TIME_COL].to_numpy(float))
            pos = pdt[pdt > 0]
            gap = max(600.0, 100.0 * float(np.median(pos))) if pos.size else np.inf
            big = pdt[pdt > gap]
            hd = dict(hdr)
            if all(c in part.columns for c in CURRENT_COLS):   # measured current as 'I'
                I = float(np.nanmedian(np.hypot(part[CURRENT_COLS[0]], part[CURRENT_COLS[1]])))
                if np.isfinite(I) and I > 0:
                    hd["I"] = I
            segs.append({"header": hd, "df": part, "start": a + 1, "device": dev["serial"],
                         "role": dev["role"],
                         "reason": "start of file" if k == 0 else "excitation current changed",
                         "gap_note": f"{big.size} time gap(s) up to {big.max():.0f} s" if big.size else None})
    if not segs and not steps:
        raise ValueError("No measurement data found.")
    return segs


def read_numeric_table(path: Path) -> np.ndarray:
    """Read any numeric table (separator , ; tab or space). Lines with text are skipped."""
    rows = []
    with open(path, "r", encoding="latin1") as f:
        for line in f:
            parts = [p for p in re.split(r"[,;\t ]+", line.strip()) if p]
            if len(parts) < 2:
                continue
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError("No numeric data found in the file.")
    n = Counter(len(r) for r in rows).most_common(1)[0][0]
    return np.array([r for r in rows if len(r) == n], dtype=float)


def column_mean(df: pd.DataFrame, col: str):
    if col in df.columns:
        v = float(df[col].mean())
        if np.isfinite(v):
            return v
    return None


def classify(df: pd.DataFrame, field_step: float) -> str:
    """'sweep' (field varies), 'rphi' (field and temperature fixed, angle varies) or 'rt'
    (field fixed, temperature varies)."""
    B = df[FIELD_COL].to_numpy(float)
    b_span = float(np.nanpercentile(B, 99) - np.nanpercentile(B, 1))
    t_span = 0.0
    if TEMP_COL in df.columns and df[TEMP_COL].notna().sum() > 10:
        T = df[TEMP_COL].to_numpy(float)
        t_span = float(np.nanpercentile(T, 99) - np.nanpercentile(T, 1))
    b_lim = max(4 * field_step, 200.0)
    if b_span > b_lim:
        return "sweep"
    a_span = 0.0
    if ANGLE_COL in df.columns and df[ANGLE_COL].notna().sum() > 10:
        a_span = float(np.nanmax(df[ANGLE_COL]) - np.nanmin(df[ANGLE_COL]))
    if a_span >= 5.0 and t_span < 1.0:       # rotator scan at (nearly) constant T and B
        return "rphi"
    if t_span >= 0.5:
        return "rt"
    raise ValueError(f"Neither field sweep, R(T) curve nor angle scan (field range {b_span:.0f} Oe, "
                     f"temperature range {t_span:.2f} K).")


# ============================================================
# Current and resistivity
# ============================================================
def determine_current(df: pd.DataFrame, header: dict, source: str):
    I_hdr = header.get("I")
    I_meas = None
    if all(c in df.columns for c in CURRENT_COLS):
        I_meas = float(np.nanmean(np.hypot(df[CURRENT_COLS[0]], df[CURRENT_COLS[1]])))
        if not np.isfinite(I_meas) or I_meas == 0:
            I_meas = None

    if source == "header":
        if not I_hdr:
            raise ValueError("No current 'I=' in the header.")
        return I_hdr, I_hdr, I_meas
    if I_meas is None:
        raise ValueError("No valid current columns (Re I / Im I).")
    return I_meas, I_hdr, I_meas


def to_resistivity(df: pd.DataFrame, current_A: float, factor: float):
    df = df.copy()
    cols = []
    for c in VOLTAGE_COLS:
        if c not in df.columns:
            continue
        base = c.replace("[V]", "").strip()
        name = f"{base} [µOhm cm]"
        df[name] = df[c] / current_A * factor * RHO_OHM_M_TO_UOHM_CM
        cs = re.sub(r"\s*\[", " sem [", c, count=1)
        if cs in df.columns:
            df[re.sub(r"\s*\[", " sem [", name, count=1)] = df[cs] / current_A * factor * RHO_OHM_M_TO_UOHM_CM
        cols.append(name)
    return df, cols


# ============================================================
# Sweep separation
# ============================================================
def _plateau_end(mask: np.ndarray, i: int) -> int:
    """Last index of the contiguous True region that starts at i."""
    rest = np.flatnonzero(~mask[i:])
    return i + int(rest[0]) - 1 if rest.size else len(mask) - 1


def split_loop(df: pd.DataFrame, field_step: float, min_points: int):
    """Split a field loop into down and up sweep.

    Works for +Bmax -> -Bmax -> +Bmax and -Bmax -> +Bmax -> -Bmax, also with a
    virgin curve at the start (0 -> Bmax) or extra data at the end. Plateaus at the
    turning points (stepwise) belong to both sweeps.
    """
    B = df[FIELD_COL].to_numpy(float)
    n = len(B)
    tol = max(0.5 * abs(field_step), 1e-9)
    if B.max() - B.min() < 4 * tol:
        raise ValueError("Field range too small for a loop (or field step too large).")

    hi = np.flatnonzero(B >= B.max() - tol)
    lo = np.flatnonzero(B <= B.min() + tol)
    starts_high = hi[0] <= lo[0]
    span = B.max() - B.min()
    if B[0] >= B.max() - 0.25 * span:     # the file starts near the top / bottom, maybe not quite at the extreme
        starts_high = True
    elif B[0] <= B.min() + 0.25 * span:
        starts_high = False
    x = B if starts_high else -B          # x always runs: top -> bottom -> top

    top = x.max() - tol
    bottom = x.min() + tol
    m_top, m_bottom = x >= top, x <= bottom

    i_start = int(np.flatnonzero(m_top)[0])
    if x[0] >= x.max() - 0.25 * (x.max() - x.min()) and np.flatnonzero(m_bottom).size \
            and i_start > int(np.flatnonzero(m_bottom)[0]):
        i_start = 0                       # the loop begins a little below the top (the top is only reached at its end)
    lo_after = np.flatnonzero(m_bottom[i_start:])
    if lo_after.size == 0:
        raise ValueError("No turning point found.")
    i_lo0 = i_start + int(lo_after[0])
    i_lo1 = _plateau_end(m_bottom, i_lo0)

    hi_after = np.flatnonzero(m_top[i_lo1:])
    i_end = _plateau_end(m_top, i_lo1 + int(hi_after[0])) if hi_after.size else n - 1

    first = df.iloc[i_start:i_lo1 + 1].reset_index(drop=True)
    second = df.iloc[i_lo0:i_end + 1].reset_index(drop=True)

    notes = []
    if i_start > min_points:
        notes.append(f"{i_start} points before the loop (virgin curve) ignored.")
    if n - 1 - i_end > min_points:
        notes.append(f"{n - 1 - i_end} points after the loop ignored (only the first loop is evaluated).")
    if hi_after.size == 0:
        notes.append("Second sweep does not fully reach the start field.")

    if hi_after.size == 0 and len(first) >= max(min_points, 5) and len(second) < min_points \
            and B.min() < -tol and B.max() > tol:
        # one ramp through zero (-Bmax -> +Bmax): R(B) and R(-B) both come from this ramp
        ramp = df.iloc[i_start:].reset_index(drop=True)
        return ramp, ramp.copy(), ["Only one field ramp: 'down' and 'up' are the same data. Sym/antisym are "
                                   "taken from R(B) and R(-B) of this ramp; a hysteresis cannot be separated."]
    if len(first) < min_points or len(second) < min_points:
        raise ValueError(f"Sweeps too short ({len(first)} / {len(second)} points, minimum {min_points}).")

    down, up = (first, second) if starts_high else (second, first)
    return down, up, notes


# ============================================================
# Field grid, resampling, symmetrisation
# ============================================================
def symmetric_grid(down: pd.DataFrame, up: pd.DataFrame, step: float) -> np.ndarray:
    lo = max(down[FIELD_COL].min(), up[FIELD_COL].min())
    hi = min(down[FIELD_COL].max(), up[FIELD_COL].max())
    bm = min(-lo, hi)
    if bm <= 0:
        raise ValueError("The common field range does not contain B = 0 – cannot symmetrise.")
    # +0.1 step tolerance so that e.g. 89999.7 Oe still counts as 90000 Oe
    n = int(np.floor(bm / step + 0.1))
    if n < 1:
        raise ValueError("Field grid too small – reduce the field step.")
    return np.arange(-n, n + 1) * step   # exactly symmetric by construction


def resample(sweep: pd.DataFrame, grid: np.ndarray, step: float, cols: list, method: str) -> pd.DataFrame:
    data = sweep[[FIELD_COL] + cols]
    if method == "bin":
        keys = np.rint(data[FIELD_COL].to_numpy() / step).astype(np.int64)
    else:
        keys = data[FIELD_COL].round(6).to_numpy()
    g = data.groupby(keys).mean().sort_values(FIELD_COL)

    x = g[FIELD_COL].to_numpy()
    out = {FIELD_COL: grid}
    for c in cols:
        y = g[c].to_numpy()
        ok = np.isfinite(y) & np.isfinite(x)
        out[c] = np.interp(grid, x[ok], y[ok]) if ok.sum() >= 2 else np.full(grid.shape, np.nan)
    return pd.DataFrame(out)


def symmetrize(down_rs: pd.DataFrame, up_rs: pd.DataFrame, cols: list) -> pd.DataFrame:
    B = down_rs[FIELD_COL].to_numpy()
    if not np.array_equal(B, up_rs[FIELD_COL].to_numpy()):
        raise ValueError("down and up sweep are not on the same grid.")
    if not np.allclose(B, -B[::-1], atol=1e-9 * max(1.0, np.abs(B).max())):
        raise ValueError("Field grid is not symmetric around 0.")

    down_part = {FIELD_COL: B[::-1], BRANCH: "down"}   # +Bmax -> -Bmax
    up_part = {FIELD_COL: B, BRANCH: "up"}             # -Bmax -> +Bmax
    for c in cols:
        d = down_rs[c].to_numpy()          # S_down(B)
        u = up_rs[c].to_numpy()            # S_up(B)
        u_mirror = u[::-1]                 # S_up(-B)
        sym = 0.5 * (d + u_mirror)
        anti = 0.5 * (d - u_mirror)

        down_part[f"{c}_raw"] = d[::-1]
        down_part[f"{c}_sym"] = sym[::-1]
        down_part[f"{c}_antisym"] = anti[::-1]
        up_part[f"{c}_raw"] = u
        up_part[f"{c}_sym"] = sym[::-1]        #  sym_up(B) = sym_down(-B)
        up_part[f"{c}_antisym"] = -anti[::-1]  # anti_up(B) = -anti_down(-B)

    return pd.concat([pd.DataFrame(down_part), pd.DataFrame(up_part)], ignore_index=True)


def make_loop(down, up, grid, s: Settings, cols: list, steps: bool = False) -> pd.DataFrame:
    if steps:
        return symmetrize_steps(down, up, cols)
    return symmetrize(resample(down, grid, s.field_step, cols, s.method),
                      resample(up, grid, s.field_step, cols, s.method), cols)


SET_FIELD_COL = "Field set [Oe]"


def step_keys(sweep: pd.DataFrame) -> np.ndarray:
    """Field of each averaged step in Oe: the set field if known, otherwise the measured
    field rounded to 10 Oe."""
    if SET_FIELD_COL in sweep.columns and sweep[SET_FIELD_COL].notna().all():
        return np.round(sweep[SET_FIELD_COL].to_numpy(float), 3)
    return np.round(sweep[FIELD_COL].to_numpy(float), -1)


def _steps_mean(sweep: pd.DataFrame, cols: list) -> pd.DataFrame:
    """One row per step field (mean if a field was measured twice, e.g. at the turning point)."""
    return sweep[cols].groupby(step_keys(sweep)).mean().sort_index()


def _partner(other: pd.DataFrame, B: np.ndarray, c: str):
    """S_other(-B): the step at -B if it was measured, otherwise linear between the two
    neighbouring steps (only where the step fields are not mirror-symmetric). NaN outside."""
    x = other.index.to_numpy(float)
    y = other[c].to_numpy(float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        return np.full(B.shape, np.nan), np.zeros(B.shape, bool)
    target = -B
    exact = np.isin(np.round(target, 3), np.round(x, 3))
    val = np.interp(target, x, y, left=np.nan, right=np.nan)
    return val, ~exact & np.isfinite(val)


def symmetrize_steps(down: pd.DataFrame, up: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Sym/antisym of averaged steps at their own fields, without resampling onto a grid:
    sym_down(B) = [S_down(B) + S_up(-B)] / 2 with B = the measured steps of the down sweep
    (and the same for up). Column ``mirror_interp``: S(-B) had to be interpolated between
    two steps because no step was measured at exactly -B."""
    d, u = _steps_mean(down, cols), _steps_mean(up, cols)
    parts = []
    for own, other, branch, sign in ((d, u, "down", 1.0), (u, d, "up", -1.0)):
        B = own.index.to_numpy(float)
        order = np.argsort(-B) if branch == "down" else np.argsort(B)   # down: +B -> -B
        B = B[order]
        part = {FIELD_COL: B, BRANCH: branch}
        interp = np.zeros(B.shape, bool)
        for c in cols:
            v = own[c].to_numpy(float)[order]
            m, ip = _partner(other, B, c)
            interp |= ip
            part[f"{c}_raw"] = v
            part[f"{c}_sym"] = 0.5 * (v + m)
            part[f"{c}_antisym"] = 0.5 * (v - m)     # down: S_down(B) - S_up(-B); up: S_up(B) - S_down(-B)
        part["mirror_interp"] = interp
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


# ============================================================
# Quantities, normalisation, comparison
# ============================================================
def unit_scale(res: FileResult, quantity: str):
    """Factor from volt to the requested quantity."""
    if res.resistive:       # columns are already resistance: no division by a current
        if quantity == "rho":
            if not res.rho_factor:
                raise ValueError("no sample dimensions – rho cannot be calculated")
            return res.rho_factor * RHO_OHM_M_TO_UOHM_CM, "µΩ cm"
        return 1.0, "Ω"
    if quantity == "V":
        return 1.0, "V"
    if not res.current_A:
        raise ValueError("no current known")
    if quantity == "R":
        return 1.0 / res.current_A, "Ω"
    if not res.rho_factor:
        raise ValueError("no sample dimensions – rho cannot be calculated")
    return res.rho_factor * RHO_OHM_M_TO_UOHM_CM / res.current_A, "µΩ cm"


# phase-corrected impedance of the Inductance tab as signals of the comparison
IND_COLS = {"Ind R [Ohm]": "R [Ohm]", "Ind ImZ [Ohm]": "ImZ [Ohm]", "Ind L [H]": "L [H]"}


def _ind_curve(res: FileResult, col: str, comp: str):
    from . import induction as ind          # late: induction imports this module
    p = res.induction
    if not p:
        raise ValueError("no phase correction set (Inductance tab: choose this sweep, set φ / C, "
                         "or 'Apply to all sweeps')")
    if comp == "hall":
        raise ValueError("choose raw / sym / antisym (the NHE subtraction is set in the Inductance tab)")
    df = ind.corrected(res, p["phi"], p["C_F"], p.get("f"), p.get("nhe_bmin"), p.get("nhe_model", "lin"))
    q = IND_COLS[col]
    key = f"{q}_{comp}"
    if key not in df.columns:
        raise ValueError(f"{comp} not available (down / up branches do not pair)")
    return (df[FIELD_COL].to_numpy(float), df[BRANCH].to_numpy(), df[key].to_numpy(float),
            "H" if q.startswith("L") else "Ω")


def pair_cols(col: str):
    """(Re-like, Im-like) signals of the complex pair ``col`` belongs to, or None."""
    if col.startswith(("ReZ", "ImZ")):
        return "ReZ" + col[3:], "ImZ" + col[3:]
    if col in (ROT_R, ROT_Q):
        return ROT_R, ROT_Q
    return None


def pair_key(col: str):
    """Key of the Re/Im pair of ``col`` in ``FileResult.hall_phi`` (φ is set per harmonic: a phase
    shift of the current enters the n-th harmonic with n·φ, the chain delay at n·f comes on top)."""
    if col in (ROT_R, ROT_Q):
        return "R/Q"
    if col.startswith(("ReZ", "ImZ")):
        return col[4:7]          # '1st', '2nd', '3rd'
    return None


def _comp_values(res: FileResult, col: str, comp: str, B):
    """Volts of one signal for the component ``comp`` (raw / sym / antisym / hall)."""
    v = res.vloop
    if comp == "hall":
        slope = unrotated_hall_slope(res, col)
        if slope is None:
            raise ValueError("no normal Hall fit for this signal (Hall tab)")
        return v[f"{col}_antisym"].to_numpy(float) - slope * B
    key = f"{col}_{comp}"
    if key not in v.columns:
        raise ValueError("signal not present")
    return v[key].to_numpy(float)


def phi_text(res: FileResult, col: str, rotate: bool = True):
    """Legend text of the phase rotation applied to a comparison curve of ``col`` (None: not applicable)."""
    if col in IND_COLS:
        p = res.induction
        return f"φ = {p['phi']:g}° (Inductance)" if p else None
    if pair_cols(col) is None or not rotate:
        return None
    phi = res.hall_phi.get(pair_key(col), 0.0)
    return f"φ = {phi:g}° (Hall, {pair_key(col)})" if phi else "unrotated"


THE_COL = "THE (Hall fit residual)"   # comparison only; antisymmetric by construction, unit of the fit


def same_data(a, b) -> bool:
    """Do two evaluations give the same numbers (up to rounding)?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=0, atol=1e-9 * float(np.nanmax(np.abs(a), initial=0.0)),
                                                   equal_nan=True))


def get_curve(res: FileResult, col: str, comp: str, quantity: str, rotate: bool = True):
    if col == THE_COL:
        if not res.the_resid:
            raise ValueError("no Hall fit yet (fit AHE + THE first)")
        return res.the_resid
    if col in IND_COLS:
        return _ind_curve(res, col, comp)
    v = res.vloop
    B = v[FIELD_COL].to_numpy(float)
    br = v[BRANCH].to_numpy()
    if quantity == "dT":
        if res.heating is None:
            raise ValueError("no heating analysis yet (Heating tab)")
        return B, br, res.heating["dT_2w [K]"].to_numpy(float), "K"
    pr = pair_cols(col)
    phi = res.hall_phi.get(pair_key(col), 0.0) if pr is not None else 0.0
    if rotate and phi and pr is not None:
        # per-sweep phase rotation of the Hall fit: Z' = Z·e^(−iφ); commutes with sym/antisym
        a, b = (_comp_values(res, c, comp, B) for c in pr)
        c_, s_ = np.cos(np.radians(phi)), np.sin(np.radians(phi))
        y = a * c_ + b * s_ if col == pr[0] else b * c_ - a * s_
    else:
        y = _comp_values(res, col, comp, B)
    if col in PHI_COLS:
        return B, br, y, "°"
    sc, unit = unit_scale(res, quantity)
    return B, br, y * sc, unit


def apply_norm(B, y, unit, norm: str, n: float, I):
    if norm == "none":
        return y, unit
    if norm == "In":
        if not I:
            raise ValueError("no current known")
        return y / I ** n, f"{unit}/A^{n:g}"
    y0 = float(np.nanmean(y[np.abs(B) == np.abs(B).min()]))
    if not np.isfinite(y0) or y0 == 0:
        raise ValueError("S(B = 0) is 0 – cannot normalise")
    if norm == "mr":
        return 100.0 * (y - y0) / y0, "%"
    return y / y0, "rel."


def param_value(res: FileResult, key: str):
    if key == "T":
        return res.T_K
    if key == "I":
        return res.current_A * 1e6 if res.current_A else None
    if key == "f":
        return res.f_Hz
    if key == "angle":
        return res.angle
    return None


def build_comparison(results: list, col: str, comp: str, quantity: str, norm: str, n: float, param: str):
    curves, skipped, units = [], [], []
    for k, res in enumerate(results):
        try:
            B, br, y, unit = get_curve(res, col, comp, quantity)
            y, unit = apply_norm(B, y, unit, norm, n, res.current_A)
        except ValueError as e:
            skipped.append(f"{res.path.name}: {e}")
            continue
        p = k + 1 if param == "idx" else param_value(res, param)
        curves.append({"res": res, "B": B, BRANCH: br, "y": y, "p": p, "phi_txt": phi_text(res, col)})
        units.append(unit)
    unit = " / ".join(dict.fromkeys(units))
    return curves, unit, skipped


def dependence(curves: list, b0_oe) -> pd.DataFrame:
    rows = []
    for c in curves:
        if c["p"] is None:
            continue
        res, B, y = c["res"], c["B"], c["y"]
        if b0_oe is None:
            if not np.isfinite(y).any():
                continue
            i = int(np.nanargmax(np.abs(y)))
            val, Bv = float(y[i]), float(B[i])
        else:
            vals = []
            for br in ("down", "up"):
                m = c[BRANCH] == br
                if not m.any():
                    continue
                j = int(np.argmin(np.abs(B[m] - b0_oe)))
                if abs(B[m][j] - b0_oe) <= 0.51 * res.field_step:
                    vals.append(y[m][j])
            if not vals:
                continue
            val, Bv = float(np.nanmean(vals)), float(b0_oe)
        rows.append({"File": res.path.name, "x": float(c["p"]), "y": val, "B [Oe]": Bv})
    return pd.DataFrame(rows, columns=["File", "x", "y", "B [Oe]"])


def power_fit(x: np.ndarray, y: np.ndarray):
    good = (x > 0) & np.isfinite(y) & (y != 0)
    if good.sum() < 2 or np.unique(x[good]).size < 2:
        return None
    lx, ly = np.log(x[good]), np.log(np.abs(y[good]))
    err = np.nan
    if good.sum() >= 4:
        p, cov = np.polyfit(lx, ly, 1, cov=True)
        err = float(np.sqrt(cov[0, 0]))
    else:
        p = np.polyfit(lx, ly, 1)
    return {"n": float(p[0]), "ln_a": float(p[1]), "err": err}


# fits of the values vs. parameter (right plot of the comparison): name -> powers of x
DEP_FITS = {"none": None, "linear: a + b·x": (0, 1), "proportional: b·x": (1,),
            "quadratic: a + b·x + c·x²": (0, 1, 2), "parabola: a + c·x²": (0, 2), "pure square: c·x²": (2,),
            "cubic: a + b·x + c·x² + d·x³": (0, 1, 2, 3)}
_COEF = {0: "a", 1: "b", 2: "c", 3: "d"}


def dep_fit(x: np.ndarray, y: np.ndarray, kind: str, xlim: tuple | None = None):
    """Least-squares fit y = sum c_k x^k over the powers of DEP_FITS[kind]; ``xlim`` = (lo, hi):
    only the points with lo <= x <= hi are fitted (None for no limit on that side).
    Returns dict kind, powers, coef, err (1 sigma, NaN without enough points), r2, text; None if impossible."""
    powers = DEP_FITS.get(kind)
    if not powers:
        return None
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    lo, hi = xlim or (None, None)
    if lo is not None:
        ok &= x >= lo
    if hi is not None:
        ok &= x <= hi
    x, y = x[ok], y[ok]
    if len(x) < len(powers) or np.unique(x).size < len(powers):
        return None
    A = np.column_stack([x ** k for k in powers])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    dof = len(x) - len(powers)
    err = np.full(len(powers), np.nan)
    if dof > 0:
        try:
            cov = np.linalg.inv(A.T @ A) * float(res @ res) / dof
            err = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            pass
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(res @ res) / ss if ss > 0 else np.nan
    parts = [f"{_COEF[k]} = {c:.4g}" + ("" if np.isnan(e) else f" ± {e:.2g}")
             for k, c, e in zip(powers, coef, err)]
    return {"kind": kind, "powers": list(powers), "coef": [float(c) for c in coef],
            "err": [float(e) for e in err], "r2": r2, "text": ", ".join(parts),
            "range": (float(x.min()), float(x.max())), "n_points": int(len(x)), "xlim": (lo, hi)}


def dep_fit_eval(fit: dict, x: np.ndarray) -> np.ndarray:
    return sum(c * np.asarray(x, float) ** k for k, c in zip(fit["powers"], fit["coef"]))


def same_series(a: FileResult, b: FileResult, vary: str) -> bool:
    """True if a and b differ at most in the parameter 'vary'."""
    if a.geometry != b.geometry:
        return False
    checks = {
        "T": lambda x, y: abs(x - y) <= max(0.15, 0.01 * abs(y)),
        "I": lambda x, y: abs(x - y) <= 0.02 * abs(y),
        "f": lambda x, y: abs(x - y) <= max(0.5, 0.01 * abs(y)),
        "angle": lambda x, y: abs(x - y) <= 1.0,
    }
    for k, close in checks.items():
        if k == vary:
            continue
        x, y = param_value(a, k), param_value(b, k)
        if (x is None) != (y is None):
            return False
        if x is not None and not close(x, y):
            return False
    return True


def comparison_ylabel(col, comp, quantity):
    if col == THE_COL:
        return "ρxy^unc (THE)"
    if quantity == "dT":
        return "ΔT₂ω"
    return f"{short_name(col)} {COMPONENTS[comp]}"


def export_comparison(lc: dict, dpi: int = 200) -> str:
    """Save curves, values vs. parameter and figure of a comparison. ``lc`` holds 'args'
    (as passed to plot_comparison), 'col', 'comp', 'quantity', 'norm', 'n', 'param', 'first'."""
    curves, unit, ylabel, param, _, branches, dep, fit, _, b0 = lc["args"]
    first = lc["first"].path
    what = "dT" if lc["quantity"] == "dT" else f"{short_name(lc['col'])}_{lc['comp']}"
    base = f"Comparison_{safe_name(what)}_{param}_{stamp()}"
    pname, punit = PARAMS[param]
    unit_o = unit.replace("Ω", "Ohm")
    where = f"B = {b0 / OE_PER_T:g} T" if b0 is not None else "maximum |S| in the loop"
    meta = {
        "Content": f"Comparison: {ylabel}",
        "Evaluated": now(),
        "Signal": lc["col"] if lc["quantity"] != "dT" else "dT_2w (heating)",
        "Component": COMPONENTS[lc["comp"]] if lc["quantity"] != "dT" else None,
        "Quantity": QUANTITIES[lc["quantity"]],
        "Normalisation": NORMS[lc["norm"]] + (f" (n = {lc['n']:g})" if lc["norm"] == "In" else ""),
        "Parameter": f"{pname} [{punit}]" if punit else pname,
        "Branches": branches,
        "Measurements": "; ".join(f"{c['res'].path.name} ({c['res'].tag})" for c in curves),
        "Phase rotation": "; ".join(f"{c['res'].path.name}: {c['phi_txt']}" for c in curves
                                    if c.get("phi_txt")) or None,
    }
    cols = []
    for c in curves:
        r = c["res"]
        m = np.ones(len(c["B"]), bool) if branches == "both" else (c[BRANCH] == branches)
        legend = f"{c['p']:g} {punit}".strip() if c["p"] is not None and param != "idx" else r.tag
        cols.append((f"B ({r.path.stem})", "T", legend, c["B"][m] / OE_PER_T))
        cols.append((ylabel, unit_o, legend, c["y"][m]))
    write_origin(out_dir(first) / f"{base}_curves.csv", meta, cols)
    if len(dep):
        dmeta = {**meta, "Content": f"{ylabel} at {where} vs {pname}"}
        if fit:
            dmeta["Power law |S| ∝ x^n"] = f"n = {fit['n']:.4f}" + (
                "" if np.isnan(fit["err"]) else f" ± {fit['err']:.4f}")
        pf = lc.get("kw", {}).get("dep_fit_res")
        if pf:
            dmeta[f"Fit {pf['kind']}"] = pf["text"] + (
                "" if np.isnan(pf["r2"]) else f"; R² = {pf['r2']:.5f}")
            if pf.get("xlim") and any(v is not None for v in pf["xlim"]):
                dmeta["Fit range"] = (f"{pf['n_points']} points, {pname} = {pf['range'][0]:g} … "
                                      f"{pf['range'][1]:g} {punit}").strip()
        write_origin(out_dir(first) / f"{base}_values.csv", dmeta,
                     [(pname, punit, "", dep["x"].to_numpy()), (ylabel, unit_o, where, dep["y"].to_numpy()),
                      ("B", "T", "", dep["B [Oe]"].to_numpy() / OE_PER_T), ("File", "", "", dep["File"].to_numpy())])
    img = img_dir(first, "comparison") / f"{base}.png"
    save_figure(img, dpi, plot_comparison, *lc["args"], **lc.get("kw", {}))
    return base


# ============================================================
# Plots (Figure API only, no pyplot)
# ============================================================
def plot_sym_antisym(fig: Figure, loop: pd.DataFrame, col: str, unit: str, title: str):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    for branch, ls, color in (("down", "-", "C0"), ("up", "--", "C1")):
        part = loop[loop[BRANCH] == branch]
        B = part[FIELD_COL].to_numpy() / OE_PER_T
        ax1.plot(B, part[f"{col}_sym"], ls, color=color, lw=1.6, label=f"sym ({branch})")
        ax2.plot(B, part[f"{col}_antisym"], ls, color=color, lw=1.6, label=f"antisym ({branch})")
    name = short_name(col)
    ax1.set_ylabel(f"{name} sym [{unit}]")
    ax2.set_ylabel(f"{name} antisym [{unit}]")
    ax2.set_xlabel("Magnetic field [T]")
    ax2.axhline(0, color="0.7", lw=0.8, zorder=0)
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)


RH_QUANTITIES = ("X", "Y", "R", "theta")


def harmonic_quantity(df: pd.DataFrame, cols: list, n: int, quantity: str):
    """X (Re), Y (Im), R (magnitude) or theta (phase in degrees) of harmonic ``n`` from the
    value columns ``cols`` of a sweep. Returns (values, label) or None if the harmonic is absent."""
    key = {1: "1st", 2: "2nd", 3: "3rd"}[n]
    re_c = next((c for c in cols if c.startswith("ReZ") and key in c), None)
    im_c = next((c for c in cols if c.startswith("ImZ") and key in c), None)
    if re_c is None or im_c is None or re_c not in df.columns:
        return None
    x, y = df[re_c].to_numpy(float), df[im_c].to_numpy(float)
    unit = re.search(r"\[(.*?)\]", re_c).group(1)
    if quantity == "X":
        return x, f"X {key} [{unit}]"
    if quantity == "Y":
        return y, f"Y {key} [{unit}]"
    if quantity == "R":
        return np.hypot(x, y), f"R {key} [{unit}]"
    return np.degrees(np.arctan2(y, x)), f"theta {key} [deg]"


def harmonic_error(df: pd.DataFrame, cols: list, n: int, quantity: str):
    """Standard error of ``harmonic_quantity`` from the ``... sem [..]`` columns (averaged
    steps), propagated for R and theta (deg). None if there are no such columns."""
    key = {1: "1st", 2: "2nd", 3: "3rd"}[n]
    re_c = next((c for c in cols if c.startswith("ReZ") and key in c), None)
    im_c = next((c for c in cols if c.startswith("ImZ") and key in c), None)
    if re_c is None or im_c is None:
        return None
    sx_c, sy_c = (re.sub(r"\s*\[", " sem [", c, count=1) for c in (re_c, im_c))
    if sx_c not in df.columns or sy_c not in df.columns:
        return None
    x, y = df[re_c].to_numpy(float), df[im_c].to_numpy(float)
    sx, sy = df[sx_c].to_numpy(float), df[sy_c].to_numpy(float)
    if quantity == "X":
        return sx
    if quantity == "Y":
        return sy
    r = np.maximum(np.hypot(x, y), 1e-300)
    if quantity == "R":
        return np.hypot(x * sx, y * sy) / r
    return np.degrees(np.hypot(y * sx, x * sy) / r ** 2)


def plot_rh(fig: Figure, res: FileResult, harmonics: list, quantity: str, title: str = "",
            show: str = "continuous", errorbars: bool = False):
    """R(H): down (+B -> -B) and up sweep of the selected harmonic(s) and quantity
    (X/Y/R/theta) against the field in Oe (several harmonics: one panel each).
    ``show``: "continuous", "steps" (averaged steps only) or "both" (steps over continuous)."""
    fig.clear()
    items = [(n, harmonic_quantity(res.down_raw, res.value_cols, n, quantity)) for n in harmonics]
    items = [(n, d) for n, d in items if d is not None]
    if not items:
        return
    axes = fig.subplots(len(items), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (n, (_, label)) in zip(axes, items):
        if res.is_steps:            # a steps file on its own
            st, cont, show = res, None, "steps"
        else:
            st, cont = res.steps, res
            if show != "continuous" and st is None:
                show = "continuous"
        for src, kind in ((cont, "continuous"), (st, "steps")):
            if src is None or show not in (kind, "both"):
                continue
            both = show == "both"
            for raw, name, color in ((src.down_raw, "down", "C0"), (src.up_raw, "up", "C1")):
                v = harmonic_quantity(raw, src.value_cols, n, quantity)
                if v is None or not len(raw):
                    continue
                lab = f"{name} ({kind})" if both else name
                err = harmonic_error(raw, src.value_cols, n, quantity) if errorbars and kind == "steps" else None
                if err is not None:
                    ax.errorbar(raw[FIELD_COL], v[0], yerr=err, fmt="none", ecolor=color, elinewidth=0.9,
                                capsize=2, zorder=2)
                if kind == "steps":
                    ax.plot(raw[FIELD_COL], v[0], "o" if both else "-o", ms=5 if both else 3, lw=1.0,
                            color=color, mec="k", mew=0.6, label=lab)
                else:
                    ax.plot(raw[FIELD_COL], v[0], "-", lw=0.8 if both else 1.0, alpha=0.6 if both else 1,
                            color=color, label=lab)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Magnetic field [Oe]")
    title = title or res.path.stem
    fd = res.meta.get("Filter delay corrected") if not res.is_steps and show != "steps" else None
    if fd:      # check: down and up sweep should lie on top of each other outside hysteresis
        title += f"\nfilter delay corrected: {fd}"
    axes[0].set_title(title, fontsize=10)


def plot_raw(fig: Figure, res: FileResult, col: str):
    fig.clear()
    ax = fig.add_subplot()
    for raw, branch, color in ((res.down_raw, "down", "C0"), (res.up_raw, "up", "C1")):
        ax.plot(raw[FIELD_COL] / OE_PER_T, raw[col], ".", ms=2.5, alpha=0.35, color=color,
                label=f"{branch}: measured")
        part = res.loop[res.loop[BRANCH] == branch]
        ax.plot(part[FIELD_COL] / OE_PER_T, part[f"{col}_raw"], "-", lw=1.4, color=color,
                label=f"{branch}: on grid")
    ax.set_xlabel("Magnetic field [T]")
    ax.set_ylabel(f"{short_name(col)} [{col_unit(res, col)}]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{res.path.stem} – raw data", fontsize=10)


def plot_rt(fig: Figure, items: list, marks: list):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    unit = items[0][1]["unit"] if items else "Ω"
    sym = "ρ" if unit == "µΩ cm" else "R"
    for k, (rt, d) in enumerate(items):
        color = f"C{k % 10}"
        ax1.plot(d["T"], d["y"], ".", ms=1.5, alpha=0.3, color=color)
        ax1.plot(d["grid"], d["val"], "-", lw=1.3, color=color, label=rt.label)
        ax2.plot(d["grid"], d["der"], "-", lw=1.3, color=color, label=rt.label)
    for T in marks:
        for ax in (ax1, ax2):
            ax.axvline(T, color="C3", ls="--", lw=0.8, alpha=0.5, zorder=0)
    ax1.set_ylabel(f"{sym} [{unit}]")
    ax2.set_ylabel(f"d{sym}/dT [{unit}/K]")
    ax2.set_xlabel("T [K]")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    if items and len(items) <= 10:
        ax1.legend(fontsize=8)
    if marks:
        ax1.set_title("red dashed: temperatures of the loaded field sweeps", fontsize=9)


def plot_heating(fig: Figure, res: FileResult, rt: RTCurve, out: pd.DataFrame, fit: dict, window: float):
    fig.clear()
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5])
    ax_rt = fig.add_subplot(gs[:, 0])
    ax_dt = fig.add_subplot(gs[0, 1])
    ax_ph = fig.add_subplot(gs[1, 1], sharex=ax_dt)

    T0, R0, dRdT, mask = fit["T0"], fit["R0"], fit["dRdT"], fit["mask"]
    ax_rt.plot(rt.T, rt.R, ".", ms=2, color="0.6", label=f"R(T): {rt.label}")
    ax_rt.plot(rt.T[mask], rt.R[mask], ".", ms=3, color="C3", label="fit range")
    span = max(3 * window, np.ptp(rt.T[mask]))
    tt = np.linspace(T0 - span, T0 + span, 50)
    ax_rt.plot(tt, R0 + dRdT * (tt - T0), "-", color="C3", lw=1.2, label=f"dR/dT = {dRdT:.3g} Ω/K")
    ax_rt.axvline(T0, color="C3", ls=":", lw=1)
    ax_rt.set_xlabel("T [K]")
    ax_rt.set_ylabel("R [Ω]")
    ax_rt.grid(True, alpha=0.3)
    ax_rt.legend(fontsize=8)

    for branch, ls, color in (("down", "-", "C0"), ("up", "--", "C1")):
        part = out[out[BRANCH] == branch]
        B = part[FIELD_COL].to_numpy() / OE_PER_T
        ax_dt.plot(B, part["dT_2w [K]"], ls, color=color, lw=1.5, label=branch)
        ax_ph.plot(B, part["Phase 3f [deg]"], ls, color=color, lw=1.2, label=branch)
    ax_dt.set_ylabel("ΔT₂ω [K]")
    ax_ph.set_ylabel("Phase 3f [°]")
    ax_ph.set_xlabel("Magnetic field [T]")
    for ax in (ax_dt, ax_ph):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.ticklabel_format(axis="y", useOffset=False)
    ph = out["Phase 3f [deg]"].to_numpy()
    if np.isfinite(ph).any() and np.nanmax(ph) - np.nanmin(ph) < 2:   # almost constant phase
        mid = float(np.nanmedian(ph))
        ax_ph.set_ylim(mid - 5, mid + 5)
    fig.suptitle(f"{res.path.stem}:  T = {T0:.2f} K,  I = {fit['I'] * 1e6:.3g} µA", fontsize=10)


def plot_hall(fig: Figure, items: list, unit: str, bmin_T: float, col: str):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    bmax = 0.0
    for k, (res, c) in enumerate(items):
        for br, ls in (("down", "-"), ("up", "--")):
            # one measurement: down and up in two colours; several: one colour each, up dashed
            color = ({"down": "C0", "up": "C1"}[br]) if len(items) == 1 else f"C{k % 10}"
            m = c[BRANCH] == br
            B = c["B"][m] / OE_PER_T
            lab = f"{res.path.stem} {br}" if len(items) == 1 else (res.path.stem if br == "down" else None)
            ax1.plot(B, c["anti"][m], ls, color=color, lw=1.3, label=lab)
            if c["corr"] is not None:
                ax2.plot(B, c["corr"][m], ls, color=color, lw=1.3, label=lab)
        bmax = max(bmax, float(np.nanmax(np.abs(c["B"]))) / OE_PER_T)
        if c["fit"] is None:                     # nothing fitted yet: only the signal
            ax2.text(0.5, 0.5, "no normal Hall fit yet", ha="center", va="center", transform=ax2.transAxes)
            continue
        m = c[BRANCH] == "up"
        ax1.plot(c["B"][m] / OE_PER_T, c["fit"][m], ":", color="k", lw=1.1,
                 label="fit normal Hall" if k == 0 else None)
    if bmax > bmin_T:
        for ax in (ax1, ax2):
            ax.axvspan(bmin_T, bmax, color="C3", alpha=0.07, lw=0)
            ax.axvspan(-bmax, -bmin_T, color="C3", alpha=0.07, lw=0)
    name = short_name(col)
    ax1.set_ylabel(f"{name} antisym [{unit}]")
    ax2.set_ylabel(f"antisym − R₀·B [{unit}]")
    ax2.set_xlabel("Magnetic field [T]")
    ax2.axhline(0, color="0.7", lw=0.8, zorder=0)
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
        if len(items) <= 10 and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    phis = sorted({c.get("phi", 0.0) for _r, c in items})
    ax1.set_title("φ = " + ", ".join(f"{p:g}°" for p in phis[:6]) + (" …" if len(phis) > 6 else "")
                  + f"   fit range |B| ≥ {bmin_T:g} T (shaded red)", fontsize=9)


def plot_comparison(fig: Figure, curves: list, unit: str, ylabel: str, param: str, offset: float,
                    branches: str, dep: pd.DataFrame, fit, loglog: bool, b0_oe,
                    right: dict | None = None, show_right: bool = True, style: dict | None = None,
                    title: str = "", dep_fit_res: dict | None = None, xlim2: tuple | None = None):
    """``right``: second signal on a right y-axis of the left plot (dict curves, unit, ylabel;
    same colours, thinner and semi-transparent); ``show_right``: show the right plot
    (values vs. parameter) or give the whole width to the left plot.
    ``style``: colour map, line width and style (see DEFAULT_STYLE); up and down share the
    down settings if ``same_updown``."""
    st = {**DEFAULT_STYLE, **(style or {})}
    cmap = get_cmap(st["cmap"], st["reverse"])
    ls_dn = LINESTYLES.get(st["ls"], "-")
    lw_dn = float(st["lw"])
    ls_up = ls_dn if st["same_updown"] else LINESTYLES.get(st["ls_up"], "--")
    lw_up = lw_dn if st["same_updown"] else float(st["lw_up"])
    fig.clear()
    if title:
        fig.suptitle(title, fontsize=11)
    if show_right:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
    else:
        ax1 = fig.add_subplot()
        ax2 = None
    pname, punit = PARAMS[param]

    norm, ps = param_norm([c["p"] for c in curves])
    use_cbar = norm is not None
    lf = list(st["legend_fields"])
    if "phi" not in lf and any(c.get("phi_txt") for c in curves):
        lf.append("phi")              # a rotated curve must always be recognisable
    labels, common = legend_labels(curves, param, lf, st["legend_common"])
    head = legend_head(st, common)     # legend title: note + common values
    for k, c in enumerate(curves):
        color = color_for(k, len(curves), cmap, norm, ps)
        lab = labels[k]
        first = True
        for br, ls, lw in (("down", ls_dn, lw_dn), ("up", ls_up, lw_up)):
            if branches not in ("both", br):
                continue
            m = c[BRANCH] == br
            ax1.plot(c["B"][m] / OE_PER_T, c["y"][m] + k * offset, ls, color=color, lw=lw,
                     label=lab if first else None)
            first = False
    if ax2 is not None and b0_oe is not None:     # field at which the right plot reads the values
        ax1.axvline(b0_oe / OE_PER_T, ls="--", color="0.35", lw=1.0, zorder=0.5)
    ax1.set_xlabel("Magnetic field [T]")
    ax1.set_ylabel(f"{ylabel} [{unit}]" + (f"  (+ offset {offset:g})" if offset else ""))
    ax1.grid(True, alpha=0.3)
    if right and right.get("curves"):
        axr = ax1.twinx()
        cols, fixed = right_colors(st, len(right["curves"]), cmap, norm, ps)
        for c, color in zip(right["curves"], cols):
            for br, ls, lw in (("down", ls_dn, lw_dn), ("up", ls_up, lw_up)):
                if branches in ("both", br):
                    m = c[BRANCH] == br
                    axr.plot(c["B"][m] / OE_PER_T, c["y"][m], ls, color=color, lw=0.6 * lw, alpha=0.55)
        style_right_axis(axr, f"{right['ylabel']} [{right['unit']}]", fixed)
    if use_cbar:
        add_colorbar(fig, ax1, norm, cmap, f"{pname} [{punit}]" if punit else pname)
    draw_legend(ax1, len(curves), st, head)     # legend off: note and common values as a text box
    if branches == "both" and not st["same_updown"]:
        names = {v: k for k, v in LINESTYLES.items()}
        ax1.set_title(f"{names.get(ls_dn, ls_dn)}: down,  {names.get(ls_up, ls_up)}: up", fontsize=9)
    if ax2 is None:
        return

    if dep is not None and len(dep):
        x = dep["x"].to_numpy(float)
        y = dep["y"].to_numpy(float)
        xlabel = f"{pname} [{punit}]" if punit else pname
        # x range of the right plot (xlim2 = (lo, hi), None: from the data); the fit is drawn over all of it
        x_lo = xlim2[0] if xlim2 and xlim2[0] is not None else float(np.nanmin(x))
        x_hi = xlim2[1] if xlim2 and xlim2[1] is not None else float(np.nanmax(x))
        if loglog:
            ok = x > 0
            pos, neg = ok & (y > 0), ok & (y < 0)
            if pos.any():
                ax2.loglog(x[pos], y[pos], "o", color="C0", label="value > 0")
            if neg.any():
                ax2.loglog(x[neg], -y[neg], "o", mfc="none", color="C0", label="value < 0")
            if fit:
                xx = np.geomspace(x[ok].min(), x[ok].max(), 50)
                err = "" if np.isnan(fit["err"]) else f" ± {fit['err']:.2f}"
                ax2.loglog(xx, np.exp(fit["ln_a"]) * xx ** fit["n"], "-", color="C3",
                           label=f"fit: n = {fit['n']:.2f}{err}")
            ax2.set_xscale("log")
            ax2.set_yscale("log")
            ax2.xaxis.set_major_formatter(ScalarFormatter())
            ax2.xaxis.set_minor_formatter(ScalarFormatter())
            if dep_fit_res:
                a, b = (x_lo, x_hi) if xlim2 else dep_fit_res["range"]
                xx = np.geomspace(a, b, 200) if 0 < a < b else np.array([])
                yy = np.abs(dep_fit_eval(dep_fit_res, xx))     # |S| on log axes
                ax2.loglog(xx[yy > 0], yy[yy > 0], "--", color="C2", label=dep_fit_res["kind"].split(":")[0])
            ax2.set_ylabel(f"|S| [{unit}]")
            ax2.legend(fontsize=8)
            if xlim2 and 0 < x_lo < x_hi:
                ax2.set_xlim(x_lo, x_hi)
        else:
            order = np.argsort(x)
            ax2.plot(x[order], y[order], "o" if dep_fit_res else "o-", color="C0", lw=1.2)
            if dep_fit_res:
                a, b = dep_fit_res["range"]
                xx = np.linspace(x_lo, x_hi, 400)
                inside = (xx >= a) & (xx <= b)
                r2 = "" if np.isnan(dep_fit_res["r2"]) else f", R² = {dep_fit_res['r2']:.4f}"
                ax2.plot(xx[inside], dep_fit_eval(dep_fit_res, xx[inside]), "-", color="C3", lw=1.2,
                         label=f"{dep_fit_res['kind']}{r2}" + chr(10) + dep_fit_res["text"])
                if not inside.all():     # fit range only part of the data: extension dotted, range shaded
                    yy = dep_fit_eval(dep_fit_res, xx)
                    ax2.plot(np.where(inside, np.nan, xx), np.where(inside, np.nan, yy), ":", color="C3", lw=1.0)
                    ax2.axvspan(a, b, color="C3", alpha=0.07, lw=0)
                ax2.legend(fontsize=7)
            ax2.axhline(0, color="0.7", lw=0.8, zorder=0)
            ax2.set_ylabel(f"S [{unit}]")
            if xlim2 and x_lo < x_hi:
                ax2.set_xlim(x_lo, x_hi)
        ax2.set_xlabel(xlabel)
        ax2.grid(True, which="both", alpha=0.3)
        where = f"value at B = {b0_oe / OE_PER_T:g} T" if b0_oe is not None else "maximum |S| in the loop"
        ax2.set_title(where, fontsize=9)
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "no parameter values\nfor this plot", ha="center", va="center", color="0.55")


# ============================================================
# Evaluation of one file
# ============================================================
def frequency_of(header: dict, df: pd.DataFrame):
    return header.get("f_Hz") or column_mean(df, FREQ_COL)


def process_path(path: Path, s: Settings, log=print) -> list:
    """Evaluate one file. If the measurement was restarted in the same file, s.restart
    decides: 'last' = last evaluable section, 'each' = every section separately (as
    <name>_part<k>), 'all' = everything together. Returns a list of results
    (FileResult for sweeps, RTCurve for R(T) curves)."""
    path = Path(path)
    segs = read_segments(path, delay=s.correct_delay, log=log)
    devs = list(dict.fromkeys(g.get("device") for g in segs))
    if devs != [None]:          # lock-in program: every lock-in is a measurement of its own
        results, errors = [], []
        for d in devs:
            dsegs = [g for g in segs if g.get("device") == d]
            role = dsegs[0].get("role") or ""
            sd = s
            choice = (s.device_geometry or {}).get(d)
            if choice == "skip":
                log(f"  — lock-in {d}: skipped (user choice)")
                continue
            if choice in ("xx", "xy"):
                role = choice
                sd = replace(s, geometry=choice)
            elif role in ("xx", "xy"):
                sd = replace(s, geometry=role)
            _add_rotated_columns(path, d, dsegs)
            vpath = path.with_name(f"{path.stem}_{d}{'_' + role if role else ''}{path.suffix}")
            log(f"  — lock-in {d}{' (' + role + ')' if role else ''} → {vpath.stem}")
            try:
                results += _process_segments(vpath, dsegs, sd, log)
            except ValueError as e:
                errors.append(f"{d}: {e}")
                log(f"  WARNING: lock-in {d} cannot be evaluated: {e}")
        if not results:
            raise ValueError("; ".join(errors) or "No lock-in can be evaluated.")
        if not zi_lockin_is_steps(path):
            _attach_steps(path, results, s, log)
        return results
    return _process_segments(path, segs, s, log)


def _add_rotated_columns(path: Path, serial: str, dsegs: list):
    """Lock-in program file: add the 1st-harmonic voltage in the phase of the current (R = Re(V/I))
    and its quadrature part as extra signals (``ROT_R``, ``ROT_Q``); Re/Im stay unchanged."""
    from . import zi_lockin
    meta = zi_lockin.read_meta(path)
    dev = next((d for d in zi_lockin.devices(path, meta) if d["serial"] == serial), None)
    if dev is None or 1 not in dev["harmonics"]:
        return
    n = 1
    for g in dsegs:
        df = g["df"]
        if all(c in df.columns for c in CURRENT_COLS + ALL_COLUMNS[5:7]):
            rot = zi_lockin.rotate_to_current(df, [(ALL_COLUMNS[5], ALL_COLUMNS[6])], CURRENT_COLS, [n])
            df[ROT_R], df[ROT_Q] = rot[ALL_COLUMNS[5]], rot[ALL_COLUMNS[6]]


_VIRTUAL = re.compile(r"_(DEV\d+(?:_[A-Za-z]+)?|part\d+)$")


def real_path(path) -> Path:
    """File behind the name of an evaluated measurement: one lock-in of a lock-in program file
    is called '<file>_DEV30985_xx.h5', one section '<file>_part2.dat' (see :func:`process_path`);
    those names exist only in evalprog and the database. Returns the file on disk (unchanged
    path if it exists or nothing matches)."""
    p = Path(path)
    if p.exists():
        return p
    stem = _VIRTUAL.sub("", p.stem)
    q = p.with_name(stem + p.suffix)
    return q if stem != p.stem and q.exists() else p


def zi_lockin_is_steps(path: Path) -> bool:
    from . import zi_lockin
    return zi_lockin.is_steps_file(path)


def _attach_steps(path: Path, results: list, s: Settings, log=print):
    """Evaluate the averaged steps of the same measurement (group 'steps' or ``*_steps.csv``)
    and attach them as ``FileResult.steps`` to the matching lock-in result."""
    from dataclasses import replace
    try:
        segs = _zi_segments(path, steps=True)
    except Exception as e:      # steps are optional
        log(f"  WARNING: steps cannot be read: {e}")
        return
    s2 = replace(s, write_files=False, make_plots=False, min_points=min(s.min_points, 5))
    for r in results:
        dev = next((d for d in dict.fromkeys(g.get("device") for g in segs)
                    if d and f"_{d}" in r.path.stem), None)
        dsegs = [g for g in segs if g.get("device") == dev]
        if not dsegs:
            continue
        _add_rotated_columns(path, dev, dsegs)
        try:
            r.steps = _process_segments(r.path, dsegs[-1:], s2, lambda m: None)[0]
            log(f"  steps: {len(r.steps.down_raw)} down / {len(r.steps.up_raw)} up")
        except ValueError as e:
            log(f"  WARNING: steps of {dev} cannot be evaluated: {e}")


def _process_segments(path: Path, segs: list, s: Settings, log=print) -> list:
    short = [g for g in segs if len(g["df"]) < 10]
    segs = [g for g in segs if len(g["df"]) >= 10]
    if short:
        log(f"  WARNING: {len(short)} section(s) with < 10 points ignored.")
    if not segs:
        raise ValueError("Too few valid data points.")
    n = len(segs)
    for g in segs:
        if g["gap_note"]:
            log(f"  WARNING: {g['gap_note']} from line {g['start']} – measurement interrupted?")

    if n == 1:
        return [process_df(path, segs[0]["df"], segs[0]["header"], s, log)]

    log(f"  WARNING: file contains {n} sections – measurement was restarted in the same file:")
    for k, g in enumerate(segs, 1):
        log(f"    section {k}: from line {g['start']}, {len(g['df'])} points ({g['reason']})")

    if s.restart == "all":
        log("  → all sections are evaluated together")
        df = pd.concat([g["df"] for g in segs], ignore_index=True)
        return [process_df(path, df, segs[0]["header"], s, log,
                           note=f"all {n} sections together (measurement restarted in the same file)")]

    if s.restart == "each":
        results = []
        for k, g in enumerate(segs, 1):
            vpath = path.with_name(f"{path.stem}_part{k}{path.suffix}")
            log(f"  — section {k} → {vpath.stem}")
            try:
                results.append(process_df(vpath, g["df"], g["header"], s, log,
                                          note=f"section {k} of {n} from {path.name} (from line {g['start']})"))
            except ValueError as e:
                log(f"  WARNING: section {k} cannot be evaluated: {e}")
        if not results:
            raise ValueError("No section can be evaluated.")
        return results

    for k in range(n, 0, -1):            # 'last': from the last section backwards
        g = segs[k - 1]
        buf: list = []
        try:
            res = process_df(path, g["df"], g["header"], s, buf.append,
                             note=f"section {k} of {n} (from line {g['start']}); "
                                  f"measurement restarted in the same file, other sections discarded")
        except ValueError as e:
            log(f"  section {k} cannot be evaluated ({e}) – trying the previous one")
            continue
        log(f"  → using section {k} of {n}")
        for m in buf:
            log(m)
        return [res]
    raise ValueError("No section can be evaluated.")


def _fallback_current(header: dict, s: Settings, log) -> dict:
    """Header without ``I=`` (old LabVIEW files): I = j·w·t from the current density of the header and
    the sample cross-section, otherwise U / R if both are in the header. Without either, no current
    is known (voltage only)."""
    if header.get("I") or header.get("resistance"):
        return header
    j = header.get("j")
    if j and s.w_um > 0 and s.t_um > 0:
        I = j * s.w_um * 1e-6 * s.t_um * 1e-6
        log(f"  Current not in the header: I = j·w·t = {I:.4e} A")
        return {**header, "I": I}
    if header.get("U_V") and header.get("R"):
        return {**header, "I": header["U_V"] / header["R"]}
    return header


def process_df(path: Path, df: pd.DataFrame, header: dict, s: Settings, log=print, note=None):
    if s.values in ("voltage", "resistance"):
        header = {**header, "resistance": s.values == "resistance"}
    header = _fallback_current(header, s, log)
    add_polar(df)
    if header.get("resistance"):
        log("  Old LabVIEW file: values taken as resistances (Ω, assumed from their size), "
            "not divided by a current again; current unknown.")
    parts = []
    if "f_Hz" in header:
        parts.append(f"f = {header['f_Hz']:g} Hz")
    if "U_V" in header:
        parts.append(f"U = {header['U_V']:g} V")
    if "I" in header:
        parts.append(f"I = {header['I']:.4e} A")
    if "R" in header:
        parts.append(f"R = {header['R']:g} Ω")
    if parts:
        log("  Header: " + ", ".join(parts))
    kind = classify(df, s.field_step)
    if kind == "rt":
        return process_rt(path, df, header, s, log, note)
    if kind == "rphi":
        return process_rphi(path, df, header, s, log, note)
    return process_sweep(path, df, header, s, log, note)


def process_rt(path: Path, df: pd.DataFrame, header: dict, s: Settings, log=print, note=None) -> RTCurve:
    if RE1 not in df.columns:
        raise ValueError("R(T) file contains no ReZ 1f column.")
    resistive = bool(header.get("resistance"))
    I = 1.0 if resistive else determine_current(df, header, s.current_source)[0]
    f_Hz, angle = frequency_of(header, df), column_mean(df, ANGLE_COL)
    rt = make_rt(path, df[TEMP_COL], df[RE1] / I,
                 "measurement file, values already resistance (assumed Ω)" if resistive
                 else f"measurement file, R = ReZ1f / I (I = {I:.4e} A)",
                 B_oe=column_mean(df, FIELD_COL), angle=angle, current_A=header.get("I") if resistive else I,
                 rho_factor=rho_factor_from(s), f_Hz=f_Hz,
                 signals={c: df[c].to_numpy(float) for c in VOLTAGE_COLS if c in df.columns},
                 orientation=getattr(s, "orientation", None))
    j, j_src = current_density(header.get("I") if resistive else I, header, s)
    meta = base_meta(path, "R(T) curve", header, s, header.get("I") if resistive else I, j, j_src, f_Hz, angle)
    meta["Temperature [K]"] = f"{rt.T.min():.3f} … {rt.T.max():.3f}"
    meta["Magnetic field [T]"] = f"{(rt.B_oe or 0) / OE_PER_T:.4g} (mean)"
    meta["Resistance"] = "R = ReZ 1st Harm / I"
    meta["Section"] = note
    if header.get("filter_delay"):
        meta["Filter delay corrected"] = header["filter_delay"]
    rt.meta = meta

    if s.write_files:
        cols = [("T", "K", "", rt.T), ("R", "Ohm", path.stem, rt.R)]
        if rt.rho_factor:
            cols.append(("rho", "µOhm cm", path.stem, rt.R * rt.rho_factor * RHO_OHM_M_TO_UOHM_CM))
        write_origin(out_dir(path) / f"{path.stem}_RT.csv", {**meta, "Content": "R(T) raw data, sorted by T"}, cols)
        log(f"  saved: output/{path.stem}_RT.csv")
    log(f"  → R(T) curve: {rt.T.min():.2f} … {rt.T.max():.2f} K, B = {fmt((rt.B_oe or 0) / OE_PER_T, '.3g')} T, "
        f"R = {rt.R[0]:.4g} Ω ({rt.T[0]:.1f} K) … {rt.R[-1]:.4g} Ω ({rt.T[-1]:.1f} K)")
    return rt


def process_sweep(path: Path, df: pd.DataFrame, header: dict, s: Settings, log=print, note=None) -> FileResult:
    log(f"  → field sweep: {len(df)} data points, field {df[FIELD_COL].min():.0f} … {df[FIELD_COL].max():.0f} Oe")
    T_K = column_mean(df, TEMP_COL)
    if T_K is not None:
        log(f"  Temperature: {T_K:.3f} K (± {df[TEMP_COL].std():.3f} K)")
    angle = column_mean(df, ANGLE_COL)
    f_Hz = frequency_of(header, df)

    volt_cols = [c for c in VOLTAGE_COLS if c in df.columns]
    if not volt_cols:
        raise ValueError("No harmonic columns found in the file.")
    # |Z| and Phi are nonlinear in Re/Im: they are not symmetrised themselves but formed from the
    # symmetrised Re and Im (see add_polar_loop); the raw data carry them directly
    phi_cols = [c for c in PHI_COLS if c in df.columns]
    volt_cols = [c for c in volt_cols if c not in MAG_COLS]

    resistive = bool(header.get("resistance"))
    try:
        if resistive:
            if not header.get("I"):
                raise ValueError("Values are already resistance (old LabVIEW file), current unknown.")
            current, I_hdr, I_meas = header["I"], header["I"], None
            log(f"  Current: {current:.4e} A (from the offsets in the settings line; values are already Ω)")
        else:
            current, I_hdr, I_meas = determine_current(df, header, s.current_source)
            log(f"  Current: {current:.4e} A ({'header' if s.current_source == 'header' else 'measured'})")
        if I_hdr and I_meas:
            dev = abs(I_meas - I_hdr) / I_hdr
            if dev > 0.05:
                log(f"  WARNING: measured current ({I_meas:.4e} A) deviates by {dev:.0%} from the header "
                    f"(RMS vs. amplitude?)")
    except ValueError as e:
        if s.mode == "rho" and not resistive:
            raise
        current = None
        log(f"  WARNING: {e} R, rho, heating and current scaling are not possible for this file.")

    factor = rho_factor_from(s)
    if s.mode == "rho":
        if factor is None:
            raise ValueError("Sample dimensions missing for rho.")
        df, cols = to_resistivity(df, 1.0 if resistive else current, factor)
        cols = [c for c in cols if not c.startswith("|Z|")]
        unit = "µΩ cm"
        suffix = f"rho_{s.geometry}_uOhmcm"
    else:
        cols = volt_cols
        unit = "Ω" if resistive else "V"
        suffix = "R" if resistive else "V"

    down, up, notes = split_loop(df, s.field_step, s.min_points)
    for n in notes:
        log(f"  WARNING: {n}")
    log(f"  down sweep: {len(down)} points, up sweep: {len(up)} points")

    steps = bool(header.get("steps"))
    if steps:
        loop0 = symmetrize_steps(down, up, volt_cols)
        grid = np.sort(loop0[FIELD_COL].unique())
        n_ip = int(loop0["mirror_interp"].sum())
        log(f"  Steps: {len(grid)} field values, used as measured (no grid)"
            + (f"; at {n_ip} steps no step at -B exists, partner interpolated between neighbours" if n_ip else ""))
    else:
        grid = symmetric_grid(down, up, s.field_step)
        log(f"  Field grid: ±{grid[-1]:.0f} Oe in {s.field_step:g} Oe steps ({len(grid)} points)")
    loop = make_loop(down, up, grid, s, cols, steps)
    vloop = loop if s.mode == "voltage" else make_loop(down, up, grid, s, volt_cols, steps)
    mags, phis = add_polar_loop(loop, cols)
    if vloop is not loop:
        add_polar_loop(vloop, volt_cols)
    cols = cols + mags + phis

    j, j_src = current_density(current, header, s)
    meta = base_meta(path, "Field sweep (loop)", header, s, current, j, j_src, f_Hz, angle)
    meta["Section"] = note
    if T_K is not None:
        meta["Temperature [K]"] = f"{T_K:.3f} ± {df[TEMP_COL].std():.3f}"
    meta["Magnetic field [T]"] = f"{grid[0] / OE_PER_T:g} … {grid[-1] / OE_PER_T:g}"
    meta["Field grid"] = (f"averaged steps at their set fields (no interpolation); {len(down)} / {len(up)} steps down / up"
                          if steps else
                          f"{s.field_step:g} Oe; {METHODS[s.method]}; {len(down)} / {len(up)} points down / up")
    meta["Symmetrisation"] = "sym(B) = [S_down(B) + S_up(-B)] / 2;  antisym(B) = [S_down(B) - S_up(-B)] / 2"
    if header.get("filter_delay") and not steps:
        meta["Filter delay corrected"] = header["filter_delay"]

    tag = tag_of(T_K, current, f_Hz, angle)
    csv_path = None
    if s.write_files:
        csv_path = fit_path(out_dir(path) / f"{path.stem}_sym_antisym_{suffix}.csv")
        write_origin(csv_path, {**meta, "Content": f"symmetrised loop in {unit} (branch down: +B → -B; up: -B → +B)"},
                     field_columns(loop[FIELD_COL]) + df_columns(loop, tag))
        if s.make_plots:
            plotdir = img_dir(path)
            save, data = (save_figure_later, loop.copy()) if s.plots_later else (save_figure, loop)
            for c in cols:
                save(plotdir / f"{path.stem}_{safe_name(c)}_sym_antisym.png", s.dpi,
                            plot_sym_antisym, data, c, "°" if c in PHI_COLS else unit, f"{path.stem}   ({tag})"
                            + (f"\nfilter delay corrected: {meta['Filter delay corrected']}"
                               if meta.get("Filter delay corrected") else ""))
            log(f"  {len(cols)} plots {'are being written to' if s.plots_later else 'saved in'} "
                f"output/figures/{plotdir.name}/")

    keep = [FIELD_COL] + cols + [c for c in down.columns if " sem [" in c]
    return FileResult(
        path=path, unit=unit, value_cols=cols, loop=loop, vloop=vloop,
        down_raw=down[keep].copy(), up_raw=up[keep].copy(), csv_path=csv_path,
        current_A=current, T_K=T_K, f_Hz=f_Hz, angle=angle, field_step=s.field_step,
        geometry=s.geometry, rho_factor=factor, meta=meta, j_Am2=j, is_steps=steps,
        orientation=s.orientation, resistive=resistive,
    )


# ============================================================
# Parts in evalprog.core.rh (imported last: they take the helpers above from this module)
# ============================================================
from .rh.orientation import *  # noqa: E402,F401,F403
from .rh.orientation import (_AX_VEC, _ORIENT_KEYS, _ORIENT_NAME, _SERIES_NAMES, _SERIES_TOL,  # noqa: E402,F401
                             _axis_token, _direction_vec)
from .rh.rt_curves import *  # noqa: E402,F401,F403
from .rh.rt_curves import _RTLegend  # noqa: E402,F401
from .rh.heating import *  # noqa: E402,F401,F403
from .rh.hall import *  # noqa: E402,F401,F403
from .rh.rphi import *  # noqa: E402,F401,F403
