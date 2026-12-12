"""Reading lock-in measurements for the Relaxation and f-Sweep tabs.

Sources (all give :class:`Series` objects with complex harmonics):

* LabVIEW harmonics files (Zurich lock-ins, columns as ``harmonics.ALL_COLUMNS``:
  time, T, field, angle, frequency, ReZ/ImZ 1st..3rd harmonic, Re/Im I),
* files of the Python lock-in program (``.h5`` or the CSV copy, also ``*_steps.csv``;
  one series per lock-in and excitation current, see ``zi_lockin``). Relaxation files
  carry the root attribute ``t_field_reached`` (unix time when the target field was
  reached), used as t = 0,
* frequency scans of the lock-in program's sweeper (``*_Fscan_<DEV>.csv``: comment
  lines, then ``f_Hz, abs, phase_deg`` of Z = V/I or V).

Quantities: X (in phase), Y (quadrature), R = |S|, theta = phase in degrees, of the
voltage V or of Z = V / I (current of the 1st harmonic) of harmonic n.
"""

from __future__ import annotations

from evalprog import errlog

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from evalprog.core import harmonics as hh

QUANTITIES = {"X": "X (in phase)", "Y": "Y (quadrature)", "R": "R = |S|", "theta": "θ (phase)"}
SIGNALS = {"V": "voltage V", "Z": "Z = V / I"}
HARM_NAMES = {1: "1st", 2: "2nd", 3: "3rd"}
_ids = itertools.count(1)


@dataclass(eq=False)          # identity: series hold arrays
class Series:
    path: Path
    label: str
    t: np.ndarray                  # time stamp (s), absolute or relative
    T: np.ndarray                  # temperature (K)
    H: np.ndarray                  # field (T)
    f: np.ndarray                  # reference frequency (Hz)
    V: dict                        # harmonic -> complex voltage (or Z for an Fscan file)
    V_err: dict = field(default_factory=dict)   # harmonic -> (sigma_x, sigma_y) (averaged steps)
    I: np.ndarray | None = None    # complex current (A) or None
    meta: dict = field(default_factory=dict)
    sid: int = field(default_factory=lambda: next(_ids))

    @property
    def n(self) -> int:
        return len(self.t)

    def harmonics(self) -> list:
        return sorted(self.V)

    def mean(self, key: str) -> float:
        """Mean temperature (K), field (T), frequency (Hz) or current (µA)."""
        if key == "I":
            if self.I is None:
                return float(self.meta.get("I_A", np.nan)) * 1e6
            return float(np.nanmedian(np.abs(self.I))) * 1e6
        a = {"T": self.T, "H": self.H, "f": self.f}.get(key)
        if a is None or not np.isfinite(a).any():
            return np.nan
        return float(np.nanmedian(a))

    def describe(self) -> str:
        bits = []
        for k, fmt_, unit in (("T", "{:.4g}", "K"), ("H", "{:.4g}", "T"), ("f", "{:.5g}", "Hz")):
            v = self.mean(k)
            if np.isfinite(v):
                bits.append(fmt_.format(v) + " " + unit)
        return f"{self.label}  ({self.n} pts" + (", " + ", ".join(bits) if bits else "") + ")"


# ------------------------------------------------------------------ detection / reading
def is_fscan(path) -> bool:
    path = Path(path)
    if path.suffix.lower() not in (".csv", ".txt"):
        return False
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(6):
                line = f.readline()
                if not line:
                    break
                if line.strip().replace(" ", "").lower().startswith("f_hz,abs,phase_deg"):
                    return True
    except OSError:
        return False
    return False


def read_fscan(path) -> Series:
    """Sweeper scan of the lock-in program: complex Z = abs·exp(i·phase) per frequency."""
    path = Path(path)
    comments, rows = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                comments.append(s.lstrip("# ").strip())
                continue
            parts = s.split(",")
            try:
                rows.append([float(p) for p in parts[:3]])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"{path.name}: no data rows.")
    a = np.array(rows, float)
    a = a[np.argsort(a[:, 0])]
    z = a[:, 1] * np.exp(1j * np.radians(a[:, 2]))
    head = " ".join(comments)
    ratio = "V/I" in head
    nan = np.full(len(a), np.nan)
    m = re.search(r"(DEV\d+)", head + path.stem)
    meta = {"source": "fscan", "comment": "; ".join(comments), "unit": "Ω" if ratio else "V",
            "is_ratio": ratio, "device": m.group(1) if m else ""}
    rec = re.search(r"Empfehlung\s+([-+0-9.eE]+)\s*Hz", head)
    if rec:
        meta["f_recommended"] = float(rec.group(1))
    return Series(path, path.stem, np.arange(len(a), dtype=float), nan, nan.copy(), a[:, 0], {1: z}, meta=meta)


def _h5_marks(path: Path) -> dict:
    """Root attributes of a lock-in program file that matter here (t_field_reached, mode)."""
    h5 = path if path.suffix.lower() in (".h5", ".hdf5") else path.with_suffix(".h5")
    if not h5.exists() and path.stem.endswith("_steps"):
        h5 = path.with_name(path.stem[:-6] + ".h5")
    if not h5.exists():
        return {}
    out = {}
    try:
        import h5py
        with h5py.File(h5, "r") as f:
            for k in ("t_field_reached", "mode", "sequence_name", "created"):
                if k in f.attrs:
                    v = f.attrs[k]
                    v = v.decode() if isinstance(v, bytes) else v
                    try:
                        out[k] = float(v) if k == "t_field_reached" else str(v)
                    except (TypeError, ValueError):
                        pass
    except Exception:
        errlog.log.warning("could not read the attributes of %s", path, exc_info=True)
    return out


def _series_from_segment(path: Path, seg: dict, label: str, extra: dict) -> Series:
    df = seg["df"]
    hdr = seg.get("header", {}) or {}

    def col(name):
        return df[name].to_numpy(float) if name in df.columns else np.full(len(df), np.nan)

    V, err = {}, {}
    for n, key in HARM_NAMES.items():
        re_c, im_c = f"ReZ {key} Harm [V]", f"ImZ {key} Harm [V]"
        if re_c in df.columns and im_c in df.columns:
            x, y = col(re_c), col(im_c)
            if np.isfinite(x).any():
                V[n] = x + 1j * y
                sx, sy = hh.harmonic_error(df, [re_c, im_c], n, "X"), hh.harmonic_error(df, [re_c, im_c], n, "Y")
                if sx is not None and sy is not None:
                    err[n] = (np.asarray(sx, float), np.asarray(sy, float))
    if not V:
        raise ValueError(f"{path.name}: no harmonic voltage columns.")
    I = None
    if all(c in df.columns for c in hh.CURRENT_COLS):
        Ic = col(hh.CURRENT_COLS[0]) + 1j * col(hh.CURRENT_COLS[1])
        if np.isfinite(Ic).any() and np.nanmax(np.abs(Ic)) > 0:
            I = Ic
    meta = {"source": hdr.get("format", "labview"), "header": hdr.get("raw", ""), "unit": "V",
            "device": seg.get("device", ""), "steps": bool(hdr.get("steps")), **extra}
    if I is None and hdr.get("I"):
        meta["I_A"] = float(hdr["I"])         # LabVIEW header: current amplitude (A)
    f = col(hh.FREQ_COL)
    if not np.isfinite(f).any() and hdr.get("f_Hz"):
        f = np.full(len(df), float(hdr["f_Hz"]))
    return Series(path, label, col(hh.TIME_COL), col(hh.TEMP_COL), col(hh.FIELD_COL) / hh.OE_PER_T, f, V, err,
                  I, meta)


def read_series(path, steps: bool = False) -> list:
    """All series of a file. ``steps``: for lock-in program files use the averaged steps
    (if there are none, the continuous data). Returns a list of Series."""
    path = Path(path)
    if is_fscan(path):
        return [read_fscan(path)]
    from evalprog.core import zi_lockin
    extra = {}
    segs = None
    if zi_lockin.is_zi_file(path):
        extra = _h5_marks(path)
        if steps and zi_lockin.steps_path(path) is not None:
            segs = hh._zi_segments(path, steps=True)
            extra["steps"] = True
    if not segs:
        segs = hh.read_segments(path)
    out = []
    for k, seg in enumerate(segs):
        lab = path.stem
        if seg.get("device"):
            lab += f" [{seg['device']}]"
        if len(segs) > 1:
            lab += f" #{k + 1}"
        out.append(_series_from_segment(path, seg, lab, dict(extra)))
    return out


# ------------------------------------------------------------------ quantities
def complex_signal(s: Series, harmonic: int, signal: str):
    """Complex signal of ``harmonic`` and its (sigma_x, sigma_y) or None, plus the unit."""
    if harmonic not in s.V:
        raise ValueError(f"{s.label}: no {HARM_NAMES.get(harmonic, harmonic)} harmonic.")
    z = s.V[harmonic]
    e = s.V_err.get(harmonic)
    unit = s.meta.get("unit", "V")
    if signal == "Z" and not s.meta.get("is_ratio"):
        if s.I is not None:
            I = s.I
        elif s.meta.get("I_A"):
            I = np.full(len(z), float(s.meta["I_A"]), complex)
        else:
            raise ValueError(f"{s.label}: no current known for Z = V / I.")
        with np.errstate(divide="ignore", invalid="ignore"):
            z = z / I
            if e is not None:
                a = np.abs(I)
                e = (e[0] / a, e[1] / a)      # current error neglected; rotation keeps the size
        unit = "Ω"
    return z, e, unit


def project(z: np.ndarray, quantity: str, unwrap: bool = False) -> np.ndarray:
    z = np.asarray(z)
    if quantity == "X":
        return z.real.astype(float)
    if quantity == "Y":
        return z.imag.astype(float)
    if quantity == "R":
        return np.abs(z).astype(float)
    ph = np.angle(z)
    if unwrap:
        ok = np.isfinite(ph)
        ph = ph.copy()
        ph[ok] = np.unwrap(ph[ok])
    return np.degrees(ph)


def project_err(z, e, quantity: str):
    if e is None:
        return None
    sx, sy = e
    if quantity == "X":
        return sx
    if quantity == "Y":
        return sy
    x, y = z.real, z.imag
    r = np.maximum(np.abs(z), 1e-300)
    if quantity == "R":
        return np.hypot(x * sx, y * sy) / r
    return np.degrees(np.hypot(y * sx, x * sy) / r ** 2)


def quantity_label(quantity: str, harmonic: int, unit: str, signal: str = "V") -> tuple:
    """(axis label, unit) of a projected quantity."""
    sym = "Z" if signal == "Z" or unit == "Ω" else "V"
    h = HARM_NAMES.get(harmonic, str(harmonic))
    if quantity == "theta":
        return f"θ {h} ({sym}) [deg]", "deg"
    name = {"X": "X", "Y": "Y", "R": "|" + sym + "|"}[quantity]
    return f"{name} {h} [{unit}]", unit


def bin_equal(x: np.ndarray, rtol: float = 1e-4):
    """Group indices of (nearly) equal x values (e.g. rows of one frequency step).
    Returns a list of index arrays in ascending x."""
    x = np.asarray(x, float)
    ok = np.flatnonzero(np.isfinite(x))
    if ok.size == 0:
        return []
    order = ok[np.argsort(x[ok], kind="stable")]
    xs = x[order]
    tol = rtol * np.maximum(np.abs(xs[1:]), 1e-300)
    cuts = np.flatnonzero(np.diff(xs) > tol) + 1
    return np.split(order, cuts)


def average_groups(groups: list, *arrays):
    """Mean of each array per group; for complex arrays also the standard errors of re/im
    (returned as extra (sx, sy) after each complex array, None for single rows)."""
    out = []
    for a in arrays:
        a = np.asarray(a)
        m = np.array([np.nanmean(a[g]) for g in groups])
        out.append(m)
        if np.iscomplexobj(a):
            def sem(v):
                v = v[np.isfinite(v)]
                return np.std(v, ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
            sx = np.array([sem(a[g].real) for g in groups])
            sy = np.array([sem(a[g].imag) for g in groups])
            out.append((sx, sy) if np.isfinite(sx).any() else None)
    return out
