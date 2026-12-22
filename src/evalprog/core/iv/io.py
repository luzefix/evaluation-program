"""Files of the IV program (Keithley 2611A + PPMS): loader.

Always load the ``.h5`` file: a CSV copy has the same columns but no set points and no settings.
If a CSV is given, the attributes are taken from the ``.h5`` next to it.

HDF5 layout (SI units: A, V, K, T, s, Ohm; H = mu0 H in T):

* single file: ``/data/<column>`` (float64, 1D), for ``dc_nr`` also ``/steps/<column>``;
  attributes on the root;
* collection file (``kind = "sequence"``): one group per measurement ``/001_<name>/data/...``
  (and ``steps/``); measurement attributes on the group. Sequence text and configuration can be
  stored on the file only: an attribute missing on the group is looked up on the file.

Non-scalar attributes are JSON strings. Missing values are NaN. Nothing here may crash on an
aborted measurement: missing columns / groups give empty arrays and a message in ``IVRun.problems``.

Column lists per kind:

====== =====================================================================================
iv      t_rel I_set_A I_A V_V V_smu_V V_vm_V branch compliance T_K H_T ppms_age_s repeat
dc_nr   t_rel I_set_A I_A V_V V_smu_V V_vm_V amplitude_A sign compliance;
        /steps: amplitude_A V_plus_V V_minus_V V_odd_V V_even_V sem_V n T_K H_T T_set_K H_set_T R_odd_Ohm
ic      time T_K H_T T_set_K H_set_T repeat Ic_plus_A Ic_minus_A dIc_A   (one row per repeat)
rt      time T_K H_T V_plus_V V_minus_V R_Ohm
rectify t_rel I_A V_V amplitude_A
====== =====================================================================================
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("iv", "dc_nr", "ic", "rt", "rectify")
JSON_ATTRS = ("config_iv", "smu_settings", "iv_params", "nr_params", "ic_params", "rt_params", "rect_params")
DEFAULT_PATH = [0, 1, 0, -1, 0]
H_TOL = 1e-9                      # T: two set fields are the same field


def _h5py():
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading .h5 files needs the package h5py (pip install h5py).") from e
    return h5py


# --------------------------------------------------------------------------------------- attributes
def _scalar(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "SO":
            return [_scalar(x) for x in v.tolist()]
        return v.item() if v.size == 1 else v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def decode_attrs(raw) -> dict:
    """h5py attributes -> plain Python values; JSON attributes are parsed (a bad one stays a string)."""
    out = {}
    for k in raw.keys():
        try:
            v = _scalar(raw[k])
        except Exception:
            continue
        if k in JSON_ATTRS and isinstance(v, str):
            try:
                v = json.loads(v) if v.strip() else {}
            except ValueError:
                pass
        out[str(k)] = v
    return out


def _num(v, default=math.nan) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x


def _first_finite(*vals) -> float:
    for v in vals:
        x = _num(v)
        if math.isfinite(x):
            return x
    return math.nan


# --------------------------------------------------------------------------------------- one measurement
@dataclass
class IVRun:
    """One measurement (one file, or one group of a collection file)."""
    path: Path
    group: str = ""                              # '' for a single file
    kind: str = ""
    attrs: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)     # /data columns (float arrays)
    steps: dict = field(default_factory=dict)    # /steps columns (dc_nr)
    problems: list = field(default_factory=list)
    from_csv: bool = False

    # ---- identification
    @property
    def key(self) -> str:
        return f"{self.path}:{self.group}" if self.group else str(self.path)

    @property
    def name(self) -> str:
        return f"{self.path.name}:{self.group}" if self.group else self.path.name

    @property
    def config(self) -> dict:
        c = self.attrs.get("config_iv")
        return c if isinstance(c, dict) else {}

    @property
    def sample(self) -> str:
        return str(self.config.get("sample") or "").strip()

    @property
    def params(self) -> dict:
        p = self.attrs.get(f"{self.kind}_params") or self.attrs.get("iv_params")
        return p if isinstance(p, dict) else {}

    @property
    def smu(self) -> dict:
        """Source-meter settings; those stored for this measurement win over the file's."""
        s = self.attrs.get("smu_settings")
        out = dict(s) if isinstance(s, dict) else {}
        own = self.params.get("smu")
        if isinstance(own, dict):
            out.update(own)
        return out

    @property
    def voltmeter(self) -> str:
        vm = self.config.get("voltmeter")
        model = vm.get("model") if isinstance(vm, dict) else ""
        return str(model or "") or str(self.attrs.get("vm_idn") or "")

    @property
    def path_segments(self) -> list:
        p = self.params.get("path")
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                return [float(x) for x in p]
            except (TypeError, ValueError):
                pass
        return list(DEFAULT_PATH)

    # ---- column access
    def col(self, name: str, source: str = "data") -> np.ndarray:
        d = self.steps if source == "steps" else self.data
        v = d.get(name)
        return np.asarray(v, float) if v is not None else np.empty(0)

    def has(self, name: str) -> bool:
        v = self.data.get(name)
        return v is not None and len(v) > 0 and bool(np.isfinite(np.asarray(v, float)).any())

    @property
    def n_points(self) -> int:
        if self.kind == "dc_nr" and len(self.steps.get("amplitude_A", [])) and not self.data:
            return len(self.steps["amplitude_A"])
        for k in ("I_A", "I_set_A", "Ic_plus_A", "R_Ohm", "T_K", "V_V"):
            if k in self.data:
                return len(self.data[k])
        return max((len(v) for v in self.data.values()), default=0)

    @property
    def n_compliance(self) -> int:
        c = self.col("compliance")
        return int(np.nansum(c > 0.5)) if len(c) else 0

    def _median(self, name, source="data") -> float:
        v = self.col(name, source)
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else math.nan

    @property
    def T_set(self) -> float:
        """Set temperature; start temperature (then measured) for manual runs (set point NaN)."""
        return _first_finite(self.attrs.get("T_set_K"), self.attrs.get("T_start_K"),
                             self._median("T_set_K", "steps"), self._median("T_K", "steps"),
                             self._median("T_K"))

    @property
    def H_set(self) -> float:
        return _first_finite(self.attrs.get("H_set_T"), self.attrs.get("H_start_T"),
                             self._median("H_set_T", "steps"), self._median("H_T", "steps"),
                             self._median("H_T"))

    @property
    def T_meas(self) -> float:
        return _first_finite(self._median("T_K"), self._median("T_K", "steps"), self.attrs.get("T_start_K"))

    @property
    def H_meas(self) -> float:
        return _first_finite(self._median("H_T"), self._median("H_T", "steps"), self.attrs.get("H_start_T"))

    @property
    def stable(self) -> bool:
        return not (_num(self.attrs.get("T_stable"), 1) == 0 or _num(self.attrs.get("H_stable"), 1) == 0)

    def describe(self) -> str:
        T, H = self.T_set, self.H_set
        bits = [self.kind or "?", self.sample or "–",
                f"{T:g} K" if math.isfinite(T) else "T ?", f"{H:+g} T" if math.isfinite(H) else "H ?",
                f"{self.n_points} pts"]
        if self.n_compliance:
            bits.append(f"⚠ compliance ×{self.n_compliance}")
        if self.problems:
            bits.append("⚠ " + self.problems[0])
        return "  |  ".join(bits)


# --------------------------------------------------------------------------------------- reading
def _read_columns(h5group) -> dict:
    out = {}
    if h5group is None:
        return out
    for k in h5group.keys():
        try:
            a = np.asarray(h5group[k][()], float).ravel()
        except Exception:
            continue
        out[str(k)] = a
    return out


def _guess_kind(cols: dict, steps: dict) -> str:
    if "Ic_plus_A" in cols:
        return "ic"
    if "R_Ohm" in cols and "V_plus_V" in cols:
        return "rt"
    if "amplitude_A" in cols and "branch" not in cols and "sign" not in cols and "I_set_A" not in cols:
        return "rectify"
    if steps or "sign" in cols:
        return "dc_nr"
    if "branch" in cols or "I_set_A" in cols:
        return "iv"
    return ""


def _run_from_group(path: Path, name: str, g, file_attrs: dict) -> IVRun:
    attrs = {**file_attrs, **decode_attrs(g.attrs)}
    if attrs.get("kind") == "sequence":
        attrs.pop("kind")
    run = IVRun(path=path, group=name, attrs=attrs)
    try:
        data_g = g["data"] if "data" in g else None
        steps_g = g["steps"] if "steps" in g else None
        run.data, run.steps = _read_columns(data_g), _read_columns(steps_g)
    except Exception as exc:
        run.problems.append(f"data not readable ({type(exc).__name__})")
    kind = str(attrs.get("kind") or "")
    if kind not in KINDS:
        kind = _guess_kind(run.data, run.steps)
        if kind:
            run.problems.append(f"kind guessed: {kind}")
    run.kind = kind
    if not run.data and not run.steps:
        run.problems.append("no data (aborted or empty)")
    return run


def is_iv_file(path) -> bool:
    """HDF5 file of the IV program: attribute ``kind`` in the known kinds (or 'sequence') and attribute
    ``config_iv`` on the file or on a group. (The lock-in program writes ``config`` instead.)"""
    p = Path(path)
    if p.suffix.lower() not in (".h5", ".hdf5"):
        return False
    try:
        h5py = _h5py()
        with h5py.File(p, "r") as f:
            a = decode_attrs(f.attrs)
            kind = a.get("kind")
            if kind == "sequence":
                if "config_iv" in a:
                    return True
                return any("config_iv" in g.attrs for g in f.values() if hasattr(g, "attrs"))
            return kind in KINDS and "config_iv" in a
    except Exception:
        return False


def load_h5(path) -> list[IVRun]:
    """All measurements of one HDF5 file (one for a single file, many for a collection file)."""
    path = Path(path)
    h5py = _h5py()
    runs: list[IVRun] = []
    with h5py.File(path, "r") as f:
        fa = decode_attrs(f.attrs)
        sub = [k for k in f.keys() if hasattr(f[k], "keys") and ("data" in f[k] or "steps" in f[k])]
        if fa.get("kind") == "sequence" or (sub and "data" not in f and "steps" not in f):
            for name in sorted(f.keys()):
                g = f[name]
                if not hasattr(g, "keys"):
                    continue
                try:
                    runs.append(_run_from_group(path, name, g, fa))
                except Exception as exc:
                    r = IVRun(path=path, group=name, attrs=dict(fa))
                    r.problems.append(f"group not readable ({type(exc).__name__}: {exc})")
                    runs.append(r)
        else:
            runs.append(_run_from_group(path, "", f, fa))      # single file: attributes on the root
    return runs


def load_csv(path) -> list[IVRun]:
    """CSV copy: columns only. Attributes (kind, set points, settings) come from the ``.h5`` of the
    same name next to it, if there is one; a ``<name>_steps.csv`` is the dc_nr summary."""
    import pandas as pd

    path = Path(path)
    if path.stem.endswith("_steps"):
        return []
    run = IVRun(path=path, from_csv=True)
    try:
        df = pd.read_csv(path)
        run.data = {str(c): pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in df.columns}
    except Exception as exc:
        run.problems.append(f"CSV not readable ({type(exc).__name__})")
    sp = path.with_name(path.stem + "_steps.csv")
    if sp.exists():
        try:
            df = pd.read_csv(sp)
            run.steps = {str(c): pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in df.columns}
        except Exception:
            run.problems.append("steps CSV not readable")
    h5 = path.with_suffix(".h5")
    if h5.exists():
        try:
            h5py = _h5py()
            with h5py.File(h5, "r") as f:
                run.attrs = decode_attrs(f.attrs)
        except Exception:
            run.problems.append("attributes of the .h5 not readable")
    else:
        run.problems.append("no .h5 next to the CSV: set points and settings missing")
    kind = str(run.attrs.get("kind") or "")
    run.kind = kind if kind in KINDS else _guess_kind(run.data, run.steps)
    if not run.data:
        run.problems.append("no data")
    return [run]


def load_file(path) -> list[IVRun]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return load_csv(p)
    return load_h5(p)


def expand_paths(paths) -> list[Path]:
    """Files and folders (searched recursively) -> .h5 files; a CSV only if no .h5 of that name exists."""
    out: list[Path] = []
    for p in map(Path, paths):
        cand = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
        for q in cand:
            s = q.suffix.lower()
            if s in (".h5", ".hdf5") or (s == ".csv" and not q.with_suffix(".h5").exists()
                                         and not q.stem.endswith("_steps")):
                out.append(q)
    return list(dict.fromkeys(out))


def load_paths(paths, only_iv: bool = True) -> tuple[list[IVRun], list[str]]:
    """Load many files/folders. -> (runs, messages about files that were skipped or damaged).
    ``only_iv``: HDF5 files of other programs are skipped silently when a folder is read."""
    runs: list[IVRun] = []
    msgs: list[str] = []
    for f in expand_paths(paths):
        try:
            if f.suffix.lower() in (".h5", ".hdf5") and only_iv and not is_iv_file(f):
                if any(Path(x) == f for x in paths):
                    msgs.append(f"{f.name}: not a file of the IV program (no kind / config_iv attribute)")
                continue
            got = load_file(f)
            if not got:
                msgs.append(f"{f.name}: nothing to load")
            runs.extend(got)
        except Exception as exc:
            msgs.append(f"{f.name}: {type(exc).__name__}: {exc}")
    return runs, msgs
