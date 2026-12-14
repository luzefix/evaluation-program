"""Readers for EBSD orientation maps: EDAX/TSL ``.ang``, Oxford ``.ctf`` and Oxford ``.h5oina``.

All three are exported maps on a regular grid with one orientation (Bunge Euler angles) per
point. They are converted to one :class:`EBSDMap` (arrays of shape ``(ny, nx)``); lengths in µm,
angles in radians.

Assumptions (stated because they cannot be checked from the file alone):

* The grid is square (hexagonal grids of .ang files are read as rows of equal start, the
  half-step shift of every second row is ignored; fine for statistics, not for pixel-exact work).
* The Euler angles are Bunge angles in the *crystal frame of the vendor software*. For cubic
  crystals this is unambiguous. For hexagonal / trigonal crystals EDAX (x ∥ a) and Oxford
  (x ∥ a*) differ by 30°: IPF colours of hexagonal maps can then be rotated by 30° in the key.
* HDF5 files of EDAX OIM Analysis (``.h5``) are not read; export ``.ang`` from OIM instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .symmetry import laue_from_channel5, laue_from_oim_symmetry, laue_from_space_group, system_of


@dataclass
class Phase:
    index: int                              # as in the phase column of the file (1, 2, ...)
    name: str = "phase"
    laue: str = "m-3m"
    lattice: tuple = (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)   # a, b, c (Å), alpha, beta, gamma (deg)
    space_group: int | None = None

    @property
    def system(self) -> str:
        return system_of(self.laue)


def default_lattice(laue: str) -> tuple:
    s = system_of(laue)
    if s == "hexagonal" or s == "trigonal":
        return (1.0, 1.0, 1.6, 90.0, 90.0, 120.0)
    if s == "tetragonal":
        return (1.0, 1.0, 1.2, 90.0, 90.0, 90.0)
    return (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)


@dataclass
class EBSDMap:
    path: Path
    fmt: str                                # 'ang' | 'ctf' | 'h5oina'
    step: float                             # µm (x step; y step in ``step_y``)
    step_y: float
    euler: np.ndarray                       # (ny, nx, 3) radians, Bunge
    phase: np.ndarray                       # (ny, nx) int, 0 = not indexed
    ci: np.ndarray | None = None            # confidence index (EDAX, high = good)
    iq: np.ndarray | None = None            # image quality / band contrast
    mad: np.ndarray | None = None           # mean angular deviation (Oxford, deg, low = good)
    fit: np.ndarray | None = None           # fit (deg, EDAX)
    bands: np.ndarray | None = None
    phases: dict = field(default_factory=dict)      # index -> Phase
    header: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.phase.shape

    @property
    def extent(self):
        ny, nx = self.shape
        return (0.0, nx * self.step, ny * self.step_y, 0.0)

    def phase_of(self, index: int) -> Phase:
        return self.phases.get(index) or next(iter(self.phases.values()))

    def quality_name(self) -> str:
        return "CI" if self.ci is not None else ("MAD" if self.mad is not None else "")


# ------------------------------------------------------------------ helpers
def _grid(n_points: int, x: np.ndarray, y: np.ndarray, nx_hint: int | None = None, ny_hint: int | None = None):
    """Number of columns / rows of a map stored point by point (x fastest)."""
    if nx_hint and ny_hint and nx_hint * ny_hint == n_points:
        return nx_hint, ny_hint
    # the second row starts where y first changes
    d = np.nonzero(np.abs(np.diff(y)) > 1e-9 * max(1.0, float(np.abs(y).max())))[0]
    nx = int(d[0] + 1) if len(d) else n_points
    return nx, int(np.ceil(n_points / nx))


def _reshape(a: np.ndarray, nx: int, ny: int, fill=0.0):
    """(n,) or (n,k) point list -> (ny, nx[, k]); missing tail points are filled."""
    n = nx * ny
    a = np.asarray(a)
    if len(a) < n:
        pad = np.full((n - len(a),) + a.shape[1:], fill, dtype=a.dtype)
        a = np.concatenate([a, pad])
    a = a[:n]
    return a.reshape((ny, nx) + a.shape[1:])


def load_ebsd(path) -> EBSDMap:
    """Read an orientation map; the format follows the file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ang":
        return read_ang(p)
    if ext == ".ctf":
        return read_ctf(p)
    if ext in (".h5oina", ".h5", ".hdf5"):
        return read_h5oina(p)
    raise ValueError(f"Unknown EBSD file type '{ext}' (expected .ang, .ctf or .h5oina)")


# ------------------------------------------------------------------ EDAX .ang
def read_ang(path) -> EBSDMap:
    """EDAX/TSL .ang: ``#`` header, then phi1 Phi phi2 (rad), x y (µm), IQ, CI, phase, ..."""
    import pandas as pd
    p = Path(path)
    header, phases, cur = {}, {}, None
    skip = 0
    with open(p, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            skip += 1
            t = line[1:].strip()
            if not t:
                continue
            key, _, val = t.partition(" ")
            key = key.rstrip(":")
            val = val.strip()
            if key == "PHASE":
                cur = Phase(int(float(val)) if val else len(phases) + 1)
                phases[cur.index] = cur
            elif cur is not None and key == "MaterialName":
                cur.name = val or cur.name
            elif cur is not None and key == "Symmetry":
                try:
                    cur.laue = laue_from_oim_symmetry(int(float(val.split()[0])))
                except ValueError:
                    pass
            elif cur is not None and key == "LatticeConstants":
                try:
                    v = tuple(float(x) for x in val.split()[:6])
                    if len(v) == 6:
                        cur.lattice = v
                except ValueError:
                    pass
            else:
                header[key] = val
    df = pd.read_csv(p, sep=r"\s+", comment="#", header=None, skiprows=0, engine="c", dtype=np.float64,
                     on_bad_lines="skip")
    if df.shape[1] < 5:
        raise ValueError("Not an EBSD .ang file (fewer than 5 data columns)")
    a = df.to_numpy()
    n = len(a)
    x, y = a[:, 3], a[:, 4]
    nx, ny = _grid(n, x, y, _int(header.get("NCOLS_ODD")), _int(header.get("NROWS")))
    if _int(header.get("NCOLS_ODD")) and _int(header.get("NCOLS_EVEN")) and \
            _int(header["NCOLS_ODD"]) != _int(header["NCOLS_EVEN"]):
        # hexagonal grid: rows alternate between n and n-1 points; read as rows of equal start
        nx, ny, a = _hex_to_square(a, _int(header["NCOLS_ODD"]), _int(header["NCOLS_EVEN"]))
    xs = abs(_flt(header.get("XSTEP"), 0.0)) or _estimate_step(x)
    ys = abs(_flt(header.get("YSTEP"), 0.0)) or xs
    euler = _reshape(a[:, :3], nx, ny)
    ncol = a.shape[1]
    phase = _reshape(a[:, 7].astype(int), nx, ny, 0) if ncol > 7 else np.ones((ny, nx), int)
    iq = _reshape(a[:, 5], nx, ny) if ncol > 5 else None
    ci = _reshape(a[:, 6], nx, ny, -1.0) if ncol > 6 else None
    fit = _reshape(a[:, 9], nx, ny) if ncol > 9 else None
    if ci is not None and ncol > 7:
        phase = np.where(ci < 0, 0, phase)           # EDAX marks unindexed points with CI = -1
    if not phases:
        phases[1] = Phase(1, "phase 1")
    phase = np.where(phase == 0, 0, phase)
    if ncol <= 7:                                    # old single-phase files without phase column
        phase = np.where(ci < 0, 0, 1) if ci is not None else phase
    m = EBSDMap(p, "ang", xs, ys, euler, phase, ci=ci, iq=iq, fit=fit, phases=phases, header=header)
    for ph in m.phases.values():
        if ph.lattice[0] == 1.0 and ph.lattice[2] == 1.0:
            ph.lattice = default_lattice(ph.laue)
    return m


def _hex_to_square(a, n_odd, n_even):
    rows, i = [], 0
    while i < len(a):
        n = n_odd if len(rows) % 2 == 0 else n_even
        rows.append(a[i:i + n])
        i += n
    nx = max(len(r) for r in rows)
    out = np.zeros((len(rows) * nx, a.shape[1]))
    if a.shape[1] > 6:
        out[:, 6] = -1.0
    for j, r in enumerate(rows):
        out[j * nx:j * nx + len(r)] = r
    return nx, len(rows), out


def _int(s):
    try:
        return int(float(str(s).split()[0]))
    except (TypeError, ValueError, IndexError):
        return None


def _flt(s, default=None):
    try:
        return float(str(s).split()[0])
    except (TypeError, ValueError, IndexError):
        return default


def _estimate_step(x):
    d = np.diff(np.unique(np.round(x, 6)))
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


# ------------------------------------------------------------------ Oxford .ctf
def read_ctf(path) -> EBSDMap:
    """Oxford Channel 5 .ctf: tab separated, Euler angles in degrees, MAD instead of CI."""
    import pandas as pd
    p = Path(path)
    header, phases = {}, {}
    skip = None
    with open(p, "r", errors="replace") as f:
        lines = []
        for i, line in enumerate(f):
            lines.append(line.rstrip("\r\n"))
            if line.startswith("Phase\tX\tY"):
                skip = i
                break
            if i > 400:
                break
    if skip is None:
        raise ValueError("Not an Oxford .ctf file (column header 'Phase X Y ...' not found)")
    cols = lines[skip].split("\t")
    for i, line in enumerate(lines[:skip]):
        parts = line.split("\t")
        if parts[0] == "Phases":
            n = int(float(parts[1]))
            for k in range(n):
                q = lines[i + 1 + k].split("\t")
                try:
                    ab = [float(v) for v in q[0].split(";")]
                    ang = [float(v) for v in q[1].split(";")]
                    laue = laue_from_channel5(int(float(q[3]))) if len(q) > 3 and q[3] else "m-3m"
                    sg = int(float(q[4])) if len(q) > 4 and q[4] else None
                    phases[k + 1] = Phase(k + 1, q[2] if len(q) > 2 else f"phase {k + 1}", laue,
                                          tuple(ab + ang), sg)
                except (ValueError, IndexError):
                    phases[k + 1] = Phase(k + 1, f"phase {k + 1}")
        elif len(parts) >= 2:
            header[parts[0]] = parts[1]
    df = pd.read_csv(p, sep="\t", skiprows=skip, header=0, engine="c", on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    need = ["Phase", "X", "Y", "Euler1", "Euler2", "Euler3"]
    if any(c not in df.columns for c in need):
        raise ValueError("Unexpected columns in .ctf file: " + ", ".join(df.columns))
    n = len(df)
    nx, ny = _grid(n, df["X"].to_numpy(), df["Y"].to_numpy(), _int(header.get("XCells")), _int(header.get("YCells")))
    xs = abs(_flt(header.get("XStep"), 0.0)) or _estimate_step(df["X"].to_numpy())
    ys = abs(_flt(header.get("YStep"), 0.0)) or xs
    euler = np.deg2rad(_reshape(df[["Euler1", "Euler2", "Euler3"]].to_numpy(float), nx, ny))
    phase = _reshape(df["Phase"].to_numpy(int), nx, ny, 0)

    def col(name):
        return _reshape(df[name].to_numpy(float), nx, ny) if name in df.columns else None
    if not phases:
        for k in sorted(set(int(v) for v in np.unique(phase)) - {0}):
            phases[k] = Phase(k, f"phase {k}")
    return EBSDMap(p, "ctf", xs, ys, euler, phase, iq=col("BC"), mad=col("MAD"), bands=col("Bands"),
                   phases=phases, header=header)


# ------------------------------------------------------------------ Oxford .h5oina
def read_h5oina(path) -> EBSDMap:
    """Oxford AZtec .h5oina (HDF5): first EBSD data set; Euler angles in radians, Phase 0 = not indexed."""
    import h5py
    p = Path(path)
    with h5py.File(p, "r") as f:
        grp = None
        for key in f:
            g = f[key]
            if isinstance(g, h5py.Group) and "EBSD" in g and "Data" in g["EBSD"]:
                grp = g["EBSD"]
                break
        if grp is None:
            raise ValueError("No EBSD data set found in this HDF5 file")
        d, h = grp["Data"], grp["Header"]

        def get(g, name, default=None):
            if name in g:
                v = g[name][()]
                return v
            return default
        euler = np.asarray(d["Euler"][()], float)
        phase = np.asarray(d["Phase"][()]).astype(int)
        n = len(phase)
        xc = int(np.ravel(get(h, "X Cells", [0]))[0])
        yc = int(np.ravel(get(h, "Y Cells", [0]))[0])
        x = np.asarray(d["X"][()], float) if "X" in d else np.arange(n, dtype=float)
        y = np.asarray(d["Y"][()], float) if "Y" in d else np.zeros(n)
        nx, ny = _grid(n, x, y, xc, yc)
        xs = float(np.ravel(get(h, "X Step", [0.0]))[0]) or _estimate_step(x)
        ys = float(np.ravel(get(h, "Y Step", [0.0]))[0]) or xs
        phases = {}
        if "Phases" in h:
            for k in h["Phases"]:
                ph = h["Phases"][k]
                try:
                    idx = int(k)
                except ValueError:
                    continue
                dim = np.ravel(get(ph, "Lattice Dimensions", [1, 1, 1])).astype(float)
                ang = np.degrees(np.ravel(get(ph, "Lattice Angles", [np.pi / 2] * 3)).astype(float))
                name = get(ph, "Phase Name", f"phase {idx}")
                name = name[0] if isinstance(name, np.ndarray) and name.ndim else name
                name = name.decode() if isinstance(name, bytes) else str(name)
                sg = int(np.ravel(get(ph, "Space Group", [0]))[0]) or None
                laue_n = get(ph, "Laue Group")
                laue = (laue_from_channel5(int(np.ravel(laue_n)[0])) if laue_n is not None
                        else laue_from_space_group(sg or 225))
                # lattice lengths are in Å in .h5oina (nm in some versions: > 20 means Å anyway)
                dim = dim * (10.0 if dim.max() < 2.0 else 1.0)
                phases[idx] = Phase(idx, name, laue, tuple(dim) + tuple(ang), sg)
        for k in sorted(set(int(v) for v in np.unique(phase)) - {0} - set(phases)):
            phases[k] = Phase(k, f"phase {k}")

        def arr(name):
            return _reshape(np.asarray(d[name][()], float), nx, ny) if name in d else None
        m = EBSDMap(p, "h5oina", xs, ys, _reshape(euler, nx, ny), _reshape(phase, nx, ny, 0),
                    iq=arr("Band Contrast"), mad=arr("Mean Angular Deviation"), bands=arr("Bands"),
                    phases=phases, header={"X Cells": nx, "Y Cells": ny})
    return m
