"""EBSD map analysis: valid points, grain segmentation, size statistics, misorientation
distributions, KAM and pole-figure data. No GUI; pure functions on :class:`~.io.EBSDMap`.

Pipeline (:func:`evaluate`):

1. **Valid points**: indexed (phase > 0) and above the quality limit (CI >= min_ci for EDAX
   files, MAD <= max_mad for Oxford files).
2. **Grain segmentation**: neighbouring points (4-connectivity) of the same phase belong to the
   same grain when their misorientation (smallest angle over the crystal symmetry) is below the
   *grain boundary threshold* (typically 5-15 deg; 15 deg = high-angle boundary, 2-5 deg =
   sub-grain). Connected points form a grain (connected components of the "same grain" graph).
3. **Grain statistics**: area -> equivalent circle diameter (ECD, the diameter of a circle of
   equal area), aspect ratio from the second moments, mean orientation, grain orientation spread
   (GOS = mean misorientation of the points to the grain mean). Grains smaller than a minimum
   number of points are dropped from the statistics (noise), grains touching the map edge can be
   left out (they are cut).
4. **Misorientation**: angle distribution over all grain-boundary segments (neighbours with
   angle above the noise limit) compared with the uncorrelated "random cubic" (Mackenzie)
   distribution, fraction of low-angle (< 15 deg) boundaries, coincidence boundaries (cubic: Σ3 twin etc.).
5. **KAM** (kernel average misorientation): mean misorientation of a point to its 4 neighbours
   (only neighbours below 5 deg count) - a map of local lattice distortion / strain / dislocations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from . import ipf as I
from .io import EBSDMap
from .symmetry import euler_to_matrix, misorientation, random_rotations, to_fundamental

# coincidence site lattice boundaries of cubic crystals: name, angle (deg), axis, Brandon exponent
CSL = [("Σ3", 60.0, (1, 1, 1)), ("Σ5", 36.87, (1, 0, 0)), ("Σ7", 38.21, (1, 1, 1)), ("Σ9", 38.94, (1, 1, 0)),
       ("Σ11", 50.48, (1, 1, 0))]
SIGMA = {"Σ3": 3, "Σ5": 5, "Σ7": 7, "Σ9": 9, "Σ11": 11}


@dataclass
class Settings:
    min_ci: float = 0.1                  # EDAX confidence index lower limit
    max_mad: float = 1.5                 # Oxford MAD upper limit (deg)
    threshold: float = 5.0               # grain boundary threshold (deg)
    min_points: int = 5                  # smaller grains are not counted
    exclude_edge: bool = True            # leave out grains touching the map edge in the statistics
    boundary_min: float = 2.0            # smallest angle (deg) counted as boundary in the distribution
    ipf_dir: str = "z"                   # sample direction of the IPF colours
    phase: int = 0                       # 0 = all phases, else only this phase index
    families: tuple = ()                 # pole figure families (text) ; empty = defaults of the crystal system
    pf_source: str = "grains"            # 'grains' (area weighted grain means) or 'points'
    pf_sigma: float = 6.0                # deg
    max_points: int = 150_000            # random subsample for pole figures from points


@dataclass
class Result:
    settings: Settings
    shape: tuple
    step: float
    step_y: float
    laue: str
    phase_id: int
    valid: np.ndarray                    # (ny, nx) bool, valid and in the selected phase
    labels: np.ndarray                   # (ny, nx) int, grain index (0 = none), 1..n
    g: np.ndarray                        # (ny, nx, 3, 3) orientations
    grains: dict                         # arrays per grain (index 0 .. n-1 = label 1 .. n)
    stats: dict                          # name -> (value, unit)
    kam: np.ndarray                      # (ny, nx) deg, NaN where undefined
    mis_hist: tuple                      # (bin centres, measured, random) per cent per degree
    sigma_frac: dict                     # CSL name -> fraction of boundary segments
    notes: list = field(default_factory=list)
    pole_figures: list = field(default_factory=list)       # (name, grid, extent, max)
    phase_fractions: dict = field(default_factory=dict)    # name -> fraction of all points

    # ---- rows for the results table: (quantity, value, error, unit, note)
    def rows(self):
        out = []
        for k, (v, u, *note) in self.stats.items():
            out.append((k, v, float("nan"), u, note[0] if note else ""))
        return out

    def main_results(self):
        return {k: (v, u) for k, (v, u, *_) in self.stats.items()}


# ------------------------------------------------------------------ valid points
def valid_mask(m: EBSDMap, st: Settings) -> np.ndarray:
    v = m.phase > 0
    if m.ci is not None:
        v &= m.ci >= st.min_ci
    elif m.mad is not None:
        v &= m.mad <= st.max_mad
    return v


# ------------------------------------------------------------------ neighbours
def _edges(valid, phase):
    """Index pairs of horizontally and vertically neighbouring valid points of the same phase."""
    ny, nx = valid.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    ok_h = valid[:, :-1] & valid[:, 1:] & (phase[:, :-1] == phase[:, 1:])
    ok_v = valid[:-1, :] & valid[1:, :] & (phase[:-1, :] == phase[1:, :])
    a = np.concatenate([idx[:, :-1][ok_h], idx[:-1, :][ok_v]])
    b = np.concatenate([idx[:, 1:][ok_h], idx[1:, :][ok_v]])
    return a, b


# ------------------------------------------------------------------ main evaluation
def evaluate(m: EBSDMap, st: Settings, cache: dict | None = None) -> Result:
    cache = cache if cache is not None else {}
    ny, nx = m.shape
    notes = []
    # ---- phase
    all_valid = valid_mask(m, st)
    present = sorted(int(p) for p in np.unique(m.phase[all_valid]))
    pf = {m.phase_of(p).name: float((all_valid & (m.phase == p)).sum() / m.phase.size) for p in present}
    if not present:
        raise ValueError("No valid points: lower the confidence-index limit (or the map has no indexed points).")
    pid = st.phase if st.phase in present else max(present, key=lambda p: (all_valid & (m.phase == p)).sum())
    if st.phase and st.phase not in present:
        notes.append(f"Phase {st.phase} not present; showing phase {pid}")
    ph = m.phase_of(pid)
    valid = all_valid & (m.phase == pid)
    laue = ph.laue
    # ---- orientations (cached)
    gkey = ("g", id(m))
    if gkey not in cache:
        cache[gkey] = euler_to_matrix(m.euler)
    g = cache[gkey]
    gf = g.reshape(-1, 3, 3)
    n = nx * ny
    # ---- neighbour misorientations (cached by validity + phase)
    vkey = ("edges", id(m), st.min_ci, st.max_mad, pid)
    if vkey not in cache:
        a, b = _edges(valid, np.where(valid, m.phase, 0))
        ang = np.degrees(misorientation(gf[a], gf[b], laue))
        cache.clear()
        cache[gkey] = g
        cache[vkey] = (a, b, ang)
    a, b, ang = cache[vkey]
    # ---- segmentation
    keep = ang < st.threshold
    graph = sparse.coo_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(n, n))
    _nc, lab = connected_components(graph, directed=False)
    lab = np.where(valid.ravel(), lab, -1)
    # relabel to 1..N by first appearance, 0 = invalid
    uniq, inv = np.unique(lab[valid.ravel()], return_inverse=True)
    labels = np.zeros(n, int)
    labels[valid.ravel()] = inv + 1
    labels = labels.reshape(ny, nx)
    ngr = len(uniq)
    # ---- per-grain quantities
    lf = labels.ravel()
    npx = np.bincount(lf, minlength=ngr + 1)[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    xs = xx.ravel() * m.step
    ys = yy.ravel() * m.step_y
    cx = np.bincount(lf, xs, ngr + 1)[1:] / np.maximum(npx, 1)
    cy = np.bincount(lf, ys, ngr + 1)[1:] / np.maximum(npx, 1)
    dx, dy = xs - np.concatenate([[0], cx])[lf], ys - np.concatenate([[0], cy])[lf]
    sxx = np.bincount(lf, dx * dx, ngr + 1)[1:] / np.maximum(npx, 1)
    syy = np.bincount(lf, dy * dy, ngr + 1)[1:] / np.maximum(npx, 1)
    sxy = np.bincount(lf, dx * dy, ngr + 1)[1:] / np.maximum(npx, 1)
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-12)
    aspect = np.sqrt(l1 / np.maximum(l2, 1e-12))
    aspect = np.where(npx < 3, np.nan, aspect)
    angle = 0.5 * np.degrees(np.arctan2(2 * sxy, sxx - syy))        # orientation of the long axis, from +x
    area = npx * m.step * m.step_y
    ecd = 2 * np.sqrt(area / np.pi)
    edge = np.zeros(ngr + 1, bool)
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    edge[np.unique(border)] = True
    edge = edge[1:]
    # mean orientation, GOS
    first = np.zeros(ngr + 1, int)
    order = np.argsort(lf, kind="stable")
    starts = np.searchsorted(lf[order], np.arange(1, ngr + 2))
    first[1:] = order[starts[:-1]]
    ref = gf[first[lf]]                                              # grain reference of each point
    inside = lf > 0
    gin = to_fundamental(gf[inside], ref[inside], laue)
    sums = np.zeros((ngr + 1, 9))
    for k in range(9):
        sums[:, k] = np.bincount(lf[inside], gin.reshape(-1, 9)[:, k], ngr + 1)
    mean_g = sums[1:].reshape(ngr, 3, 3) / np.maximum(npx, 1)[:, None, None]
    u, _s, vt = np.linalg.svd(mean_g)
    mean_g = u @ vt
    neg = np.linalg.det(mean_g) < 0
    if neg.any():
        u[neg, :, -1] *= -1
        mean_g = u @ vt
    gm_pt = mean_g[lf[inside] - 1]
    dev = np.degrees(misorientation(gin, gm_pt, laue))
    gos = np.bincount(lf[inside], dev, ngr + 1)[1:] / np.maximum(npx, 1)
    grains = {"npx": npx, "area": area, "ecd": ecd, "aspect": aspect, "angle": angle, "edge": edge,
              "gos": gos, "g": mean_g, "x": cx, "y": cy}
    counted = npx >= st.min_points
    if st.exclude_edge:
        counted &= ~edge
    grains["counted"] = counted
    # ---- KAM
    kam = _kam(gf, valid, laue, ny, nx, a, b, ang, 5.0)
    # ---- misorientation distribution of boundary segments
    bnd = ang >= max(st.boundary_min, 1e-6)
    cnt = _mis_hist(ang[bnd], laue)
    # ---- CSL
    sig = _csl(gf, a[bnd], b[bnd], ang[bnd], laue) if laue in ("m-3m", "m-3") else {}
    # ---- statistics
    stats = {}
    stats["points evaluated"] = (int(valid.sum()), "")
    stats["indexed fraction"] = (float(all_valid.mean() * 100), "%")
    stats["phase"] = (ph.name, "")
    for name, fr in pf.items():
        if len(pf) > 1:
            stats[f"phase fraction {name}"] = (fr * 100, "%")
    stats["step size"] = (m.step, "µm")
    stats["grains"] = (int(counted.sum()), "", f"of {ngr} segmented (threshold {st.threshold:g}°)")
    if counted.sum():
        e, a_ = ecd[counted], area[counted]
        stats["ECD mean"] = (float(e.mean()), "µm", "number-weighted")
        stats["ECD median"] = (float(np.median(e)), "µm")
        stats["ECD std"] = (float(e.std()), "µm")
        stats["ECD area-weighted"] = (float((e * a_).sum() / a_.sum()), "µm")
        stats["area mean"] = (float(a_.mean()), "µm²")
        stats["aspect ratio mean"] = (float(np.nanmean(aspect[counted])), "")
        stats["GOS mean"] = (float(gos[counted].mean()), "°")
    stats["KAM mean"] = (float(np.nanmean(kam)) if np.isfinite(kam).any() else float("nan"), "°",
                         "neighbours < 5°, 1st order")
    if bnd.sum():
        stats["boundary segments"] = (int(bnd.sum()), "", f"angle ≥ {st.boundary_min:g}°")
        stats["low-angle boundaries"] = (float((ang[bnd] < 15).mean() * 100), "%", "2°… < 15°")
        stats["mean boundary angle"] = (float(ang[bnd].mean()), "°")
    for k, v in sig.items():
        stats[f"fraction {k}"] = (v * 100, "%", "of boundary segments (Brandon)")
    if not grains["counted"].any():
        notes.append("No grain passes the size filter; lower the minimum number of points.")
    res = Result(st, (ny, nx), m.step, m.step_y, laue, pid, valid, labels, g, grains, stats, kam, cnt, sig, notes,
                 phase_fractions=pf)
    res.pole_figures = pole_figures(res, ph, st)
    for name, grid, ext, mx in res.pole_figures:
        stats[f"texture max {name}"] = (mx, "mrd")
    return res


def _kam(gf, valid, laue, ny, nx, a, b, ang, limit):
    """Mean misorientation (deg) of every point to its 4-neighbours that are below ``limit``."""
    n = ny * nx
    ok = ang < limit
    s = np.bincount(a[ok], ang[ok], n) + np.bincount(b[ok], ang[ok], n)
    c = np.bincount(a[ok], minlength=n) + np.bincount(b[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(c > 0, s / c, np.nan)
    return np.where(valid.ravel(), k, np.nan).reshape(ny, nx)


_RANDOM = {}


def random_distribution(laue: str):
    """Misorientation angle distribution of randomly oriented crystals (Mackenzie for cubic): histogram of
    the disorientation of 200 000 random pairs, one bin per degree (probability density, 1/deg)."""
    if laue not in _RANDOM:
        a = random_rotations(200_000, 11)
        b = random_rotations(200_000, 12)
        ang = np.degrees(misorientation(a, b, laue))
        h, e = np.histogram(ang, bins=np.arange(0, 181, 1.0), density=True)
        _RANDOM[laue] = (0.5 * (e[1:] + e[:-1]), h)
    return _RANDOM[laue]


def _mis_hist(ang, laue):
    centres, rnd = random_distribution(laue)
    hi = float(centres[np.nonzero(rnd)[0].max()]) + 1
    bins = np.arange(0, hi + 1, 1.0)
    h, _ = np.histogram(ang, bins=bins, density=True) if len(ang) else (np.zeros(len(bins) - 1), None)
    c = 0.5 * (bins[1:] + bins[:-1])
    return c, h, np.interp(c, centres, rnd)


def _csl(gf, a, b, ang, laue):
    """Fraction of the boundary segments that are coincidence boundaries (cubic), Brandon criterion
    (15 deg / sqrt(Sigma)) for angle and axis, per CSL type."""
    out = {}
    if len(a) == 0:
        return {name: 0.0 for name, _t, _x in CSL}
    angs, axes = misorientation(gf[a], gf[b], laue, want_axis=True)
    angs = np.degrees(angs)
    ax = np.sort(np.abs(axes), axis=1)
    for name, theta, hkl in CSL:
        tol = 15.0 / np.sqrt(SIGMA[name])
        ref = np.sort(np.abs(np.array(hkl, float) / np.linalg.norm(hkl)))
        dev_axis = np.degrees(np.arccos(np.clip(ax @ ref, -1, 1)))
        out[name] = float(((np.abs(angs - theta) < tol) & (dev_axis < tol)).mean())
    return out


# ------------------------------------------------------------------ pole figures
PF_DEFAULTS = {"cubic": ["001", "011", "111"], "hexagonal": ["0001", "10-10", "11-20"],
               "trigonal": ["0001", "10-10", "11-20"], "tetragonal": ["001", "100", "110"],
               "orthorhombic": ["100", "010", "001"], "monoclinic": ["100", "010", "001"],
               "triclinic": ["100", "010", "001"]}


def pole_figures(res: Result, ph, st: Settings):
    from .symmetry import system_of
    fams = list(st.families) or PF_DEFAULTS[system_of(res.laue)]
    ok = res.grains["counted"]
    if st.pf_source == "grains" and ok.any():
        g, w = res.grains["g"][ok], res.grains["area"][ok]
    else:
        idx = np.nonzero(res.valid.ravel())[0]
        if len(idx) > st.max_points:
            idx = np.random.default_rng(3).choice(idx, st.max_points, replace=False)
        g, w = res.g.reshape(-1, 3, 3)[idx], None
    out = []
    for text in fams:
        try:
            hkl = I.parse_miller(text)
            fam = I.family_vectors(hkl, res.laue, ph.lattice, "plane")
        except Exception as exc:
            res.notes.append(f"Pole figure {text}: {exc}")
            continue
        d = I.pole_directions(g, fam)
        ww = None if w is None else np.repeat(w, len(fam))
        grid, ext, mx = I.pole_density(d, ww, sigma_deg=st.pf_sigma)
        name = "{" + text.strip().replace(" ", "") + "}"
        out.append((name, grid, ext, mx))
    return out


# ------------------------------------------------------------------ images
def ipf_image(res: Result, direction: str | None = None) -> np.ndarray:
    """(ny, nx, 3) RGB image of the IPF colours (invalid points black)."""
    img = I.ipf_colors(res.g, res.laue, direction or res.settings.ipf_dir)
    return np.where(res.valid[..., None], img, 0.0)


def grain_boundary_mask(labels: np.ndarray) -> np.ndarray:
    """(ny, nx) bool of points whose right or lower neighbour belongs to another grain."""
    b = np.zeros(labels.shape, bool)
    d = labels[:, :-1] != labels[:, 1:]
    b[:, :-1] |= d
    b[:, 1:] |= d
    d = labels[:-1] != labels[1:]
    b[:-1] |= d
    b[1:] |= d
    return b


def random_grain_colors(labels: np.ndarray, seed: int = 5) -> np.ndarray:
    n = int(labels.max()) + 1
    rgb = np.random.default_rng(seed).uniform(0.15, 1.0, (n, 3))
    rgb[0] = 0
    return rgb[labels]


def size_histogram(res: Result, bins: int = 25, area_weighted: bool = False):
    """Grain size distribution (ECD): bin edges, counts (or area fractions)."""
    ok = res.grains["counted"]
    e = res.grains["ecd"][ok]
    if len(e) == 0:
        return np.array([0, 1.0]), np.zeros(1)
    w = res.grains["area"][ok] if area_weighted else None
    h, edges = np.histogram(e, bins=bins, weights=w)
    if area_weighted:
        h = h / max(h.sum(), 1e-12) * 100
    return edges, h
