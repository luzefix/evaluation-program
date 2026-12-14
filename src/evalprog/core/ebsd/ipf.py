"""Inverse pole figure (IPF) colours, colour keys and pole figures.

An IPF colour answers: *which crystal direction points along the chosen sample direction*
(x, y or z of the sample)? Every grain gets a colour from the crystal direction ``h = g @ d``
(``d`` = sample direction, ``g`` = orientation). All symmetry-equivalent directions get the same
colour, so ``h`` is folded into one small *fundamental sector* of the sphere (for cubic the
triangle [001] - [101] - [111]); the three corners are red, green and blue.

Colour scheme (simple and common, not the optimised Nolze-Hielscher one):

* cubic: sort the absolute components of ``h`` (x <= y <= z); ``(R, G, B) = (z - y, y - x, x)``
  (pure red at [001], green at [101], blue at [111]), scaled to the maximum, square root for brightness.
* all other classes: polar angle ``theta`` from the c axis and azimuth ``phi`` folded into the
  sector of the Laue class; ``R = 1 - theta/90 deg``, ``G = (1 - w) theta/90 deg``,
  ``B = w theta/90 deg`` with ``w = phi / sector width``.
"""

from __future__ import annotations

import numpy as np

from .symmetry import operators, system_of

# Laue class -> (azimuthal period, folded by a mirror?, sector width) in degrees (non-cubic classes)
_SECTORS = {
    "6/mmm": (60.0, True, 30.0), "6/m": (60.0, False, 60.0),
    "-3m": (120.0, True, 60.0), "-3": (120.0, False, 120.0),
    "4/mmm": (90.0, True, 45.0), "4/m": (90.0, False, 90.0),
    "mmm": (180.0, True, 90.0), "2/m": (360.0, True, 180.0), "-1": (360.0, False, 360.0),
}
DIRECTIONS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def ipf_colors(g, laue: str, direction="z") -> np.ndarray:
    """RGB colours (float 0-1, shape (...,3)) of orientations ``g`` (...,3,3) for a sample direction
    ('x', 'y', 'z' or a 3-vector)."""
    d = np.asarray(DIRECTIONS[direction] if isinstance(direction, str) else direction, float)
    d = d / np.linalg.norm(d)
    h = np.einsum("...ab,b->...a", g, d)                      # crystal direction along the sample direction
    return key_colors(h, laue)


def key_colors(h, laue: str) -> np.ndarray:
    """Colour of crystal directions ``h`` (...,3) (need not be normalised)."""
    h = _unit(np.asarray(h, float))
    if system_of(laue) == "cubic":
        a = np.sort(np.abs(h), axis=-1)                       # x <= y <= z
        rgb = np.stack([a[..., 2] - a[..., 1], a[..., 1] - a[..., 0], a[..., 0]], axis=-1)
        rgb = rgb / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-12)
        return np.sqrt(rgb)
    period, fold, width = _SECTORS[laue]
    theta = np.degrees(np.arccos(np.clip(np.abs(h[..., 2]), 0, 1))) / 90.0
    phi = np.degrees(np.arctan2(h[..., 1], h[..., 0])) % period
    if fold:
        phi = np.minimum(phi, period - phi)
    w = np.clip(phi / width, 0, 1)
    rgb = np.stack([1 - theta, (1 - w) * theta, w * theta], axis=-1)
    rgb = rgb / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-12)
    return np.sqrt(rgb)


def key_image(laue: str, n: int = 240):
    """Colour key of an IPF map: RGBA image on the stereographic projection of the fundamental sector
    and its extent ``(x0, x1, y0, y1)``. Points outside the sector are transparent."""
    cubic = system_of(laue) == "cubic"
    lim = 0.45 if cubic else 1.0
    xs = np.linspace(0, lim, n)
    X, Y = np.meshgrid(xs, xs)
    r2 = X * X + Y * Y
    z = (1 - r2) / (1 + r2)                                   # inverse stereographic projection
    f = 1 + z
    h = np.stack([X * f, Y * f, z], axis=-1)
    if cubic:
        inside = (h[..., 0] >= -1e-9) & (h[..., 0] <= h[..., 1] + 1e-9) & (h[..., 1] <= h[..., 2] + 1e-9)
    else:
        phi = np.degrees(np.arctan2(h[..., 1], h[..., 0])) % 360
        inside = (r2 <= 1) & (phi <= _SECTORS[laue][2] + 1e-9)
    rgba = np.zeros(X.shape + (4,))
    rgba[..., :3] = key_colors(h, laue)
    rgba[..., 3] = inside
    return rgba, (0, lim, 0, lim)


# ------------------------------------------------------------------ pole figures
def lattice_matrices(lattice):
    """Direct and reciprocal basis (rows = vectors in an orthonormal frame, x ∥ a, z ∥ c*)."""
    a, b, c, al, be, ga = lattice
    al, be, ga = np.radians([al, be, ga])
    v1 = np.array([a, 0, 0])
    v2 = np.array([b * np.cos(ga), b * np.sin(ga), 0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 1e-12))
    A = np.array([v1, v2, [cx, cy, cz]])
    R = np.linalg.inv(A).T                                    # rows: a*, b*, c*
    return A, R


def parse_miller(text: str):
    """'1 1 1', '111', '-1,1,0' or four-index Miller-Bravais '1 0 -1 0' -> (h, k, l)."""
    t = text.strip()
    for ch in "{}()[]<>,":
        t = t.replace(ch, " ")
    if " " in t.strip():
        parts = t.split()
    else:
        parts, i = [], 0
        t = t.strip()
        while i < len(t):
            if t[i] == "-":
                parts.append(t[i:i + 2])
                i += 2
            else:
                parts.append(t[i])
                i += 1
    v = [int(p) for p in parts]
    if len(v) == 4:
        return v[0], v[1], v[3]                                # (hkil) -> (hkl)
    if len(v) != 3:
        raise ValueError(f"'{text}' is not a Miller index")
    return tuple(v)


def family_vectors(hkl, laue: str, lattice, kind: str = "plane") -> np.ndarray:
    """All symmetry-equivalent crystal directions of a plane normal {hkl} (or direction <uvw>) as unit
    vectors in the crystal frame (with the inverses, so + and - are both present)."""
    A, R = lattice_matrices(lattice)
    v = np.asarray(hkl, float) @ (R if kind == "plane" else A)
    ops = operators(laue)
    allv = _unit(np.concatenate([ops @ v, -(ops @ v)]))
    keep = []
    for x in allv:
        if not any(np.allclose(x, k, atol=1e-6) for k in keep):
            keep.append(x)
    return np.array(keep)


def pole_directions(g, family: np.ndarray) -> np.ndarray:
    """Sample-frame directions (n*m, 3) of crystal directions ``family`` (m,3) for orientations ``g`` (n,3,3):
    ``d_sample = g^T h``."""
    return np.einsum("nba,mb->nma", g, family).reshape(-1, 3)


def project(d: np.ndarray, kind: str = "equal-area") -> np.ndarray:
    """Upper-hemisphere projection (n,2) of unit vectors onto the unit disc; vectors with z < 0 are
    flipped to their antipode (a pole and its inverse are the same for centrosymmetric Laue classes)."""
    d = np.where(d[:, 2:3] < 0, -d, d)
    z = np.clip(d[:, 2], -1, 1)
    f = 1 / (1 + z) if kind == "stereographic" else 1 / np.sqrt(1 + z)     # Wulff / Schmidt (Lambert)
    return d[:, :2] * f[:, None]


def pole_density(d: np.ndarray, weights=None, n: int = 181, sigma_deg: float = 6.0):
    """Density of poles in multiples of a random distribution (mrd) on an equal-area grid.

    Returns ``(grid (n, n), extent, max)``; points outside the unit disc are NaN. The grid is
    smoothed with a Gaussian of ``sigma_deg`` (angular, exact near the centre) in the equal-area
    plane, where equal areas on the sphere are equal areas on the plot."""
    from scipy.ndimage import gaussian_filter
    xy = project(d, "equal-area")
    edges = np.linspace(-1, 1, n + 1)
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[edges, edges], weights=weights)
    h = h.T                                                    # rows = y
    c = (edges[:-1] + edges[1:]) / 2
    X, Y = np.meshgrid(c, c)
    inside = X * X + Y * Y <= 1
    sig_px = max(0.6, np.radians(sigma_deg) / np.sqrt(2) / (2.0 / n))     # r ≈ theta / sqrt(2) near the centre
    sm = gaussian_filter(h, sig_px, mode="constant")
    norm = gaussian_filter(inside.astype(float), sig_px, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        sm = np.where(norm > 1e-9, sm / norm, 0.0)
    sm = np.where(inside, sm, np.nan)
    mean = np.nanmean(sm)
    if mean > 0:
        sm = sm / mean
    return sm, (-1, 1, -1, 1), float(np.nanmax(sm))
