"""Laue (thickness) fringes and superlattice satellites in symmetric 2theta-omega scans.

Usable without the GUI. Two levels of analysis:

1. **Peak-position analysis** (model free, robust):

   * :func:`laue_fringe_analysis` - maxima of the thickness fringes around a film
     reflection -> fringe spacing -> coherent film thickness ``t``.
   * :func:`satellite_analysis` - positions of superlattice satellites SL_n ->
     period ``Lambda`` and position of SL0 (average out-of-plane spacing).

2. **Kinematic model fits** (fit the whole intensity profile on a log scale):

   * :func:`fit_laue` - single film of ``N`` unit cells, interference (Laue) function,
     optional Gaussian distribution of ``N`` (thickness inhomogeneity / roughness).
   * :func:`fit_superlattice` - ``[A_nA / B_nB] x N_rep`` stack of atomic planes,
     lattice sum of the scattered amplitude.

Physical assumptions (also listed in :data:`ASSUMPTIONS`):

* Symmetric reflection, 2theta/omega (coupled) scan: the scattering vector is along
  the surface normal, so only the out-of-plane spacings enter. Positions are used in
  reciprocal units ``s = 2 sin(theta) / lambda = 1/d`` (1/Angstrom); for a (0 0 l)
  reflection ``s = l / c``.
* Radiation Cu K-alpha1 (lambda = 1.540598 Angstrom) unless the scan says otherwise;
  in the model fits a K-alpha2 copy (lambda = 1.544426 Angstrom, ratio 0.5) can be
  added. For the position analysis the K-alpha2 contribution is ignored (it only
  broadens the fringes, the spacing in ``s`` is the same for both lines).
* Kinematic (single-scattering) theory: valid for thin films / superlattices
  (well below the extinction length, i.e. up to ~100 nm for oxides); no dynamical
  effects, no absorption, no refraction correction.
* Scattering factors are taken as constant over the fitted window (no s-dependence
  of f, no Debye-Waller factor), and the Lorentz-polarisation factor is neglected
  (it varies slowly over a window of a few degrees).
* Instrumental resolution is a Gaussian in 2theta (FWHM fitted or fixed).
* Laue fringes: coherent, homogeneously strained film of ``N`` planes with spacing
  ``c``; the fringe spacing gives the *coherently scattering* thickness, which can
  be smaller than the total thickness (dead / relaxed / intermixed layers).
* Superlattice: perfectly periodic stack with sharp interfaces; the spacing at an
  interface is the mean of the two spacings. Interface roughness and period
  fluctuations are not modelled (they reduce the satellite intensities; the fitted
  scattering contrast then comes out too small, positions and period stay correct).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

from ..lsq import inv_normal
from .io import CU_KA1, CU_KA2, KA2_RATIO

ASSUMPTIONS = (
    "Symmetric 2θ/ω scan (scattering vector ‖ surface normal), only out-of-plane spacings.",
    "Cu Kα1, λ = 1.540598 Å (Kα2 optional in the model fit, ratio 0.5).",
    "Reciprocal coordinate s = 2 sin θ / λ = 1/d; for (0 0 l): s = l / c.",
    "Kinematic theory: thin film, no dynamical scattering, absorption or refraction.",
    "Constant scattering factors over the window, Lorentz-polarisation factor neglected.",
    "Gaussian instrumental resolution in 2θ.",
    "Laue fringes give the coherently scattering thickness.",
    "Superlattice: periodic, sharp interfaces, interface spacing = mean of both spacings.",
)


# --------------------------------------------------------------------------
# coordinates
# --------------------------------------------------------------------------
def s_from_tt(tt, wavelength=CU_KA1):
    """Reciprocal coordinate s = 2 sin(theta)/lambda (1/Angstrom)."""
    return 2.0 * np.sin(np.radians(np.asarray(tt, float)) / 2.0) / wavelength


def tt_from_s(s, wavelength=CU_KA1):
    with np.errstate(invalid="ignore"):
        return np.degrees(2.0 * np.arcsin(np.asarray(s, float) * wavelength / 2.0))


def _mask(x, exclude):
    m = np.isfinite(x)
    for lo, hi in exclude or ():
        m &= ~((x >= lo) & (x <= hi))
    return m


def strip_ka2(tt, intensity, wavelength=CU_KA1, wavelength2=CU_KA2, ratio=KA2_RATIO):
    """Rachinger correction: remove the K-alpha2 contribution, I1(x) = I(x) - r I1(x - delta(x)),
    evaluated from low to high angle. Returns the K-alpha1-only intensity (clipped at 0)."""
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float).copy()
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    s = np.sin(np.radians(xs) / 2) * wavelength2 / wavelength
    x_src = xs - (np.degrees(2 * np.arcsin(np.clip(s, -1, 1))) - xs)   # angle whose Ka2 lands on xs
    out = ys.copy()
    j = 0
    for i in range(xs.size):
        xi = x_src[i]
        if xi <= xs[0]:
            continue
        while j < i - 1 and xs[j + 1] < xi:
            j += 1
        f = (xi - xs[j]) / (xs[j + 1] - xs[j]) if xs[j + 1] > xs[j] else 0.0
        out[i] = ys[i] - ratio * (out[j] * (1 - f) + out[j + 1] * f)
    res = np.empty_like(out)
    res[order] = np.clip(out, 0.0, None)
    return res


# --------------------------------------------------------------------------
# peak detection on a log scale
# --------------------------------------------------------------------------
def find_log_maxima(tt, intensity, *, prominence=0.05, smooth=7, exclude=(), min_distance=None):
    """Local maxima of log10(I) after Savitzky-Golay smoothing.

    ``prominence`` in decades. ``exclude``: list of (lo, hi) 2theta ranges (e.g. the
    substrate peak). Returns (positions, log10 heights, prominences), positions refined
    by a parabola through the three smoothed points around each maximum.
    """
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    ly = np.log10(np.clip(y, 0.5, None))
    if smooth and smooth >= 5 and x.size > smooth + 2:
        win = int(smooth) | 1
        ly = savgol_filter(ly, win, 2)
    kw = {"prominence": prominence}
    if min_distance:
        step = float(np.median(np.diff(x)))
        kw["distance"] = max(1, int(round(min_distance / step)))
    idx, props = find_peaks(ly, **kw)
    keep = _mask(x[idx], exclude)
    idx, prom = idx[keep], props["prominences"][keep]
    pos = []
    for i in idx:
        if 0 < i < x.size - 1:
            y0, y1, y2 = ly[i - 1], ly[i], ly[i + 1]
            den = y0 - 2 * y1 + y2
            dx = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            dx = float(np.clip(dx, -1, 1))
            pos.append(x[i] + dx * (x[i + 1] - x[i - 1]) / 2)
        else:
            pos.append(x[i])
    return np.array(pos, float), ly[idx], np.asarray(prom, float)


# --------------------------------------------------------------------------
# 1. Laue fringe positions -> thickness
# --------------------------------------------------------------------------
def fringe_period_periodogram(s, intensity, s0, *, exclude_s, mask=None, step_s=None, bg=1.0,
                              t_min=None, t_max=None):
    """Thickness t (Angstrom) whose fringe frequency dominates the log intensity.

    Each side of the main peak (|s - s0| > ``exclude_s``) is detrended with a straight
    line in log10 I vs log|s - s0| (the Laue envelope falls as (s - s0)^-2) and the
    Lomb-Scargle periodogram of both sides is summed. Search range: t from
    ~2/(window) to 1/(4 step_s) (Nyquist with margin).
    """
    from scipy.signal import lombscargle
    s = np.asarray(s, float)
    ly = np.log10(np.clip(np.asarray(intensity, float), max(bg, 0.5) * 0.5, None))
    m = np.isfinite(ly) if mask is None else (np.asarray(mask) & np.isfinite(ly))
    step_s = step_s or float(np.median(np.abs(np.diff(s))))
    span = float(np.max(np.abs(s[m] - s0)))
    t_lo = t_min or max(1.0 / span * 2.0, 2.0 / exclude_s * 0.3) if exclude_s > 0 else 1.0 / span * 2
    t_hi = t_max or 1.0 / (4 * step_s)
    ts = np.geomspace(t_lo, t_hi, 3000)
    power = np.zeros_like(ts)
    for g in (-1, 1):
        sel = m & (g * (s - s0) > exclude_s)
        if sel.sum() < 12:
            continue
        u = np.abs(s[sel] - s0)
        v = ly[sel]
        A = np.column_stack([np.log(u), np.ones_like(u)])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = v - A @ coef
        r = r - r.mean()
        power += lombscargle(u, r, 2 * np.pi * ts, precenter=True, normalize=False) * sel.sum()
    if not np.any(power > 0):
        raise ValueError("Not enough points beside the main peak for the fringe period")
    return float(ts[int(np.argmax(power))])


@dataclass
class LaueAnalysis:
    center: float                 # 2theta of the main (Bragg) maximum
    positions: np.ndarray         # 2theta of the fringe maxima used
    orders: np.ndarray            # signed fringe index (- left, + right of the main peak)
    spacing_s: float              # fringe spacing in s (1/Angstrom)
    thickness: float              # Angstrom
    thickness_err: float
    wavelength: float = CU_KA1
    lattice: float | None = None  # out-of-plane spacing per unit cell (Angstrom), if given
    n_cells: float | None = None

    def describe(self) -> str:
        t = f"t = {self.thickness / 10:.2f} ± {self.thickness_err / 10:.2f} nm from {self.positions.size} fringes"
        if self.n_cells:
            t += f" (≈ {self.n_cells:.1f} unit cells)"
        return t


def laue_fringe_analysis(tt, intensity, *, center=None, window=None, exclude=(), prominence=0.05,
                         smooth=None, wavelength=CU_KA1, lattice=None, max_order=30, ka2=True,
                         wavelength2=CU_KA2, ka2_ratio=KA2_RATIO) -> LaueAnalysis:
    """Film thickness from the spacing of the Laue fringe maxima.

    For a film of thickness t the secondary maxima of |sin(pi t s)/sin(pi c s)|^2 lie at
    ``s_k ~ s_0 +- (k + 1/2)/t`` (k = 1, 2, ...), i.e. equidistant with spacing 1/t
    (the first one is slightly shifted). The fringe index is assigned from the
    median spacing (gaps of missing fringes are allowed), and ``s`` versus index is
    fitted with a common slope 1/t and one intercept per side.

    ``ka2``: remove the K-alpha2 replica first (Rachinger), otherwise every fringe is a doublet.
    ``center``: 2theta of the film peak (default: strongest maximum outside ``exclude``).
    ``window``: (lo, hi) 2theta range to search. ``lattice``: c (Angstrom) to report N = t/c.
    """
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float)
    if window:
        m = (x >= window[0]) & (x <= window[1])
        x, y = x[m], y[m]
    if x.size < 10:
        raise ValueError("Too few points in the fringe window")
    if ka2:
        y = strip_ka2(x, y, wavelength, wavelength2, ka2_ratio)
    free = _mask(x, exclude)
    if center is None:
        center = float(x[free][np.argmax(y[free])])
    bg = max(float(np.percentile(y[free], 5)), 0.5)
    s0 = float(s_from_tt(center, wavelength))
    sx = s_from_tt(x, wavelength)
    step_s = float(np.median(np.abs(np.diff(sx))))
    from .peaks import estimate_fwhm
    i_c = int(np.argmin(np.abs(x - center)))
    w_lin = estimate_fwhm(x, y, i_c, bg)
    half_s = abs(float(s_from_tt(center + w_lin, wavelength)) - s0)   # ~ one FWHM in s
    # 1) fringe period from a periodogram of the detrended log intensity (uses all points)
    t_fft = fringe_period_periodogram(sx, y, s0, exclude_s=1.2 * half_s, mask=free, step_s=step_s, bg=bg)
    d_est = 1.0 / t_fft
    # 2) positions of the maxima
    step = float(np.median(np.diff(np.sort(x))))
    if smooth is None:
        smooth = max(5, int(round(0.15 * d_est / max(step_s, 1e-12))))
    pos, lh, prom = find_log_maxima(x, y, prominence=prominence, smooth=smooth, exclude=exclude)
    real = 10 ** lh > bg + 3 * np.sqrt(bg) + 1
    pos, lh = pos[real], lh[real]
    s = s_from_tt(pos, wavelength)
    side = s - s0
    keep = np.abs(side) > max(3 * step_s, 0.8 * half_s)
    pos, s, side, lh = pos[keep], s[keep], side[keep], lh[keep]
    # 3) index: secondary maxima at (k + 1/2) / t; keep one maximum per index, the one
    # closest to the expected position, and only those within 30 % of a spacing
    k = np.maximum(np.round(np.abs(side) / d_est - 0.5), 1).astype(int)
    expected = (k + 0.5) * d_est
    ok = (np.abs(np.abs(side) - expected) < 0.3 * d_est) & (k <= max_order)
    pos, s, side, k, expected = pos[ok], s[ok], side[ok], k[ok], expected[ok]
    sgn = np.sign(side).astype(int)
    sel = []
    for g in (-1, 1):
        for kk in np.unique(k[sgn == g]):
            ii = np.where((sgn == g) & (k == kk))[0]
            sel.append(ii[np.argmin(np.abs(np.abs(side[ii]) - expected[ii]))])
    sel = np.array(sorted(sel), int)
    pos, s, sgn, k = pos[sel], s[sel], sgn[sel], k[sel]
    if pos.size < 2:
        raise ValueError("Fewer than two fringe maxima found (lower the prominence or widen the window)")
    sides = [g for g in (-1, 1) if np.any(sgn == g)]
    cols = [sgn * k] + [(sgn == g).astype(float) for g in sides]
    A = np.column_stack(cols)
    if s.size <= A.shape[1]:
        # not enough points for a fit with intercepts: use the plain spacing estimate
        slope, slope_err = d_est, float("nan")
        if s.size >= 2 and len(sides) == 1:
            slope = abs(float(np.diff(np.sort(s)).mean() / max(np.diff(np.sort(k)).mean(), 1)))
    else:
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        slope = float(coef[0])
        resid = s - A @ coef
        dof = s.size - A.shape[1]
        cov = np.linalg.pinv(A.T @ A) * float(np.sum(resid ** 2)) / dof
        slope_err = float(np.sqrt(max(cov[0, 0], 0)))
    t = 1.0 / slope
    t_err = slope_err / slope ** 2 if np.isfinite(slope_err) else float("nan")
    return LaueAnalysis(center=float(center), positions=pos, orders=(sgn * k).astype(int), spacing_s=slope,
                        thickness=float(t), thickness_err=float(t_err), wavelength=wavelength,
                        lattice=lattice, n_cells=float(t / lattice) if lattice else None)


# --------------------------------------------------------------------------
# 2. Satellite positions -> superlattice period
# --------------------------------------------------------------------------
@dataclass
class SatelliteAnalysis:
    positions: np.ndarray         # 2theta of the satellites used
    orders: np.ndarray            # satellite order n (SL0 = 0)
    period: float                 # Lambda (Angstrom)
    period_err: float
    s0: float                     # position of SL0 in s (1/Angstrom)
    s0_err: float
    tt0: float                    # 2theta of SL0 (from the fit)
    l: int = 1                    # reflection order used for the average spacing
    wavelength: float = CU_KA1

    @property
    def mean_spacing(self) -> float:
        """Average out-of-plane spacing per unit cell (Angstrom): c_avg = l / s0."""
        return self.l / self.s0

    @property
    def cells_per_period(self) -> float:
        """Lambda / c_avg = nA + nB (exact for a perfect superlattice)."""
        return self.period / self.mean_spacing

    def describe(self) -> str:
        return (f"Λ = {self.period / 10:.3f} ± {self.period_err / 10:.3f} nm, SL0 at 2θ = {self.tt0:.4f}°, "
                f"c̄ = {self.mean_spacing:.4f} Å, Λ/c̄ = {self.cells_per_period:.2f} u.c. "
                f"({self.positions.size} satellites, orders {self.orders.min():+d}…{self.orders.max():+d})")


def satellite_analysis(positions, *, sl0=None, heights=None, l=1, wavelength=CU_KA1,
                       spacing=None) -> SatelliteAnalysis:
    """Superlattice period from satellite positions (2theta).

    Satellites of a superlattice with period Lambda lie at ``s_n = s0 + n / Lambda``.
    ``sl0``: 2theta of the zero-order peak (default: the strongest of ``heights``, else
    the middle one). ``spacing``: approximate satellite spacing in s; default the
    smallest robust spacing between neighbours. ``l``: reflection order to which SL0
    belongs (for the average spacing c_avg = l / s0).
    """
    pos = np.sort(np.asarray(positions, float))
    if pos.size < 2:
        raise ValueError("Need at least two satellite positions")
    s = s_from_tt(pos, wavelength)
    if sl0 is None:
        if heights is not None:
            h = np.asarray(heights, float)[np.argsort(np.asarray(positions, float))]
            sl0 = pos[int(np.argmax(h))]
        else:
            sl0 = pos[pos.size // 2]
    s_ref = float(s_from_tt(sl0, wavelength))
    if spacing is None:
        d = np.diff(s)
        d = d[d > 0]
        # use the lower half of the spacings: missing satellites make gaps of 2x, 3x
        spacing = float(np.median(np.sort(d)[:max(1, (d.size + 1) // 2)]))
    n = np.round((s - s_ref) / spacing).astype(int)
    # one position per order (closest to expectation)
    sel = []
    for nn in np.unique(n):
        ii = np.where(n == nn)[0]
        sel.append(ii[np.argmin(np.abs(s[ii] - (s_ref + nn * spacing)))])
    sel = np.array(sel)
    pos, s, n = pos[sel], s[sel], n[sel]
    if np.unique(n).size < 2:
        raise ValueError("All peaks were assigned to the same order; check SL0 / spacing")
    A = np.column_stack([n, np.ones_like(n, dtype=float)])
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    if s.size > 2:
        resid = s - A @ coef
        cov = np.linalg.pinv(A.T @ A) * float(np.sum(resid ** 2)) / (s.size - 2)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    else:
        err = np.array([np.nan, np.nan])
    inv_L, s0 = float(coef[0]), float(coef[1])
    L = 1.0 / inv_L
    return SatelliteAnalysis(positions=pos, orders=n, period=L, period_err=float(err[0] / inv_L ** 2),
                             s0=s0, s0_err=float(err[1]), tt0=float(tt_from_s(s0, wavelength)), l=int(l),
                             wavelength=wavelength)


def find_satellites(tt, intensity, *, period=None, sl0=None, exclude=(), n_max=6, min_separation=0.4,
                    smooth=7, wavelength=CU_KA1, ka2=True, wavelength2=CU_KA2, ka2_ratio=KA2_RATIO):
    """Positions and log heights of superlattice satellites in a scan.

    With an approximate ``period`` (Angstrom, e.g. the nominal nA*dA + nB*dB) the highest
    maximum in each window ``s_SL0 + n/period +- 0.3/period`` is taken (n = -n_max..n_max),
    which skips the thickness fringes between the satellites. Without it the strongest
    maxima that are at least ``min_separation`` (deg 2theta) apart are used.
    ``sl0``: 2theta of SL0 (default: strongest maximum outside ``exclude``).
    """
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float)
    if ka2:
        y = strip_ka2(x, y, wavelength, wavelength2, ka2_ratio)
    pos, lh, _ = find_log_maxima(x, y, prominence=0.02, smooth=smooth, exclude=exclude)
    if pos.size == 0:
        raise ValueError("No maxima found")
    if sl0 is None:
        sl0 = float(pos[np.argmax(lh)])
    s_ref = float(s_from_tt(sl0, wavelength))
    s = s_from_tt(pos, wavelength)
    if period:
        out = []
        for n in range(-n_max, n_max + 1):
            m = np.abs(s - (s_ref + n / period)) < 0.3 / period
            if np.any(m):
                i = np.where(m)[0][np.argmax(lh[m])]
                out.append(i)
        idx = np.array(out, int)
    else:
        idx = []
        for i in np.argsort(lh)[::-1]:
            if all(abs(pos[i] - pos[j]) >= min_separation for j in idx):
                idx.append(i)
            if len(idx) >= 2 * n_max + 1:
                break
        idx = np.array(sorted(idx, key=lambda i: pos[i]), int)
    return pos[idx], lh[idx]


def suggest_layer_numbers(period, d_a, d_b, *, tol=0.03, n_max=40):
    """Integer (nA, nB) with nA*dA + nB*dB within ``tol`` (relative) of the period,
    sorted by deviation."""
    out = []
    for na in range(1, n_max + 1):
        nb = int(round((period - na * d_a) / d_b))
        for nbb in (nb - 1, nb, nb + 1):
            if nbb < 1:
                continue
            L = na * d_a + nbb * d_b
            dev = (L - period) / period
            if abs(dev) <= tol:
                out.append((na, nbb, float(L), float(dev)))
    out = sorted(set(out), key=lambda r: abs(r[3]))
    return out


# --------------------------------------------------------------------------
# kinematic models
# --------------------------------------------------------------------------
def laue_function(s, n_planes, spacing):
    """|sum_{j<N} exp(2 pi i s j c)|^2 = sin^2(pi N c s) / sin^2(pi c s), normalised to 1 at
    the Bragg condition. ``n_planes`` integer."""
    x = np.pi * spacing * np.asarray(s, float)
    num = np.sin(n_planes * x)
    den = np.sin(x)
    small = np.abs(den) < 1e-9
    out = np.empty_like(x)
    out[~small] = (num[~small] / den[~small]) ** 2
    out[small] = float(n_planes) ** 2
    return out / float(n_planes) ** 2


def laue_intensity(s, n_cells, spacing, sigma_n=0.0):
    """Laue function averaged over a Gaussian distribution of the number of cells
    (mean ``n_cells`` - may be non-integer, width ``sigma_n``)."""
    sig = max(float(sigma_n), 0.3)          # keeps the model continuous in n_cells
    lo = max(1, int(np.floor(n_cells - 4 * sig)))
    hi = max(lo, int(np.ceil(n_cells + 4 * sig)))
    ns = np.arange(lo, hi + 1)
    w = np.exp(-0.5 * ((ns - n_cells) / sig) ** 2)
    w /= w.sum()
    out = np.zeros_like(np.asarray(s, float))
    for n, wi in zip(ns, w):
        out += wi * laue_function(s, n, spacing) * (n / n_cells) ** 2
    return out


def superlattice_planes(n_a, d_a, n_b, d_b, n_rep, f_ratio=1.0):
    """Plane positions z_j and scattering factors f_j of a [A_nA / B_nB] x n_rep stack
    (A first, f_A = 1, f_B = f_ratio). Interface spacing = (dA + dB)/2."""
    period_z = []
    period_f = []
    z = 0.0
    for i in range(n_a):
        period_z.append(z)
        period_f.append(1.0)
        z += d_a if i < n_a - 1 else 0.5 * (d_a + d_b)
    for i in range(n_b):
        period_z.append(z)
        period_f.append(f_ratio)
        z += d_b if i < n_b - 1 else 0.5 * (d_a + d_b)
    L = n_a * d_a + n_b * d_b
    zz = (np.array(period_z)[None, :] + L * np.arange(n_rep)[:, None]).ravel()
    ff = np.tile(period_f, n_rep)
    return zz, ff


def superlattice_intensity(s, n_a, d_a, n_b, d_b, n_rep, f_ratio=1.0):
    """Kinematic intensity of the stack, normalised to 1 for an A-only crystal of the
    same number of planes at its Bragg condition. Uses |F_period|^2 x Laue(n_rep, Lambda)."""
    s = np.asarray(s, float)
    zp, fp = superlattice_planes(n_a, d_a, n_b, d_b, 1, f_ratio)
    phase = 2j * np.pi * np.outer(s, zp)
    F = np.exp(phase) @ fp
    L = n_a * d_a + n_b * d_b
    lf = laue_function(s, n_rep, L) * float(n_rep) ** 2
    return np.abs(F) ** 2 * lf / float((n_a + n_b) * n_rep) ** 2


def _instrument(x, fn, resolution, wavelength, wavelength2, ka2_ratio):
    """Evaluate ``fn(s)`` for K-alpha1 (+ K-alpha2) and convolve with a Gaussian of FWHM
    ``resolution`` (deg 2theta) on a uniform grid."""
    x = np.asarray(x, float)
    step = float(np.median(np.diff(np.sort(x)))) if x.size > 1 else 0.01
    if resolution and resolution > 0:
        step = min(step, resolution / 4)
        pad = 3 * resolution
    else:
        pad = 0.0
    grid = np.arange(x.min() - pad, x.max() + pad + step / 2, step)
    y = fn(s_from_tt(grid, wavelength))
    if wavelength2 and ka2_ratio > 0:
        y = y + ka2_ratio * fn(s_from_tt(grid, wavelength2))
    if resolution and resolution > 0:
        sig = resolution / (2 * np.sqrt(2 * np.log(2)))
        k = np.arange(-int(np.ceil(4 * sig / step)), int(np.ceil(4 * sig / step)) + 1) * step
        g = np.exp(-0.5 * (k / sig) ** 2)
        g /= g.sum()
        y = np.convolve(y, g, mode="same")
    return np.interp(x, grid, y)


# --------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------
@dataclass
class ModelFit:
    kind: str                      # 'laue' or 'superlattice'
    params: dict                   # name -> value
    errors: dict                   # name -> 1 sigma
    fixed: dict                    # fixed inputs (integers, wavelengths)
    x: np.ndarray
    y: np.ndarray
    y_fit: np.ndarray
    mask: np.ndarray               # points used in the fit
    chi2_log: float                # mean squared residual of log10 I
    success: bool
    message: str = ""
    _fn: object = field(default=None, repr=False)

    def evaluate(self, x):
        return self._fn(np.asarray(x, float))

    def describe(self) -> str:
        p, e = self.params, self.errors

        def pm(k, scale=1.0, unit="", fmt=".4f"):
            v = p[k] * scale
            er = e.get(k, float("nan")) * scale
            return f"{v:{fmt}}" + (f" ± {er:{fmt}}" if np.isfinite(er) else "") + unit

        if self.kind == "laue":
            return (f"c = {pm('c', unit=' Å')}, N = {pm('N', fmt='.1f')}, t = {pm('t', 0.1, ' nm', '.2f')}, "
                    f"σ_N = {pm('sigma_N', fmt='.2f')}, res = {p['resolution']:.4f}°, "
                    f"rms(log I) = {np.sqrt(self.chi2_log):.3f}")
        f = self.fixed
        return (f"[{f['n_a']}×A / {f['n_b']}×B]×{f['n_rep']}: d_A = {pm('d_a', unit=' Å')}, "
                f"d_B = {pm('d_b', unit=' Å')}, Λ = {pm('period', 0.1, ' nm', '.3f')}, "
                f"t = {p['thickness'] / 10:.2f} nm, f_B/f_A = {pm('f_ratio', fmt='.3f')}, "
                f"res = {p['resolution']:.4f}°, rms(log I) = {np.sqrt(self.chi2_log):.3f}")


def _fit_log(x, y, mask, model, p0, lo, hi):
    floor = 0.5
    ly = np.log10(np.clip(y[mask], floor, None))
    xm = x[mask]

    def resid(p):
        return np.log10(np.clip(model(xm, p), floor, None)) - ly

    res = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", max_nfev=4000)
    dof = max(int(mask.sum()) - len(p0), 1)
    chi2 = float(np.sum(res.fun ** 2)) / dof
    try:
        cov = inv_normal(res.jac) * chi2
        perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        perr = np.full(len(p0), np.nan)
    return res, perr, chi2


def fit_laue(tt, intensity, *, l=1, c0=None, n0=None, window=None, exclude=(), sigma_n0=1.0,
             resolution=0.02, fit_resolution=False, fit_sigma=True, wavelength=CU_KA1,
             wavelength2=CU_KA2, ka2_ratio=KA2_RATIO, fit_ka2=True, background=None) -> ModelFit:
    """Fit a single-film Laue profile around the (0 0 l) film reflection.

    Model: I(2theta) = bg + A * [L(s1) + r L(s2)] (*) Gaussian(resolution), with
    L = Laue function of N cells of spacing c averaged over a Gaussian distribution of N
    (width sigma_N), s1/s2 for K-alpha1/2. Fitted on log10 I. Free: c, N, A, bg
    (+ sigma_N, resolution). ``c0``/``n0`` start values (default from the peak position
    and the fringe spacing). ``exclude``: 2theta ranges left out (substrate peak).
    """
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float)
    if window:
        m = (x >= window[0]) & (x <= window[1])
        x, y = x[m], y[m]
    mask = _mask(x, exclude) & np.isfinite(y)
    if mask.sum() < 15:
        raise ValueError("Too few points for the Laue fit")
    wl2 = wavelength2 if fit_ka2 else None
    r = ka2_ratio if fit_ka2 else 0.0
    xm, ym = x[mask], y[mask]
    i_pk = int(np.argmax(ym))
    if c0 is None:
        c0 = l / float(s_from_tt(xm[i_pk], wavelength))
    if n0 is None:
        try:
            la = laue_fringe_analysis(x, y, center=xm[i_pk], exclude=exclude, wavelength=wavelength)
            n0 = la.thickness / c0
        except ValueError:
            # from the peak width: FWHM_s ~ 0.886 / t
            from .peaks import estimate_fwhm
            w = estimate_fwhm(xm, ym, i_pk, float(np.percentile(ym, 5)))
            ds = float(s_from_tt(xm[i_pk] + w / 2, wavelength) - s_from_tt(xm[i_pk] - w / 2, wavelength))
            n0 = 0.886 / ds / c0
    bg0 = background if background is not None else max(float(np.percentile(ym, 3)), 0.5)
    a0 = max(float(ym[i_pk]) - bg0, 1.0)
    # one scattering plane per unit cell (spacing c): its Laue function peaks at every
    # s = l/c, the per-cell structure factor is part of the amplitude A
    names = ["c", "N", "logA", "logbg", "sigma_N", "resolution"]
    free = [True, True, True, background is None, fit_sigma, fit_resolution]
    full0 = np.array([c0, n0, np.log10(a0), np.log10(bg0), sigma_n0, resolution], float)
    lo_full = np.array([c0 * 0.97, 2.0, np.log10(a0) - 3, np.log10(bg0) - 3, 0.0, 1e-4])
    hi_full = np.array([c0 * 1.03, 5000.0, np.log10(a0) + 3, np.log10(bg0) + 3, 20.0, 0.5])
    fi = np.where(free)[0]

    def full(p):
        q = full0.copy()
        q[fi] = p
        return q

    def model_full(xx, q):
        c, n, la_, lb, sn, res_ = q
        fn = lambda s: laue_intensity(s, n, c, sn)
        return 10 ** lb + 10 ** la_ * _instrument(xx, fn, res_, wavelength, wl2, r)

    def model(xx, p):
        return model_full(xx, full(p))

    # coarse search over N (the fringe fit is multimodal in N)
    def cost(q):
        return float(np.mean((np.log10(np.clip(model_full(xm, q), 0.5, None))
                              - np.log10(np.clip(ym, 0.5, None))) ** 2))
    best = full0.copy()
    best_c = cost(best)
    for n in np.linspace(max(2.0, 0.7 * n0), 1.4 * n0, 29):
        q = full0.copy()
        q[1] = n
        cc = cost(q)
        if cc < best_c:
            best, best_c = q, cc
    p0 = np.clip(best[fi], lo_full[fi] + 1e-12, hi_full[fi] - 1e-12)
    res, perr, chi2 = _fit_log(x, y, mask, model, p0, lo_full[fi], hi_full[fi])
    q = full(res.x)
    errs = np.full(len(names), np.nan)
    errs[fi] = perr
    params = dict(zip(names, map(float, q)))
    errors = dict(zip(names, map(float, errs)))
    params["t"] = params["c"] * params["N"]
    errors["t"] = float(np.hypot(errors["c"] * params["N"], params["c"] * errors["N"])) \
        if np.isfinite(errors["N"]) else float("nan")
    fn = lambda xx: model_full(np.asarray(xx, float), q)
    return ModelFit(kind="laue", params=params, errors=errors,
                    fixed={"l": l, "wavelength": wavelength, "ka2": bool(fit_ka2)},
                    x=x, y=y, y_fit=fn(x), mask=mask, chi2_log=chi2, success=bool(res.success),
                    message=str(res.message), _fn=fn)


def fit_superlattice(tt, intensity, *, n_a, n_b, n_rep, d_a, d_b, l=1, f_ratio0=1.0, window=None,
                     exclude=(), resolution=0.02, fit_resolution=False, fit_f=True, fit_split_grid=True,
                     wavelength=CU_KA1, wavelength2=CU_KA2, ka2_ratio=KA2_RATIO, fit_ka2=True,
                     background=None) -> ModelFit:
    """Kinematic fit of a [A_nA / B_nB] x n_rep superlattice around its (0 0 l) reflection.

    Integer layer numbers ``n_a``, ``n_b`` (unit cells per layer) and ``n_rep`` (number of
    periods) are fixed; free are the out-of-plane spacings d_A, d_B (one plane per unit
    cell), the scattering contrast f_B/f_A (per-cell structure factors at this reflection),
    scale and background (+ resolution). Fitted on log10 I.
    """
    x = np.asarray(tt, float)
    y = np.asarray(intensity, float)
    if window:
        m = (x >= window[0]) & (x <= window[1])
        x, y = x[m], y[m]
    mask = _mask(x, exclude) & np.isfinite(y)
    if mask.sum() < 15:
        raise ValueError("Too few points for the superlattice fit")
    n_a, n_b, n_rep, l = int(n_a), int(n_b), int(n_rep), int(l)
    wl2 = wavelength2 if fit_ka2 else None
    r = ka2_ratio if fit_ka2 else 0.0
    ym = y[mask]
    bg0 = background if background is not None else max(float(np.percentile(ym, 3)), 0.5)
    names = ["d_a", "d_b", "f_ratio", "logA", "logbg", "resolution"]
    free = [True, True, fit_f, True, background is None, fit_resolution]

    # one plane per unit cell; the per-cell structure factors at this (00l) are in f_B/f_A
    def shape(s, da, db, fr):
        return superlattice_intensity(s, n_a, da, n_b, db, n_rep, fr)

    a0 = 1.0
    full0 = np.array([d_a, d_b, f_ratio0, 0.0, np.log10(bg0), resolution], float)
    # scale start: match the maximum
    peak = float(np.max(_instrument(x[mask], lambda s: shape(s, d_a, d_b, f_ratio0), resolution,
                                    wavelength, wl2, r)))
    a0 = max(float(ym.max()) - bg0, 1.0) / max(peak, 1e-12)
    full0[3] = np.log10(a0)
    lo_full = np.array([d_a * 0.95, d_b * 0.95, 0.0, full0[3] - 4, full0[4] - 3, 1e-4])
    hi_full = np.array([d_a * 1.05, d_b * 1.05, 10.0, full0[3] + 4, full0[4] + 3, 0.5])
    fi = np.where(free)[0]

    def full(p):
        q = full0.copy()
        q[fi] = p
        return q

    def model_full(xx, q):
        da, db, fr, la_, lb, res_ = q
        return 10 ** lb + 10 ** la_ * _instrument(xx, lambda s: shape(s, da, db, fr), res_, wavelength, wl2, r)

    def model(xx, p):
        return model_full(xx, full(p))

    # coarse grid: the satellite positions fix the period and the mean spacing well, the
    # split d_A - d_B and the contrast f_B/f_A mostly the satellite intensities; scan both
    xm, lym = x[mask], np.log10(np.clip(ym, 0.5, None))

    def cost(q):
        q = q.copy()
        mod = model_full(xm, q)
        # best scale for this shape (closed form in log space)
        q[3] += float(np.mean(lym - np.log10(np.clip(mod, 0.5, None))))
        return float(np.mean((np.log10(np.clip(model_full(xm, q), 0.5, None)) - lym) ** 2)), q

    period0 = n_a * d_a + n_b * d_b
    best_c, best = cost(full0)
    splits = np.linspace(-0.03, 0.03, 13) * 0.5 * (d_a + d_b) if fit_split_grid else [d_b - d_a]
    for dd in splits:
        # keep the period: n_a d_a + n_b d_b = period0, d_b - d_a = dd
        da = (period0 - n_b * dd) / (n_a + n_b)
        db = da + dd
        if not (lo_full[0] < da < hi_full[0] and lo_full[1] < db < hi_full[1]):
            continue
        for fr in ((0.4, 0.7, 1.0, 1.4, 2.0, 3.0) if fit_f else (f_ratio0,)):
            q = full0.copy()
            q[0], q[1], q[2] = da, db, fr
            cc, q = cost(q)
            if cc < best_c:
                best_c, best = cc, q
    p0 = np.clip(best[fi], lo_full[fi] + 1e-12, hi_full[fi] - 1e-12)
    res, perr, chi2 = _fit_log(x, y, mask, model, p0, lo_full[fi], hi_full[fi])
    q = full(res.x)
    errs = np.full(len(names), np.nan)
    errs[fi] = perr
    params = dict(zip(names, map(float, q)))
    errors = dict(zip(names, map(float, errs)))
    params["period"] = n_a * params["d_a"] + n_b * params["d_b"]
    errors["period"] = float(np.hypot(n_a * errors["d_a"], n_b * errors["d_b"]))
    params["thickness"] = n_rep * params["period"]
    params["c_mean"] = params["period"] / (n_a + n_b)
    fn = lambda xx: model_full(np.asarray(xx, float), q)
    return ModelFit(kind="superlattice", params=params, errors=errors,
                    fixed={"n_a": n_a, "n_b": n_b, "n_rep": n_rep, "l": l, "wavelength": wavelength,
                           "ka2": bool(fit_ka2)},
                    x=x, y=y, y_fit=fn(x), mask=mask, chi2_log=chi2, success=bool(res.success),
                    message=str(res.message), _fn=fn)


# --------------------------------------------------------------------------
# synthetic data (tests, demos)
# --------------------------------------------------------------------------
def synth_laue_scan(c=3.95, n_cells=40, l=1, sigma_n=0.5, lo=None, hi=None, step=0.005, amplitude=1e4,
                    background=3.0, resolution=0.015, seed=0, wavelength=CU_KA1):
    tt0 = float(tt_from_s(l / c, wavelength))
    lo = tt0 - 4 if lo is None else lo
    hi = tt0 + 4 if hi is None else hi
    x = np.arange(lo, hi, step)
    fn = lambda s: laue_intensity(s, n_cells, c, sigma_n)
    y = background + amplitude * _instrument(x, fn, resolution, wavelength, CU_KA2, KA2_RATIO)
    return x, np.random.default_rng(seed).poisson(y).astype(float)


def synth_superlattice_scan(n_a=8, d_a=3.905, n_b=4, d_b=3.95, n_rep=10, f_ratio=1.6, l=1, lo=None, hi=None,
                            step=0.005, amplitude=2e4, background=3.0, resolution=0.015, seed=0,
                            wavelength=CU_KA1):
    c_mean = (n_a * d_a + n_b * d_b) / (n_a + n_b)
    tt0 = float(tt_from_s(l / c_mean, wavelength))
    lo = tt0 - 6 if lo is None else lo
    hi = tt0 + 6 if hi is None else hi
    x = np.arange(lo, hi, step)
    fn = lambda s: superlattice_intensity(s, n_a, d_a, n_b, d_b, n_rep, f_ratio)
    y = background + amplitude * _instrument(x, fn, resolution, wavelength, CU_KA2, KA2_RATIO)
    return x, np.random.default_rng(seed).poisson(y).astype(float)
