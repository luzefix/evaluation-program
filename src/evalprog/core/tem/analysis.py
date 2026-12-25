"""Thin-film cross sections in (S)TEM images: interfaces, layer thickness and lattice repeats.

The image is reduced to a profile across the interfaces: every pixel is projected onto
the interface normal (angle ``angle_deg`` from the image x axis, measured towards +y,
i.e. downwards in the displayed image) and the intensities are averaged in bins along
that direction. Slightly tilted interfaces are handled without interpolating the image.

On that profile

* the lattice repeat (atomic planes) is found from the Fourier transform,
* the profile is smoothed over exactly one repeat (removes the atomic contrast but keeps
  the steps), steps are located and each one is fitted with an error function plus a
  linear background: position and width (10–90 %, corrected for the smoothing),
* layers are the segments between the interfaces: thickness, out-of-plane repeat
  (profile along the normal) and in-plane repeat (profile along the interface,
  restricted to the layer), each relative to the reference segment (substrate).

Ratios to the substrate do not depend on the pixel calibration; absolute values can be
calibrated with a known substrate repeat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize, signal, special

Q1090 = 2 * 1.2815515655446004          # 10–90 % width of an erf step in units of sigma


# ------------------------------------------------------------------ images
def image_2d(im) -> tuple[np.ndarray, float]:
    """(float image, pixel size in nm) of a DMImage: 2D images as they are, spectrum images
    summed over the energy axis. Raises for spectra / uncalibrated images."""
    d = np.asarray(im.data)
    if d.ndim == 3 and im.kind == "spectrum image":
        d = d.sum(axis=0)
    if d.ndim != 2:
        raise ValueError(f"{im.name}: not an image (shape {d.shape})")
    px = im.pixel_nm
    if not px:
        raise ValueError(f"{im.name}: the image has no length calibration (units "
                         f"{im.axes[-1].units!r}); set the pixel size by hand")
    return d.astype(float), float(px)


def crop(img: np.ndarray, pixel_nm: float, roi) -> tuple[np.ndarray, int, int]:
    """Sub-image of ``roi`` = (x0, x1, y0, y1) in nm (None: whole image) and its pixel origin."""
    if roi is None:
        return img, 0, 0
    x0, x1 = sorted(roi[:2])
    y0, y1 = sorted(roi[2:])
    ny, nx = img.shape
    i0, i1 = int(np.clip(np.floor(y0 / pixel_nm), 0, ny)), int(np.clip(np.ceil(y1 / pixel_nm), 0, ny))
    j0, j1 = int(np.clip(np.floor(x0 / pixel_nm), 0, nx)), int(np.clip(np.ceil(x1 / pixel_nm), 0, nx))
    if i1 - i0 < 4 or j1 - j0 < 4:
        raise ValueError("The region is too small (less than 4 pixels).")
    return img[i0:i1, j0:j1], j0, i0


def interface_angle(img: np.ndarray, pixel_nm: float, roi=None, smooth_nm: float = 1.0) -> float:
    """Direction of the interface normal (degrees, 0–180, from +x towards +y) from the
    structure tensor of the strongly smoothed image (atomic contrast is averaged out)."""
    sub, _, _ = crop(img, pixel_nm, roi)
    sigma = max(smooth_nm / pixel_nm, 2.0)
    sigma = min(sigma, min(sub.shape) / 6)
    g = ndimage.gaussian_filter(sub, sigma)
    gy, gx = np.gradient(g)
    m = max(int(2 * sigma), 1)                       # edges of the filtered image are biased
    gx, gy = gx[m:-m, m:-m], gy[m:-m, m:-m]
    if gx.size == 0:
        raise ValueError("The image is too small to find the interface direction.")
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    ang = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))
    return float(ang % 180.0)


# ------------------------------------------------------------------ profiles
@dataclass
class Profile:
    s: np.ndarray            # position along the normal (nm), bin centres
    y: np.ndarray            # mean intensity
    sem: np.ndarray          # standard error of the mean
    n: np.ndarray            # pixels per bin
    angle: float             # normal direction (deg)
    origin: tuple            # (x, y) in nm of s = 0 (start of the profile)


def _coords(shape, pixel_nm, j0, i0):
    ny, nx = shape
    x = (np.arange(nx) + j0 + 0.5) * pixel_nm
    y = (np.arange(ny) + i0 + 0.5) * pixel_nm
    return np.meshgrid(x, y)


def projected_profile(img: np.ndarray, pixel_nm: float, angle_deg: float, roi=None,
                      bin_nm: float | None = None, s_range=None, along: bool = False) -> Profile:
    """Mean intensity in bins along the normal (``along=False``) or along the interface
    (``along=True``, i.e. the direction rotated by +90°). ``s_range`` = (s0, s1) restricts
    the pixels to that band of normal positions (used for in-plane profiles of one layer)."""
    sub, j0, i0 = crop(img, pixel_nm, roi)
    X, Y = _coords(sub.shape, pixel_nm, j0, i0)
    th = np.radians(angle_deg)
    n = (np.cos(th), np.sin(th))
    s_all = X * n[0] + Y * n[1]
    t_all = -X * n[1] + Y * n[0]
    s0 = s_all.min()
    s_rel = s_all - s0
    coord = t_all - t_all.min() if along else s_rel
    mask = np.isfinite(sub)
    if s_range is not None:
        mask &= (s_rel >= s_range[0]) & (s_rel <= s_range[1])
    if mask.sum() < 8:
        raise ValueError("Too few pixels for a profile.")
    b = bin_nm or pixel_nm
    idx = np.floor(coord[mask] / b).astype(int)
    v = sub[mask]
    nb = idx.max() + 1
    cnt = np.bincount(idx, minlength=nb).astype(float)
    sm = np.bincount(idx, v, minlength=nb)
    sq = np.bincount(idx, v * v, minlength=nb)
    ok = cnt > 0
    mean = np.where(ok, sm / np.maximum(cnt, 1), np.nan)
    var = np.where(cnt > 1, (sq - cnt * mean ** 2) / np.maximum(cnt - 1, 1), np.nan)
    sem = np.sqrt(np.clip(var, 0, None) / np.maximum(cnt, 1))
    pos = (np.arange(nb) + 0.5) * b
    # bins at the corners of a tilted region hold few pixels: drop those below half the median
    keep = ok & (cnt >= 0.5 * np.median(cnt[ok]))
    k = np.flatnonzero(keep)
    sl = slice(k[0], k[-1] + 1)
    mean, sem, cnt, pos = mean[sl], sem[sl], cnt[sl], pos[sl]
    if np.isnan(mean).any():                        # interior holes (should not happen): interpolate
        good = ~np.isnan(mean)
        mean = np.interp(pos, pos[good], mean[good])
    # origin of s = 0 in image coordinates (point of the region with the smallest s)
    flat = np.argmin(s_all)
    origin = (float(X.ravel()[flat]), float(Y.ravel()[flat]))
    return Profile(pos, mean, sem, cnt, float(angle_deg), origin)


def boxcar(y: np.ndarray, n: int) -> np.ndarray:
    """Moving average over ``n`` points (edges: shrinking window, no zero padding)."""
    n = int(n)
    if n <= 1:
        return np.asarray(y, float).copy()
    k = np.ones(n)
    num = np.convolve(y, k, mode="same")
    den = np.convolve(np.ones_like(y, dtype=float), k, mode="same")
    return num / den


# ------------------------------------------------------------------ periodicity
@dataclass
class Period:
    period: float            # nm (nan if none found)
    error: float
    strength: float          # fraction of the (detrended) variance in the peak, 0–1
    freq: np.ndarray = field(default=None, repr=False)
    power: np.ndarray = field(default=None, repr=False)


def periodicity(s: np.ndarray, y: np.ndarray, pmin: float = 0.15, pmax: float = 2.5,
                pad: int = 16, expected: float | None = None, min_repeats: float = 4.0,
                min_strength: float = 0.04) -> Period:
    """Dominant repeat of a profile (FFT, Hann window, zero padding, parabolic peak
    refinement). ``expected``: only look within ±25 % of that period. No repeat (nan) if the
    profile is shorter than ``min_repeats`` periods or the peak holds less than
    ``min_strength`` of the power (amorphous layer, atoms not resolved)."""
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    nan = Period(np.nan, np.nan, 0.0)
    if len(s) < 8:
        return nan
    ds = float(np.median(np.diff(s)))
    L = s[-1] - s[0]
    pmin = max(pmin, 2.5 * ds)
    pmax = min(pmax, L / min_repeats)
    if expected:
        pmin, pmax = max(pmin, 0.75 * expected), min(pmax, 1.25 * expected)
    if not (pmax > pmin):
        return nan
    # detrend with a smooth background (window of 2 pmax) so that steps do not leak in
    bg = ndimage.uniform_filter1d(y, max(int(round(2 * pmax / ds)), 3), mode="nearest")
    r = (y - bg) * np.hanning(len(y))
    nfft = int(2 ** np.ceil(np.log2(len(r) * pad)))
    P = np.abs(np.fft.rfft(r, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, ds)
    band = (f >= 1 / pmax) & (f <= 1 / pmin)
    if band.sum() < 3:
        return nan
    ib = np.flatnonzero(band)
    i = ib[np.argmax(P[band])]
    if 0 < i < len(P) - 1:
        a, b, c = np.log(P[i - 1:i + 2] + 1e-300)
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        d = 0.0
    fpk = f[i] + d * (f[1] - f[0])
    if fpk <= 0:
        return nan
    # strength: power within the peak (±1.5 resolution widths) / power of the whole band
    res = 1.0 / L
    inband = f > 0.5 / pmax
    pk = (np.abs(f - fpk) <= 1.5 * res) & inband
    tot = P[inband].sum()
    strength = float(P[pk].sum() / tot) if tot > 0 else 0.0
    period = 1.0 / fpk
    if L < min_repeats * period or strength < min_strength:
        return Period(np.nan, np.nan, strength, f, P)
    # uncertainty: spread of the two halves (falls back to a fraction of the resolution)
    err = period ** 2 * res / 10
    if L > 8 * period:
        half = len(s) // 2
        p1 = periodicity(s[:half], y[:half], pmin, pmax, pad, expected=period, min_strength=0)
        p2 = periodicity(s[half:], y[half:], pmin, pmax, pad, expected=period, min_strength=0)
        if np.isfinite(p1.period) and np.isfinite(p2.period):
            err = max(err, abs(p1.period - p2.period) / 2)
    return Period(float(period), float(err), strength, f, P)


# ------------------------------------------------------------------ interfaces
@dataclass
class Interface:
    position: float          # nm along the profile
    position_err: float
    sigma: float             # erf width (nm), corrected for the smoothing
    sigma_err: float
    low: float               # level on the left / right of the step (fit)
    high: float
    window: tuple            # fitted range (nm)
    popt: np.ndarray = field(default=None, repr=False)

    @property
    def width(self) -> float:
        """10–90 % width (nm)."""
        return Q1090 * self.sigma

    @property
    def width_err(self) -> float:
        return Q1090 * self.sigma_err

    @property
    def contrast(self) -> float:
        return self.high - self.low


def step_model(x, x0, sigma, a, h, k):
    """Error-function step of height h at x0 on a linear background a + k (x - x0)."""
    return a + k * (x - x0) + 0.5 * h * (1 + special.erf((x - x0) / (np.sqrt(2) * sigma)))


def _fit_step(s, y, w, x0, lo, hi, smooth_sigma2, ds):
    m = (s >= lo) & (s <= hi)
    xs, ys = s[m], y[m]
    if len(xs) < 6:
        return None
    left = ys[xs < x0]
    right = ys[xs > x0]
    if len(left) < 2 or len(right) < 2:
        return None
    a0, h0 = np.median(left), np.median(right) - np.median(left)
    p0 = [x0, max(2 * ds, (hi - lo) / 20), a0, h0, 0.0]
    sig_w = None if w is None else w[m]
    try:
        popt, pcov = optimize.curve_fit(step_model, xs, ys, p0=p0, sigma=sig_w, absolute_sigma=False,
                                        bounds=([lo, ds / 4, -np.inf, -np.inf, -np.inf],
                                                [hi, hi - lo, np.inf, np.inf, np.inf]), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
    sig_fit = popt[1]
    sig = np.sqrt(max(sig_fit ** 2 - smooth_sigma2, (ds / 2) ** 2))
    sig_err = perr[1] * sig_fit / sig if sig > 0 else perr[1]
    return Interface(float(popt[0]), float(perr[0]), float(sig), float(sig_err), float(popt[2]),
                     float(popt[2] + popt[3]), (float(lo), float(hi)), popt)


def _line_at(xs, ys, x0):
    """Value at x0 of a straight line fitted to (xs, ys)."""
    if len(xs) < 2:
        return float(np.mean(ys)) if len(ys) else np.nan
    k, a = np.polyfit(xs - x0, ys, 1)
    return float(a)


def find_interfaces(s: np.ndarray, y: np.ndarray, smooth_nm: float = 0.0, min_contrast: float = 0.1,
                    n_max: int = 0, window_nm: float | None = None) -> list[Interface]:
    """Steps of the profile. ``smooth_nm``: boxcar length (normally one lattice repeat);
    ``min_contrast``: smallest step as a fraction of the intensity range of the smoothed,
    linearly detrended profile; ``n_max``: keep only the n strongest steps (0: all);
    ``window_nm``: half width of the range used to measure / fit a step (default
    max(1 nm, 3 smoothing lengths)).

    The step height of a candidate (maximum of |d/ds| of the smoothed profile) is the
    difference of two straight lines fitted on both sides, so a slow intensity gradient
    (thickness change of the lamella) does not count as a step."""
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    ds = float(np.median(np.diff(s)))
    nb = max(int(round(smooth_nm / ds)), 1) if smooth_nm else 1
    ys = boxcar(y, nb)
    smooth_sigma2 = (nb * ds) ** 2 / 12 if nb > 1 else 0.0
    W = window_nm or max(1.0, 3 * nb * ds, 6 * ds)
    w = max(int(round(W / ds)), 3)
    g = np.gradient(ndimage.gaussian_filter1d(ys, max(nb / 2, 1.0)), s)
    trend = np.polyval(np.polyfit(s, ys, 1), s)
    rng = np.nanpercentile(ys - trend, 99) - np.nanpercentile(ys - trend, 1)
    if not rng > 0:
        return []
    cands, _ = signal.find_peaks(np.abs(g), distance=max(w // 2, 1))
    steps = []
    gap = max(nb, 2)                                   # points next to the step left out of the lines
    for i in cands:
        L = slice(max(i - w, 0), max(i - gap, 0))
        R = slice(min(i + gap, len(s)), min(i + w, len(s)))
        if L.stop - L.start < max(3, w // 2) or R.stop - R.start < max(3, w // 2):
            continue                                   # too close to the end of the profile
        h = _line_at(s[R], ys[R], s[i]) - _line_at(s[L], ys[L], s[i])
        if np.sign(h) != np.sign(g[i]):
            continue
        steps.append((abs(h), int(i), h))
    steps = [st for st in steps if st[0] >= min_contrast * rng]
    # strongest first; a weaker candidate within one window of a stronger one is the same step
    steps.sort(reverse=True)
    kept = []
    for st in steps:
        if all(abs(s[st[1]] - s[k[1]]) > W for k in kept):
            kept.append(st)
    if n_max:
        kept = kept[:n_max]
    idx = sorted(k[1] for k in kept)
    out = []
    for k, i in enumerate(idx):
        lo = max(s[i] - 2 * W, (s[idx[k - 1]] + s[i]) / 2 if k > 0 else s[0])
        hi = min(s[i] + 2 * W, (s[i] + s[idx[k + 1]]) / 2 if k + 1 < len(idx) else s[-1])
        res = _fit_step(s, ys, None, s[i], lo, hi, smooth_sigma2, ds)
        if res is not None:
            out.append(res)
    # the fitted step must be as large as the threshold too (a candidate on the flank of a
    # big step can look large with the straight-line estimate)
    out = [r for r in out if abs(r.contrast) >= min_contrast * rng
           and r.width < 0.8 * (r.window[1] - r.window[0])          # step not resolved in its window
           and abs(r.contrast) < 3 * rng]
    # two fits that ended on the same step: keep the one with the larger contrast
    out.sort(key=lambda r: -abs(r.contrast))
    final = []
    for r in out:
        if all(abs(r.position - q.position) > W / 2 for q in final):
            final.append(r)
    return sorted(final, key=lambda r: r.position)


# ------------------------------------------------------------------ lattice (2D FFT)
@dataclass
class Peak:
    kx: float                # 1/nm (image x / y directions)
    ky: float
    ratio: float             # peak power / background power of the ring with the same |k|

    @property
    def k(self) -> float:
        return float(np.hypot(self.kx, self.ky))

    @property
    def d(self) -> float:
        return 1.0 / self.k

    @property
    def direction(self) -> float:
        """Direction of the reciprocal vector (deg, 0–180)."""
        return float(np.degrees(np.arctan2(self.ky, self.kx)) % 180.0)

    def component(self, angle_deg: float) -> float:
        """|k · u| for the unit vector u at ``angle_deg``."""
        th = np.radians(angle_deg)
        return float(abs(self.kx * np.cos(th) + self.ky * np.sin(th)))


def _band_mask(shape, pixel_nm, j0, i0, angle_deg, s_range, s_origin):
    X, Y = _coords(shape, pixel_nm, j0, i0)
    th = np.radians(angle_deg)
    s = X * np.cos(th) + Y * np.sin(th) - s_origin
    return (s >= s_range[0]) & (s <= s_range[1])


def bragg_peaks(img: np.ndarray, pixel_nm: float, roi=None, angle_deg: float = 0.0, s_range=None,
                s_origin: float | None = None, pmin: float = 0.15, pmax: float = 2.5, n: int = 24,
                max_px: int = 1024) -> list[Peak]:
    """Lattice reflections in the power spectrum of the image (or of the band
    ``s_range`` along the normal ``angle_deg``): local maxima of power / median power of
    the ring with the same |k|. Only one of each Friedel pair (ky > 0) is returned, the
    strongest first. Regions larger than ``max_px`` are cut to their centre."""
    sub, j0, i0 = crop(img, pixel_nm, roi)
    if s_range is not None:
        if s_origin is None:
            X, Y = _coords(sub.shape, pixel_nm, j0, i0)
            th = np.radians(angle_deg)
            s_origin = float((X * np.cos(th) + Y * np.sin(th)).min())
        m = _band_mask(sub.shape, pixel_nm, j0, i0, angle_deg, s_range, s_origin)
        if m.sum() < 64:
            return []
        ii, jj = np.nonzero(m)
        sl = (slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1))
        sub, m = sub[sl], m[sl].astype(float)
    else:
        m = np.ones(sub.shape)
    # centre crop of at most max_px × max_px (precision comes from the 1D refinement)
    ny, nx = sub.shape
    cy, cx = ny // 2, nx // 2
    hy, hx = min(ny, max_px) // 2, min(nx, max_px) // 2
    sub = sub[cy - hy:cy - hy + 2 * hy or None, cx - hx:cx - hx + 2 * hx or None]
    m = m[cy - hy:cy - hy + 2 * hy or None, cx - hx:cx - hx + 2 * hx or None]
    npx = float(m.sum())
    if npx < 64 or min(sub.shape) < 8:
        return []
    apo = ndimage.gaussian_filter(m, max(2.0, 0.04 * min(sub.shape))) * m      # soft edges
    v = (sub - (sub * m).sum() / npx) * apo
    N = int(2 ** np.ceil(np.log2(max(v.shape) * 2)))
    P = np.abs(np.fft.fftshift(np.fft.fft2(v, (N, N)))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(N, pixel_nm))
    KX, KY = np.meshgrid(k, k)
    K = np.hypot(KX, KY)
    kmax = min(1 / pmin, 0.5 / pixel_nm)
    band = (K >= 1 / pmax) & (K <= kmax)
    # background of each ring of equal |k|: geometric mean of the power (fast and robust
    # against the few bright reflections; for speckle it is 0.56 × the mean)
    edges = np.linspace(0, kmax * 1.02, 160)
    rb = np.clip(np.digitize(K, edges), 0, len(edges)).ravel()
    lp = np.log(P + 1e-300)
    cnt = np.bincount(rb, minlength=len(edges) + 1)
    gm = np.exp(np.bincount(rb, lp.ravel(), minlength=len(edges) + 1) / np.maximum(cnt, 1))
    R = (P.ravel() / np.maximum(gm[rb], 1e-300)).reshape(P.shape)
    loc = (R == ndimage.maximum_filter(R, size=5)) & band & ((KY > 0) | ((KY == 0) & (KX > 0)))
    pk = np.argwhere(loc)
    if not len(pk):
        return []
    vals = R[pk[:, 0], pk[:, 1]]
    order = np.argsort(vals)[::-1][:n]
    out = []
    dk = k[1] - k[0]
    for i, j in pk[order]:
        dx = dy = 0.0
        if 0 < i < N - 1 and 0 < j < N - 1:                # parabolic refinement in log power
            a, b, c = lp[i, j - 1:j + 2]
            den = a - 2 * b + c
            dx = 0.5 * (a - c) / den if den != 0 else 0.0
            a, b, c = lp[i - 1:i + 2, j]
            den = a - 2 * b + c
            dy = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append(Peak(float(KX[i, j] + np.clip(dx, -.5, .5) * dk), float(KY[i, j] + np.clip(dy, -.5, .5) * dk),
                        float(R[i, j])))
    return out


def lattice_normal(peaks: list, approx_deg: float, tol: float = 15.0, min_ratio: float = 0.0) -> float | None:
    """Direction (deg, near ``approx_deg``) of the lattice planes parallel to the interface:
    the strongest reflection within ``tol`` of the approximate normal."""
    best = None
    for p in peaks:
        dev = (p.direction - approx_deg + 90.0) % 180.0 - 90.0
        if abs(dev) <= tol and p.ratio >= min_ratio and (best is None or p.ratio > best[0].ratio):
            best = (p, dev)
    if best is None:
        return None
    return approx_deg + best[1]


@dataclass
class Repeat:
    """Lattice repeat of a layer along one direction."""
    period: float = np.nan   # nm
    error: float = np.nan
    source: str = ""         # 'profile' (1D refinement) or 'FFT'
    harmonic: int = 1        # period = harmonic × repeat of the 1D profile

    @property
    def ok(self) -> bool:
        return bool(np.isfinite(self.period))


def _repeat_1d(img, pixel_nm, angle, roi, bin_nm, s_range, along, st, expected=None) -> Repeat:
    """Repeat of the 1D profile of the band ``s_range`` along the normal (``along=False``) or
    along the interface. With ``expected`` (repeat of the reference layer) the same harmonic
    is searched: near ``expected`` or, if the profile shows only half of it (centred cell,
    weaker contrast), near ``expected / 2`` (result doubled)."""
    try:
        pp = projected_profile(img, pixel_nm, angle, roi, bin_nm, s_range=s_range, along=along)
    except ValueError:
        return Repeat()
    if expected is None:
        p = periodicity(pp.s, pp.y, st.pmin, st.pmax)
        return Repeat(p.period, p.error, "profile") if np.isfinite(p.period) else Repeat()
    best = None
    for n in (1, 2):
        p = periodicity(pp.s, pp.y, st.pmin / 2, 2 * st.pmax, expected=expected / n, min_strength=0.02)
        if np.isfinite(p.period) and (best is None or p.strength > best[1].strength):
            best = (n, p)
    if best is None:
        return Repeat()
    n, p = best
    return Repeat(n * p.period, n * p.error, "profile", n)


@dataclass
class Lattice:
    contrast: float = 0.0            # strongest reflection: peak / background power
    perp: Repeat = field(default_factory=Repeat)
    par: Repeat = field(default_factory=Repeat)
    peaks: list = field(default_factory=list, repr=False)


def layer_lattice(img, pixel_nm, angle, roi, bin_nm, s_range, s_origin, st, expected=(None, None)) -> Lattice:
    """Lattice contrast of one layer (2D power spectrum) and its repeats ⊥ and ∥ to the
    interface (1D profiles along the lattice-aligned directions)."""
    peaks = bragg_peaks(img, pixel_nm, roi, angle, s_range, s_origin, st.pmin, st.pmax)
    lat = Lattice(max((p.ratio for p in peaks), default=0.0), peaks=peaks)
    if lat.contrast < st.crystal_min:
        return lat
    lat.perp = _repeat_1d(img, pixel_nm, angle, roi, bin_nm, s_range, False, st, expected[0])
    lat.par = _repeat_1d(img, pixel_nm, angle, roi, bin_nm, s_range, True, st, expected[1])
    return lat


# ------------------------------------------------------------------ layers
@dataclass
class Layer:
    index: int
    start: float             # nm (profile coordinate)
    end: float
    start_err: float
    end_err: float
    bounded: bool            # True: between two interfaces (thickness is meaningful)
    mean: float              # mean intensity
    lattice: Lattice
    crystalline: bool
    planes: np.ndarray = field(default=None, repr=False)   # positions of atomic planes (nm)

    @property
    def perp(self) -> Repeat:
        return self.lattice.perp

    @property
    def par(self) -> Repeat:
        return self.lattice.par

    @property
    def thickness(self) -> float:
        return self.end - self.start

    @property
    def thickness_err(self) -> float:
        return float(np.hypot(self.start_err, self.end_err))


def plane_positions(s, y, period: float, lo: float, hi: float) -> np.ndarray:
    """Positions of the intensity maxima (atomic planes) between lo and hi, refined with a
    parabola through the three highest points of each maximum."""
    if not np.isfinite(period):
        return np.array([])
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    m = (s >= lo) & (s <= hi)
    if m.sum() < 5:
        return np.array([])
    ds = float(np.median(np.diff(s)))
    xs, ys = s[m], y[m]
    bg = ndimage.uniform_filter1d(ys, max(int(round(period / ds)), 1), mode="nearest")
    pk, _ = signal.find_peaks(ys - bg, distance=max(int(0.6 * period / ds), 1))
    out = []
    for i in pk:
        if 0 < i < len(ys) - 1:
            a, b, c = ys[i - 1:i + 2]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            out.append(xs[i] + np.clip(d, -0.5, 0.5) * ds)
    return np.asarray(out)


MAX_STRAIN = 0.15      # a larger repeat ratio is a wrongly picked period, not a lattice strain


@dataclass
class Settings:
    angle: float | None = None       # normal direction (deg); None: automatic
    align_lattice: bool = True       # automatic angle refined on the lattice planes
    reverse: bool = False            # profile runs the other way (s -> -s)
    roi: tuple | None = None         # (x0, x1, y0, y1) nm
    bin_nm: float | None = None      # profile bin (None: pixel size)
    smooth_nm: float | None = None   # boxcar for the interface search (None: one lattice repeat)
    min_contrast: float = 0.1
    n_interfaces: int = 0
    edge_nm: float = 0.5             # margin to the interfaces for the lattice analysis of a layer
    pmin: float = 0.15
    pmax: float = 2.5
    crystal_min: float = 1000.0      # lattice contrast (reflection / background) of a crystalline layer
    lattice: bool = True             # lattice repeats per layer (2D FFT + 1D refinement)
    merge_amorphous: bool = True     # drop steps between two segments without lattice
    min_layer_nm: float = 0.8        # thinner layers are artefacts of one step found twice: merged
    reference: str = "auto"          # 'first', 'last', 'auto' (end segment with the clearest lattice)
    ref_perp_nm: float = 0.0         # known substrate repeat along the normal (0: no calibration)
    ref_par_nm: float = 0.0          # known substrate repeat along the interface
    positions: tuple | None = None   # interfaces set by hand (nm along the profile); None: automatic


@dataclass
class ProfileResult:
    settings: Settings
    pixel_nm: float
    angle: float
    profile: Profile
    smooth_nm: float
    smoothed: np.ndarray
    period: Period                   # repeat of the whole profile
    interfaces: list
    layers: list
    reference: int                   # index of the reference layer (-1: none)
    scale_perp: float = 1.0          # calibration factor (known / measured substrate repeat)
    scale_par: float = 1.0
    harmonic_perp: int = 1           # known repeat = harmonic × measured repeat
    harmonic_par: int = 1
    notes: list = field(default_factory=list)

    @property
    def reference_layer(self):
        return self.layers[self.reference] if 0 <= self.reference < len(self.layers) else None

    def ratio(self, layer: Layer, which: str) -> tuple[float, float]:
        """Repeat of ``layer`` / repeat of the reference ('perp' or 'par') with error; the
        two repeats are compared at the same harmonic."""
        ref = self.reference_layer
        if ref is None:
            return np.nan, np.nan
        a, b = getattr(layer, which), getattr(ref, which)
        if not (a.ok and b.ok):
            return np.nan, np.nan
        pa, pb = a.period, b.period
        n = int(round(pb / pa)) if pb > pa else 1
        m = int(round(pa / pb)) if pa > pb else 1
        if n > 1 and abs(n * pa / pb - 1) < 0.15:
            pa, ea = n * pa, n * a.error
        elif m > 1 and abs(pa / (m * pb) - 1) < 0.15:
            pb, ea = m * pb, a.error
        else:
            ea = a.error
        eb = b.error * pb / b.period
        r = pa / pb
        return float(r), float(r * np.hypot(ea / pa if np.isfinite(ea) else 0, eb / pb if np.isfinite(eb) else 0))

    # --------------------------------------------------------------- tables
    def rows(self) -> list:
        """Results as (quantity, value, error, unit, note)."""
        R = [("Normal direction", self.angle, "", "°", "from +x towards +y (down)")]
        if np.isfinite(self.period.period):
            R.append(("Repeat of the whole profile", self.period.period, self.period.error, "nm",
                      "used as smoothing length"))
        for k, itf in enumerate(self.interfaces, 1):
            R.append((f"Interface {k}: position", itf.position, itf.position_err, "nm", ""))
            if not np.isfinite(itf.width):        # set by hand: no step was fitted
                continue
            note = f"σ = {itf.sigma:.3f} nm"
            if self.smooth_nm and itf.width < self.smooth_nm:
                note += "; below one lattice repeat: only an upper limit"
            R.append((f"Interface {k}: width 10-90", itf.width, itf.width_err, "nm", note))
        ref = self.reference_layer
        for L in self.layers:
            tag = f"Layer {L.index}" + (" (reference)" if ref is L else "")
            kind = "crystalline" if L.crystalline else "no lattice"
            if L.bounded:
                R.append((f"{tag}: thickness", L.thickness * self.scale_perp, L.thickness_err * self.scale_perp,
                          "nm", kind))
            else:
                R.append((f"{tag}: extent", L.thickness * self.scale_perp, "", "nm", kind + ", end of the region"))
            for nm, rep, sc in (("⊥", L.perp, self.scale_perp), ("∥", L.par, self.scale_par)):
                if rep.ok:
                    R.append((f"{tag}: repeat {nm}", rep.period * sc, rep.error * sc, "nm",
                              rep.source + (f", {rep.harmonic}× profile repeat" if rep.harmonic > 1 else "")))
            if L.bounded and L.perp.ok:
                R.append((f"{tag}: thickness / repeat ⊥", L.thickness / L.perp.period,
                          L.thickness_err / L.perp.period, "", "number of profile repeats"))
                if self.scale_perp != 1.0:
                    cell = L.perp.period * self.harmonic_perp
                    R.append((f"{tag}: unit cells", L.thickness / cell, L.thickness_err / cell, "u.c.",
                              f"cell ⊥ = {self.harmonic_perp} × repeat"))
            if ref is not None and ref is not L:
                for nm, which in (("⊥", "perp"), ("∥", "par")):
                    r, e = self.ratio(L, which)
                    if np.isfinite(r):
                        note = (f"strain {100 * (r - 1):+.2f} %" if abs(r - 1) <= MAX_STRAIN else
                                "not a strain: a different period of the lattice was picked up")
                        R.append((f"{tag}: repeat {nm} / reference", r, e, "", note))
        if self.scale_perp != 1.0 or self.scale_par != 1.0:
            R.append(("Calibration ⊥", self.scale_perp, "", "", f"known / measured substrate repeat "
                                                                f"(harmonic {self.harmonic_perp})"))
            R.append(("Calibration ∥", self.scale_par, "", "", f"harmonic {self.harmonic_par}"))
        return R

    def film_layer(self):
        """The layer taken as 'the film': the bounded crystalline layer next to the
        reference, else the first bounded layer."""
        b = [L for L in self.layers if L.bounded]
        if not b:
            return None
        ref = self.reference_layer
        if ref is not None:
            b.sort(key=lambda L: abs(L.index - ref.index))
        cr = [L for L in b if L.crystalline]
        return (cr or b)[0]

    def main_results(self) -> dict:
        """Key numbers for the database (film layer and its interfaces)."""
        out = {}
        L = self.film_layer()
        if L is not None:
            out["thickness"] = (L.thickness * self.scale_perp, L.thickness_err * self.scale_perp, "nm")
            if L.perp.ok:
                out["repeat_perp"] = (L.perp.period * self.scale_perp, L.perp.error * self.scale_perp, "nm")
                if self.scale_perp != 1.0:
                    cell = L.perp.period * self.harmonic_perp
                    out["unit cells"] = (L.thickness / cell, L.thickness_err / cell, "u.c.")
            if L.par.ok:
                out["repeat_par"] = (L.par.period * self.scale_par, L.par.error * self.scale_par, "nm")
            for nm, which in (("strain_perp", "perp"), ("strain_par", "par")):
                r, e = self.ratio(L, which)
                if np.isfinite(r) and abs(r - 1) <= MAX_STRAIN:
                    out[nm] = (100 * (r - 1), 100 * e, "%")
            for k, itf in enumerate(self.interfaces, 1):
                if abs(itf.position - L.start) < 1e-9 or abs(itf.position - L.end) < 1e-9:
                    side = "lower" if abs(itf.position - L.start) < 1e-9 else "upper"
                    if np.isfinite(itf.width):
                        out[f"interface width {side}"] = (itf.width, itf.width_err, "nm")
        return out


def _harmonic(known: float, measured: float) -> int:
    """n with known / n closest to the measured repeat (the image may show half the cell)."""
    ns = np.arange(1, 7)
    return int(ns[np.argmin(np.abs(known / ns - measured) / measured)])


def build_layers(img, pixel_nm, angle, prof: Profile, itfs: list, st: Settings, expected=(None, None),
                 only=None, previous=None) -> list:
    """Segments between the interfaces with their lattice. ``expected``: repeats of the
    reference layer (other layers are searched at the same harmonic); ``only``: indices to
    (re)compute, the others are taken from ``previous``."""
    s, y = prof.s, prof.y
    th = np.radians(angle)
    sub, j0, i0 = crop(img, pixel_nm, st.roi)
    X, Y = _coords(sub.shape, pixel_nm, j0, i0)
    s_origin = float((X * np.cos(th) + Y * np.sin(th)).min())
    # s of the profile starts at the first kept bin: express band limits in the same frame
    bounds = [s[0] - 0.5 * (s[1] - s[0])] + [i.position for i in itfs] + [s[-1] + 0.5 * (s[1] - s[0])]
    errs = [0.0] + [i.position_err for i in itfs] + [0.0]
    layers = []
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        lo, hi = a + (st.edge_nm if k > 0 else 0.0), b - (st.edge_nm if k < len(bounds) - 2 else 0.0)
        m = (s >= lo) & (s <= hi)
        if only is not None and k not in only and previous is not None:
            layers.append(previous[k])
            continue
        lat = Lattice()
        planes, mean = np.array([]), float("nan")
        if hi - lo > 0 and m.sum() >= 4:
            mean = float(np.mean(y[m]))
            if st.lattice:
                lat = layer_lattice(img, pixel_nm, angle, st.roi, st.bin_nm, (lo, hi), s_origin, st, expected)
                if lat.perp.ok:
                    planes = plane_positions(s, y, lat.perp.period / lat.perp.harmonic, lo, hi)
        cryst = lat.contrast >= st.crystal_min
        layers.append(Layer(k, float(a), float(b), errs[k], errs[k + 1], 0 < k < len(bounds) - 2, mean,
                            lat, cryst, planes))
    return layers


def evaluate(img: np.ndarray, pixel_nm: float, st: Settings | None = None) -> ProfileResult:
    """Profile, interfaces and layers of a cross-section image."""
    st = st or Settings()
    notes = []
    if st.angle is not None:
        angle = float(st.angle)
    else:
        angle = interface_angle(img, pixel_nm, st.roi)
        angle = angle - 180.0 if angle > 90.0 else angle        # profile left -> right / top -> bottom
        if st.align_lattice:
            lat = lattice_normal(bragg_peaks(img, pixel_nm, st.roi, pmin=st.pmin, pmax=st.pmax), angle,
                                 min_ratio=st.crystal_min)
            if lat is not None:
                notes.append(f"normal aligned to the lattice planes ({lat - angle:+.2f}° from the "
                             f"intensity gradient)")
                angle = lat
        if angle <= -89.0:                  # near-horizontal interfaces: profile top -> bottom
            angle += 180.0
    if st.reverse:
        angle = angle + 180.0
    angle = (angle + 180.0) % 360.0 - 180.0
    prof = projected_profile(img, pixel_nm, angle, st.roi, st.bin_nm)
    s, y = prof.s, prof.y
    per = periodicity(s, y, st.pmin, st.pmax)
    if st.smooth_nm is not None:
        smooth = st.smooth_nm
    elif np.isfinite(per.period):
        smooth = per.period
    else:
        smooth = 0.0
        notes.append("no lattice repeat in the profile: interfaces searched without smoothing")
    nb = max(int(round(smooth / (s[1] - s[0]))), 1) if smooth else 1
    ys = boxcar(y, nb)
    manual = st.positions is not None
    if manual:
        half = smooth / 2 if smooth else 2 * (s[1] - s[0])     # uncertainty of a clicked position
        itfs = [Interface(float(x), float(half), np.nan, np.nan, np.nan, np.nan, (float(x), float(x)))
                for x in sorted(st.positions) if s[0] < x < s[-1]]
        notes.append("interfaces set by hand (uncertainty: half a lattice repeat)")
    else:
        itfs = find_interfaces(s, y, smooth, st.min_contrast, st.n_interfaces)
    layers = build_layers(img, pixel_nm, angle, prof, itfs, st)
    if st.merge_amorphous and st.lattice and not manual:
        # two neighbouring segments without lattice (protective layer, glue, vacuum): the step
        # between them is contrast inside the amorphous region, not an interface of the film
        while True:
            drop = [k for k in range(1, len(layers)) if not layers[k - 1].crystalline and not layers[k].crystalline]
            if not drop:
                break
            itfs = [itf for k, itf in enumerate(itfs, 1) if k not in drop]
            layers = build_layers(img, pixel_nm, angle, prof, itfs, st)
    # a sliver between two steps (one broad step found twice): drop the weaker step
    while st.min_layer_nm > 0 and not manual:
        thin = [k for k in range(1, len(layers) - 1) if layers[k].thickness < st.min_layer_nm]
        if not thin:
            break
        k = thin[0]
        a, b = itfs[k - 1], itfs[k]
        weak = k - 1 if abs(a.contrast) < abs(b.contrast) else k
        itfs = [itf for j, itf in enumerate(itfs) if j != weak]
        layers = build_layers(img, pixel_nm, angle, prof, itfs, st)
    # reference segment (substrate)
    ref = -1
    if layers:
        if st.reference == "first":
            ref = 0
        elif st.reference == "last":
            ref = len(layers) - 1
        elif len(layers) > 1:
            score = [L.lattice.contrast if L.crystalline else 0.0
                     for L in (layers[0], layers[-1])]
            ref = 0 if score[0] >= score[1] else len(layers) - 1
        else:
            ref = 0
    if ref >= 0 and st.lattice and layers[ref].crystalline:
        R = layers[ref]
        others = [k for k in range(len(layers)) if k != ref and layers[k].crystalline]
        if others:
            layers = build_layers(img, pixel_nm, angle, prof, itfs, st,
                                  (R.perp.period if R.perp.ok else None, R.par.period if R.par.ok else None),
                                  only=others, previous=layers)
    res = ProfileResult(st, pixel_nm, float(angle), prof, float(smooth), ys, per, itfs, layers, ref, notes=notes)
    if ref >= 0:
        R = layers[ref]
        if st.ref_perp_nm > 0 and R.perp.ok:
            res.harmonic_perp = _harmonic(st.ref_perp_nm, R.perp.period)
            res.scale_perp = st.ref_perp_nm / res.harmonic_perp / R.perp.period
        if st.ref_par_nm > 0 and R.par.ok:
            res.harmonic_par = _harmonic(st.ref_par_nm, R.par.period)
            res.scale_par = st.ref_par_nm / res.harmonic_par / R.par.period
        for nm, sc in (("⊥", res.scale_perp), ("∥", res.scale_par)):
            if abs(sc - 1) > 0.05:
                notes.append(f"calibration {nm} changes lengths by {100 * (sc - 1):+.1f} %: check the "
                             f"known substrate repeat and the reference segment")
    return res


# ------------------------------------------------------------------ FFT of an image
def power_spectrum(img: np.ndarray, pixel_nm: float, roi=None) -> tuple[np.ndarray, float]:
    """Log power spectrum (centred, Hann window) of the image or region and its
    reciprocal pixel size (1/nm)."""
    sub, _, _ = crop(img, pixel_nm, roi)
    n = min(sub.shape)
    sub = sub[:n, :n] - sub[:n, :n].mean()
    w = np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fftshift(np.fft.fft2(sub * w))
    return np.log10(np.abs(F) ** 2 + 1e-12), 1.0 / (n * pixel_nm)


def scale_bar_length(width_nm: float) -> float:
    """A round scale bar length of about 1/5 of the image width (1, 2, 5 × 10^n nm)."""
    target = width_nm / 5
    if target <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(target))
    for m in (5, 2, 1):
        if m * e <= target:
            return float(m * e)
    return float(e)
