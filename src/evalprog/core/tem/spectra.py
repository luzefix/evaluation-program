"""Spectra and spectrum images for the EDX and EELS analysis (no GUI).

* :class:`Spectrum` – one spectrum with the energy axis in eV,
* :class:`Cube` – spectrum image (energy, y, x) with the energy axis in eV,
* readers: from a DigitalMicrograph data set (:func:`spectrum_of`, :func:`cube_of`), from
  EMSA / MSA files and from plain two-column text files (:func:`load_spectrum_file`),
* small numerical helpers shared by EDX and EELS (power law fit, SNIP background, ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

UNIT_TO_EV = {"ev": 1.0, "kev": 1e3, "mev": 1e6}


# ------------------------------------------------------------------ containers
@dataclass
class Spectrum:
    e_ev: np.ndarray                 # energy axis (eV): energy loss (EELS) or photon energy (EDX)
    y: np.ndarray                    # counts
    name: str = ""
    kind: str = ""                   # 'EDX', 'EELS' or '' (unknown)
    pixels: int = 1                  # number of summed spectra
    meta: dict = field(default_factory=dict)

    @property
    def e_kev(self) -> np.ndarray:
        return self.e_ev / 1e3

    @property
    def dispersion(self) -> float:
        """Channel width (eV)."""
        return float(np.median(np.diff(self.e_ev)))

    def sliced(self, lo_ev: float, hi_ev: float) -> "Spectrum":
        m = (self.e_ev >= lo_ev) & (self.e_ev <= hi_ev)
        return Spectrum(self.e_ev[m], self.y[m], self.name, self.kind, self.pixels, dict(self.meta))

    def shifted(self, delta_ev: float) -> "Spectrum":
        return Spectrum(self.e_ev + delta_ev, self.y, self.name, self.kind, self.pixels, dict(self.meta))


@dataclass
class Cube:
    e_ev: np.ndarray                 # (nE,)
    data: np.ndarray                 # (nE, ny, nx) float
    pixel_nm: float | None           # x pixel size (nm); None if not calibrated in length
    pixel_y_nm: float | None
    name: str = ""
    kind: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    @property
    def dispersion(self) -> float:
        return float(np.median(np.diff(self.e_ev)))

    def sum_image(self) -> np.ndarray:
        return self.data.sum(axis=0)

    def spectrum(self, roi_nm=None) -> Spectrum:
        """Sum over the region ``roi_nm`` = (x0, x1, y0, y1) in nm (None: whole map)."""
        _, ny, nx = self.data.shape
        j0, j1, i0, i1 = 0, nx, 0, ny
        if roi_nm is not None and self.pixel_nm:
            px, py = self.pixel_nm, self.pixel_y_nm or self.pixel_nm
            x0, x1 = sorted(roi_nm[:2])
            y0, y1 = sorted(roi_nm[2:])
            j0, j1 = int(np.clip(np.floor(x0 / px), 0, nx - 1)), int(np.clip(np.ceil(x1 / px), 1, nx))
            i0, i1 = int(np.clip(np.floor(y0 / py), 0, ny - 1)), int(np.clip(np.ceil(y1 / py), 1, ny))
            j1, i1 = max(j1, j0 + 1), max(i1, i0 + 1)
        sub = self.data[:, i0:i1, j0:j1]
        return Spectrum(self.e_ev, sub.reshape(sub.shape[0], -1).sum(axis=1), self.name, self.kind,
                        int(sub.shape[1] * sub.shape[2]), dict(self.meta))


# ------------------------------------------------------------------ from DigitalMicrograph
def _unit_factor(units: str) -> float | None:
    return UNIT_TO_EV.get(units.strip().lower())


def guess_kind(im) -> str:
    """'EDX' / 'EELS' of a DM data set from its signal tag and energy axis ('' if unknown)."""
    sig = (im.signal or "").lower()
    if "eels" in sig:
        return "EELS"
    if any(k in sig for k in ("x-ray", "xray", "eds", "edx")):
        return "EDX"
    if "eels" in str(im.name).lower():
        return "EELS"
    if any(k in str(im.name).lower() for k in ("eds", "edx", "x-ray")):
        return "EDX"
    ax = im.axes[0]
    if _unit_factor(ax.units) is None:
        return ""
    return "EDX" if ax.units.strip().lower() == "kev" else "EELS"      # EDX axes are in keV


def _find_key(tree, needle: str):
    """First value in a nested dict whose key contains ``needle`` (case-insensitive)."""
    if not isinstance(tree, dict):
        return None
    for k, v in tree.items():
        if needle in str(k).lower() and not isinstance(v, (dict, list)):
            return v
    for v in tree.values():
        r = _find_key(v, needle)
        if r is not None:
            return r
    return None


def acquisition_params(im) -> dict:
    """Beam / spectrometer parameters from the DM tags (those found): 'E0_kV', 'beta_mrad'
    (collection), 'alpha_mrad' (convergence), 'dispersion_eV', 'exposure_s', 'live_time_s'."""
    tags = im.tags or {}
    out = {}
    v = (tags.get("Microscope Info") or {}).get("Voltage")   # not "Formatted Voltage" ('200kV')
    if v:
        out["E0_kV"] = float(v) / 1e3 if float(v) > 1e3 else float(v)
    b = _find_key(tags.get("EELS", tags), "collection semi-angle")
    if b:
        out["beta_mrad"] = float(b)
    a = _find_key(tags.get("EELS", tags), "convergence semi-angle")
    if a:
        out["alpha_mrad"] = float(a)
    ex = _find_key(tags.get("EELS", {}), "exposure")
    if ex:
        out["exposure_s"] = float(ex)
    lt = _find_key(tags.get("EDS", tags.get("EDX", {})), "live time")
    if isinstance(lt, (int, float)):       # spectrum images hold a per-pixel live time map
        out["live_time_s"] = float(lt)
    out["dispersion_eV"] = abs(im.axes[0].scale * (_unit_factor(im.axes[0].units) or 1.0))
    return out


def _energy_axis(im) -> np.ndarray:
    ax = im.axes[0]
    f = _unit_factor(ax.units)
    if f is None:
        raise ValueError(f"{im.name}: the first axis is not an energy axis (units {ax.units!r})")
    return ax.values() * f


def is_spectral(im) -> bool:
    return im.kind in ("spectrum", "spectrum image") and _unit_factor(im.axes[0].units) is not None


def dead_channels(y: np.ndarray) -> np.ndarray:
    """Indices of dead detector channels: narrow dips far below both neighbourhoods."""
    y = np.asarray(y, float)
    k = 3
    if y.size < 2 * k + 1:
        return np.array([], int)
    side = np.minimum(y[:-2 * k], y[2 * k:])
    mid = y[k:-k]
    bad = (side > 0) & (mid < 0.85 * side) & (side - mid > 8 * np.sqrt(np.abs(side)))
    return np.nonzero(bad)[0] + k


def _repair(data: np.ndarray) -> np.ndarray:
    """Dead channels of EELS data (energy first) replaced by the mean of their neighbourhood."""
    total = data if data.ndim == 1 else data.reshape(data.shape[0], -1).sum(axis=1)
    bad = dead_channels(total)
    if bad.size:
        data = data.copy()
        good = np.setdiff1d(np.arange(len(total)), bad)
        for i in bad:
            lo, hi = good[good < i], good[good > i]
            if lo.size and hi.size:
                data[i] = 0.5 * (data[lo[-1]] + data[hi[0]])
    return data


def spectrum_of(im, roi_nm=None) -> Spectrum:
    """Spectrum of a DM data set: a 1D spectrum as it is, a spectrum image summed over the
    region ``roi_nm`` (nm; None: whole map)."""
    if not is_spectral(im):
        raise ValueError(f"{im.name}: no spectrum (kind {im.kind!r}, units {im.axes[0].units!r})")
    if im.kind == "spectrum":
        y = np.asarray(im.data, float)
        if guess_kind(im) == "EELS":
            y = _repair(y)
        return Spectrum(_energy_axis(im), y, im.name, guess_kind(im), 1,
                        acquisition_params(im))
    return cube_of(im).spectrum(roi_nm)


def cube_of(im) -> Cube:
    if im.kind != "spectrum image" or not is_spectral(im):
        raise ValueError(f"{im.name}: not a spectrum image")
    data = np.asarray(im.data, float)
    if guess_kind(im) == "EELS":
        data = _repair(data)
    return Cube(_energy_axis(im), data, im.axes[-1].scale_nm, im.axes[-2].scale_nm,
                im.name, guess_kind(im), acquisition_params(im))


def low_loss_partner(images, im):
    """Dual EELS: the low-loss data set recorded with the core-loss data set ``im`` (None if there
    is none): same kind, same pixels and dispersion, an axis that includes zero loss. Among several,
    one with the same number of channels (raw / processed belong together), then the strongest."""
    if not is_spectral(im) or guess_kind(im) != "EELS" or _energy_axis(im)[0] < 50.0:
        return None
    found = []
    for o in images:
        if o is im or o.kind != im.kind or not is_spectral(o) or guess_kind(o) != "EELS" \
                or o.shape[1:] != im.shape[1:]:
            continue
        e = _energy_axis(o)
        if e[0] < 0 < e[-1] and np.isclose(e[1] - e[0], np.diff(_energy_axis(im)[:2])[0], rtol=1e-3):
            found.append(o)
    return max(found, key=lambda o: (len(_energy_axis(o)) == len(_energy_axis(im)),
                                     float(np.sum(o.data, dtype=float))), default=None)


# ------------------------------------------------------------------ text files
def _num(s: str):
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def load_msa(path) -> Spectrum:
    """EMSA / MSA (ISO 22029) spectrum file."""
    path = Path(path)
    hdr, ys, xs = {}, [], []
    in_data = False
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            key, _, val = s[1:].partition(":")
            key = key.strip().upper()
            if key == "SPECTRUM":
                in_data = True
            elif key == "ENDOFDATA":
                break
            elif not in_data:
                hdr[key] = val.strip()
            continue
        if in_data:
            parts = [p for p in re.split(r"[,\s;]+", s) if p]
            vals = [_num(p) for p in parts]
            if any(v is None for v in vals):
                continue
            if len(vals) >= 2:
                xs.append(vals[0])
                ys.append(vals[1])
            elif vals:
                ys.append(vals[0])
    if not ys:
        raise ValueError(f"{path.name}: no spectrum data found")
    y = np.asarray(ys, float)
    unit = hdr.get("XUNITS", "eV").lower().replace(" ", "")
    f = UNIT_TO_EV.get(unit, 1.0)
    if len(xs) == len(ys):
        e = np.asarray(xs, float) * f
    else:
        scale = _num(hdr.get("XPERCHAN", "1")) or 1.0
        off = _num(hdr.get("OFFSET", "0")) or 0.0
        e = (off + scale * np.arange(len(y))) * f
    sig = hdr.get("SIGNALTYPE", "").upper()
    kind = "EELS" if "EEL" in sig else ("EDX" if sig.startswith(("ED", "XR", "EDS")) else "")
    meta = {}
    for k_in, k_out, div in (("BEAMKV", "E0_kV", 1.0), ("COLLANGLE", "beta_mrad", 1.0),
                              ("CONVANGLE", "alpha_mrad", 1.0), ("LIVETIME", "live_time_s", 1.0)):
        v = _num(hdr.get(k_in, ""))
        if v:
            meta[k_out] = v / div
    return Spectrum(e, y, hdr.get("TITLE", path.stem), kind, 1, meta)


def load_text(path) -> Spectrum:
    """Two-column text / csv (energy, counts); header lines are skipped. Energies below 40 are
    taken as keV (EDX), else eV."""
    path = Path(path)
    xs, ys = [], []
    for line in path.read_text(errors="replace").splitlines():
        parts = [p for p in re.split(r"[,;\t ]+", line.strip()) if p]
        if len(parts) < 2:
            continue
        a, b = _num(parts[0]), _num(parts[1])
        if a is None or b is None:
            continue
        xs.append(a)
        ys.append(b)
    if len(xs) < 8:
        raise ValueError(f"{path.name}: no two-column spectrum found")
    e = np.asarray(xs, float)
    kev = e.max() <= 40.0
    return Spectrum(e * (1e3 if kev else 1.0), np.asarray(ys, float), path.stem, "EDX" if kev else "", 1, {})


def load_spectrum_file(path) -> Spectrum:
    p = Path(path)
    if p.suffix.lower() in (".msa", ".emsa"):
        return load_msa(p)
    return load_text(p)


# ------------------------------------------------------------------ numerics
def fit_power_law(e, y, lo: float, hi: float, w=None):
    """Power law background A·E^-r on [lo, hi] by weighted linear regression of ln y on ln E
    (weights = counts, the inverse variance of ln y). Returns (lnA, r, cov) with cov the
    2×2 covariance of (lnA, r); raises if there are too few usable channels."""
    e = np.asarray(e, float)
    y = np.asarray(y, float)
    m = (e >= lo) & (e <= hi) & (e > 0)
    if m.sum() < 4:
        raise ValueError(f"fit window {lo:.0f}–{hi:.0f} eV holds fewer than 4 channels")
    x = np.log(e[m])
    yy = np.maximum(y[m], 1.0)
    wt = yy if w is None else np.asarray(w, float)[m]
    X = np.column_stack([np.ones_like(x), -x])
    XtW = X.T * wt
    cov = np.linalg.pinv(XtW @ X)
    beta = cov @ (XtW @ np.log(yy))
    # scale the covariance with the residual of the fit (reduced chi²), at least 1
    res = np.log(yy) - X @ beta
    chi2 = float((wt * res ** 2).sum() / max(m.sum() - 2, 1))
    return float(beta[0]), float(beta[1]), cov * max(chi2, 1.0)


def power_law(e, lnA: float, r: float):
    return np.exp(lnA - r * np.log(np.maximum(np.asarray(e, float), 1e-9)))


def snip(y, width_ch: float, smooth: int = 3) -> np.ndarray:
    """SNIP background (statistics-sensitive non-linear iterative peak clipping) of a spectrum
    with peaks; ``width_ch``: largest clipping half-window in channels (about the peak width)."""
    y = np.maximum(np.asarray(y, float), 0.0)
    s = ndimage.uniform_filter1d(y, smooth, mode="nearest") if smooth > 1 else y
    v = np.log(np.log(np.sqrt(s + 1.0) + 1.0) + 1.0)
    n = len(v)
    for p in range(int(max(width_ch, 1)), 0, -1):
        if 2 * p >= n:
            continue
        m = 0.5 * (v[:-2 * p] + v[2 * p:])
        v[p:-p] = np.minimum(v[p:-p], m)
    b = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0
    return np.minimum(np.maximum(b, 0.0), y + 3 * np.sqrt(y + 1))


def interp_index(e, value: float) -> float:
    """Fractional channel index of ``value`` on the (ascending) axis ``e``."""
    return float(np.interp(value, e, np.arange(len(e))))


def band_sum(cs, e, lo: float, hi: float) -> tuple[np.ndarray, int]:
    """Sum of the channels with lo <= E < hi from the cumulative sum ``cs`` (leading axis of
    length nE+1, ``cs[0] = 0``). Returns (sum, number of channels)."""
    i0 = int(np.searchsorted(e, lo, side="left"))
    i1 = int(np.searchsorted(e, hi, side="left"))
    i1 = max(i1, i0)
    return cs[i1] - cs[i0], i1 - i0


def cumsum0(data) -> np.ndarray:
    """Cumulative sum along the energy axis with a leading zero channel."""
    cs = np.zeros((data.shape[0] + 1,) + data.shape[1:], float)
    np.cumsum(data, axis=0, out=cs[1:])
    return cs
