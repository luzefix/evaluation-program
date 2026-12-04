"""Temperature from interference fringes of a double-side polished transparent substrate.

Front- and back-surface reflections interfere; heating changes the optical path n·d through
thermal expansion and dn/dT. One intensity extremum pair (max→max) = one wavelength of path
difference: 2 d cosθt (n α + dn/dT) ΔT = λ  (linear approximation, as in the thesis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


@dataclass
class Substrate:
    thickness_mm: float = 5.0
    n: float = 1.766                 # Al2O3 (ordinary) at 632.8 nm, room temperature
    alpha_per_K: float = 7.5e-6      # thermal expansion
    dndT_per_K: float = 1.3e-5       # thermo-optic coefficient
    T0_C: float = 25.0               # temperature at the first fringe (start of the run)

    def dT_per_fringe(self, wavelength_nm, angle_deg):
        st = np.sin(np.deg2rad(angle_deg)) / self.n
        ct = np.sqrt(1 - st ** 2)
        return wavelength_nm * 1e-9 / (2 * self.thickness_mm * 1e-3 * ct *
                                       (self.n * self.alpha_per_K + self.dndT_per_K))


def find_fringes(t, I, smooth_s=1.0, prominence=0.01):
    """Indices of maxima and minima of the smoothed intensity."""
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(smooth_s / dt)))
    y = uniform_filter1d(np.asarray(I, float), w)
    mx, _ = find_peaks(y, prominence=prominence)
    mn, _ = find_peaks(-y, prominence=prominence)
    return mx, mn, y


def fringe_temperature(t, mx, mn, sub: Substrate, wavelength_nm, angle_deg):
    """Temperature at each extremum (half a fringe per extremum) and for every time point."""
    ext = np.sort(np.r_[mx, mn])
    dT = sub.dT_per_fringe(wavelength_nm, angle_deg)
    T_ext = sub.T0_C + 0.5 * dT * np.arange(1, len(ext) + 1)
    T_t = np.interp(t, np.asarray(t)[ext], T_ext, left=np.nan, right=np.nan) if len(ext) else None
    return ext, T_ext, T_t, dT
