"""Ψ/Δ from the PMSA lock-in signals (polariser 45° – PEM – sample – analyser 45°).

Intensity at the detector (Esser, PhD thesis, eq. 3.6)::

    I(t) = I0 [1 + J0 sin2Ψ cosΔ + 2 J1 sin2Ψ sinΔ sin(ωt) + 2 J2 sin2Ψ cosΔ cos(2ωt)]

For a PEM amplitude δ0 = 138° J0 ≈ 0, so I_ω/I_DC = 2 J1 sin2Ψ sinΔ and
I_2ω/I_DC = 2 J2 sin2Ψ cosΔ (the thesis prints J1 in eq. 3.11 where J2 belongs).
The lock-in phases are taken into account via the in-phase component R cos(θ − φ_offset).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import jv


@dataclass
class Setup:
    wavelength_nm: float = 632.8
    angle_deg: float = 65.0          # angle of incidence (chamber side-wall tilt, thesis: 65°)
    delta0_deg: float = 138.0        # PEM modulation amplitude
    rms: bool = True                 # SR830 reports RMS amplitudes -> amplitude = sqrt(2) * R
    phase_f_deg: float = 0.0         # lock-in phase offsets (subtracted from Theta)
    phase_2f_deg: float = 0.0
    gain: float = 1.0                # common gain error of both channels (sin2Ψ scaled by 1/gain)
    gain_ratio: float = 1.0          # relative gain of the f channel vs the 2f channel
    pol_offset_deg: float = 0.0      # reserved: polariser/analyser angle error (see correct_*)

    def bessel(self):
        d = np.deg2rad(self.delta0_deg)
        return jv(0, d), jv(1, d), jv(2, d)


def psi_delta(df, s: Setup):
    """Return (psi_deg, delta_deg, sin2psi) arrays; Δ is wrapped to (−180°, 180°]."""
    _, J1, J2 = s.bessel()
    k = np.sqrt(2.0) if s.rms else 1.0
    I = df["I"].to_numpy()
    xf = df["R_f"].to_numpy() * np.cos(np.deg2rad(df["theta_f"].to_numpy() - s.phase_f_deg))
    x2 = df["R_2f"].to_numpy() * np.cos(np.deg2rad(df["theta_2f"].to_numpy() - s.phase_2f_deg))
    S1 = k * xf / I / (2 * J1) / (s.gain * s.gain_ratio)      # sin2Ψ sinΔ
    S2 = k * x2 / I / (2 * J2) / s.gain                       # sin2Ψ cosΔ
    delta = np.degrees(np.arctan2(S1, S2))
    s2p = np.hypot(S1, S2)
    psi = 0.5 * np.degrees(np.arcsin(np.clip(s2p, 0, 1)))
    return psi, delta, s2p


def reference_correction(psi, delta, n_ref: int):
    """Relative change to the mean of the first ``n_ref`` points (bare substrate)."""
    n = max(1, int(n_ref))
    return psi - np.nanmean(psi[:n]), (delta - np.nanmean(delta[:n]) + 180) % 360 - 180
