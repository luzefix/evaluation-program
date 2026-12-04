"""Ψ/Δ from the PMSA lock-in signals (polariser 45° – PEM – sample – analyser 45°).

Intensity at the detector (Esser, PhD thesis, eq. 3.6)::

    I(t) = I0 [1 + J0 sin2Ψ cosΔ + 2 J1 sin2Ψ sinΔ sin(ωt) + 2 J2 sin2Ψ cosΔ cos(2ωt)]

For a PEM amplitude δ0 = 138° J0 ≈ 0, so I_ω/I_DC = 2 J1 sin2Ψ sinΔ and
I_2ω/I_DC = 2 J2 sin2Ψ cosΔ (the thesis prints J1 in eq. 3.11 where J2 belongs).
Polariser/analyser angle errors are handled in :func:`psi_delta`.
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
    pol_err_deg: float = 0.0         # polariser angle error (nominal 45° to the plane of incidence)
    ana_err_deg: float = 0.0         # analyser angle error (nominal 45°)
    delta_offset_deg: float = 0.0    # static retardation (windows/lenses), subtracted from Δ

    def bessel(self):
        d = np.deg2rad(self.delta0_deg)
        return jv(0, d), jv(1, d), jv(2, d)


def psi_delta(df, s: Setup):
    """Return (psi_deg, delta_deg, q) arrays; Δ is wrapped to (−180°, 180°].

    Model: polariser P = 45°+err, PEM axis in the plane of incidence, analyser A = 45°+err::

        I = I0 [a + b (cosΔ cosδ + sinΔ sinδ)],  δ = δ0 sin ωt
        a = tan²Ψ cos²A cos²P + sin²A sin²P,   b = ½ tanΨ sin2A sin2P

    so I_ω/I_DC = 2J1 q sinΔ / (1 + q J0 cosΔ), I_2ω/I_DC = 2J2 q cosΔ / (1 + q J0 cosΔ) with
    q = b/a. Δ follows from the ratio alone (independent of P, A); q is inverted for tanΨ
    (smaller root, Ψ < 45° branch). For P = A = 45°, q = sin2Ψ.
    """
    J0, J1, J2 = s.bessel()
    k = np.sqrt(2.0) if s.rms else 1.0
    I = df["I"].to_numpy()
    xf = df["R_f"].to_numpy() * np.cos(np.deg2rad(df["theta_f"].to_numpy() - s.phase_f_deg))
    x2 = df["R_2f"].to_numpy() * np.cos(np.deg2rad(df["theta_2f"].to_numpy() - s.phase_2f_deg))
    u = k * xf / I / (2 * J1) / (s.gain * s.gain_ratio)       # q sinΔ / (1 + q J0 cosΔ)
    v = k * x2 / I / (2 * J2) / s.gain                        # q cosΔ / (1 + q J0 cosΔ)
    delta = np.arctan2(u, v)
    den = np.sin(delta) - u * J0 * np.cos(delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(np.abs(den) > 1e-12, u / den, np.hypot(u, v))
    P, A = np.deg2rad(45.0 + s.pol_err_deg), np.deg2rad(45.0 + s.ana_err_deg)
    B = 0.5 * np.sin(2 * A) * np.sin(2 * P)
    c, sq = (np.cos(A) * np.cos(P)) ** 2, (np.sin(A) * np.sin(P)) ** 2
    q_max = B / (2 * np.sqrt(c * sq))
    qc = np.clip(q, 1e-12, q_max)
    tau = (B - np.sqrt(np.maximum(B ** 2 - 4 * qc ** 2 * c * sq, 0))) / (2 * qc * c)
    psi = np.degrees(np.arctan(tau))
    delta_deg = (np.degrees(delta) - s.delta_offset_deg + 180) % 360 - 180
    return psi, delta_deg, q / q_max


def reference_correction(psi, delta, n_ref: int):
    """Relative change to the mean of the first ``n_ref`` points (bare substrate)."""
    n = max(1, int(n_ref))
    return psi - np.nanmean(psi[:n]), (delta - np.nanmean(delta[:n]) + 180) % 360 - 180


def fresnel_psi_delta(n_complex, angle_deg, n_ambient=1.0):
    """Ψ, Δ (deg) of a bare, semi-infinite substrate; Δ = arg(r_p / r_s)."""
    th = np.deg2rad(angle_deg)
    n1, n2 = n_ambient, complex(n_complex)
    ct1 = np.cos(th)
    ct2 = np.sqrt(1 - (n1 * np.sin(th) / n2) ** 2)
    rp = (n2 * ct1 - n1 * ct2) / (n2 * ct1 + n1 * ct2)
    rs = (n1 * ct1 - n2 * ct2) / (n1 * ct1 + n2 * ct2)
    rho = rp / rs
    return float(np.degrees(np.arctan(abs(rho)))), float(np.degrees(np.angle(rho)))


def fit_to_reference(df, s: Setup, psi_ref: float, delta_ref: float, n_ref: int,
                     param: str = "gain"):
    """Adjust ``param`` ('gain', 'ana_err_deg' or 'pol_err_deg') and ``delta_offset_deg`` so that
    the mean Ψ, Δ of the first ``n_ref`` points equal the known reference. Returns a new Setup."""
    from dataclasses import replace

    from scipy.optimize import minimize_scalar

    d = df.iloc[:max(1, int(n_ref))]
    s0 = replace(s, delta_offset_deg=0.0)
    _, dl, _ = psi_delta(d, s0)
    mean_d = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dl)))))
    s1 = replace(s0, delta_offset_deg=float(((mean_d - delta_ref) + 180) % 360 - 180))
    lo, hi = {"gain": (0.2, 5.0), "ana_err_deg": (-40.0, 40.0), "pol_err_deg": (-40.0, 40.0)}[param]

    def cost(x):
        psi, _, _ = psi_delta(d, replace(s1, **{param: x}))
        return (np.nanmean(psi) - psi_ref) ** 2

    xs = np.linspace(lo, hi, 161)
    x0 = xs[int(np.nanargmin([cost(x) for x in xs]))]
    r = minimize_scalar(cost, bracket=None, bounds=(max(lo, x0 - (hi - lo) / 80),
                                                    min(hi, x0 + (hi - lo) / 80)),
                        method="bounded")
    return replace(s1, **{param: float(r.x)})
