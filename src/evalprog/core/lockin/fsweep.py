"""Frequency-sweep models S(f) (f in Hz, ω = 2πf).

Response functions are complex and fitted to the quantity shown (X, Y, |S|, θ) or to X and
Y together; their phase offset φ₀ (setup / reference phase, degrees) is fixed at 0 by
default. Peak and power-law models are real and fitted to the shown quantity directly.
For θ alone the overall amplitude is fixed automatically (the phase does not depend on it).
"""

from __future__ import annotations

import numpy as np

from .fitting import Model, Param

TWO_PI = 2 * np.pi


def _rot(phi_deg):
    return np.exp(1j * np.radians(phi_deg))


def _mag(y):
    return np.abs(np.asarray(y))


def _fgrid(f, n=6):
    f = np.asarray(f, float)
    f = f[f > 0]
    if f.size == 0:
        return [1.0]
    return list(np.geomspace(f.min(), f.max(), n))


def _edges(y):
    """Values at the low- and the high-frequency end (data sorted by f)."""
    y = np.asarray(y)
    n = max(2, y.size // 10)
    return np.mean(y[:n]), np.mean(y[-n:])


PHI = Param("phi0", "φ₀", "deg", fixed=True, value=0.0)


# ------------------------------------------------------------------ response functions
def _rc_low(f, A, fc, phi0):
    return A * _rot(phi0) / (1 + 1j * f / fc)


def _g_rc_low(f, y):
    lo, _hi = _edges(_mag(y))
    return [[lo, fc, 0.0] for fc in _fgrid(f)]


def _rc_high(f, A, fc, phi0):
    s = 1j * f / fc
    return A * _rot(phi0) * s / (1 + s)


def _g_rc_high(f, y):
    _lo, hi = _edges(_mag(y))
    return [[hi, fc, 0.0] for fc in _fgrid(f)]


def _debye(f, eps_inf, delta, tau, phi0):
    return _rot(phi0) * (eps_inf + delta / (1 + 1j * TWO_PI * f * tau))


def _cole_cole(f, eps_inf, delta, tau, alpha, phi0):
    return _rot(phi0) * (eps_inf + delta / (1 + (1j * TWO_PI * f * tau) ** (1 - alpha)))


def _hn(f, eps_inf, delta, tau, a, b, phi0):
    return _rot(phi0) * (eps_inf + delta / (1 + (1j * TWO_PI * f * tau) ** a) ** b)


def _relax_start(f, y):
    y = np.asarray(y)
    lo, hi = _edges(y.real if np.iscomplexobj(y) else y)
    return float(hi), float(lo - hi) or float(np.ptp(_mag(y))) or 1.0


def _g_debye(f, y):
    e, d = _relax_start(f, y)
    return [[e, d, 1 / (TWO_PI * fc), 0.0] for fc in _fgrid(f)]


def _g_cole(f, y):
    e, d = _relax_start(f, y)
    return [[e, d, 1 / (TWO_PI * fc), al, 0.0] for fc in _fgrid(f) for al in (0.1, 0.4)]


def _g_hn(f, y):
    e, d = _relax_start(f, y)
    return [[e, d, 1 / (TWO_PI * fc), 0.8, 0.8, 0.0] for fc in _fgrid(f)]


def _resonator(f, A, f0, Q, C, phi0):
    return A * _rot(phi0) * f0 ** 2 / (f0 ** 2 - f ** 2 + 1j * f * f0 / Q) + C


def _peak(f, y):
    m = _mag(np.asarray(y) - np.median(np.asarray(y).real if np.iscomplexobj(y) else y))
    i = int(np.nanargmax(m))
    return float(f[i]), float(m[i])


def _g_res(f, y):
    f0, pk = _peak(f, _mag(y))
    return [[pk / Q, f0, Q, 0.0, 0.0] for Q in (2.0, 10.0, 50.0, 300.0)]


# ------------------------------------------------------------------ real models
def _lorentz(f, y0, A, f0, gamma):
    return y0 + A / (1 + ((f - f0) / (gamma / 2)) ** 2)


def _g_lorentz(f, y):
    y = np.asarray(y, float)
    lo, hi = _edges(y)
    y0 = float(min(lo, hi, key=lambda v: abs(v - np.median(y))))
    d = y - y0
    i = int(np.nanargmax(np.abs(d)))
    A, f0 = float(d[i]), float(f[i])
    half = f[np.abs(d) >= abs(A) / 2]
    g0 = float(half.max() - half.min()) if half.size > 1 else 0.0
    span = float(np.ptp(f)) or 1.0
    gs = ([g0] if g0 > 0 else []) + [span * k for k in (0.01, 0.05, 0.2)]
    return [[y0, A, f0, g] for g in gs]


def _power(f, y0, A, n):
    return y0 + A * np.clip(f, 1e-300, None) ** n


def _g_power(f, y):
    y = np.asarray(y, float)
    ok = (f > 0) & (np.abs(y) > 0)
    if ok.sum() >= 2:
        n, la = np.polyfit(np.log(f[ok]), np.log(np.abs(y[ok])), 1)
        return [[0.0, float(np.sign(np.median(y[ok])) * np.exp(la)), float(n)]]
    return [[0.0, 1.0, 1.0]]


def _linear(f, a, b):
    return a + b * f


def _g_linear(f, y):
    b, a = np.polyfit(f, np.asarray(y, float), 1)
    return [[float(a), float(b)]]


def _fpeak(p):
    return 1.0 / (TWO_PI * p["tau"])


MODELS = {m.key: m for m in [
    Model("lorentz", "Lorentz peak", "y₀ + A / (1 + ((f − f₀)/(Γ/2))²)",
          [Param("y0", "y₀", "y"), Param("A", "A", "y"), Param("f0", "f₀", "x", lo=0), Param("gamma", "Γ (FWHM)", "x", lo=0)],
          _lorentz, _g_lorentz, derived=[("Q", "Q = f₀/Γ", "", lambda p: p["f0"] / p["gamma"])]),
    Model("resonator", "Driven resonator (complex)", "A·e^{iφ₀}·f₀² / (f₀² − f² + i·f·f₀/Q) + C",
          [Param("A", "A", "y"), Param("f0", "f₀", "x", lo=0), Param("Q", "Q", "", lo=0),
           Param("C", "C (background)", "y", fixed=True), PHI],
          _resonator, _g_res, complex=True, scale_param="A",
          derived=[("gamma", "Γ = f₀/Q", "x", lambda p: p["f0"] / p["Q"])]),
    Model("rc_low", "RC low-pass / R∥C (complex)", "A·e^{iφ₀} / (1 + i·f/f_c)",
          [Param("A", "A", "y"), Param("fc", "f_c", "x", lo=0), PHI],
          _rc_low, _g_rc_low, complex=True, scale_param="A",
          derived=[("tau", "τ = 1/(2π f_c)", "1/x", lambda p: 1 / (TWO_PI * p["fc"]))]),
    Model("rc_high", "RC high-pass (complex)", "A·e^{iφ₀}·(i·f/f_c) / (1 + i·f/f_c)",
          [Param("A", "A", "y"), Param("fc", "f_c", "x", lo=0), PHI],
          _rc_high, _g_rc_high, complex=True, scale_param="A",
          derived=[("tau", "τ = 1/(2π f_c)", "1/x", lambda p: 1 / (TWO_PI * p["fc"]))]),
    Model("debye", "Debye relaxation (complex)", "e^{iφ₀}·(ε∞ + Δ / (1 + iωτ))",
          [Param("eps_inf", "ε∞", "y"), Param("delta", "Δ", "y"), Param("tau", "τ", "1/x", lo=0), PHI],
          _debye, _g_debye, complex=True, scale_param="delta",
          derived=[("f_peak", "f_peak = 1/(2πτ)", "x", _fpeak)]),
    Model("cole_cole", "Cole–Cole (complex)", "e^{iφ₀}·(ε∞ + Δ / (1 + (iωτ)^(1−α)))",
          [Param("eps_inf", "ε∞", "y"), Param("delta", "Δ", "y"), Param("tau", "τ", "1/x", lo=0),
           Param("alpha", "α", "", lo=0, hi=0.99), PHI],
          _cole_cole, _g_cole, complex=True, scale_param="delta",
          derived=[("f_peak", "f_peak = 1/(2πτ)", "x", _fpeak)]),
    Model("hn", "Havriliak–Negami (complex)", "e^{iφ₀}·(ε∞ + Δ / (1 + (iωτ)^a)^b)",
          [Param("eps_inf", "ε∞", "y"), Param("delta", "Δ", "y"), Param("tau", "τ", "1/x", lo=0),
           Param("a", "a", "", lo=0.01, hi=1.0), Param("b", "b", "", lo=0.01, hi=1.0), PHI],
          _hn, _g_hn, complex=True, scale_param="delta",
          derived=[("f_tau", "1/(2πτ)", "x", _fpeak)]),
    Model("power", "Power law", "y₀ + A·f^n",
          [Param("y0", "y₀", "y", fixed=True), Param("A", "A", "y"), Param("n", "n", "")],
          _power, _g_power, xpos=True),
    Model("linear", "Linear", "a + b·f",
          [Param("a", "a", "y"), Param("b", "b", "y/x")], _linear, _g_linear),
]}
DEFAULT = "rc_low"
