"""Relaxation models: signal y(t) after a field / temperature step (t = 0 when the target
is reached). Every model has a linear drift c·t that is fixed at 0 by default (untick
'fix' in the parameter table to fit a slow thermal drift on top)."""

from __future__ import annotations

import numpy as np
from scipy.special import gamma as _gamma

from .fitting import Model, Param


def _base(y):
    y = np.asarray(y, float)
    n = max(3, y.size // 10)
    return float(np.nanmean(y[-n:])), float(np.nanmean(y[:max(2, y.size // 50)]))


def _tau_1e(t, y, yinf, A):
    """Time at which |y − y∞| has dropped to |A|/e (first crossing); NaN if never."""
    d = np.abs(np.asarray(y, float) - yinf)
    hit = np.flatnonzero(d <= abs(A) / np.e)
    return float(t[hit[0]] - t[0]) if hit.size and t[hit[0]] > t[0] else np.nan


def _taus(t, y, yinf, A):
    span = float(np.nanmax(t) - np.nanmin(t)) or 1.0
    tau = _tau_1e(t, y, yinf, A)
    grid = [span * k for k in (0.01, 0.05, 0.2, 0.5, 2.0)]
    return ([tau] if np.isfinite(tau) and tau > 0 else []) + grid


DRIFT = Param("c", "drift c", "y/x", fixed=True, value=0.0)


def _exp(t, yinf, A, tau, c):
    return yinf + A * np.exp(-t / tau) + c * t


def _g_exp(t, y):
    yinf, y0 = _base(y)
    A = y0 - yinf
    return [[yinf, A, tau, 0.0] for tau in _taus(t, y, yinf, A)]


def _kww(t, yinf, A, tau, beta, c):
    return yinf + A * np.exp(-(np.clip(t, 0, None) / tau) ** beta) + c * t


def _g_kww(t, y):
    return [[a, b, tau, beta, 0.0] for a, b, tau, _c in _g_exp(t, y) for beta in (0.5, 0.8)]


def _exp2(t, yinf, A1, tau1, A2, tau2, c):
    return yinf + A1 * np.exp(-t / tau1) + A2 * np.exp(-t / tau2) + c * t


def _g_exp2(t, y):
    yinf, y0 = _base(y)
    A = y0 - yinf
    out = []
    for tau in _taus(t, y, yinf, A)[:3]:
        out.append([yinf, A / 2, tau / 5, A / 2, tau * 2, 0.0])
        out.append([yinf, 0.7 * A, tau / 10, 0.3 * A, tau, 0.0])
    return out


def _power(t, yinf, A, alpha, c):
    return yinf + A * np.clip(t, 1e-300, None) ** (-alpha) + c * t


def _g_power(t, y):
    yinf, _ = _base(y)
    t1, y1 = float(t[0]), float(y[0])
    out = []
    for alpha in (0.2, 0.5, 1.0):
        out.append([yinf, (y1 - yinf) * t1 ** alpha, alpha, 0.0])
        out.append([yinf - 0.5 * (y1 - yinf), 1.5 * (y1 - yinf) * t1 ** alpha, alpha, 0.0])
    return out


def _power_t0(t, yinf, A, t0, alpha, c):
    return yinf + A * (1 + t / t0) ** (-alpha) + c * t


def _g_power_t0(t, y):
    yinf, y0 = _base(y)
    span = float(np.nanmax(t) - np.nanmin(t)) or 1.0
    return [[yinf, y0 - yinf, span * k, alpha, 0.0] for k in (0.01, 0.1) for alpha in (0.3, 1.0)]


def _log(t, y0, S, t0, c):
    return y0 - S * np.log(1 + np.clip(t, 0, None) / t0) + c * t


def _g_log(t, y):
    yl, yf = _base(y)
    span = float(np.nanmax(t) - np.nanmin(t)) or 1.0
    out = []
    for k in (0.001, 0.01, 0.1):
        t0 = span * k
        S = (yf - yl) / np.log(1 + span / t0)
        out.append([yf, S, t0, 0.0])
    return out


def _stretch_mean(p):
    return p["tau"] / p["beta"] * _gamma(1.0 / p["beta"])


MODELS = {m.key: m for m in [
    Model("exp", "Exponential", "y∞ + A·exp(−t/τ) + c·t",
          [Param("y_inf", "y∞", "y"), Param("A", "A", "y"), Param("tau", "τ", "x", lo=0), DRIFT],
          _exp, _g_exp, derived=[("rate", "1/τ", "1/x", lambda p: 1.0 / p["tau"])]),
    Model("kww", "Stretched exponential (KWW)", "y∞ + A·exp(−(t/τ)^β) + c·t",
          [Param("y_inf", "y∞", "y"), Param("A", "A", "y"), Param("tau", "τ", "x", lo=0),
           Param("beta", "β", "", lo=0.05, hi=3.0), DRIFT],
          _kww, _g_kww, derived=[("tau_mean", "⟨τ⟩ = τ/β·Γ(1/β)", "x", _stretch_mean)]),
    Model("exp2", "Double exponential", "y∞ + A₁·exp(−t/τ₁) + A₂·exp(−t/τ₂) + c·t",
          [Param("y_inf", "y∞", "y"), Param("A1", "A₁", "y"), Param("tau1", "τ₁", "x", lo=0),
           Param("A2", "A₂", "y"), Param("tau2", "τ₂", "x", lo=0), DRIFT],
          _exp2, _g_exp2, derived=[("frac1", "A₁/(A₁+A₂)", "", lambda p: p["A1"] / (p["A1"] + p["A2"]))]),
    Model("power", "Power law", "y∞ + A·t^(−α) + c·t",
          [Param("y_inf", "y∞", "y"), Param("A", "A", "y"), Param("alpha", "α", "", lo=-5, hi=10), DRIFT],
          _power, _g_power, xpos=True),
    Model("power_t0", "Power law with onset t₀", "y∞ + A·(1 + t/t₀)^(−α) + c·t",
          [Param("y_inf", "y∞", "y"), Param("A", "A", "y"), Param("t0", "t₀", "x", lo=0),
           Param("alpha", "α", "", lo=-5, hi=10), DRIFT],
          _power_t0, _g_power_t0),
    Model("log", "Logarithmic (magnetic viscosity)", "y₀ − S·ln(1 + t/t₀) + c·t",
          [Param("y0", "y₀", "y"), Param("S", "S", "y"), Param("t0", "t₀", "x", lo=0), DRIFT],
          _log, _g_log, derived=[("S_rel", "S/y₀", "", lambda p: p["S"] / p["y0"])]),
]}
DEFAULT = "exp"
