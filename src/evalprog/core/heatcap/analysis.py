"""Heat-capacity analysis (pure numpy / scipy, no GUI).

Conventions
-----------
* Temperatures in K, magnetic fields in T, heat capacities in J/K unless a function says "molar"
  (then J/(mol K) per mole of formula units; ``n_atoms`` = atoms per formula unit).
* ``gamma`` in J/(mol K²), ``beta`` in J/(mol K⁴); the GUI shows them in mJ.
* Functions return plain dicts / arrays; a failed fit gives ``{"ok": False, "msg": ...}``.

Contents
--------
:func:`norm_factor`          J/K -> J/(mol K), J/(g K), J/(mol-atom K)
:func:`reference_curve`      addenda / non-magnetic reference interpolated onto the measured T
:func:`fit_low_T`            C/T = γ + βT² (+ δT⁴, + A/T³): Sommerfeld γ, Debye β, θ_D, N(E_F)
:func:`debye_C`, :func:`einstein_C`, :func:`fit_background`   phonon background
:func:`entropy`, :func:`magnetic_entropy`                      S = ∫ C/T dT
:func:`schottky`, :func:`fit_schottky`                         two-level Schottky anomaly
:func:`detect_transitions`, :func:`jump_analysis`              T_c / T_N from peaks and steps
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, signal
from scipy.interpolate import PchipInterpolator

R_GAS = 8.314462618          # J / (mol K)
K_B = 1.380649e-23           # J / K
N_A = 6.02214076e23          # 1 / mol
E_CHARGE = 1.602176634e-19   # J / eV

NORM_MODES = ["J/K", "J/(mol K)", "J/(g K)", "J/(mol-atom K)"]


# ------------------------------------------------------------------ normalisation
def norm_factor(mode: str, mass_mg: float = 0.0, molar_mass: float = 0.0, atoms: float = 1.0) -> tuple[float, str]:
    """Factor that turns J/K of the sample into the requested unit, and the unit text.

    ``mass_mg`` sample mass, ``molar_mass`` in g/mol per formula unit, ``atoms`` atoms per f.u.
    Raises ``ValueError`` when the needed quantity is missing."""
    if mode == "J/K":
        return 1.0, "J/K"
    if mass_mg <= 0:
        raise ValueError("Enter the sample mass.")
    m_g = mass_mg * 1e-3
    if mode == "J/(g K)":
        return 1.0 / m_g, "J/(g K)"
    if molar_mass <= 0:
        raise ValueError("Enter the molar mass (g/mol per formula unit).")
    n_mol = m_g / molar_mass
    if mode == "J/(mol K)":
        return 1.0 / n_mol, "J/(mol K)"
    if mode == "J/(mol-atom K)":
        return 1.0 / (n_mol * max(atoms, 1e-9)), "J/(mol-atom K)"
    raise ValueError(f"Unknown normalisation {mode!r}")


# ------------------------------------------------------------------ addenda / reference
def _clean_xy(T, C):
    T, C = np.asarray(T, float), np.asarray(C, float)
    ok = np.isfinite(T) & np.isfinite(C)
    T, C = T[ok], C[ok]
    if T.size < 3:
        raise ValueError("Reference curve has fewer than 3 points.")
    order = np.argsort(T, kind="stable")
    T, C = T[order], C[order]
    # duplicate temperatures (several points per setpoint): average
    uT, inv = np.unique(T, return_inverse=True)
    uC = np.bincount(inv, weights=C) / np.bincount(inv)
    return uT, uC


def reference_curve(T_ref, C_ref, T, scale: float = 1.0) -> np.ndarray:
    """``scale × C_ref(T)``, monotone (PCHIP) interpolation; NaN outside the range of the reference."""
    uT, uC = _clean_xy(T_ref, C_ref)
    f = PchipInterpolator(uT, uC, extrapolate=False)
    return scale * f(np.asarray(T, float))


def nearest_field_group(B_T: np.ndarray, B_wanted: float, tol_T: float = 0.01) -> np.ndarray:
    """Boolean mask of the points of a multi-field file whose field is closest to ``B_wanted``
    (all points if the file has one field only)."""
    B = np.asarray(B_T, float)
    vals = np.unique(np.round(B, 3))
    if vals.size <= 1:
        return np.ones(B.shape, bool)
    best = vals[np.argmin(np.abs(vals - B_wanted))]
    return np.abs(B - best) <= max(tol_T, 0.02 * abs(best))


# ------------------------------------------------------------------ low-T fit
def fit_low_T(T, C, Tmax: float, Tmin: float = 0.0, err=None, n_atoms: float = 1.0, molar: bool = True,
              quartic: bool = False, nuclear: bool = False) -> dict:
    """Fit C/T = γ + β T² (+ δ T⁴) (+ A/T³) on ``Tmin ≤ T ≤ Tmax``.

    ``C`` must be molar (J/(mol K), per f.u.) for θ_D and N(E_F) to be meaningful (``molar``).
    ``err``: error of C (same units), used as weights when given. Returns γ, β, (δ, A) with errors,
    Debye temperature θ_D = (12π⁴ n R / 5β)^(1/3) with n = ``n_atoms``, the density of states
    N(E_F) = 3γ / (π² k_B²) in states/(eV f.u.), and the points used."""
    T, C = np.asarray(T, float), np.asarray(C, float)
    m = np.isfinite(T) & np.isfinite(C) & (T > 0) & (T >= Tmin) & (T <= Tmax)
    n_par = 2 + int(quartic) + int(nuclear)
    if m.sum() < n_par + 1:
        return {"ok": False, "msg": f"Only {int(m.sum())} points in {Tmin:g}–{Tmax:g} K "
                                    f"(need ≥ {n_par + 1} for this model)."}
    t, y = T[m], C[m] / T[m]
    cols = [np.ones_like(t), t ** 2]
    names = ["gamma", "beta"]
    if quartic:
        cols.append(t ** 4)
        names.append("delta")
    if nuclear:
        cols.append(t ** -3.0)
        names.append("A_nuc")
    X = np.column_stack(cols)
    if err is not None:
        e = np.asarray(err, float)[m] / t
        w = np.where(np.isfinite(e) & (e > 0), 1.0 / e, 0.0)
        if np.count_nonzero(w) < n_par + 1:
            w = np.ones_like(t)
    else:
        w = np.ones_like(t)
    Xw, yw = X * w[:, None], y * w
    try:
        p, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        res = yw - Xw @ p
        dof = max(len(t) - n_par, 1)
        chi2_red = float(res @ res) / dof
        cov = np.linalg.inv(Xw.T @ Xw) * chi2_red
        perr = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError as exc:
        return {"ok": False, "msg": f"Fit failed: {exc}"}
    out = {"ok": True, "n": int(len(t)), "T_range": (float(t.min()), float(t.max())), "chi2_red": chi2_red,
           "names": names, "weighted": err is not None, "T": t, "y": y, "molar": molar}
    for k, (v, e) in enumerate(zip(p, perr)):
        out[names[k]] = float(v)
        out[names[k] + "_err"] = float(e)
    g, b = out["gamma"], out["beta"]
    if molar:
        out["N_EF"] = 3 * g * E_CHARGE / (np.pi ** 2 * N_A * K_B ** 2)          # states / (eV f.u.)
        out["N_EF_err"] = 3 * out["gamma_err"] * E_CHARGE / (np.pi ** 2 * N_A * K_B ** 2)
        if b > 0:
            th = (12 * np.pi ** 4 * n_atoms * R_GAS / (5 * b)) ** (1 / 3)
            out["theta_D"] = float(th)
            out["theta_D_err"] = float(th / 3 * out["beta_err"] / b)
        else:
            out["theta_D"], out["theta_D_err"] = float("nan"), float("nan")
    out["fit_func"] = lambda tt, _p=p, _q=quartic, _n=nuclear: _eval_low(np.asarray(tt, float), _p, _q, _n)
    return out


def _eval_low(t, p, quartic, nuclear):
    """C(T) of the low-T model (the fit is done on C/T)."""
    f = p[0] + p[1] * t ** 2
    k = 2
    if quartic:
        f = f + p[k] * t ** 4
        k += 1
    if nuclear:
        f = f + p[k] * t ** -3.0
    return f * t


# ------------------------------------------------------------------ phonon models
_GL_X, _GL_W = np.polynomial.legendre.leggauss(128)
_Y_CAP = 40.0


def _debye_integral(y):
    """∫₀^y x⁴ eˣ/(eˣ−1)² dx (saturates at 4π⁴/15 for y ≳ 40)."""
    y = np.minimum(np.atleast_1d(np.asarray(y, float)), _Y_CAP)
    x = 0.5 * y[:, None] * (_GL_X[None, :] + 1.0)
    w = 0.5 * y[:, None] * _GL_W[None, :]
    f = x ** 4 * np.exp(-x) / (-np.expm1(-x)) ** 2
    return (w * f).sum(axis=1)


def debye_C(T, theta_D: float, n_atoms: float = 1.0) -> np.ndarray:
    """Debye lattice heat capacity per mole of f.u. with ``n_atoms`` atoms: 9 n R (T/θ)³ ∫…"""
    T = np.maximum(np.atleast_1d(np.asarray(T, float)), 1e-9)
    y = theta_D / T
    return 9.0 * n_atoms * R_GAS * (T / theta_D) ** 3 * _debye_integral(y)


def einstein_C(T, theta_E: float, n_atoms: float = 1.0) -> np.ndarray:
    """Einstein heat capacity 3 n R x² eˣ/(eˣ−1)², x = θ_E/T."""
    T = np.maximum(np.atleast_1d(np.asarray(T, float)), 1e-9)
    x = theta_E / T
    xx = np.minimum(x, 600.0)
    return 3.0 * n_atoms * R_GAS * xx ** 2 * np.exp(-xx) / (-np.expm1(-xx)) ** 2


BACKGROUND_MODELS = ["Debye + γT", "Debye + Einstein + γT", "Odd polynomial γT + βT³ + δT⁵"]


def fit_background(T, C, model: str, windows, err=None, n_atoms: float = 1.0, p0: dict | None = None,
                   rel_floor: float = 0.01) -> dict:
    """Fit the non-magnetic (electronic + lattice) heat capacity on the temperature ``windows``
    (list of (lo, hi) in K; leave the transition out). ``C`` molar, J/(mol K).

    Models (see :data:`BACKGROUND_MODELS`):

    * ``Debye + γT``: γ, θ_D (the Debye part carries the full 3 n R).
    * ``Debye + Einstein + γT``: γ, θ_D, θ_E and the fraction ``f_E`` of the 3 n R in the Einstein mode.
    * ``Odd polynomial``: γ, β, δ.

    The fit minimises (C − model)/σ with σ² = err² + (rel_floor·C)², so that the decades of C(T)
    count about equally. Returns the parameters with errors and ``func(T)`` for the background."""
    T, C = np.asarray(T, float), np.asarray(C, float)
    m = np.isfinite(T) & np.isfinite(C) & (T > 0)
    sel = np.zeros_like(m)
    for lo, hi in windows:
        sel |= (T >= lo) & (T <= hi)
    m &= sel
    n_par = {BACKGROUND_MODELS[0]: 2, BACKGROUND_MODELS[1]: 4, BACKGROUND_MODELS[2]: 3}.get(model)
    if n_par is None:
        return {"ok": False, "msg": f"Unknown model {model!r}"}
    if m.sum() < n_par + 2:
        return {"ok": False, "msg": f"Only {int(m.sum())} points in the fit windows (need ≥ {n_par + 2})."}
    t, c = T[m], C[m]
    e = np.zeros_like(c) if err is None else np.nan_to_num(np.asarray(err, float)[m])
    sig = np.sqrt(e ** 2 + (rel_floor * np.abs(c)) ** 2)
    sig = np.where(sig > 0, sig, 1.0)
    p0 = p0 or {}
    g0 = p0.get("gamma", max(float(np.nanmin(c / t)) * 0.5, 1e-6))
    th0 = p0.get("theta_D", 300.0)

    if model == BACKGROUND_MODELS[0]:
        names = ["gamma", "theta_D"]
        x0 = [g0, th0]
        lo_b, hi_b = [0.0, 20.0], [np.inf, 3000.0]

        def func(tt, p):
            return p[0] * tt + debye_C(tt, p[1], n_atoms)
    elif model == BACKGROUND_MODELS[1]:
        names = ["gamma", "theta_D", "theta_E", "f_E"]
        x0 = [g0, th0, p0.get("theta_E", 1.5 * th0), 0.3]
        lo_b, hi_b = [0.0, 20.0, 20.0, 0.0], [np.inf, 3000.0, 3000.0, 1.0]

        def func(tt, p):
            return p[0] * tt + (1 - p[3]) * debye_C(tt, p[1], n_atoms) + p[3] * einstein_C(tt, p[2], n_atoms)
    else:
        names = ["gamma", "beta", "delta"]
        x0 = [g0, p0.get("beta", 1e-4), 0.0]
        lo_b, hi_b = [0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]

        def func(tt, p):
            return p[0] * tt + p[1] * tt ** 3 + p[2] * tt ** 5

    def resid(p):
        return (func(t, p) - c) / sig

    try:
        sol = optimize.least_squares(resid, x0, bounds=(lo_b, hi_b), x_scale="jac", max_nfev=2000)
    except Exception as exc:  # noqa: BLE001 - report to the GUI
        return {"ok": False, "msg": f"Fit failed: {exc}"}
    dof = max(len(t) - len(names), 1)
    chi2_red = float(sol.fun @ sol.fun) / dof
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * chi2_red
        perr = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        perr = np.full(len(names), np.nan)
    out = {"ok": True, "model": model, "names": names, "n": int(len(t)), "chi2_red": chi2_red,
           "rms_rel": float(np.sqrt(np.mean(((func(t, sol.x) - c) / c) ** 2))), "windows": list(windows),
           "func": lambda tt, _p=sol.x: func(np.asarray(tt, float), _p), "n_atoms": n_atoms}
    for k, nm in enumerate(names):
        out[nm] = float(sol.x[k])
        out[nm + "_err"] = float(perr[k])
    return out


# ------------------------------------------------------------------ entropy
def entropy(T, C, extrapolate: str = "gamma", n_low: int = 6):
    """Entropy S(T) = ∫₀ᵀ C/T' dT' on the measured points (sorted). Returns ``(T, S, S0)``.

    Below the lowest point: ``"gamma"`` = C/T = a + bT² fitted on the lowest ``n_low`` points,
    ``"const"`` = C/T constant, ``"none"`` = start at 0 (S(T_min) = 0). ``S0`` is the entropy of the
    extrapolated part. Same unit as C (per K): J/(mol K) for a molar C."""
    T, C = np.asarray(T, float), np.asarray(C, float)
    ok = np.isfinite(T) & np.isfinite(C) & (T > 0)
    T, C = T[ok], C[ok]
    order = np.argsort(T, kind="stable")
    T, C = T[order], C[order]
    if T.size < 2:
        raise ValueError("Need at least two points for an entropy.")
    f = C / T
    S0 = 0.0
    if extrapolate == "const":
        S0 = float(f[0] * T[0])
    elif extrapolate == "gamma":
        k = min(max(n_low, 3), T.size)
        X = np.column_stack([np.ones(k), T[:k] ** 2])
        (a, b), *_ = np.linalg.lstsq(X, f[:k], rcond=None)
        S0 = float(a * T[0] + b * T[0] ** 3 / 3)
    S = S0 + np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(T))])
    return T, S, S0


def magnetic_entropy(T, C, C_bg, T1: float, T2: float, n_mag: float = 1.0, J: float | None = None) -> dict:
    """ΔS = ∫_{T1}^{T2} (C − C_bg)/T dT (trapezoid on the data, interpolated at the limits).

    ``C_bg`` array (same length as T). If ``J`` is given (spin/total angular momentum of the magnetic
    ion) the result is compared with ``n_mag · R ln(2J+1)``; ``R ln 2`` is always returned too."""
    T, C, B = np.asarray(T, float), np.asarray(C, float), np.asarray(C_bg, float)
    ok = np.isfinite(T) & np.isfinite(C) & np.isfinite(B) & (T > 0)
    T, d = T[ok], (C - B)[ok]
    order = np.argsort(T, kind="stable")
    T, d = T[order], d[order]
    lo, hi = max(T1, T[0]), min(T2, T[-1])
    if hi <= lo:
        return {"ok": False, "msg": "No data between the limits."}
    inner = (T > lo) & (T < hi)
    tt = np.concatenate([[lo], T[inner], [hi]])
    dd = np.concatenate([np.interp([lo], T, d), d[inner], np.interp([hi], T, d)])
    f = dd / tt
    dS = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(tt)))
    out = {"ok": True, "dS": dS, "T_range": (float(lo), float(hi)), "dS_over_Rln2": dS / (R_GAS * np.log(2))}
    if J is not None and J >= 0:
        full = n_mag * R_GAS * np.log(2 * J + 1)
        out["dS_full"] = full
        out["fraction"] = dS / full if full > 0 else float("nan")
    return out


# ------------------------------------------------------------------ Schottky
def schottky(T, delta_K: float, n: float = 1.0, ratio: float = 1.0) -> np.ndarray:
    """Two-level Schottky anomaly, n·R·x²·r e^{−x}/(1 + r e^{−x})², x = Δ/T, r = g₁/g₀ (J/(mol K))."""
    T = np.maximum(np.atleast_1d(np.asarray(T, float)), 1e-9)
    x = np.minimum(delta_K / T, 600.0)
    q = ratio * np.exp(-x)
    return n * R_GAS * x ** 2 * q / (1.0 + q) ** 2


def fit_schottky(T, C_mag, Tlo: float, Thi: float, ratio: float = 1.0, err=None) -> dict:
    """Fit n and the splitting Δ (K) of a two-level Schottky anomaly to the magnetic part of C."""
    T, C = np.asarray(T, float), np.asarray(C_mag, float)
    m = np.isfinite(T) & np.isfinite(C) & (T >= Tlo) & (T <= Thi)
    if m.sum() < 5:
        return {"ok": False, "msg": f"Only {int(m.sum())} points in {Tlo:g}–{Thi:g} K."}
    t, c = T[m], C[m]
    i = int(np.argmax(c))
    if c[i] <= 0:
        return {"ok": False, "msg": "No positive maximum in the magnetic part."}
    d0 = 2.4 * t[i]
    n0 = c[i] / (0.4392 * R_GAS)
    sig = np.ones_like(c) * max(float(np.max(c)) * 0.02, 1e-12)
    if err is not None:
        e = np.asarray(err, float)[m]
        sig = np.sqrt(np.nan_to_num(e) ** 2 + sig ** 2)

    def resid(p):
        return (schottky(t, p[1], p[0], ratio) - c) / sig

    try:
        sol = optimize.least_squares(resid, [n0, d0], bounds=([0.0, 0.0], [np.inf, np.inf]), x_scale="jac")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "msg": f"Fit failed: {exc}"}
    chi2_red = float(sol.fun @ sol.fun) / max(len(t) - 2, 1)
    try:
        perr = np.sqrt(np.abs(np.diag(np.linalg.inv(sol.jac.T @ sol.jac) * chi2_red)))
    except np.linalg.LinAlgError:
        perr = np.full(2, np.nan)
    return {"ok": True, "n": float(sol.x[0]), "n_err": float(perr[0]), "delta": float(sol.x[1]),
            "delta_err": float(perr[1]), "ratio": ratio, "chi2_red": chi2_red,
            "func": lambda tt, _p=sol.x, _r=ratio: schottky(tt, _p[1], _p[0], _r), "N": int(len(t))}


# ------------------------------------------------------------------ transitions
def _grid(T, y, n=None):
    uT, uy = _clean_xy(T, y)
    n = n or int(np.clip(3 * uT.size, 300, 4000))
    Tg = np.linspace(uT[0], uT[-1], n)
    return Tg, np.interp(Tg, uT, uy), uT, uy


def smooth(T, y, window_K: float):
    """Savitzky-Golay smoothing on a uniform temperature grid. Returns ``(Tg, ys, dys)`` (value and
    first derivative on the grid)."""
    Tg, yg, _, _ = _grid(T, y)
    dT = Tg[1] - Tg[0]
    w = int(round(window_K / dT)) | 1            # odd number of grid points
    w = int(np.clip(w, 7, max(7, (len(Tg) // 2) * 2 - 1)))
    ys = signal.savgol_filter(yg, w, 3)
    dys = signal.savgol_filter(yg, w, 3, deriv=1, delta=dT)
    return Tg, ys, dys


def detect_transitions(T, C, window_K: float = 1.0, min_rel: float = 0.03, use_C_over_T: bool = True,
                       Tlo: float | None = None, Thi: float | None = None) -> list:
    """Find peaks (λ-type, first order, antiferromagnetic order) and steps (second-order, superconducting)
    in C/T (or C).

    ``window_K``: smoothing window; ``min_rel``: smallest peak height / step size as a fraction of the
    median of the curve. Returns a list of dicts sorted by temperature with ``kind`` ("peak" / "step"),
    ``T`` (peak position or steepest slope), ``height`` (above the surrounding), ``fwhm`` (peaks),
    ``T_rise`` / ``T_fall`` (steepest slopes below / above a peak), ``jump`` (steps, in the units of the
    chosen quantity)."""
    T, C = np.asarray(T, float), np.asarray(C, float)
    ok = np.isfinite(T) & np.isfinite(C) & (T > 0)
    if Tlo is not None:
        ok &= T >= Tlo
    if Thi is not None:
        ok &= T <= Thi
    T, C = T[ok], C[ok]
    if T.size < 12:
        return []
    y = C / T if use_C_over_T else C
    Tg, ys, dys = smooth(T, y, window_K)
    dT = Tg[1] - Tg[0]
    scale = float(np.median(np.abs(ys))) or 1.0
    prom = min_rel * scale
    found = []
    pk, props = signal.find_peaks(ys, prominence=prom)
    widths = signal.peak_widths(ys, pk, rel_height=0.5, prominence_data=(props["prominences"], props["left_bases"],
                                                                         props["right_bases"]))
    for k, i in enumerate(pk):
        fw = float(widths[0][k] * dT)
        lo = max(int(i - widths[0][k] - 1), 0)
        hi = min(int(i + widths[0][k] + 2), len(Tg))
        seg = slice(lo, i + 1)
        seg2 = slice(i, hi)
        j1 = lo + int(np.argmax(dys[seg])) if i > lo else i
        j2 = i + int(np.argmin(dys[seg2])) if hi > i else i
        found.append({"kind": "peak", "T": float(Tg[i]), "value": float(ys[i]), "height": float(props["prominences"][k]),
                      "fwhm": fw, "T_rise": float(Tg[j1]), "T_fall": float(Tg[j2]),
                      "T_left_half": float(Tg[0] + widths[2][k] * dT), "T_right_half": float(Tg[0] + widths[3][k] * dT)})
    # steps: strongest falling slopes, away from peaks
    thr = prom / (2 * window_K)
    sp, sprops = signal.find_peaks(-dys, prominence=thr)
    for k, i in enumerate(sp):
        t0 = Tg[i]
        if any(abs(t0 - p["T"]) <= max(2 * p["fwhm"], 2 * window_K) for p in found if p["kind"] == "peak"):
            continue
        w = max(2 * window_K, 3 * dT)
        a = (Tg >= t0 - 3 * w) & (Tg <= t0 - w)
        b = (Tg >= t0 + w) & (Tg <= t0 + 3 * w)
        if a.sum() < 3 or b.sum() < 3:
            continue
        jump = float(np.mean(ys[a]) - np.mean(ys[b]))
        if abs(jump) < prom:
            continue
        found.append({"kind": "step", "T": float(t0), "value": float(ys[i]), "height": abs(jump), "fwhm": float("nan"),
                      "jump": jump, "T_rise": float("nan"), "T_fall": float("nan")})
    found.sort(key=lambda d: d["T"])
    return found


def jump_analysis(T, C, T_guess: float, flank_K: float = 2.0, gap_K: float = 0.3, use_C_over_T: bool = True) -> dict:
    """Equal-entropy construction of a second-order transition (superconducting T_c).

    Straight lines are fitted to C/T (or C) in ``[T_guess − gap − flank, T_guess − gap]`` (low side) and
    ``[T_guess + gap, T_guess + gap + flank]`` (high side). T_c is the temperature at which an ideal
    step between the two lines has the same area (entropy) as the data in ``[T_guess − gap, T_guess + gap]``.
    Returns T_c, the jump ``Δ = low(T_c) − high(T_c)`` in the units of the quantity (``dC_over_T`` in
    J/(mol K²) for C/T), ``dC = Δ·T_c`` (J/(mol K)) and the lines."""
    T, C = np.asarray(T, float), np.asarray(C, float)
    ok = np.isfinite(T) & np.isfinite(C) & (T > 0)
    T, C = T[ok], C[ok]
    order = np.argsort(T, kind="stable")
    T, C = T[order], C[order]
    y = C / T if use_C_over_T else C
    lowm = (T >= T_guess - gap_K - flank_K) & (T <= T_guess - gap_K)
    highm = (T >= T_guess + gap_K) & (T <= T_guess + gap_K + flank_K)
    if lowm.sum() < 3 or highm.sum() < 3:
        return {"ok": False, "msg": f"Need ≥ 3 points on each side ({int(lowm.sum())} / {int(highm.sum())}); "
                                    "widen the flank window."}
    b1, a1 = np.polyfit(T[lowm], y[lowm], 1)
    b2, a2 = np.polyfit(T[highm], y[highm], 1)
    Tl, Th = T_guess - gap_K, T_guess + gap_K
    inner = (T > Tl) & (T < Th)
    tt = np.concatenate([[Tl], T[inner], [Th]])
    yy = np.concatenate([np.interp([Tl], T, y), y[inner], np.interp([Th], T, y)])
    I_data = float(np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt)))

    def AL(t):
        return a1 * t + b1 * t * t / 2

    def AH(t):
        return a2 * t + b2 * t * t / 2

    def g(tc):
        return I_data - (AL(tc) - AL(Tl) + AH(Th) - AH(tc))

    try:
        Tc = optimize.brentq(g, Tl, Th) if g(Tl) * g(Th) < 0 else float("nan")
    except ValueError:
        Tc = float("nan")
    if not np.isfinite(Tc):
        grid = np.linspace(Tl, Th, 400)
        Tc = float(grid[np.argmin(np.abs([g(x) for x in grid]))])
        note = "no sign change of the area balance – T_c from the smallest imbalance"
    else:
        note = ""
    low_at, high_at = a1 + b1 * Tc, a2 + b2 * Tc
    jump = low_at - high_at
    out = {"ok": True, "Tc": float(Tc), "jump": float(jump), "low_line": (float(a1), float(b1)),
           "high_line": (float(a2), float(b2)), "use_C_over_T": use_C_over_T, "note": note,
           "T_window": (float(Tl), float(Th))}
    if use_C_over_T:
        out["dC_over_T"] = float(jump)
        out["dC"] = float(jump * Tc)
    else:
        out["dC"] = float(jump)
    return out
