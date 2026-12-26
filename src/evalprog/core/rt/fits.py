"""Model fits of R(T) / rho(T) over a selectable temperature range.

GUI independent. Every fit works on (T, y) where y is whatever quantity is shown
(R, rho, R_sheet, normalised); the parameter called ``rho0`` is then the residual
value of that quantity. Linear models (power law with fixed exponent, polynomial,
T^2 + T^5, ln T) are solved exactly by least squares, the others with
``scipy.optimize.curve_fit`` started from a grid / linearised estimate.

Errors are 1 sigma from the covariance matrix scaled with the residuals (unweighted
fit, like ``curve_fit(absolute_sigma=False)``); ``chi2_red`` = RSS / (N - p) in
units of y^2, ``r2`` = 1 - RSS / TSS.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

KB_MEV = 8.617333262e-2   # Boltzmann constant in meV/K

# key -> (display name, short label, formula)
MODELS = {
    "T1": ("Linear: ρ0 + A·T", "T", "ρ0 + A·T"),
    "T2": ("Fermi liquid: ρ0 + A·T²", "T²", "ρ0 + A·T²"),
    "T3": ("ρ0 + A·T³", "T³", "ρ0 + A·T³"),
    "T5": ("Phonon (low T): ρ0 + A·T⁵", "T⁵", "ρ0 + A·T⁵"),
    "power_fixed": ("Power law ρ0 + A·Tⁿ (n fixed)", "Tⁿ", "ρ0 + A·Tⁿ"),
    "power_free": ("Power law ρ0 + A·Tⁿ (n free)", "Tⁿ (n free)", "ρ0 + A·Tⁿ"),
    "poly": ("Polynomial Σ c_k·T^k (order k)", "poly", "Σ c_k·T^k"),
    "fl_phonon": ("FL + phonon: ρ0 + A·T² + B·T⁵", "T²+T⁵", "ρ0 + A·T² + B·T⁵"),
    "bg": ("Bloch–Grüneisen: ρ0 + ρ_BG(T; Θ_D)", "BG",
           "ρ0 + A·(T/Θ_D)ⁿ·∫₀^(Θ_D/T) xⁿ/((eˣ−1)(1−e⁻ˣ)) dx"),
    "arrhenius": ("Arrhenius: ρ0·exp(E_a / k_B T)", "Arrhenius", "ρ0·exp(E_a/(k_B·T))"),
    "vrh3d": ("Mott VRH 3D: ρ0·exp((T0/T)^1/4)", "VRH 3D", "ρ0·exp((T0/T)^(1/4))"),
    "vrh2d": ("Mott VRH 2D: ρ0·exp((T0/T)^1/3)", "VRH 2D", "ρ0·exp((T0/T)^(1/3))"),
    "es": ("Efros–Shklovskii: ρ0·exp((T0/T)^1/2)", "ES-VRH", "ρ0·exp((T0/T)^(1/2))"),
    "logT": ("Kondo / weak localisation: ρ0 − c·ln T", "ln T", "ρ0 − c·ln(T/1 K)"),
}
# models that take the exponent n (value, label) or the polynomial order
EXPONENT_MODELS = {"power_fixed": 2.0, "bg": 5.0}
ORDER_MODELS = {"poly"}
_FIXED_N = {"T1": 1, "T2": 2, "T3": 3, "T5": 5}
_VRH_P = {"vrh3d": 0.25, "vrh2d": 1 / 3, "es": 0.5}


@dataclass
class FitResult:
    model: str
    model_name: str
    formula: str
    t_min: float
    t_max: float
    n_points: int
    names: list
    values: list
    errors: list
    units: list
    r2: float
    chi2_red: float
    rms: float
    y_unit: str = ""
    n: float | None = None            # fixed exponent (power law, BG) or polynomial order
    data_t_min: float = float("nan")  # full T range of the fitted curve (for extrapolation)
    data_t_max: float = float("nan")
    meta: dict = field(default_factory=dict)   # label, curve, branch, quantity, sample …

    @property
    def label(self) -> str:
        return self.meta.get("label") or f"{MODELS[self.model][1]} {self.t_min:g}–{self.t_max:g} K"

    def evaluate(self, T) -> np.ndarray:
        T = np.asarray(T, float)
        with np.errstate(all="ignore"):
            y = _spec(self.model, self.n).func(T, *self.values)
        y = np.asarray(y, float)
        y[~np.isfinite(y)] = np.nan
        return y

    def param(self, name, default=None):
        return self.values[self.names.index(name)] if name in self.names else default

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.label
        return d


# ------------------------------------------------------------------ models
@dataclass
class _Spec:
    names: list
    units: list                       # '{u}' = unit of y
    func: Callable
    basis: Callable | None = None     # linear model: T -> design matrix (N x p)
    p0: Callable | None = None        # nonlinear: (T, y) -> start values
    bounds: tuple = (-np.inf, np.inf)


def _yunit(u, k):
    if k == 0:
        return "{u}"
    return "{u}/K" if k == 1 else f"{{u}}/K^{k:g}"


@lru_cache(maxsize=8)
def _bg_table(n: float):
    z = np.linspace(0.0, 400.0, 40001)
    f = np.zeros_like(z)
    x = z[1:]
    ex = np.exp(-x)
    f[1:] = x ** n * ex / (1.0 - ex) ** 2          # = x^n / ((e^x - 1)(1 - e^-x))
    return z, cumulative_trapezoid(f, z, initial=0.0)


def bg_integral(z, n=5.0):
    """J_n(z) = ∫_0^z x^n / ((e^x − 1)(1 − e^−x)) dx (tabulated, n ≥ 2)."""
    zt, J = _bg_table(float(n))
    return np.interp(np.asarray(z, float), zt, J)


def _exp(a):
    return np.exp(np.clip(a, -700, 700))


def _grid_linear(T, y, basis_of, grid):
    """Start value for a model linear in all but one parameter: scan the nonlinear one."""
    best = None
    for g in grid:
        X = basis_of(T, g)
        if not np.all(np.isfinite(X)):
            continue
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((y - X @ coef) ** 2))
        if best is None or rss < best[0]:
            best = (rss, coef, g)
    if best is None:
        raise ValueError("no start values found")
    return best[1], best[2]


def _spec(model: str, n: float | None = None) -> _Spec:
    if model in _FIXED_N or model == "power_fixed":
        k = _FIXED_N.get(model, n if n is not None else 2.0)
        return _Spec(["rho0", "A"], ["{u}", _yunit(None, k)],
                     lambda T, r0, A: r0 + A * T ** k,
                     basis=lambda T: np.column_stack([np.ones_like(T), T ** k]))
    if model == "poly":
        order = int(n if n is not None else 2)
        return _Spec([f"c{i}" for i in range(order + 1)], [_yunit(None, i) for i in range(order + 1)],
                     lambda T, *c: sum(ci * T ** i for i, ci in enumerate(c)),
                     basis=lambda T: np.column_stack([T ** i for i in range(order + 1)]))
    if model == "fl_phonon":
        return _Spec(["rho0", "A", "B"], ["{u}", "{u}/K^2", "{u}/K^5"],
                     lambda T, r0, A, B: r0 + A * T ** 2 + B * T ** 5,
                     basis=lambda T: np.column_stack([np.ones_like(T), T ** 2, T ** 5]))
    if model == "logT":
        return _Spec(["rho0", "c"], ["{u}", "{u}"], lambda T, r0, c: r0 - c * np.log(T),
                     basis=lambda T: np.column_stack([np.ones_like(T), -np.log(T)]))
    if model == "power_free":
        def p0(T, y):
            (r0, A), k = _grid_linear(T, y, lambda t, g: np.column_stack([np.ones_like(t), t ** g]),
                                      np.linspace(0.5, 6.0, 45))
            return [r0, A, k]
        return _Spec(["rho0", "A", "n"], ["{u}", "{u}/K^n", ""],
                     lambda T, r0, A, k: r0 + A * T ** k, p0=p0,
                     bounds=([-np.inf, -np.inf, 0.05], [np.inf, np.inf, 15.0]))
    if model == "bg":
        k = float(n if n is not None else 5.0)

        def f(T, r0, A, th):
            return r0 + A * (T / th) ** k * bg_integral(th / T, k)

        def p0(T, y):
            (r0, A), th = _grid_linear(
                T, y, lambda t, g: np.column_stack([np.ones_like(t), (t / g) ** k * bg_integral(g / t, k)]),
                np.geomspace(20, 1500, 40))
            return [r0, A, th]
        return _Spec(["rho0", "A", "Theta_D"], ["{u}", "{u}", "K"], f, p0=p0,
                     bounds=([-np.inf, -np.inf, 1.0], [np.inf, np.inf, 1e5]))
    if model == "arrhenius":
        def p0(T, y):
            m = y > 0
            if m.sum() < 2:
                return [float(np.nanmean(y)) or 1.0, 1.0]
            b, a = np.polyfit(1 / T[m], np.log(y[m]), 1)
            return [float(np.exp(a)), float(b * KB_MEV)]
        return _Spec(["rho0", "Ea"], ["{u}", "meV"], lambda T, r0, Ea: r0 * _exp(Ea / (KB_MEV * T)),
                     p0=p0, bounds=([0, -np.inf], [np.inf, np.inf]))
    if model in _VRH_P:
        p = _VRH_P[model]

        def p0(T, y):
            m = y > 0
            if m.sum() < 2:
                return [float(np.nanmean(y)) or 1.0, 100.0]
            b, a = np.polyfit(T[m] ** -p, np.log(y[m]), 1)
            return [float(np.exp(a)), float(b ** (1 / p)) if b > 0 else 1.0]
        return _Spec(["rho0", "T0"], ["{u}", "K"], lambda T, r0, T0: r0 * _exp((T0 / T) ** p), p0=p0,
                     bounds=([0, 1e-9], [np.inf, np.inf]))
    raise ValueError(f"unknown model {model!r}")


def _linear(X, y):
    s = np.sqrt((X ** 2).sum(axis=0))
    s[s == 0] = 1.0
    Q, R = np.linalg.qr(X / s)
    coef = np.linalg.solve(R, Q.T @ y)
    Rinv = np.linalg.inv(R)
    p = coef / s
    resid = y - X @ p
    dof = max(len(y) - X.shape[1], 1)
    cov = (resid @ resid / dof) * (Rinv @ Rinv.T) / np.outer(s, s)
    return p, cov


# ------------------------------------------------------------------ fitting
def fit_rt(T, y, model: str, t_min: float | None = None, t_max: float | None = None,
           n: float | None = None, y_unit: str = "") -> FitResult:
    """Fit ``model`` to the points with t_min <= T <= t_max (None: no limit)."""
    T = np.asarray(T, float)
    y = np.asarray(y, float)
    ok = np.isfinite(T) & np.isfinite(y) & (T > 0)
    if not ok.any():
        raise ValueError("no valid data")
    data_lo, data_hi = float(T[ok].min()), float(T[ok].max())
    lo = data_lo if t_min is None or t_min <= 0 else float(t_min)
    hi = data_hi if t_max is None or t_max <= 0 else float(t_max)
    if hi <= lo:
        raise ValueError(f"empty fit range {lo:g}–{hi:g} K")
    m = ok & (T >= lo) & (T <= hi)
    Tf, yf = T[m], y[m]
    o = np.argsort(Tf)
    Tf, yf = Tf[o], yf[o]
    if model in ORDER_MODELS:
        n = int(n if n is not None else 2)
    elif model in EXPONENT_MODELS:
        n = float(n if n is not None else EXPONENT_MODELS[model])
        if model == "bg" and n < 2:
            raise ValueError("Bloch–Grüneisen needs n ≥ 2 (n = 5: electron–phonon, 3: s–d scattering)")
    else:
        n = None
    sp = _spec(model, n)
    npar = len(sp.names)
    if Tf.size < npar + 2:
        raise ValueError(f"only {Tf.size} points in {lo:g}–{hi:g} K for {npar} parameters")
    with np.errstate(all="ignore"):
        if sp.basis is not None:
            p, cov = _linear(sp.basis(Tf), yf)
        else:
            # fitted with y scaled to about 1: the stop criteria of the solver are absolute, for
            # small numbers (Ω cm, µΩ) it would end at the start values
            s = float(np.max(np.abs(yf))) or 1.0
            k = np.array([s if u.startswith("{u}") else 1.0 for u in sp.units])
            p0 = sp.p0(Tf, yf / s)
            lb, ub = sp.bounds
            if np.ndim(lb):
                p0 = list(np.clip(p0, np.asarray(lb) + 1e-12, np.asarray(ub) - 1e-12))
            p, cov = curve_fit(sp.func, Tf, yf / s, p0=p0, bounds=sp.bounds, method="trf",
                               x_scale="jac", maxfev=1000)
            p, cov = p * k, cov * np.outer(k, k)
        fit = sp.func(Tf, *p)
    resid = yf - fit
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((yf - yf.mean()) ** 2))
    err = np.sqrt(np.clip(np.diag(np.atleast_2d(cov)), 0, None)) if np.all(np.isfinite(cov)) \
        else np.full(npar, np.nan)
    units = [u.replace("{u}", y_unit) if y_unit else u.replace("{u}/", "1/").replace("{u}", "")
             for u in sp.units]
    return FitResult(model=model, model_name=MODELS[model][0], formula=MODELS[model][2],
                     t_min=lo, t_max=hi, n_points=int(Tf.size), names=list(sp.names),
                     values=[float(v) for v in p], errors=[float(e) for e in err], units=units,
                     r2=1 - rss / tss if tss > 0 else float("nan"),
                     chi2_red=rss / max(Tf.size - npar, 1), rms=float(np.sqrt(rss / Tf.size)),
                     y_unit=y_unit, n=n, data_t_min=data_lo, data_t_max=data_hi)


def local_exponent(T, y, rho0: float, window: int = 11, n_grid: int = 200):
    """n(T) = d ln(y − rho0) / d ln T on a log-T grid (binned, Savitzky–Golay derivative).

    Returns (T_grid, n). A plateau at n = 2 means rho0 + A·T² etc."""
    T = np.asarray(T, float)
    z = np.asarray(y, float) - rho0
    m = np.isfinite(T) & np.isfinite(z) & (T > 0) & (z > 0)
    if m.sum() < 5:
        raise ValueError("fewer than 5 points with y − ρ0 > 0")
    x, lz = np.log(T[m]), np.log(z[m])
    n_grid = int(min(n_grid, m.sum()))
    edges = np.linspace(x.min(), x.max(), n_grid + 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    cnt, _ = np.histogram(x, edges)
    sm, _ = np.histogram(x, edges, weights=lz)
    v = cnt > 0
    zg = np.interp(cen, cen[v], sm[v] / cnt[v])
    w = int(window) | 1
    w = max(5, min(w, n_grid - (1 - n_grid % 2)))
    if w > n_grid:
        raise ValueError("too few points for the smoothing window")
    d = savgol_filter(zg, w, 2, deriv=1, delta=cen[1] - cen[0])
    return np.exp(cen), d


# ------------------------------------------------------------------ export
CSV_COLUMNS = ["fit", "sample", "curve", "branch", "quantity", "model", "formula", "n / order",
               "T_min (K)", "T_max (K)", "N", "parameter", "value", "error (1 sigma)", "unit",
               "R2", "chi2_red", "rms"]


def fits_to_rows(fits) -> list:
    rows = []
    for f in fits:
        for name, v, e, u in zip(f.names, f.values, f.errors, f.units):
            rows.append([f.label, f.meta.get("sample", ""), f.meta.get("curve", ""),
                         f.meta.get("branch", ""), f.meta.get("quantity", ""), f.model_name, f.formula,
                         "" if f.n is None else f.n, f.t_min, f.t_max, f.n_points, name, v, e, u,
                         f.r2, f.chi2_red, f.rms])
    return rows


def write_fits_csv(path, fits):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        w.writerows(fits_to_rows(fits))


def write_fits_json(path, fits):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([f.to_dict() for f in fits], fh, indent=2, ensure_ascii=False, default=float)


def fit_grid(fits, n=500) -> np.ndarray:
    lo = min(f.data_t_min for f in fits)
    hi = max(f.data_t_max for f in fits)
    return np.linspace(lo, hi, n)


def write_fit_curves(path, fits, n=500):
    """Tab separated: T and every fit on a common grid over the data range
    (NaN outside the fitted curve's data range), plus a 0/1 column 'in fit range'."""
    T = fit_grid(fits, n)
    cols, heads = [T], ["T (K)"]
    for f in fits:
        y = f.evaluate(T)
        y[(T < f.data_t_min) | (T > f.data_t_max)] = np.nan
        cols += [y, ((T >= f.t_min) & (T <= f.t_max)).astype(float)]
        heads += [f"{f.label} ({f.y_unit})", f"{f.label} in range"]
    with open(path, "w", encoding="utf-8") as fh:
        for f in fits:
            ps = ", ".join(f"{k} = {v:.6g} ± {e:.2g} {u}".rstrip() for k, v, e, u in
                           zip(f.names, f.values, f.errors, f.units))
            fh.write(f"# {f.label}: {f.formula}; {f.t_min:g}–{f.t_max:g} K; {ps}; R2 = {f.r2:.6f}\n")
        fh.write("\t".join(heads) + "\n")
        np.savetxt(fh, np.column_stack(cols), fmt="%.8g", delimiter="\t")


# ------------------------------------------------------------------ interpolation / fit series
MAX_INTERP_POINTS = 50000
MAX_WINDOWS = 1000
INTERP_METHODS = {"linear": "linear", "pchip": "PCHIP (monotone cubic)", "cubic": "cubic spline",
                  "smooth": "smoothed spline"}


def interpolate(T, y, step: float, method: str = "pchip", t_min: float | None = None,
                t_max: float | None = None):
    """Resample (T, y) on a regular grid with spacing ``step`` (K).

    Duplicate temperatures are averaged first. Returns (T_grid, y_grid)."""
    from scipy.interpolate import CubicSpline, PchipInterpolator, UnivariateSpline
    T = np.asarray(T, float)
    y = np.asarray(y, float)
    ok = np.isfinite(T) & np.isfinite(y)
    T, y = T[ok], y[ok]
    if T.size < 4:
        raise ValueError("too few points to interpolate")
    o = np.argsort(T)
    T, y = T[o], y[o]
    Tu, inv = np.unique(T, return_inverse=True)
    yu = np.bincount(inv, weights=y) / np.bincount(inv)
    lo = Tu[0] if not t_min or t_min <= 0 else max(float(t_min), Tu[0])
    hi = Tu[-1] if not t_max or t_max <= 0 else min(float(t_max), Tu[-1])
    if step <= 0 or hi <= lo:
        raise ValueError("invalid interpolation range / step")
    if (hi - lo) / step > MAX_INTERP_POINTS:
        raise ValueError(f"spacing {step:g} K gives more than {MAX_INTERP_POINTS} points – increase it")
    Tg = np.arange(lo, hi + 1e-9, step)
    if method == "linear":
        yg = np.interp(Tg, Tu, yu)
    elif method == "cubic":
        yg = CubicSpline(Tu, yu)(Tg)
    elif method == "smooth":
        s = float(np.var(np.diff(yu)) * 0.5 * len(Tu)) if len(Tu) > 3 else 0.0
        yg = UnivariateSpline(Tu, yu, s=s)(Tg)
    else:
        yg = PchipInterpolator(Tu, yu)(Tg)
    return Tg, yg


def series_windows(t_start: float, t_stop: float, width: float, step: float, mode: str = "sliding",
                   step_factor: float = 1.0, width_factor: float = 1.0, width_add: float = 0.0):
    """Fit ranges for a series: 'sliding' = window of ``width`` moved up by ``step``;
    'growing' = T_min fixed at ``t_start``, T_max rises from t_start+width by ``step``.

    ``step_factor`` multiplies the step after every window (1 = constant, 1.15 = steps grow by 15 %
    per window, e.g. for a roughly logarithmic spacing); ``width_factor`` does the same to the width
    of sliding windows; ``width_add`` (K) adds a fixed amount to the width per window (window moves up
    AND gets wider: width_k = width·width_factor^k + k·width_add), so that windows at high T stay as wide as the curve changes there."""
    if width <= 0 or step <= 0 or t_stop <= t_start or step_factor <= 0 or width_factor <= 0:
        raise ValueError("invalid series: need width > 0, step > 0, factors > 0 and T_stop > T_start")
    out = []
    a, b = (t_start, t_start + width)
    k = 0
    while b <= t_stop + 1e-9:
        if len(out) >= MAX_WINDOWS:
            raise ValueError(f"more than {MAX_WINDOWS} windows – increase the step")
        out.append((a, b))
        dt = step * step_factor ** k
        k += 1
        if mode == "growing":
            b += dt
        else:
            a += dt
            b = a + max(width * width_factor ** k + k * width_add, 1e-9)
    return out


def fit_series(T, y, model: str, windows, n: float | None = None, y_unit: str = ""):
    """Fit every (t_min, t_max) window; windows that fail are skipped.

    Returns (list of FitResult, list of (window, error message))."""
    res, bad = [], []
    for a, b in windows:
        try:
            res.append(fit_rt(T, y, model, a, b, n=n, y_unit=y_unit))
        except Exception as exc:       # too few points, no convergence …
            bad.append(((a, b), str(exc)))
    return res, bad
