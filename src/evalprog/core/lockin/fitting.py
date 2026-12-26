"""Small least-squares fit engine for the Relaxation and f-Sweep tabs.

A :class:`Model` has named parameters, a function ``func(x, *p)`` (real, or complex for
response functions such as RC, Debye or a resonator) and a ``guess(x, y)`` that returns
one or several start vectors (all are tried, the best one is kept). Complex models are
fitted to the quantity shown (X, Y, |S| or θ, see ``io.project``) or to X and Y together.

Parameters can be fixed; bounds come from the model. Errors are 1 σ from the covariance
J^T J scaled with the residuals (like ``curve_fit(absolute_sigma=False)``); derived
quantities (e.g. ⟨τ⟩ of a stretched exponential, Q of a Lorentzian) get their error from
the covariance by a numerical gradient. Quality: χ²_red (weighted), R², rms, AIC, BIC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from ..lsq import inv_normal
from . import io as lio

WEIGHTS = {"none": "none (absolute)", "relative": "relative (1/|y|)", "errors": "1/σ (step errors)"}
TARGETS = {"shown": "shown quantity", "XY": "X and Y together (complex)"}


@dataclass
class Param:
    name: str                       # ASCII key (database)
    label: str                      # shown name
    unit: str = ""                  # 'x', 'y', '1/x', 'deg' or literal; resolved by ``unit_of``
    lo: float = -np.inf
    hi: float = np.inf
    fixed: bool = False             # fixed by default (e.g. phase offset, drift)
    value: float = 0.0              # default start value of a by-default fixed parameter


@dataclass
class Model:
    key: str
    name: str
    formula: str
    params: list
    func: Callable
    guess: Callable                 # (x, y) -> list of start vectors (y: shown data or complex)
    complex: bool = False
    derived: list = field(default_factory=list)   # (name, label, unit, fn(p dict) -> value)
    xpos: bool = False              # only x > 0 is used (log, power laws)
    scale_param: str | None = None  # overall amplitude (fixed when only the phase is fitted)

    def names(self):
        return [p.name for p in self.params]


def unit_of(code: str, xunit: str, yunit: str) -> str:
    if code == "x":
        return xunit
    if code == "y":
        return yunit
    if code == "1/x":
        return "s" if xunit == "Hz" else (f"1/{xunit}" if xunit else "")
    if code == "y/x":
        return f"{yunit}/{xunit}" if xunit else yunit
    return code


@dataclass
class FitResult:
    model: str
    model_name: str
    formula: str
    quantity: str                    # X / Y / R / theta / XY
    weight: str
    xlim: tuple
    n_points: int
    names: list
    labels: list
    values: list
    errors: list
    units: list
    fixed: list
    derived: list                   # (name, label, value, error, unit)
    chi2_red: float
    rms: float
    r2: float
    aic: float
    bic: float
    ok: bool = True
    message: str = ""
    meta: dict = field(default_factory=dict)    # series label, T, H, f, signal, harmonic ...

    def params(self) -> dict:
        return dict(zip(self.names, self.values))

    def rows(self) -> list:
        """(name, label, value, error, unit) of fitted and derived quantities."""
        out = [(n, lab, v, (np.nan if fx else e), u)
               for n, lab, v, e, u, fx in zip(self.names, self.labels, self.values, self.errors, self.units,
                                              self.fixed)]
        return out + list(self.derived)

    def summary(self) -> str:
        parts = []
        for n, lab, v, e, u in self.rows():
            pm = f" ± {e:.2g}" if e is not None and np.isfinite(e) and e > 0 else ""
            parts.append(f"{lab} = {v:.5g}{pm} {u}".rstrip())
        return "; ".join(parts)


def evaluate(model: Model, values, x, quantity: str):
    """Model curve in the fitted quantity (complex models projected; 'XY' gives complex)."""
    with np.errstate(all="ignore"):
        y = model.func(np.asarray(x, float), *values)
    if not model.complex:
        return np.asarray(y, float)
    if quantity == "XY":
        return y
    return lio.project(y, quantity, unwrap=quantity == "theta")


def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def fit(model: Model, x, y, *, quantity: str = "R", err=None, weight: str = "none", xlim=None,
        start: dict | None = None, fixed: dict | None = None, xunit: str = "", yunit: str = "",
        max_nfev: int = 4000) -> FitResult:
    """Fit ``model`` to (x, y) within ``xlim``.

    ``y``: real data of the shown quantity, or complex data if quantity == 'XY'.
    ``start``: name -> start value (overrides the guesses), ``fixed``: name -> value.
    ``err``: σ of y (for 'XY' a tuple (σx, σy)); used with weight 'errors'."""
    x = np.asarray(x, float)
    y = np.asarray(y)
    if quantity == "XY" and not model.complex:
        raise ValueError(f"{model.name} is a real model; fit X and Y together only with response functions.")
    ok = np.isfinite(x) & np.isfinite(y)
    if xlim is not None:
        lo, hi = xlim
        if lo is not None and np.isfinite(lo):
            ok &= x >= lo
        if hi is not None and np.isfinite(hi):
            ok &= x <= hi
    if model.xpos:
        ok &= x > 0
    if quantity == "XY" and isinstance(err, tuple):
        ex, ey = (np.asarray(e, float) for e in err)
    elif err is not None and quantity != "XY":
        ex, ey = np.asarray(err, float), None
    else:
        ex = ey = None
    if weight == "errors":
        if ex is None:
            raise ValueError("No step errors in these data – choose another weighting.")
        ok &= np.isfinite(ex) & (ex > 0)
        if ey is not None:
            ok &= np.isfinite(ey) & (ey > 0)
    xf, yf = x[ok], y[ok]
    npar = len(model.params)
    fixed = dict(fixed or {})
    if quantity == "theta" and model.complex and model.scale_param and model.scale_param not in fixed:
        fixed[model.scale_param] = 1.0       # the phase does not depend on the overall amplitude
    free = [i for i, p in enumerate(model.params) if p.name not in fixed]
    nobs = xf.size * (2 if quantity == "XY" else 1)
    if nobs <= len(free):
        raise ValueError(f"Too few points in the fit range ({xf.size}) for {len(free)} free parameters.")
    # weights
    if weight == "errors":
        w = (1.0 / ex[ok], 1.0 / ey[ok]) if quantity == "XY" else 1.0 / ex[ok]
    elif weight == "relative":
        a = np.abs(yf)
        a = np.where(a > 0, a, np.nanmax(a) if np.isfinite(a).any() and np.nanmax(a) > 0 else 1.0)
        w = (1.0 / a, 1.0 / a) if quantity == "XY" else 1.0 / a
    else:
        w = None
    scale = 1.0
    if weight != "errors" and weight != "relative" and quantity != "theta":
        m = np.nanmax(np.abs(yf)) if yf.size else 1.0
        scale = float(m) if np.isfinite(m) and m > 0 else 1.0

    def full(pfree):
        p = np.empty(npar)
        for i, pr in enumerate(model.params):
            p[i] = fixed[pr.name] if pr.name in fixed else 0.0
        p[free] = pfree
        return p

    def resid(pfree):
        with np.errstate(all="ignore"):
            return _resid(pfree)

    def _resid(pfree):
        m = evaluate(model, full(pfree), xf, quantity)
        if quantity == "XY":
            rx, ry = m.real - yf.real, m.imag - yf.imag
            if w is not None:
                rx, ry = rx * w[0], ry * w[1]
            r = np.concatenate([rx, ry])
        else:
            r = m - yf
            if quantity == "theta":
                r = _wrap_deg(r)
            if w is not None:
                r = r * w
        r = r / scale
        return np.where(np.isfinite(r), r, 1e30)

    lo = np.array([model.params[i].lo for i in free], float)
    hi = np.array([model.params[i].hi for i in free], float)

    def clip(v):
        v = np.array(v, float)
        with np.errstate(invalid="ignore"):
            lo_in = np.where(np.isfinite(lo), lo + 1e-9 * np.maximum(np.abs(lo), 1e-12), -np.inf)
            hi_in = np.where(np.isfinite(hi), hi - 1e-9 * np.maximum(np.abs(hi), 1e-12), np.inf)
        return np.minimum(np.maximum(v, lo_in), hi_in)

    try:
        cands = model.guess(xf, yf) if xf.size else []
    except (ValueError, IndexError, FloatingPointError, ZeroDivisionError):
        cands = []
    if not cands:
        cands = [[p.value for p in model.params]]
    best, last_exc = None, None
    bounded = bool(np.isfinite(lo).any() or np.isfinite(hi).any())
    for c in cands:
        p0 = np.array([fixed.get(p.name, (start or {}).get(p.name, c[i] if i < len(c) else p.value))
                       for i, p in enumerate(model.params)], float)
        p0 = np.where(np.isfinite(p0), p0, 1.0)
        if not free:
            break
        try:
            r = least_squares(resid, clip(p0[free]), bounds=(lo, hi) if bounded else (-np.inf, np.inf),
                              x_scale="jac", max_nfev=max_nfev, method="trf")
        except (ValueError, FloatingPointError) as exc:
            last_exc = exc
            continue
        if best is None or r.cost < best.cost:
            best = r
    if free and best is None:
        raise ValueError(f"Fit failed: {last_exc}")
    if free:
        pfree, J = best.x, best.jac
        r = best.fun
        message = best.message
    else:
        pfree, J = np.array([]), np.zeros((nobs, 0))
        r = resid(pfree)
        message = "all parameters fixed"
    p = full(pfree)
    dof = max(nobs - len(free), 1)
    rss_w = float(np.sum(r ** 2)) * scale ** 2
    s2 = rss_w / dof
    cov = np.full((npar, npar), np.nan)
    if free:
        try:
            cf = inv_normal(J) * (float(np.sum(r ** 2)) / dof)
            for a, i in enumerate(free):
                for b, k in enumerate(free):
                    cov[i, k] = cf[a, b]
        except np.linalg.LinAlgError:
            pass
    errs = np.sqrt(np.clip(np.diag(cov), 0, None))
    # unweighted quality in the units of y
    m = evaluate(model, p, xf, quantity)
    if quantity == "XY":
        dv = np.concatenate([m.real - yf.real, m.imag - yf.imag])
        yy = np.concatenate([yf.real, yf.imag])
    else:
        dv = m - yf
        if quantity == "theta":
            dv = _wrap_deg(dv)
        yy = yf
    rss = float(np.sum(dv ** 2))
    tss = float(np.sum((yy - np.mean(yy)) ** 2))
    k = len(free)
    aic = nobs * np.log(max(rss, 1e-300) / nobs) + 2 * k
    bic = nobs * np.log(max(rss, 1e-300) / nobs) + k * np.log(nobs)
    names = model.names()
    pd_ = dict(zip(names, p))
    derived = []
    for dn, dl, du, fn in model.derived:
        try:
            v = float(fn(pd_))
        except (ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
            continue
        g = np.zeros(npar)
        for i in free:
            h = 1e-6 * max(abs(p[i]), 1e-12)
            q = dict(pd_)
            q[names[i]] = p[i] + h
            try:
                g[i] = (float(fn(q)) - v) / h
            except (ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
                g[i] = np.nan
        c0 = np.nan_to_num(cov)
        e = float(np.sqrt(max(g @ c0 @ g, 0))) if np.isfinite(g).all() else np.nan
        derived.append((dn, dl, v, e, unit_of(du, xunit, yunit)))
    lo_x = float(xf.min()) if xf.size else np.nan
    hi_x = float(xf.max()) if xf.size else np.nan
    return FitResult(model.key, model.name, model.formula, quantity, weight, (lo_x, hi_x), int(xf.size), names,
                     [pr.label for pr in model.params], [float(v) for v in p], [float(e) for e in errs],
                     [unit_of(pr.unit, xunit, yunit) for pr in model.params], [pr.name in fixed for pr in model.params],
                     derived, s2 if weight != "none" else rss / dof, float(np.sqrt(rss / max(nobs, 1))),
                     1 - rss / tss if tss > 0 else np.nan, float(aic), float(bic),
                     ok=bool(best.success) if free else True, message=str(message))


def fit_table_columns(fits: list) -> list:
    """Origin columns (name, unit, comment, values) of several fits (one row per fit)."""
    keys, info = [], {}
    for ft in fits:
        for n, lab, _v, _e, u in ft.rows():
            if n not in info:
                keys.append(n)
                info[n] = (lab, u)
    meta_keys = ["series", "T_K", "H_T", "f_Hz", "I_uA"]
    cols = [(k, {"T_K": "K", "H_T": "T", "f_Hz": "Hz", "I_uA": "µA"}.get(k, ""), "",
             [ft.meta.get(k, "") for ft in fits]) for k in meta_keys]
    cols.append(("model", "", "", [ft.model_name for ft in fits]))
    cols.append(("quantity", "", "", [ft.quantity for ft in fits]))
    cols.append(("range from", "", "", [ft.xlim[0] for ft in fits]))
    cols.append(("range to", "", "", [ft.xlim[1] for ft in fits]))
    for k in keys:
        vals, errs = [], []
        for ft in fits:
            r = {n: (v, e) for n, _l, v, e, _u in ft.rows()}
            v, e = r.get(k, (np.nan, np.nan))
            vals.append(v)
            errs.append(e)
        lab, u = info[k]
        cols.append((lab, u, k, vals))
        cols.append((f"d{lab}", u, "1 sigma", errs))
    for name, attr in (("chi2_red", "chi2_red"), ("R2", "r2"), ("rms", "rms"), ("AIC", "aic"), ("BIC", "bic"),
                       ("N", "n_points")):
        cols.append((name, "", "", [getattr(ft, attr) for ft in fits]))
    return cols
