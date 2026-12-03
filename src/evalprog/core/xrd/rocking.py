"""Rocking curves (omega scans): reading and peak-profile fitting.

Reading
-------
* PANalytical ``.xrdml``: omega scans and 2theta-omega / omega-2theta scans are
  read with the shared xrdml parser of :mod:`evalprog.core.xrd.io`; the omega
  positions are used as x axis. Files with several scan lines whose 2theta is
  fixed give one rocking curve per line.
* ``.xy`` / ``.txt`` / ``.csv`` / ``.dat`` two-column tables (omega, intensity).

Fitting
-------
Profiles: Gaussian, Lorentzian, pseudo-Voigt (eta free) and split pseudo-Voigt
(left/right FWHM, eta free). Optionally a second, broad component (sharp coherent
peak on a broad diffuse background, typical for epitaxial films), with a common
or free centre. Background: none, constant or linear. Uncertainties come from the
covariance matrix of the least-squares fit (scaled by the reduced chi^2); derived
quantities (integrated intensity, intensity ratio, ...) are propagated with the
numerical gradient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import io as xio
from .peaks import pseudo_voigt

PROFILES = {"gauss": "Gaussian", "lorentz": "Lorentzian", "pvoigt": "pseudo-Voigt",
            "split_pvoigt": "split pseudo-Voigt"}
BACKGROUNDS = ("none", "constant", "linear")
ARCSEC = 3600.0
# integral of a unit-height, unit-FWHM Gaussian / Lorentzian
_G_AREA = 0.5 * np.sqrt(np.pi / np.log(2.0))
_L_AREA = 0.5 * np.pi


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
@dataclass(eq=False)
class RockingScan:
    omega: np.ndarray
    intensity: np.ndarray
    two_theta: float | None = None          # fixed detector angle (None: unknown / scanned)
    path: Path | None = None
    label: str = ""                         # e.g. "scan 2" for multi-scan files
    axis: str = "Omega"                     # scan axis as written in the file
    counting_time: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        base = Path(self.path).name if self.path else "scan"
        return f"{base} [{self.label}]" if self.label else base


def _varies(a) -> bool:
    return a is not None and np.size(a) > 1 and np.ptp(a) > 1e-9


def read_rocking_xrdml(path) -> list[RockingScan]:
    path = Path(path)
    scans, meta = xio._read_xrdml_scans(path)
    lines = [s for s in scans if _varies(s["omega"])]
    if not lines:
        raise ValueError(f"{path.name}: omega is not scanned (no rocking curve). "
                         "Open 2θ scans in the 2θ-ω sub-tab.")
    if len(lines) > 1 and any(_varies(s["two_theta"]) and np.ptp(s["two_theta"]) > 1e-3 for s in lines):
        raise ValueError(f"{path.name} is a 2D map: open it in the RSM tab.")
    out = []
    for i, s in enumerate(lines):
        om = np.asarray(s["omega"], float)
        y = np.asarray(s["intensity"], float)
        order = np.argsort(om)
        tt = s["two_theta"]
        tt0 = float(np.mean(tt)) if tt is not None and np.size(tt) else None
        m = dict(meta, scan_axis=s["axis"])
        if _varies(tt):
            m["two_theta_range"] = (float(np.min(tt)), float(np.max(tt)))
        out.append(RockingScan(om[order], y[order], tt0, path, f"scan {i + 1}" if len(lines) > 1 else "",
                               s["axis"] or "Omega", s["counting_time"], m))
    return out


def read_rocking_xy(path) -> list[RockingScan]:
    s = xio.read_two_column(path)          # first column is taken as omega
    return [RockingScan(s.two_theta, s.intensity, None, Path(path), "", "Omega", None, {"format": "xy"})]


def load_rocking(path) -> list[RockingScan]:
    """All rocking curves contained in ``path`` (usually one)."""
    if Path(path).suffix.lower() == ".xrdml":
        return read_rocking_xrdml(path)
    return read_rocking_xy(path)


# --------------------------------------------------------------------------
# profiles
# --------------------------------------------------------------------------
def profile_area(kind: str, height, fwhm, eta=0.5, fwhm_r=None):
    """Integrated intensity of one component (analytic)."""
    w = fwhm if fwhm_r is None else 0.5 * (fwhm + fwhm_r)
    if kind == "gauss":
        return height * w * _G_AREA
    if kind == "lorentz":
        return height * w * _L_AREA
    return height * w * (eta * _L_AREA + (1.0 - eta) * _G_AREA)


def _component(kind, x, center, height, fwhm, eta=0.5, fwhm_r=None):
    if kind == "gauss":
        eta = 0.0
    elif kind == "lorentz":
        eta = 1.0
    if kind == "split_pvoigt":
        w = np.where(x < center, fwhm, fwhm_r)
        return pseudo_voigt(x, center, height, w, eta)
    return pseudo_voigt(x, center, height, fwhm, eta)


def _comp_names(kind):
    names = ["height", "fwhm"]
    if kind == "split_pvoigt":
        names = ["height", "fwhm", "fwhm_r", "eta"]
    elif kind == "pvoigt":
        names.append("eta")
    return names


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass(eq=False)
class Component:
    kind: str
    center: float
    center_err: float
    height: float
    height_err: float
    fwhm: float                 # total FWHM (split: (left + right) / 2)
    fwhm_err: float
    eta: float | None
    eta_err: float | None
    area: float
    area_err: float
    fwhm_left: float | None = None
    fwhm_right: float | None = None

    @property
    def fwhm_arcsec(self) -> float:
        return self.fwhm * ARCSEC

    @property
    def fwhm_arcsec_err(self) -> float:
        return self.fwhm_err * ARCSEC


@dataclass(eq=False)
class RockingFit:
    model: str
    background: str
    x: np.ndarray
    y: np.ndarray
    y_fit: np.ndarray
    y_bg: np.ndarray
    components: list            # [sharp] or [sharp, diffuse]
    comp_curves: list           # y of each component (without background)
    bg_params: tuple            # (b0, b1) about x_ref
    x_ref: float
    r2: float
    chi2_red: float
    x_range: tuple
    weights: str
    ratio_sharp_total: float | None = None
    ratio_sharp_total_err: float | None = None
    ratio_sharp_diffuse: float | None = None
    ratio_sharp_diffuse_err: float | None = None
    params: dict = field(default_factory=dict)      # name -> (value, error)
    message: str = ""
    _eval: object = None                            # callable x -> (total, bg, [components])

    @property
    def main(self) -> Component:
        return self.components[0]

    @property
    def diffuse(self) -> Component | None:
        return self.components[1] if len(self.components) > 1 else None

    def evaluate(self, x):
        """(total, background, [component curves]) on an arbitrary x grid."""
        return self._eval(np.asarray(x, float))

    def describe(self) -> str:
        s = PROFILES.get(self.model, self.model)
        if self.diffuse is not None:
            s += f" + diffuse {PROFILES.get(self.diffuse.kind, self.diffuse.kind)}"
        return f"{s}, {self.background} background"


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------
def _estimate_fwhm(x, y, i_max, bg):
    half = bg + 0.5 * (y[i_max] - bg)
    left = i_max
    while left > 0 and y[left] > half:
        left -= 1
    right = i_max
    while right < y.size - 1 and y[right] > half:
        right += 1
    w = x[right] - x[left]
    step = np.median(np.diff(x)) if x.size > 1 else 1e-3
    return float(max(w, 2 * step))


def _numgrad(f, p, cov=None):
    g = np.zeros(p.size)
    for i in range(p.size):
        sd = np.sqrt(abs(cov[i, i])) if cov is not None else 0.0
        h = 1e-5 * max(abs(p[i]), sd, 1e-12)
        dp = np.zeros(p.size)
        dp[i] = h
        g[i] = (f(p + dp) - f(p - dp)) / (2 * h)
    return g


def _prop(f, p, cov):
    if cov is None:
        return float("nan")
    try:
        g = _numgrad(f, p, cov)
        v = float(g @ cov @ g)
        return float(np.sqrt(v)) if v >= 0 else float("nan")
    except Exception:
        return float("nan")


def fit_rocking(x, y, model: str = "pvoigt", background: str = "linear", diffuse: str | None = None,
                shared_center: bool = True, x_range: tuple | None = None,
                weights: str = "poisson") -> RockingFit:
    """Fit a rocking curve.

    ``model``: main (sharp) profile, one of :data:`PROFILES`. ``diffuse``: profile of an
    additional broad component, or None. ``weights``: 'poisson' (sigma = sqrt(I)) or 'none'.
    """
    if model not in PROFILES:
        raise ValueError(f"unknown profile {model!r}")
    if diffuse is not None and diffuse not in PROFILES:
        raise ValueError(f"unknown diffuse profile {diffuse!r}")
    if background not in BACKGROUNDS:
        raise ValueError(f"unknown background {background!r}")
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if x_range is not None:
        lo, hi = sorted(x_range)
        ok &= (x >= lo) & (x <= hi)
    x, y = x[ok], y[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    if x.size < 8:
        raise ValueError("Too few points in the fit range (need at least 8).")
    span = float(x[-1] - x[0])
    step = float(np.median(np.diff(x))) or span / x.size
    x_ref = float(0.5 * (x[0] + x[-1]))

    # ---- initial values
    n_edge = max(2, x.size // 10)
    if background == "none":
        b0, b1 = 0.0, 0.0
    else:
        yl, yr = np.median(y[:n_edge]), np.median(y[-n_edge:])
        b0 = float(max(min(yl, yr), 0.0)) if background == "constant" else float(0.5 * (yl + yr))
        b1 = float((yr - yl) / span) if background == "linear" and span > 0 else 0.0
        b0 = float(min(b0, np.percentile(y, 50)))
    ys = np.convolve(y, np.ones(3) / 3, mode="same") if y.size > 5 else y
    i_max = int(np.argmax(ys))
    c0 = float(x[i_max])
    h0 = float(max(y[i_max] - b0, 1e-12))
    w0 = _estimate_fwhm(x, ys, i_max, b0)

    # ---- parameter layout
    names, p0, lo_b, hi_b = [], [], [], []

    def add(n, v, lo, hi):
        names.append(n)
        lo_b.append(lo)
        hi_b.append(hi)
        p0.append(float(np.clip(v, lo + 1e-12 * (abs(lo) + 1) if np.isfinite(lo) else v,
                                hi - 1e-12 * (abs(hi) + 1) if np.isfinite(hi) else v)))

    add("center", c0, x[0], x[-1])
    two = diffuse is not None
    for n in _comp_names(model):
        if n == "height":
            add("height", h0 * (0.9 if two else 1.0), 0.0, np.inf)
        elif n in ("fwhm", "fwhm_r"):
            add(n, w0, step * 0.2, 2 * span)
        elif n == "eta":
            add("eta", 0.5, 0.0, 1.0)
    if two:
        if not shared_center:
            add("d_center", c0, x[0], x[-1])
        for n in _comp_names(diffuse):
            if n == "height":
                add("d_height", h0 * 0.05, 0.0, np.inf)
            elif n in ("fwhm", "fwhm_r"):
                add("d_" + n, min(5 * w0, 1.5 * span), step * 0.2, 5 * span)
            elif n == "eta":
                add("d_eta", 0.5, 0.0, 1.0)
    if background != "none":
        add("b0", b0, -np.inf, np.inf)
    if background == "linear":
        add("b1", b1, -np.inf, np.inf)
    idx = {n: i for i, n in enumerate(names)}
    p0 = np.array(p0, float)

    def get(p, n, default=None):
        return p[idx[n]] if n in idx else default

    def parts(p, xx):
        c = get(p, "center")
        main = _component(model, xx, c, get(p, "height"), get(p, "fwhm"), get(p, "eta", 0.5),
                          get(p, "fwhm_r"))
        comps = [main]
        if two:
            cd = get(p, "d_center", c)
            comps.append(_component(diffuse, xx, cd, get(p, "d_height"), get(p, "d_fwhm"),
                                    get(p, "d_eta", 0.5), get(p, "d_fwhm_r")))
        bg = get(p, "b0", 0.0) + get(p, "b1", 0.0) * (xx - x_ref)
        bg = np.broadcast_to(bg, xx.shape).astype(float)
        return bg + sum(comps), bg, comps

    if weights == "poisson":
        sig = np.sqrt(np.maximum(y, 1.0))
    else:
        sig = np.ones_like(y)

    def resid(p):
        return (parts(p, x)[0] - y) / sig

    res = least_squares(resid, p0, bounds=(lo_b, hi_b), x_scale="jac", max_nfev=20000)
    p = res.x
    dof = max(x.size - p.size, 1)
    chi2_red = float(np.sum(res.fun ** 2) / dof)
    try:
        jtj = res.jac.T @ res.jac
        cov = np.linalg.pinv(jtj) * chi2_red
    except Exception:
        cov = None

    def err(n):
        if cov is None or n not in idx:
            return float("nan")
        v = cov[idx[n], idx[n]]
        return float(np.sqrt(v)) if v >= 0 else float("nan")

    def comp_area(pp, prefix, kind):
        return profile_area(kind, get(pp, prefix + "height"), get(pp, prefix + "fwhm"),
                            get(pp, prefix + "eta", 0.5), get(pp, prefix + "fwhm_r"))

    def comp_fwhm(pp, prefix):
        wr = get(pp, prefix + "fwhm_r")
        w = get(pp, prefix + "fwhm")
        return 0.5 * (w + wr) if wr is not None else w

    def make_comp(prefix, kind, center_name):
        eta = get(p, prefix + "eta")
        if kind == "gauss":
            eta_v, eta_e = 0.0, None
        elif kind == "lorentz":
            eta_v, eta_e = 1.0, None
        else:
            eta_v, eta_e = float(eta), err(prefix + "eta")
        return Component(kind, float(get(p, center_name)), err(center_name),
                         float(get(p, prefix + "height")), err(prefix + "height"),
                         float(comp_fwhm(p, prefix)), _prop(lambda q: comp_fwhm(q, prefix), p, cov),
                         eta_v, eta_e,
                         float(comp_area(p, prefix, kind)),
                         _prop(lambda q: comp_area(q, prefix, kind), p, cov),
                         float(get(p, prefix + "fwhm")) if kind == "split_pvoigt" else None,
                         float(get(p, prefix + "fwhm_r")) if kind == "split_pvoigt" else None)

    comps = [make_comp("", model, "center")]
    if two:
        comps.append(make_comp("d_", diffuse, "center" if shared_center else "d_center"))
    swapped = two and comps[1].fwhm < comps[0].fwhm      # keep the narrow one as 'sharp'
    if swapped:
        comps = comps[::-1]

    total, bg, curves = parts(p, x)
    if swapped:
        curves = curves[::-1]
    ss_res = float(np.sum((y - total) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    fit = RockingFit(model if not swapped else diffuse, background, x, y, total, bg, comps, curves,
                     (float(get(p, "b0", 0.0)), float(get(p, "b1", 0.0))), x_ref, r2, chi2_red,
                     (float(x[0]), float(x[-1])), weights,
                     params={n: (float(p[i]), err(n)) for i, n in enumerate(names)},
                     message=res.message)
    if two:
        a_s = (lambda q: comp_area(q, "d_", diffuse)) if swapped else (lambda q: comp_area(q, "", model))
        a_d = (lambda q: comp_area(q, "", model)) if swapped else (lambda q: comp_area(q, "d_", diffuse))

        def r_tot(q):
            s, d = a_s(q), a_d(q)
            return s / (s + d) if s + d > 0 else float("nan")

        def r_sd(q):
            d = a_d(q)
            return a_s(q) / d if d > 0 else float("inf")

        fit.ratio_sharp_total, fit.ratio_sharp_total_err = float(r_tot(p)), _prop(r_tot, p, cov)
        fit.ratio_sharp_diffuse, fit.ratio_sharp_diffuse_err = float(r_sd(p)), _prop(r_sd, p, cov)

    def _evaluate(xx):
        t, b, cs = parts(p, xx)
        return t, b, (cs[::-1] if swapped else cs)

    fit._eval = _evaluate
    return fit


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def result_row(scan: RockingScan, fit: RockingFit) -> dict:
    """Flat dict of one fit (for the results table / CSV)."""
    m = fit.main
    row = {"file": Path(scan.path).name if scan.path else "", "scan": scan.label,
           "two_theta_fixed": scan.two_theta, "profile": fit.describe(),
           "range_lo": fit.x_range[0], "range_hi": fit.x_range[1],
           "omega0_deg": m.center, "omega0_err_deg": m.center_err,
           "fwhm_deg": m.fwhm, "fwhm_err_deg": m.fwhm_err,
           "fwhm_arcsec": m.fwhm_arcsec, "fwhm_err_arcsec": m.fwhm_arcsec_err,
           "amplitude": m.height, "amplitude_err": m.height_err,
           "integrated_intensity": m.area, "integrated_intensity_err": m.area_err,
           "eta": m.eta, "eta_err": m.eta_err,
           "fwhm_left_deg": m.fwhm_left, "fwhm_right_deg": m.fwhm_right}
    d = fit.diffuse
    if d is not None:
        row.update({"diffuse_omega0_deg": d.center, "diffuse_omega0_err_deg": d.center_err,
                    "diffuse_fwhm_deg": d.fwhm, "diffuse_fwhm_err_deg": d.fwhm_err,
                    "diffuse_fwhm_arcsec": d.fwhm_arcsec, "diffuse_amplitude": d.height,
                    "diffuse_integrated_intensity": d.area, "diffuse_integrated_intensity_err": d.area_err,
                    "diffuse_eta": d.eta,
                    "ratio_sharp_total": fit.ratio_sharp_total,
                    "ratio_sharp_total_err": fit.ratio_sharp_total_err,
                    "ratio_sharp_diffuse": fit.ratio_sharp_diffuse,
                    "ratio_sharp_diffuse_err": fit.ratio_sharp_diffuse_err})
    row.update({"background_b0": fit.bg_params[0], "background_b1": fit.bg_params[1],
                "background_x_ref": fit.x_ref, "r2": fit.r2, "chi2_red": fit.chi2_red,
                "weights": fit.weights})
    return row


def curve_columns(fit: RockingFit, relative: bool = False) -> tuple[list[str], np.ndarray]:
    """Column names and data (x, y, fit, background, components, residual) of a fit."""
    x = fit.x - fit.main.center if relative else fit.x
    cols = ["delta_omega_deg" if relative else "omega_deg", "intensity", "fit", "background"]
    data = [x, fit.y, fit.y_fit, fit.y_bg]
    cols.append("sharp" if fit.diffuse is not None else "peak")
    data.append(fit.comp_curves[0])
    if fit.diffuse is not None:
        cols.append("diffuse")
        data.append(fit.comp_curves[1])
    cols.append("residual")
    data.append(fit.y - fit.y_fit)
    return cols, np.column_stack(data)
