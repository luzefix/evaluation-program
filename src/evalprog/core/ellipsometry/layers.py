"""Layer-stack model for ellipsometry: Ψ/Δ by transfer matrix, and fits of d, n, k.

Conventions
-----------
* Complex refractive index ``N = n + i k`` (k >= 0 absorbs), wave ``exp(i(kz - wt))``.
* ``rho = r_p / r_s = tan(Psi) exp(i Delta)`` with the Fresnel coefficients of
  :func:`evalprog.core.ellipsometry.psidelta.fresnel_psi_delta` (a bare substrate gives the same
  numbers), so a layer thickness of 0 reproduces the bare-substrate reference exactly.
* Thicknesses in nm, wavelengths in nm, angles in degrees.

Stack (top to bottom)::

    ambient (n = 1)
    surface roughness (optional: Bruggeman effective medium, 50 % top-layer material / 50 % void)
    layer 1 (top film) ... layer M
    substrate (semi-infinite)

Assumptions: isotropic, homogeneous, flat-parallel layers; incoherent substrate back side is
ignored (opaque or index-matched back side); roughness is the standard EMA-layer approximation.
No dependency on the GUI.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

# --------------------------------------------------------------------------- dispersion


@dataclass
class Material:
    """Optical constants of one material.

    ``kind``:
      * ``'const'``  – ``n``, ``k`` independent of wavelength,
      * ``'cauchy'`` – ``n = A + B/λ² + C/λ⁴`` (λ in µm) and ``k`` (constant, ``k + k1/λ²``),
      * ``'table'``  – ``wl_nm``, ``n_tab``, ``k_tab`` interpolated linearly.
    """

    kind: str = "const"
    n: float = 2.0
    k: float = 0.0
    A: float = 1.5
    B: float = 0.01
    C: float = 0.0
    k1: float = 0.0
    wl_nm: np.ndarray | None = None
    n_tab: np.ndarray | None = None
    k_tab: np.ndarray | None = None

    def nk(self, wl_nm):
        wl = np.asarray(wl_nm, float)
        if self.kind == "const":
            return np.broadcast_to(self.n + 1j * self.k, wl.shape).astype(complex)
        if self.kind == "cauchy":
            u = wl / 1000.0
            return (self.A + self.B / u ** 2 + self.C / u ** 4) + 1j * (self.k + self.k1 / u ** 2)
        if self.kind == "table":
            return np.interp(wl, self.wl_nm, self.n_tab) + 1j * np.interp(wl, self.wl_nm, self.k_tab)
        raise ValueError(f"unknown material kind '{self.kind}'")


def const(n, k=0.0) -> Material:
    return Material("const", n=float(n), k=float(k))


def cauchy(A, B=0.0, C=0.0, k=0.0, k1=0.0) -> Material:
    return Material("cauchy", A=float(A), B=float(B), C=float(C), k=float(k), k1=float(k1))


def table(wl_nm, n, k=None) -> Material:
    wl = np.asarray(wl_nm, float)
    o = np.argsort(wl)
    n = np.asarray(n, float)[o]
    k = np.zeros_like(n) if k is None else np.asarray(k, float)[o]
    return Material("table", wl_nm=wl[o], n_tab=n, k_tab=k)


VOID = const(1.0, 0.0)


def bruggeman(eps_a, eps_b, f_a):
    """Bruggeman effective-medium permittivity of two components (volume fraction ``f_a`` of a)."""
    eps_a, eps_b = np.asarray(eps_a, complex), np.asarray(eps_b, complex)
    b = (3 * f_a - 1) * eps_a + (2 - 3 * f_a) * eps_b
    eps = (b + np.sqrt(b * b + 8 * eps_a * eps_b)) / 4
    eps2 = (b - np.sqrt(b * b + 8 * eps_a * eps_b)) / 4
    return np.where(eps.imag >= 0, eps, eps2)         # physical branch: Im(eps) >= 0


# --------------------------------------------------------------------------- stack


@dataclass
class Layer:
    name: str
    d: float                                  # thickness (nm)
    mat: Material = field(default_factory=lambda: const(2.0))


@dataclass
class Stack:
    """Substrate plus film layers (top film first) and an optional roughness layer."""

    substrate: Material
    layers: list[Layer] = field(default_factory=list)
    rough_nm: float = 0.0                     # thickness of the roughness (EMA) layer on top
    rough_void: float = 0.5                   # void fraction of the roughness layer
    ambient: float = 1.0

    # ---- parameters ------------------------------------------------------------------
    def copy(self) -> "Stack":
        return Stack(replace(self.substrate), [Layer(L.name, L.d, replace(L.mat)) for L in self.layers],
                     self.rough_nm, self.rough_void, self.ambient)

    def get(self, key: str) -> float:
        obj, attr = self._locate(key)
        return float(getattr(obj, attr))

    def set(self, key: str, value: float) -> None:
        obj, attr = self._locate(key)
        setattr(obj, attr, float(value))

    def _locate(self, key: str):
        """Keys: ``'<layer name>.d|n|k|A|B|C|k1'``, ``'sub.n|k|A..'``, ``'rough'``, ``'rough_void'``."""
        if key == "rough":
            return self, "rough_nm"
        if key == "rough_void":
            return self, "rough_void"
        name, _, attr = key.rpartition(".")
        if name in ("sub", "substrate"):
            return self.substrate, attr
        for L in self.layers:
            if L.name == name:
                return (L, "d") if attr == "d" else (L.mat, attr)
        raise KeyError(key)

    @property
    def total_thickness(self) -> float:
        return float(sum(L.d for L in self.layers))

    # ---- optics ----------------------------------------------------------------------
    def reflection(self, wl_nm, angle_deg):
        """Complex (r_p, r_s); ``wl_nm`` and ``angle_deg`` broadcast against each other."""
        wl = np.asarray(wl_nm, float)
        th0 = np.deg2rad(np.asarray(angle_deg, float))
        wl, th0 = np.broadcast_arrays(wl, th0)
        n0 = self.ambient
        stack = [(self.layers[i].d, self.layers[i].mat.nk(wl)) for i in range(len(self.layers))]
        if self.rough_nm > 0:
            top = self.layers[0].mat if self.layers else self.substrate
            eps = bruggeman(top.nk(wl) ** 2, self.ambient ** 2 + 0j * wl, 1 - self.rough_void)
            stack.insert(0, (self.rough_nm, np.sqrt(eps)))
        stack.append((None, self.substrate.nk(wl)))
        sin0 = n0 * np.sin(th0)

        def cos_t(N):
            c = np.sqrt(1 - (sin0 / N) ** 2 + 0j)
            return np.where((N * c).imag < 0, -c, c)

        # bottom-up recursion of the amplitude reflection coefficient
        r = {}
        Ns = [n0 + 0j * wl] + [N for _, N in stack]
        cs = [np.cos(th0) + 0j] + [cos_t(N) for _, N in stack]
        ds = [None] + [d for d, _ in stack]

        def fresnel(pol, j):          # interface j -> j+1
            Na, Nb_, ca, cb_ = Ns[j], Ns[j + 1], cs[j], cs[j + 1]
            if pol == "p":
                return (Nb_ * ca - Na * cb_) / (Nb_ * ca + Na * cb_)
            return (Na * ca - Nb_ * cb_) / (Na * ca + Nb_ * cb_)

        for pol in ("p", "s"):
            rr = fresnel(pol, len(Ns) - 2)
            for j in range(len(Ns) - 3, -1, -1):
                beta = 2 * np.pi * ds[j + 1] * Ns[j + 1] * cs[j + 1] / wl
                ph = np.exp(2j * beta)
                r01 = fresnel(pol, j)
                rr = (r01 + rr * ph) / (1 + r01 * rr * ph)
            r[pol] = rr
        return r["p"], r["s"]

    def psi_delta(self, wl_nm, angle_deg):
        """Ψ and Δ in degrees; Δ wrapped to (−180°, 180°]."""
        rp, rs = self.reflection(wl_nm, angle_deg)
        rho = rp / rs
        return np.degrees(np.arctan(np.abs(rho))), np.degrees(np.angle(rho))

    def reflectance(self, wl_nm, angle_deg):
        rp, rs = self.reflection(wl_nm, angle_deg)
        return np.abs(rp) ** 2, np.abs(rs) ** 2


def wrap(a):
    """Wrap an angle difference to (−180°, 180°]."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------- data


@dataclass
class PsiDeltaData:
    """Ψ/Δ observations: arrays of equal length (single λ and θ may be scalars broadcast)."""

    wl_nm: np.ndarray
    angle_deg: np.ndarray
    psi: np.ndarray
    delta: np.ndarray
    sigma_psi: float = 0.1
    sigma_delta: float = 0.2

    def __post_init__(self):
        self.psi = np.asarray(self.psi, float)
        self.delta = np.asarray(self.delta, float)
        self.wl_nm = np.broadcast_to(np.asarray(self.wl_nm, float), self.psi.shape).copy()
        self.angle_deg = np.broadcast_to(np.asarray(self.angle_deg, float), self.psi.shape).copy()


def residuals(stack: Stack, data: PsiDeltaData):
    p, d = stack.psi_delta(data.wl_nm, data.angle_deg)
    return np.r_[(p - data.psi) / data.sigma_psi, wrap(d - data.delta) / data.sigma_delta]


# --------------------------------------------------------------------------- fitting

BOUNDS = {"d": (0.0, 1e5), "n": (0.5, 6.0), "k": (0.0, 6.0), "A": (0.5, 6.0), "B": (-1.0, 1.0),
          "C": (-1.0, 1.0), "k1": (0.0, 1.0), "rough": (0.0, 100.0), "rough_void": (0.0, 1.0)}


def _bounds(key):
    attr = key.rpartition(".")[2] if "." in key else key
    return BOUNDS.get(attr, (-np.inf, np.inf))


@dataclass
class FitResult:
    stack: Stack
    free: list[str]
    values: dict
    errors: dict
    chi2: float                 # reduced χ² (residuals weighted with sigma_psi/sigma_delta)
    rmse_psi: float
    rmse_delta: float
    n_points: int
    correlation: np.ndarray | None = None
    success: bool = True
    message: str = ""


def fit(stack: Stack, data: PsiDeltaData, free: list[str], max_nfev: int = 300) -> FitResult:
    """Least-squares fit of the parameters ``free`` (see :meth:`Stack.set` for the keys)."""
    from scipy.optimize import least_squares

    free = list(free)
    work = stack.copy()
    x0 = np.array([work.get(k) for k in free], float)
    lo, hi = np.array([_bounds(k) for k in free], float).T if free else (np.array([]), np.array([]))
    x0 = np.clip(x0, lo, hi)

    def fun(x):
        for k, v in zip(free, x):
            work.set(k, v)
        return residuals(work, data)

    if not free:
        r = fun(x0)
        return FitResult(work, [], {}, {}, float(np.sum(r ** 2)), *_rmse(work, data), len(data.psi))
    sol = least_squares(fun, x0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
    for k, v in zip(free, sol.x):
        work.set(k, v)
    n_obs, dof = 2 * len(data.psi), max(2 * len(data.psi) - len(free), 1)
    chi2 = float(np.sum(sol.fun ** 2) / dof)
    errors = {k: float("nan") for k in free}
    corr = None
    try:
        J = sol.jac
        cov = np.linalg.inv(J.T @ J) * chi2
        sd = np.sqrt(np.diag(cov))
        errors = dict(zip(free, map(float, sd)))
        corr = cov / np.outer(sd, sd)
    except np.linalg.LinAlgError:
        pass
    return FitResult(work, free, dict(zip(free, map(float, sol.x))), errors, chi2,
                     *_rmse(work, data), len(data.psi), corr, bool(sol.success), sol.message)


def _rmse(stack, data):
    p, d = stack.psi_delta(data.wl_nm, data.angle_deg)
    return (float(np.sqrt(np.mean((p - data.psi) ** 2))),
            float(np.sqrt(np.mean(wrap(d - data.delta) ** 2))))


def scan_thickness(stack: Stack, data: PsiDeltaData, key: str, lo: float, hi: float,
                   n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """χ² of ``key`` (normally a thickness) on a grid; the fit is multi-modal in d (periodic
    in λ / (2 n cosθ)), so start local fits from the minima of this scan."""
    work = stack.copy()
    xs = np.linspace(lo, hi, n)
    c = np.empty(n)
    for i, x in enumerate(xs):
        work.set(key, x)
        c[i] = np.sum(residuals(work, data) ** 2)
    return xs, c


def fit_global(stack: Stack, data: PsiDeltaData, free: list[str], scan_key: str,
               scan_range: tuple[float, float], n_starts: int = 4) -> FitResult:
    """Fit with several start values of ``scan_key`` (best minima of :func:`scan_thickness`)."""
    xs, c = scan_thickness(stack, data, scan_key, *scan_range)
    mins = [i for i in range(len(xs)) if (i == 0 or c[i] <= c[i - 1]) and (i == len(xs) - 1 or c[i] <= c[i + 1])]
    mins = sorted(mins, key=lambda i: c[i])[:max(1, n_starts)]
    best = None
    for i in mins:
        s = stack.copy()
        s.set(scan_key, xs[i])
        r = fit(s, data, free)
        if best is None or r.chi2 < best.chi2:
            best = r
    return best


# ------------------------------------------------------------------- in-situ growth


@dataclass
class GrowthResult:
    t: np.ndarray
    d: np.ndarray               # film thickness trace (nm)
    psi_model: np.ndarray
    delta_model: np.ndarray
    rate_nm_s: float            # slope of d(t) over the whole trace (linear regression)
    fit: FitResult | None = None


def thickness_trace(stack: Stack, t, psi, delta, wl_nm, angle_deg, layer: str,
                    d_max: float = 500.0, sigma_psi=0.1, sigma_delta=0.2) -> GrowthResult:
    """Thickness of ``layer`` for every time point of an in-situ run, other parameters fixed.

    Each point has two observables (Ψ, Δ) for one unknown. Start of the run: scan 0..d_max for
    the first point, afterwards the previous value is the start (continuous growth). Needs known
    n, k of the film (from :func:`fit_growth` or a model)."""
    t = np.asarray(t, float)
    psi, delta = np.asarray(psi, float), np.asarray(delta, float)
    work = stack.copy()
    key = f"{layer}.d"
    d = np.full(len(t), np.nan)
    prev = None
    for i in range(len(t)):
        if not (np.isfinite(psi[i]) and np.isfinite(delta[i])):
            continue
        data = PsiDeltaData(wl_nm, angle_deg, [psi[i]], [delta[i]], sigma_psi, sigma_delta)
        if prev is None:
            xs, c = scan_thickness(work, data, key, 0.0, d_max, 500)
            work.set(key, xs[int(np.argmin(c))])
        else:
            work.set(key, prev)
        r = fit(work, data, [key])
        prev = r.values[key]
        work.set(key, prev)
        d[i] = prev
    work2 = stack.copy()
    pm = np.full(len(t), np.nan)
    dm = np.full(len(t), np.nan)
    for i in np.flatnonzero(np.isfinite(d)):
        work2.set(key, d[i])
        p, dl = work2.psi_delta(wl_nm, angle_deg)
        pm[i], dm[i] = float(p), float(dl)
    ok = np.isfinite(d)
    rate = float(np.polyfit(t[ok], d[ok], 1)[0]) if ok.sum() > 1 else float("nan")
    return GrowthResult(t, d, pm, dm, rate)


def fit_growth(stack: Stack, t, psi, delta, wl_nm, angle_deg, layer: str,
               free_optics: tuple[str, ...] = ("n", "k"), rate_guess: float = 0.01,
               t0: float | None = None, sigma_psi=0.1, sigma_delta=0.2) -> GrowthResult:
    """Global fit of the whole Ψ(t)/Δ(t) trajectory with constant growth rate: d(t) = r (t − t0).

    Free: rate r, onset t0 and the film optical constants ``free_optics`` (keys of the layer's
    material, e.g. ('n', 'k')). The curvature of the Ψ–Δ trajectory (spiral, size set by k) fixes
    n and k, which a single static point cannot. Multi-layer stacks: only ``layer`` grows."""
    t = np.asarray(t, float)
    ok = np.isfinite(psi) & np.isfinite(delta)
    t, psi, delta = t[ok], np.asarray(psi, float)[ok], np.asarray(delta, float)[ok]
    work = stack.copy()
    t0 = float(t[0]) if t0 is None else t0
    names = ["rate", "t0"] + [f"{layer}.{o}" for o in free_optics]
    x0 = [rate_guess, t0] + [work.get(f"{layer}.{o}") for o in free_optics]
    from scipy.optimize import least_squares

    lo = [0.0, t[0] - 0.5 * (t[-1] - t[0])] + [_bounds(f"{layer}.{o}")[0] for o in free_optics]
    hi = [10.0, t[-1]] + [_bounds(f"{layer}.{o}")[1] for o in free_optics]

    def model(x):
        work.set(f"{layer}.d", 0.0)
        for o, v in zip(free_optics, x[2:]):
            work.set(f"{layer}.{o}", v)
        d = np.clip(x[0] * (t - x[1]), 0, None)
        pm, dm = np.empty(len(t)), np.empty(len(t))
        for i, di in enumerate(d):
            work.set(f"{layer}.d", di)
            p, dl = work.psi_delta(wl_nm, angle_deg)
            pm[i], dm[i] = float(p), float(dl)
        return d, pm, dm

    def fun(x):
        _, pm, dm = model(x)
        return np.r_[(pm - psi) / sigma_psi, wrap(dm - delta) / sigma_delta]

    sol = least_squares(fun, x0, bounds=(lo, hi), x_scale="jac", max_nfev=200)
    d, pm, dm = model(sol.x)
    dof = max(2 * len(t) - len(x0), 1)
    chi2 = float(np.sum(sol.fun ** 2) / dof)
    errors = {k: float("nan") for k in names}
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * chi2
        errors = dict(zip(names, map(float, np.sqrt(np.diag(cov)))))
    except np.linalg.LinAlgError:
        pass
    values = dict(zip(names, map(float, sol.x)))
    final = stack.copy()
    for o in free_optics:
        final.set(f"{layer}.{o}", values[f"{layer}.{o}"])
    final.set(f"{layer}.d", float(d[-1]))
    fr = FitResult(final, names, values, errors, chi2, float(np.sqrt(np.mean((pm - psi) ** 2))),
                   float(np.sqrt(np.mean(wrap(dm - delta) ** 2))), len(t), None, bool(sol.success),
                   sol.message)
    full_t = np.asarray(t)
    return GrowthResult(full_t, d, pm, dm, float(sol.x[0]), fr)


# --------------------------------------------------------------------------- file reader


def load_psi_delta_table(path, wavelength_nm: float | None = None,
                         angle_deg: float | None = None) -> PsiDeltaData:
    """Plain-text Ψ/Δ table (assumed format): whitespace/tab/comma/semicolon separated,
    ``#`` comments, decimal comma allowed. Columns are recognised from a header line
    (``wavelength``/``wl``/``lambda``, ``angle``, ``psi``/``Ψ``, ``delta``/``Δ``); without a header the
    order is ``[wavelength, [angle,]] psi, delta`` by column count (2, 3 or 4 columns; 2 columns need
    ``wavelength_nm`` and ``angle_deg``, 3 columns take the angle from ``angle_deg``)."""
    import re
    from pathlib import Path

    raw = Path(path).read_bytes()
    txt = None
    # utf-16 only with a BOM or zero bytes: plain ASCII of even length would also "decode" as utf-16
    utf16 = raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]
    for enc in (("utf-16",) if utf16 else ()) + ("utf-8-sig", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeError:
            continue
    rows, header = [], None
    for line in txt.replace("\r", "").split("\n"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if not re.search(r"[\s;]", s) and s.count(",") >= 1:
            parts = s.split(",")                    # comma separated, dot decimals
        else:
            parts = [p for p in re.split(r"[;\s]+", s) if p != ""]
        try:
            rows.append([float(p.replace(",", ".")) for p in parts])
        except ValueError:
            if header is None and not rows:
                header = [p.lower() for p in parts]
    if not rows:
        raise ValueError(f"{Path(path).name}: no numeric Ψ/Δ rows found")
    a = np.array([r for r in rows if len(r) == len(rows[0])], float)
    names = None
    if header and len(header) == a.shape[1]:
        def find(*keys):
            for i, h in enumerate(header):
                if any(k in h for k in keys):
                    return i
            return None
        names = {"wl": find("wavel", "lambda", "wl", "λ"), "angle": find("angle", "aoi", "theta", "winkel"),
                 "psi": find("psi", "ψ"), "delta": find("delta", "Δ")}
    if names is None or names["psi"] is None or names["delta"] is None:
        c = a.shape[1]
        names = {4: {"wl": 0, "angle": 1, "psi": 2, "delta": 3},
                 3: {"wl": 0, "angle": None, "psi": 1, "delta": 2},
                 2: {"wl": None, "angle": None, "psi": 0, "delta": 1}}.get(c)
        if names is None:
            raise ValueError(f"{Path(path).name}: expected 2–4 columns, found {c}")
    wl = a[:, names["wl"]] if names["wl"] is not None else wavelength_nm
    ang = a[:, names["angle"]] if names["angle"] is not None else angle_deg
    if wl is None or ang is None:
        raise ValueError("wavelength and angle of incidence are not in the file: enter them")
    return PsiDeltaData(wl, ang, a[:, names["psi"]], a[:, names["delta"]])
