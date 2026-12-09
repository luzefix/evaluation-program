"""X-ray reflectivity (XRR): Parratt recursion with Névot–Croce roughness, layer model from
chemical formula + mass density, fit in a chosen 2θ range (GUI-independent).

Model (layer 0 = ambient, layers 1 … N-1 = films from the top, N = substrate)::

    kz_j = sqrt(kz0² − 4π (SLD_j − i·SLD_j·β/δ))           kz0 = q/2 = 2π/λ · sin θ
    r_j  = (kz_j − kz_j+1)/(kz_j + kz_j+1) · exp(−2 kz_j kz_j+1 σ_j²)
    X_j  = (r_j + X_j+1 e^{2i kz_j+1 d_j+1}) / (1 + r_j X_j+1 e^{2i kz_j+1 d_j+1}),  X_N = 0
    I(2θ) = I0 · footprint(θ) · |X_0|² ⊗ resolution + background

SLD = r_e · ρ_e with the electron density from the formula (f ≈ Z: no anomalous
dispersion, so fitted densities of elements with an absorption edge just below Cu Kα
(Fe, Co, Mn …) come out a few % low). Absorption enters through β/δ per layer.
Lengths in Å, densities in g/cm³, angles in degrees.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import differential_evolution, least_squares

R_E = 2.8179403262e-5          # classical electron radius in Å
N_A = 6.02214076e23

# Z and standard atomic weight
ELEMENTS = {
    "H": (1, 1.008), "He": (2, 4.0026), "Li": (3, 6.94), "Be": (4, 9.0122), "B": (5, 10.81), "C": (6, 12.011),
    "N": (7, 14.007), "O": (8, 15.999), "F": (9, 18.998), "Ne": (10, 20.180), "Na": (11, 22.990),
    "Mg": (12, 24.305), "Al": (13, 26.982), "Si": (14, 28.085), "P": (15, 30.974), "S": (16, 32.06),
    "Cl": (17, 35.45), "Ar": (18, 39.948), "K": (19, 39.098), "Ca": (20, 40.078), "Sc": (21, 44.956),
    "Ti": (22, 47.867), "V": (23, 50.942), "Cr": (24, 51.996), "Mn": (25, 54.938), "Fe": (26, 55.845),
    "Co": (27, 58.933), "Ni": (28, 58.693), "Cu": (29, 63.546), "Zn": (30, 65.38), "Ga": (31, 69.723),
    "Ge": (32, 72.630), "As": (33, 74.922), "Se": (34, 78.971), "Br": (35, 79.904), "Kr": (36, 83.798),
    "Rb": (37, 85.468), "Sr": (38, 87.62), "Y": (39, 88.906), "Zr": (40, 91.224), "Nb": (41, 92.906),
    "Mo": (42, 95.95), "Tc": (43, 98.0), "Ru": (44, 101.07), "Rh": (45, 102.91), "Pd": (46, 106.42),
    "Ag": (47, 107.87), "Cd": (48, 112.41), "In": (49, 114.82), "Sn": (50, 118.71), "Sb": (51, 121.76),
    "Te": (52, 127.60), "I": (53, 126.90), "Xe": (54, 131.29), "Cs": (55, 132.91), "Ba": (56, 137.33),
    "La": (57, 138.91), "Ce": (58, 140.12), "Pr": (59, 140.91), "Nd": (60, 144.24), "Pm": (61, 145.0),
    "Sm": (62, 150.36), "Eu": (63, 151.96), "Gd": (64, 157.25), "Tb": (65, 158.93), "Dy": (66, 162.50),
    "Ho": (67, 164.93), "Er": (68, 167.26), "Tm": (69, 168.93), "Yb": (70, 173.05), "Lu": (71, 174.97),
    "Hf": (72, 178.49), "Ta": (73, 180.95), "W": (74, 183.84), "Re": (75, 186.21), "Os": (76, 190.23),
    "Ir": (77, 192.22), "Pt": (78, 195.08), "Au": (79, 196.97), "Hg": (80, 200.59), "Tl": (81, 204.38),
    "Pb": (82, 207.2), "Bi": (83, 208.98),
}

# a few common materials: (formula, density g/cm³)
PRESETS = {
    "SrTiO3": ("SrTiO3", 5.12), "LaAlO3": ("LaAlO3", 6.52), "MgO": ("MgO", 3.58), "Al2O3": ("Al2O3", 3.99),
    "Si": ("Si", 2.33), "SiO2": ("SiO2", 2.20), "TiO2": ("TiO2", 4.23), "DyScO3": ("DyScO3", 6.9),
    "GdScO3": ("GdScO3", 6.6), "NdGaO3": ("NdGaO3", 7.57), "LSAT": ("La0.3Sr0.7Al0.65Ta0.35O3", 6.74),
    "YSZ": ("Zr0.85Y0.15O1.93", 5.9), "Pt": ("Pt", 21.45), "Au": ("Au", 19.3),
    "SrRuO3": ("SrRuO3", 6.49), "La0.7Sr0.3MnO3": ("La0.7Sr0.3MnO3", 6.4), "CaIrO3": ("CaIrO3", 8.6),
    "SrIrO3": ("SrIrO3", 8.9), "La2CuO4": ("La2CuO4", 7.05), "La1.85Sr0.15CuO4": ("La1.85Sr0.15CuO4", 6.9),
}

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)|(\()|(\))(\d*\.?\d*)")


def parse_formula(formula: str) -> dict:
    """'La0.7Sr0.3MnO3', 'Ca(OH)2' -> {element: count}."""
    stack: list[dict] = [{}]
    pos = 0
    f = formula.replace(" ", "")
    if not f:
        raise ValueError("empty formula")
    while pos < len(f):
        m = _TOKEN.match(f, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read formula '{formula}' at '{f[pos:]}'")
        el, n, op, cl, cn = m.groups()
        if el:
            if el not in ELEMENTS:
                raise ValueError(f"unknown element '{el}' in '{formula}'")
            stack[-1][el] = stack[-1].get(el, 0.0) + (float(n) if n else 1.0)
        elif op:
            stack.append({})
        else:
            if len(stack) < 2:
                raise ValueError(f"unbalanced ')' in '{formula}'")
            grp = stack.pop()
            k = float(cn) if cn else 1.0
            for e, c in grp.items():
                stack[-1][e] = stack[-1].get(e, 0.0) + c * k
        pos = m.end()
    if len(stack) != 1:
        raise ValueError(f"unbalanced '(' in '{formula}'")
    return stack[0]


def sld(formula: str, density: float) -> float:
    """Real X-ray SLD in Å⁻² (f ≈ Z) for a formula and mass density in g/cm³."""
    comp = parse_formula(formula)
    mass = sum(ELEMENTS[e][1] * n for e, n in comp.items())
    electrons = sum(ELEMENTS[e][0] * n for e, n in comp.items())
    rho_e = density / mass * N_A * electrons * 1e-24       # electrons per Å³
    return R_E * rho_e


def q_of(two_theta, wavelength):
    return 4 * np.pi / wavelength * np.sin(np.radians(np.asarray(two_theta, float) / 2))


def critical_angle(sld_value, wavelength):
    """2θ_c in degrees for a real SLD (Å⁻²)."""
    qc = 4 * np.sqrt(np.pi * sld_value)
    return 2 * np.degrees(np.arcsin(min(qc * wavelength / (4 * np.pi), 1.0)))


def parratt(q, slds, betas, d, sigma):
    """|r|² for q (Å⁻¹). ``slds``/``betas`` (β/δ): ambient, films top→bottom, substrate;
    ``d``: thicknesses of the films (Å); ``sigma``: roughness of each interface from the top
    (len = number of layers − 1)."""
    q = np.asarray(q, float)
    s = np.asarray(slds, float) * (1 - 1j * np.asarray(betas, float))
    kz0 = q / 2
    kz = np.sqrt(kz0[None, :] ** 2 - 4 * np.pi * (s[:, None] - s[0]) + 0j)
    kz = np.where(kz.imag < 0, -kz, kz)
    n = len(s)
    X = np.zeros_like(q, dtype=complex)
    for j in range(n - 2, -1, -1):
        r = (kz[j] - kz[j + 1]) / (kz[j] + kz[j + 1]) * np.exp(-2 * kz[j] * kz[j + 1] * sigma[j] ** 2)
        if j + 1 < n - 1:
            ph = np.exp(2j * kz[j + 1] * d[j])
            X = (r + X * ph) / (1 + r * X * ph)
        else:
            X = r
    return np.abs(X) ** 2


def footprint(two_theta, sample_mm, beam_mm):
    """Fraction of a rectangular beam of height ``beam_mm`` that hits a sample of length ``sample_mm``."""
    if not sample_mm or not beam_mm:
        return np.ones_like(np.asarray(two_theta, float))
    th = np.radians(np.asarray(two_theta, float) / 2)
    return np.clip(sample_mm * np.sin(th) / beam_mm, 0, 1)


# ------------------------------------------------------------------ model
PARAMS = ("rho", "d", "sigma", "beta")
PARAM_INFO = {"rho": ("ρ", "g/cm³"), "d": ("d", "Å"), "sigma": ("σ", "Å"), "beta": ("β/δ", "")}
GLOBAL = ("I0", "bkg", "offset", "res")
GLOBAL_INFO = {"I0": ("I₀ (scale)", "counts"), "bkg": ("background", "counts"), "offset": ("2θ offset", "°"),
               "res": ("resolution 2θ FWHM", "°")}


@dataclass
class Layer:
    name: str
    formula: str
    rho: float
    d: float = 0.0           # Å (ignored for the substrate)
    sigma: float = 3.0       # roughness of the top interface of this layer (Å)
    beta: float = 0.03       # β/δ

    @property
    def sld(self):
        return sld(self.formula, self.rho)


@dataclass
class Model:
    layers: list            # films from the top, then the substrate (last)
    I0: float = 1e6
    bkg: float = 1.0
    offset: float = 0.0
    res: float = 0.01
    wavelength: float = 1.5405980
    sample_mm: float = 0.0
    beam_mm: float = 0.0

    def names(self):
        """Parameter names 'layer.param' and global names."""
        out = list(GLOBAL)
        for i, L in enumerate(self.layers):
            sub = i == len(self.layers) - 1
            out += [f"{L.name}.{p}" for p in PARAMS if not (sub and p == "d")]
        return out

    def get(self, name):
        if "." not in name:
            return getattr(self, name)
        ln, p = name.rsplit(".", 1)
        return getattr(self._layer(ln), p)

    def set(self, name, value):
        if "." not in name:
            setattr(self, name, float(value))
        else:
            ln, p = name.rsplit(".", 1)
            setattr(self._layer(ln), p, float(value))

    def _layer(self, name):
        for L in self.layers:
            if L.name == name:
                return L
        raise KeyError(name)

    def reflectivity(self, q):
        slds = [0.0] + [L.sld for L in self.layers]
        betas = [0.0] + [L.beta for L in self.layers]
        d = [L.d for L in self.layers[:-1]]
        sig = [L.sigma for L in self.layers]
        return parratt(q, slds, betas, d, sig)

    def intensity(self, two_theta):
        tt = np.asarray(two_theta, float) - self.offset
        if self.res > 0:
            # Gaussian resolution in 2θ, 9-point quadrature
            g = np.linspace(-2, 2, 9)
            w = np.exp(-0.5 * g ** 2)
            w /= w.sum()
            s = self.res / 2.3548
            R = sum(wi * self.reflectivity(q_of(np.abs(tt + gi * s), self.wavelength)) for gi, wi in zip(g, w))
        else:
            R = self.reflectivity(q_of(np.abs(tt), self.wavelength))
        return self.I0 * footprint(tt, self.sample_mm, self.beam_mm) * R + self.bkg

    def profile(self, n=600):
        """(depth z in Å from the surface, real SLD in 1e-6 Å⁻²) with error-function interfaces."""
        from scipy.special import erf
        slds = [0.0] + [L.sld for L in self.layers]
        z_if = np.cumsum([0.0] + [L.d for L in self.layers[:-1]])     # interface depths
        sig = [max(L.sigma, 1e-3) for L in self.layers]
        top, bottom = -max(30.0, 4 * sig[0]), z_if[-1] + max(30.0, 4 * sig[-1])
        z = np.linspace(top, bottom, n)
        y = np.full_like(z, slds[0])
        for j, zj in enumerate(z_if):
            y += (slds[j + 1] - slds[j]) * 0.5 * (1 + erf((z - zj) / (np.sqrt(2) * sig[j])))
        return z, y * 1e6


# ------------------------------------------------------------------ fitting
@dataclass
class FitResult:
    names: list
    values: np.ndarray
    errors: np.ndarray
    chi2: float              # mean squared residual of log10(I)
    n: int
    method: str
    log: list = field(default_factory=list)


def default_bounds(name, value):
    p = name.rsplit(".", 1)[-1]
    if p == "rho":
        return 0.5 * value, 1.5 * value
    if p == "d":
        return 0.5 * value, 1.5 * value + 5
    if p == "sigma":
        return 0.0, max(3 * value, 20.0)
    if p == "beta":
        return 0.0, max(0.5, 2 * value)
    if p == "I0":
        return value / 10, value * 10
    if p == "bkg":
        return max(value / 100, 1e-6), max(value * 100, 1e-3)
    if p == "offset":
        return value - 0.05, value + 0.05
    if p == "res":
        return 0.0, max(0.1, 3 * value)
    return -np.inf, np.inf


def _log_param(name):
    return name.rsplit(".", 1)[-1] in ("I0", "bkg")


def fit(model: Model, two_theta, intensity, free: dict, lo=None, hi=None, method="local", seed=1,
        maxiter=200, callback=None) -> FitResult:
    """Fit the free parameters ``free`` = {name: (min, max)} to log10(intensity) in the given
    points (already restricted to the fit range). ``method``: 'local' (trust-region least
    squares from the current values) or 'global' (differential evolution inside the bounds,
    then local polishing). The model is updated in place."""
    tt = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    ok = np.isfinite(tt) & np.isfinite(y) & (y > 0)
    if lo is not None:
        ok &= tt >= lo
    if hi is not None:
        ok &= tt <= hi
    tt, ly = tt[ok], np.log10(y[ok])
    if tt.size < 5:
        raise ValueError("Too few points in the fit range.")
    names = list(free)
    if not names:
        raise ValueError("No free parameter: tick 'fit' for at least one parameter.")
    tr = [_log_param(n) for n in names]
    blo = np.array([np.log10(max(free[n][0], 1e-12)) if t else free[n][0] for n, t in zip(names, tr)])
    bhi = np.array([np.log10(max(free[n][1], 1e-12)) if t else free[n][1] for n, t in zip(names, tr)])
    if np.any(bhi <= blo):
        bad = [n for n, a, b in zip(names, blo, bhi) if b <= a]
        raise ValueError(f"min must be below max: {', '.join(bad)}")

    def apply(p):
        for n, t, v in zip(names, tr, p):
            model.set(n, 10 ** v if t else v)

    def resid(p):
        apply(p)
        m = model.intensity(tt)
        return np.log10(np.clip(m, 1e-30, None)) - ly

    x0 = np.array([np.log10(max(model.get(n), 1e-12)) if t else model.get(n) for n, t in zip(names, tr)])
    x0 = np.clip(x0, blo + 1e-12 * (bhi - blo), bhi - 1e-12 * (bhi - blo))
    log = []
    if method == "global":
        de = differential_evolution(lambda p: float(np.mean(resid(p) ** 2)), list(zip(blo, bhi)), seed=seed,
                                    maxiter=maxiter, popsize=15, tol=1e-7, polish=False, x0=x0,
                                    updating="deferred", callback=callback)
        log.append(f"differential evolution: {de.nit} generations, χ² = {de.fun:.4g}")
        x0 = np.clip(de.x, blo, bhi)
    r = least_squares(resid, x0, bounds=(blo, bhi), x_scale="jac", max_nfev=3000)
    apply(r.x)
    dof = max(r.fun.size - r.x.size, 1)
    s2 = float(np.sum(r.fun ** 2)) / dof
    try:
        cov = np.linalg.pinv(r.jac.T @ r.jac) * s2
        e = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        e = np.full(r.x.size, np.nan)
    vals = np.array([10 ** v if t else v for v, t in zip(r.x, tr)])
    errs = np.array([vv * np.log(10) * ee if t else ee for vv, ee, t in zip(vals, e, tr)])
    at_bound = [n for n, v, a, b in zip(names, r.x, blo, bhi) if min(v - a, b - v) < 1e-6 * (b - a)]
    if at_bound:
        log.append("at a bound (widen min/max): " + ", ".join(at_bound))
    return FitResult(names, vals, errs, float(np.mean(r.fun ** 2)), int(r.fun.size), method, log)


# ------------------------------------------------------------------ Kiessig fringes
def kiessig_thickness(two_theta, intensity, wavelength, lo=None, hi=None, qc=0.0, dmax=None):
    """Total film thickness from the Kiessig fringes by Fourier transform.

    The log intensity·q⁴ minus a smooth trend is put on a uniform grid of
    k = sqrt(q² − q_c²) (refraction-corrected) and Fourier transformed; the strongest
    component gives the thickness D. Returns (D in Å, half width of the peak in Å, (D, power) spectrum)."""
    tt = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    ok = np.isfinite(y) & (y > 0)
    if lo is not None:
        ok &= tt >= lo
    if hi is not None:
        ok &= tt <= hi
    tt, y = tt[ok], y[ok]
    q = q_of(tt, wavelength)
    keep = q > qc * 1.02
    q, y = q[keep], y[keep]
    if q.size < 20:
        raise ValueError("Too few points above the critical angle.")
    k = np.sqrt(q ** 2 - qc ** 2)
    o = np.argsort(k)
    k, ly = k[o], np.log10(y[o] * q[o] ** 4)
    n = max(256, k.size)
    kg = np.linspace(k[0], k[-1], n)
    yg = np.interp(kg, k, ly)
    yg = yg - np.polyval(np.polyfit(kg, yg, 3), kg)            # slow trend
    yg *= np.hanning(n)
    pad = 16 * n
    spec = np.abs(np.fft.rfft(yg, pad)) ** 2
    dk = kg[1] - kg[0]
    D = 2 * np.pi * np.fft.rfftfreq(pad, dk)
    span = kg[-1] - kg[0]
    use = (D > max(4 * np.pi / span, 10.0)) & (D < (dmax or np.pi / dk))
    if not use.any():
        raise ValueError("Range too short for a thickness estimate.")
    Du, Su = D[use], spec[use]
    i = int(np.argmax(Su))
    half = Su[i] / 2
    l = i
    while l > 0 and Su[l] > half:
        l -= 1
    r = i
    while r < Su.size - 1 and Su[r] > half:
        r += 1
    return float(Du[i]), float((Du[r] - Du[l]) / 2), (Du, Su)
