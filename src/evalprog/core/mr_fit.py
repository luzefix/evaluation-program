"""Magnetotransport models fitted to evaluated field sweeps (GUI-independent).

* Two-band (Drude) model, fitted to ρxx(B) and ρxy(B) together::

      σxx = Σ nᵢ e μᵢ / (1 + μᵢ²B²)
      σxy = Σ sᵢ nᵢ e μᵢ² B / (1 + μᵢ²B²)        sᵢ = +1 holes, −1 electrons
      ρxx = σxx / (σxx² + σxy²),   ρxy = σxy / (σxx² + σxy²)

  (one band gives ρxx = 1/(neμ), ρxy = s·B/(ne); positive ρxy = holes).
* HLN (Hikami–Larkin–Nagaoka) for 2D weak (anti-)localisation::

      Δσ□(B) = α e²/(2π²ħ) · [ψ(1/2 + Bφ/|B|) − ln(Bφ/|B|)] + β B²,   Bφ = ħ / (4 e lφ²)

  α ≈ −1/2 per channel for weak antilocalisation, +1 for weak localisation.
* Kohler plot: MR = Δρ/ρ₀ against B/ρ₀ for several temperatures.

Units: B in T, ρ in Ω m, σ□ in S, n in m⁻³ (reported in cm⁻³), μ in m²/Vs (reported in cm²/Vs).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.special import digamma

from .lsq import inv_normal
from . import boot as bt

E = 1.602176634e-19
HBAR = 1.054571817e-34
G0 = E ** 2 / (2 * np.pi ** 2 * HBAR)        # e²/(2π²ħ) ≈ 1.233e-5 S
UOHMCM_TO_OHMM = 1e-8


# ============================================================ helpers
def symmetric_part(B, y):
    """(B, (y(B) + y(−B))/2) on the positive half, by interpolation (B sorted or not)."""
    B, y = np.asarray(B, float), np.asarray(y, float)
    o = np.argsort(B)
    B, y = B[o], y[o]
    if B.min() >= 0 or B.max() <= 0:              # one field direction only: no (anti)symmetrisation
        return np.abs(B), y
    pos = np.unique(np.abs(B[np.abs(B) <= min(B.max(), -B.min())]))
    return pos, 0.5 * (np.interp(pos, B, y) + np.interp(-pos, B, y))


def antisymmetric_part(B, y):
    B, y = np.asarray(B, float), np.asarray(y, float)
    o = np.argsort(B)
    B, y = B[o], y[o]
    if B.min() >= 0 or B.max() <= 0:              # one field direction only: no (anti)symmetrisation
        return np.abs(B), y
    pos = np.unique(np.abs(B[np.abs(B) <= min(B.max(), -B.min())]))
    return pos, 0.5 * (np.interp(pos, B, y) - np.interp(-pos, B, y))


def _errors(res):
    """1σ errors from the Jacobian of a least_squares result (residuals already weighted)."""
    J = res.jac
    dof = max(len(res.fun) - len(res.x), 1)
    s2 = float(np.sum(res.fun ** 2)) / dof
    try:
        cov = inv_normal(J) * s2
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(len(res.x), np.nan)


# ============================================================ two-band model
@dataclass
class TwoBandFit:
    kinds: tuple                 # ("h", "e") per band
    n: np.ndarray                # m^-3
    mu: np.ndarray               # m^2/Vs
    n_err: np.ndarray
    mu_err: np.ndarray
    B: np.ndarray                # field grid of the fit (T, >= 0)
    rxx: np.ndarray              # data on the grid (Ω m)
    rxy: np.ndarray
    rxx_fit: np.ndarray
    rxy_fit: np.ndarray
    rms_rel: float
    log: list = field(default_factory=list)
    x: np.ndarray | None = None  # fitted parameters: ln n, ln μ
    fix_rho0: bool = False
    boot: "bt.Boot | None" = None      # robust errors (:func:`two_band_errors`), n and μ in m^-3, m^2/Vs

    def set_boot(self, b: "bt.Boot"):
        """Replace the covariance errors by those from repeated fits."""
        nb = len(self.kinds)
        self.boot = b
        self.n_err, self.mu_err = np.asarray(b.err[:nb], float), np.asarray(b.err[nb:], float)

    def ranges(self) -> dict:
        """quantity (as in :meth:`table`) -> (16 %, 84 %) in the unit of the table; {} without boot."""
        if self.boot is None:
            return {}
        nb, b = len(self.kinds), self.boot
        q = [r[0] for r in self.table()]
        out = {}
        for i in range(nb):
            out[q[2 * i]] = (b.lo[i] * 1e-6, b.hi[i] * 1e-6)
            out[q[2 * i + 1]] = (b.lo[nb + i] * 1e4, b.hi[nb + i] * 1e4)
        return out

    def table(self):
        """Rows (quantity, value, error, unit)."""
        rows = []
        for i, k in enumerate(self.kinds):
            who = "holes" if k == "h" else "electrons"
            rows.append((f"n{i + 1} ({who})", self.n[i] * 1e-6, self.n_err[i] * 1e-6, "cm⁻³"))
            rows.append((f"μ{i + 1} ({who})", self.mu[i] * 1e4, self.mu_err[i] * 1e4, "cm²/Vs"))
        rows.append(("relative RMS of the fit", self.rms_rel, float("nan"), ""))
        return rows


def two_band_rho(B, n, mu, kinds):
    B = np.asarray(B, float)
    sxx = np.zeros_like(B)
    sxy = np.zeros_like(B)
    for ni, mi, k in zip(n, mu, kinds):
        s = 1.0 if k == "h" else -1.0
        d = 1 + (mi * B) ** 2
        sxx += ni * E * mi / d
        sxy += s * ni * E * mi ** 2 * B / d
    den = sxx ** 2 + sxy ** 2
    return sxx / den, sxy / den


def _two_band_limits(nb):
    """Physical limits of (ln n, ln μ): n 1e14 … 1e24 cm⁻³, μ 1e-2 … 1e5 cm²/Vs."""
    return (np.log(np.r_[np.full(nb, 1e20), np.full(nb, 1e-6)]),
            np.log(np.r_[np.full(nb, 1e30), np.full(nb, 10.0)]))


def _two_band_scale(rxx, rxy):
    return np.abs(rxx).max(), max(np.abs(rxy).max(), 1e-30)


def _unpack(p, nb, rho0=None):
    n, mu = np.exp(p[:nb]), np.exp(p[nb:])
    if rho0 is not None:                   # scale densities so that Σ n e μ = 1/ρ0
        n = n / (E * np.sum(n * mu) * rho0)
    return n, mu


def _two_band_resid(grid, rxx, rxy, kinds, fix_rho0, sx, sy):
    def resid(p):
        n, mu = _unpack(p, len(kinds), rxx[0] if fix_rho0 else None)
        fx, fy = two_band_rho(grid, n, mu, kinds)
        return np.concatenate([(fx - rxx) / sx, (fy - rxy) / sy])
    return resid


def fit_two_band(B_xx, rho_xx, B_xy, rho_xy, kinds=("h", "e"), bmax=None, fix_rho0=False, guess=None):
    """Fit the multi-band Drude model to ρxx (symmetrised) and ρxy (antisymmetrised) together.

    Inputs in T and Ω m, both branches or one, any order; the even / odd parts are taken and
    put on a common grid 0 … min(Bmax_xx, Bmax_xy, bmax). ``fix_rho0`` ties Σ neμ to 1/ρxx(0)."""
    bx, yx = symmetric_part(B_xx, rho_xx)
    by, yy = antisymmetric_part(B_xy, rho_xy)
    top = min(bx.max(), by.max(), bmax or np.inf)
    grid = np.linspace(0, top, 200)
    rxx = np.interp(grid, bx, yx)
    rxy = np.interp(grid, by, yy)
    if not (np.isfinite(rxx).all() and np.isfinite(rxy).all()) or top <= 0:
        raise ValueError("ρxx and ρxy do not overlap in field.")
    rho0 = rxx[0]
    nb = len(kinds)
    log = []
    # starting values: one-band Hall density from the high-field slope, mobility from ρ0
    slope = np.polyfit(grid[grid > 0.5 * top], rxy[grid > 0.5 * top], 1)[0] if top > 0 else 0.0
    n_h = 1 / (E * abs(slope)) if slope else 1e27
    mu_0 = 1 / (n_h * E * rho0)
    if guess is None:
        n0 = np.array([n_h * (1.0 if i == 0 else 0.5) for i in range(nb)])
        m0 = np.array([mu_0 * (1.0 if i == 0 else 3.0) for i in range(nb)])
    else:
        n0, m0 = map(np.asarray, guess)
    lo, hi = _two_band_limits(nb)

    def unpack(p):
        return _unpack(p, nb, rho0 if fix_rho0 else None)

    resid = _two_band_resid(grid, rxx, rxy, kinds, fix_rho0, *_two_band_scale(rxx, rxy))

    best = None
    for scale in (1.0, 0.3, 3.0, 10.0):          # a few starts: two-band fits have local minima
        p0 = np.clip(np.log(np.concatenate([n0, m0 * (scale if nb > 1 else 1)])), lo + 1e-6, hi - 1e-6)
        try:
            r = least_squares(resid, p0, bounds=(lo, hi), max_nfev=4000)
        except Exception as exc:  # noqa: BLE001
            log.append(f"start ×{scale}: {exc}")
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise ValueError("Two-band fit did not converge.")
    n, mu = unpack(best.x)
    err = _errors(best)
    n_err, mu_err = n * err[:nb], mu * err[nb:]       # errors of log parameters -> relative
    fx, fy = two_band_rho(grid, n, mu, kinds)
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    if fix_rho0:
        log.append("Σ n e μ fixed to 1/ρxx(0): density errors are approximate ('Robust errors' treats this "
                   "correctly).")
    return TwoBandFit(tuple(kinds), n, mu, n_err, mu_err, grid, rxx, rxy, fx, fy, rms, log, best.x, fix_rho0)


def two_band_errors(fit: TwoBandFit, n_fits: int = 200, seed: int = 1, max_seconds: float = 60.0) -> "bt.Boot":
    """Errors of n and μ from repeated fits (:mod:`evalprog.core.boot`); ρxx and ρxy get independent
    noise. Two bands of the same kind are matched to those of the best fit (their order is
    arbitrary). Store the result with :meth:`TwoBandFit.set_boot`."""
    nb, kinds, grid = len(fit.kinds), fit.kinds, fit.B
    lo, hi = _two_band_limits(nb)
    scale = _two_band_scale(fit.rxx, fit.rxy)
    names = [f"n{i + 1}" for i in range(nb)] + [f"mu{i + 1}" for i in range(nb)]
    best = np.log(np.r_[fit.n, fit.mu])

    def refit(data, _rng):
        r = least_squares(_two_band_resid(grid, data[0], data[1], kinds, fit.fix_rho0, *scale),
                          np.clip(fit.x, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=500)
        n, mu = _unpack(r.x, nb, data[0][0] if fit.fix_rho0 else None)
        v = np.log(np.r_[n, mu])
        if nb == 2 and kinds[0] == kinds[1]:
            swapped = v[[1, 0, 3, 2]]
            if np.sum((swapped - best) ** 2) < np.sum((v - best) ** 2):
                v = swapped
        return np.exp(v), [nm for nm, x, a, b in zip(names, r.x, lo, hi) if min(x - a, b - x) < 1e-5 * (b - a)]

    every = np.ones(len(grid), bool)
    return bt.run(names, np.r_[fit.n, fit.mu], [(fit.rxx_fit, fit.rxx - fit.rxx_fit, every),
                                                (fit.rxy_fit, fit.rxy - fit.rxy_fit, every)],
                  2 * nb - bool(fit.fix_rho0), refit, n_fits, seed, max_seconds)


# ============================================================ HLN
@dataclass
class HLNFit:
    alpha: float
    alpha_err: float
    l_phi_nm: float
    l_phi_err_nm: float
    beta: float                   # e²/(2π²ħ)/T²
    beta_err: float
    B: np.ndarray
    dsigma: np.ndarray            # units of e²/(2π²ħ)
    model: np.ndarray

    def table(self):
        return [("α", self.alpha, self.alpha_err, ""),
                ("l_φ", self.l_phi_nm, self.l_phi_err_nm, "nm"),
                ("B_φ = ħ/(4e l_φ²)", HBAR / (4 * E * (self.l_phi_nm * 1e-9) ** 2), float("nan"), "T"),
                ("β (quadratic background)", self.beta, self.beta_err, "e²/(2π²ħ)/T²")]


def hln(B, alpha, l_phi_m, beta=0.0):
    """Δσ□ in units of e²/(2π²ħ)."""
    B = np.abs(np.asarray(B, float))
    Bphi = HBAR / (4 * E * l_phi_m ** 2)
    out = np.zeros_like(B)
    nz = B > 1e-9
    x = Bphi / B[nz]
    out[nz] = alpha * (digamma(0.5 + x) - np.log(x))
    return out + beta * B ** 2


def sheet_dsigma(B, rho_xx_ohm_m, thickness_m):
    """Δσ□(B) = 1/R□(B) − 1/R□(0) in units of e²/(2π²ħ), from the symmetrised ρxx."""
    b, r = symmetric_part(B, rho_xx_ohm_m)
    sig = thickness_m / r
    return b, (sig - sig[0]) / G0


def fit_hln(B, rho_xx_ohm_m, thickness_m, bmax=None, background=True):
    b, ds = sheet_dsigma(B, rho_xx_ohm_m, thickness_m)
    m = b <= (bmax or np.inf)
    b, ds = b[m], ds[m]
    if b.size < 5:
        raise ValueError("Too few points in the field range.")

    def resid(p):
        a, ll, be = p[0], np.exp(p[1]), (p[2] if background else 0.0)
        return hln(b, a, ll, be) - ds

    best = None
    for a0 in (-0.5, 0.5, -1.0):
        for l0 in (20e-9, 100e-9, 500e-9):
            p0 = [a0, np.log(l0)] + ([0.0] if background else [])
            lo = [-5.0, np.log(1e-9)] + ([-np.inf] if background else [])
            hi = [5.0, np.log(1e-4)] + ([np.inf] if background else [])
            try:
                r = least_squares(resid, p0, bounds=(lo, hi), max_nfev=4000)
            except Exception:  # noqa: BLE001
                continue
            if best is None or r.cost < best.cost:
                best = r
    if best is None:
        raise ValueError("HLN fit did not converge.")
    err = _errors(best)
    a, ll = best.x[0], np.exp(best.x[1])
    be = best.x[2] if background else 0.0
    return HLNFit(float(a), float(err[0]), ll * 1e9, ll * 1e9 * float(err[1]), float(be),
                  float(err[2]) if background else 0.0, b, ds, hln(b, a, ll, be))


# ============================================================ Kohler
def kohler(B, rho_xx):
    """(B/ρ0, MR) on the positive half, MR = (ρ(B) − ρ0)/ρ0."""
    b, r = symmetric_part(B, rho_xx)
    rho0 = r[0]
    return b / rho0, (r - rho0) / rho0, rho0
