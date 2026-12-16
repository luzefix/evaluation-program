"""AC susceptibility of the MPMS3 AC option: chi'(T, f, H_dc), peak analysis, Cole-Cole.

GUI-independent. Data come from :class:`~evalprog.core.mpms.io.MPMSData` (columns ``freq``,
``ac_amp``, ``m_real`` = M', ``m_imag`` = M'' in emu, or ``chi_real`` / ``chi_imag``).

Conventions
-----------
* chi = M_ac / h_ac with the drive amplitude h_ac in Oe (CGS: emu/Oe).
* ``tau = 1 / (2 pi f)``; the freezing / blocking temperature T_p is the maximum of chi'
  (or chi'') at each frequency.
* Mydosh parameter  phi = dT_p / (T_p dlog10 f)  (slope of T_p vs log10 f over its mean).
* Arrhenius  f = f0 exp(-Ea / (kB T_p));  Vogel-Fulcher  f = f0 exp(-Ea / (kB (T_p - T0))).
* Cole-Cole (generalised Debye)  chi*(w) = chi_S + (chi_T - chi_S) / (1 + (i w tau)^(1 - alpha)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .units import SampleGeometry

N_A = 6.02214076e23

# quantity -> (unit text, needs)  needs: None | 'volume' | 'mass' | 'mol'
CHI_QUANTITIES = {
    "chi (emu/Oe)": ("emu/Oe", None),
    "chi (emu/(cm³ Oe)) [CGS volume]": ("emu/(cm^3 Oe)", "volume"),
    "chi (SI volume, dimensionless)": ("1", "volume"),
    "chi (emu/(g Oe))": ("emu/(g Oe)", "mass"),
    "chi (m³/kg)": ("m^3/kg", "mass"),
    "chi (emu/(mol Oe))": ("emu/(mol Oe)", "mol"),
    "chi (m³/mol)": ("m^3/mol", "mol"),
    "M' (emu)  [no division by h_ac]": ("emu", None),
}

MODES = {   # mode: (x role, group role, filter role)
    "T": ("temperature", "freq", "field"),
    "f": ("freq", "temperature", "field"),
    "H": ("field", "freq", "temperature"),
}
AXIS_LABEL = {"temperature": "T (K)", "freq": "f (Hz)", "field": "H_dc (Oe)"}


# ------------------------------------------------------------------ columns
def has_ac(d) -> bool:
    c = d.columns
    return bool(c.get("freq") and (c.get("m_real") or c.get("chi_real")))


@dataclass
class ACSeries:
    """One group of the AC data: constant ``group`` value (e.g. one frequency), sorted by ``x``."""

    mode: str                    # 'T', 'f' or 'H'
    group: float                 # value of the grouping variable (f in Hz, T in K or H in Oe)
    x: np.ndarray
    mr: np.ndarray               # M' (emu) or chi' (emu/Oe, see ``is_chi``)
    mi: np.ndarray
    mr_err: np.ndarray | None
    mi_err: np.ndarray | None
    T: np.ndarray
    H: np.ndarray
    f: np.ndarray
    amp: np.ndarray              # drive amplitude (Oe), NaN if unknown
    is_chi: bool = False         # mr/mi already are susceptibilities in emu/Oe
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.x)

    @property
    def label(self) -> str:
        return {"T": f"{self.group:g} Hz", "f": f"{self.group:.4g} K", "H": f"{self.group:g} Hz"}[self.mode]


# ------------------------------------------------------------------ grouping
def cluster_values(v, tol) -> np.ndarray:
    """Cluster centres of a 1-d array; values closer than ``tol(first value of the cluster)``
    to the first value of a cluster belong to it. ``tol``: callable or number."""
    v = np.sort(np.asarray(v, float)[np.isfinite(v)])
    if v.size == 0:
        return np.array([])
    tf = tol if callable(tol) else (lambda _x: tol)
    groups, cur = [], [v[0]]
    for x in v[1:]:
        if x - cur[0] <= tf(cur[0]):
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    return np.array([float(np.median(g)) for g in groups])


def default_tol(role):
    if role == "freq":
        return lambda x: 0.02 * np.abs(x) + 1e-9
    if role == "temperature":
        return lambda x: np.maximum(0.15, 0.01 * np.abs(x))
    return lambda x: np.maximum(2.0, 0.005 * np.abs(x))      # field


def _assign(values, centres, tol) -> np.ndarray:
    """Index of the cluster centre each value belongs to (-1 if none within tol)."""
    out = np.full(len(values), -1, int)
    if len(centres) == 0:
        return out
    tf = tol if callable(tol) else (lambda _x: tol)
    d = np.abs(values[:, None] - centres[None, :])
    j = np.argmin(d, axis=1)
    ok = np.isfinite(values) & (d[np.arange(len(values)), j] <= np.maximum(tf(centres[j]), 1e-12) * 1.01)
    out[ok] = j[ok]
    return out


def _arr(d, role, n):
    c = d.col(role)
    return c if c is not None else np.full(n, np.nan)


def distinct(d, role, tol=None) -> np.ndarray:
    """Distinct values (cluster centres) of ``freq`` / ``temperature`` / ``field`` in a file."""
    v = d.col(role)
    return cluster_values(v, tol or default_tol(role)) if v is not None else np.array([])


def build_series(d, mode: str = "T", filt: float | None = None, tol: dict | None = None,
                 min_points: int = 2) -> list[ACSeries]:
    """Split the AC data of ``d`` into series for ``mode``:

    * ``'T'``: chi(T), one series per frequency, at DC field ``filt`` (Oe; None = all fields)
    * ``'f'``: chi(f), one series per temperature, at DC field ``filt``
    * ``'H'``: chi(H_dc), one series per frequency, at temperature ``filt`` (K)
    """
    if not has_ac(d):
        raise ValueError("No AC columns (frequency, M', M'') in this file.")
    xr, gr, fr = MODES[mode]
    tol = {**{r: default_tol(r) for r in ("freq", "temperature", "field")}, **(tol or {})}
    n = len(d.table)
    vals = {r: _arr(d, r, n) for r in ("temperature", "freq", "field")}
    is_chi = not d.columns.get("m_real")
    mr = _arr(d, "chi_real" if is_chi else "m_real", n)
    mi = _arr(d, "chi_imag" if is_chi else "m_imag", n)
    mre = d.col("m_real_err") if not is_chi else None
    mie = d.col("m_imag_err") if not is_chi else None
    amp = _arr(d, "ac_amp", n)
    ok = np.isfinite(vals[xr]) & np.isfinite(vals[gr]) & np.isfinite(mr) & np.isfinite(mi)
    if filt is not None and np.isfinite(filt):
        ok &= np.abs(vals[fr] - filt) <= tol[fr](filt)
    centres = cluster_values(vals[gr][ok], tol[gr])
    idx = _assign(vals[gr], centres, tol[gr])
    out = []
    for gi, g in enumerate(centres):
        sel = ok & (idx == gi)
        if sel.sum() < min_points:
            continue
        order = np.argsort(vals[xr][sel], kind="stable")

        def take(a):
            return None if a is None else a[sel][order]
        out.append(ACSeries(mode=mode, group=float(g), x=take(vals[xr]), mr=take(mr), mi=take(mi),
                            mr_err=take(mre), mi_err=take(mie), T=take(vals["temperature"]),
                            H=take(vals["field"]), f=take(vals["freq"]), amp=take(amp), is_chi=is_chi))
    return out


# ------------------------------------------------------------------ normalisation
def chi_convert(s: ACSeries, quantity: str, geom: SampleGeometry | None = None, molar_mass: float = 0.0,
                amp_oe: float = 0.0):
    """chi', chi'' (and errors) of a series in the requested unit.

    ``amp_oe`` > 0 overrides the drive amplitude of the file. Returns (chi', chi'', err', err'').
    Raises ValueError if the amplitude or the sample size needed is missing."""
    unit, needs = CHI_QUANTITIES[quantity]
    g = geom or SampleGeometry()
    if quantity.startswith("M'"):
        f = np.ones_like(s.mr)
    elif s.is_chi:
        f = np.ones_like(s.mr)
    else:
        h = np.full(s.n, amp_oe) if amp_oe > 0 else np.asarray(s.amp, float)
        if not np.all(np.isfinite(h)) or np.any(h <= 0):
            raise ValueError("AC drive amplitude unknown: enter it manually (Oe).")
        f = 1.0 / h
    k = 1.0
    if needs == "volume":
        v = g.volume_cm3_eff()
        if v <= 0:
            raise ValueError("Enter film thickness and area or a volume (sample geometry).")
        k = 1.0 / v
        if "SI" in quantity:
            k *= 4 * np.pi
    elif needs == "mass":
        if g.mass_mg <= 0:
            raise ValueError("Enter the sample mass (sample geometry).")
        k = 1.0 / (g.mass_mg * 1e-3)                     # emu/(g Oe)
        if "m³/kg" in quantity:
            k *= 4 * np.pi * 1e-3
    elif needs == "mol":
        if g.mass_mg <= 0 or molar_mass <= 0:
            raise ValueError("Enter sample mass and molar mass (sample geometry).")
        k = molar_mass / (g.mass_mg * 1e-3)              # emu/(mol Oe) per emu/Oe
        if "m³/mol" in quantity:
            k *= 4 * np.pi * 1e-6
    fk = f * k
    e1 = s.mr_err * fk if s.mr_err is not None else None
    e2 = s.mi_err * fk if s.mi_err is not None else None
    return s.mr * fk, s.mi * fk, e1, e2


def chi_unit(quantity: str) -> str:
    return CHI_QUANTITIES[quantity][0]


# ------------------------------------------------------------------ peaks
@dataclass
class PeakResult:
    t_peak: float = float("nan")
    value: float = float("nan")
    index: int = -1


def find_peak(T, y, t_range=None, n_fit: int = 3, smooth: int = 1) -> PeakResult:
    """Maximum of ``y(T)`` inside ``t_range``; refined by a parabola through ``2 n_fit + 1`` points
    around the maximum (``smooth``: odd moving-average width applied before the search)."""
    T, y = np.asarray(T, float), np.asarray(y, float)
    sel = np.isfinite(T) & np.isfinite(y)
    if t_range is not None:
        lo, hi = sorted(t_range)
        sel &= (T >= lo) & (T <= hi)
    if sel.sum() < 5:
        raise ValueError("Fewer than 5 points in the temperature window.")
    idx = np.flatnonzero(sel)
    o = np.argsort(T[idx])
    idx = idx[o]
    t, v = T[idx], y[idx]
    vs = v
    if smooth > 1:
        k = int(smooth) | 1
        vs = np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    i = int(np.argmax(vs))
    if i in (0, len(t) - 1):
        raise ValueError("Maximum lies at the edge of the window – no peak inside the range.")
    a, b = max(0, i - n_fit), min(len(t), i + n_fit + 1)
    if b - a >= 3:
        c = np.polyfit(t[a:b] - t[i], vs[a:b], 2)
        if c[0] < 0:
            dt = -c[1] / (2 * c[0])
            if abs(dt) <= (t[b - 1] - t[a]):
                return PeakResult(float(t[i] + dt), float(np.polyval(c, dt)), int(idx[i]))
    return PeakResult(float(t[i]), float(vs[i]), int(idx[i]))


# ------------------------------------------------------------------ frequency dependence of T_p
@dataclass
class MydoshResult:
    phi: float = float("nan")
    slope: float = float("nan")          # dT_p / dlog10 f (K per decade)
    t_mean: float = float("nan")
    n: int = 0


def mydosh(f, tp) -> MydoshResult:
    """Mydosh parameter phi = (dT_p / dlog10 f) / <T_p> from a linear fit of T_p vs log10 f."""
    f, tp = np.asarray(f, float), np.asarray(tp, float)
    ok = np.isfinite(f) & np.isfinite(tp) & (f > 0)
    if ok.sum() < 2 or np.ptp(np.log10(f[ok])) <= 0:
        raise ValueError("Need peak positions at two or more different frequencies.")
    x = np.log10(f[ok])
    slope = float(np.polyfit(x, tp[ok], 1)[0])
    tm = float(np.mean(tp[ok]))
    return MydoshResult(phi=slope / tm, slope=slope, t_mean=tm, n=int(ok.sum()))


@dataclass
class RelaxFit:
    model: str = ""
    f0: float = float("nan")             # attempt frequency (Hz)
    tau0: float = float("nan")           # 1 / (2 pi f0) (s)
    ea_k: float = float("nan")           # E_a / kB (K)
    t0: float = 0.0                      # Vogel-Fulcher temperature (K)
    r2: float = float("nan")
    n: int = 0
    ea_ev: float = float("nan")

    def freq(self, T):
        T = np.asarray(T, float)
        return self.f0 * np.exp(-self.ea_k / (T - self.t0))


KB_EV = 8.617333262e-5


def _lin(x, y):
    p = np.polyfit(x, y, 1)
    res = y - np.polyval(p, x)
    ss = float(np.sum((y - y.mean()) ** 2))
    return p, (1 - float(np.sum(res ** 2)) / ss) if ss > 0 else float("nan"), float(np.sum(res ** 2))


def arrhenius_fit(f, tp) -> RelaxFit:
    """f = f0 exp(-Ea/(kB T_p)): linear fit of ln f vs 1/T_p."""
    f, tp = np.asarray(f, float), np.asarray(tp, float)
    ok = np.isfinite(f) & np.isfinite(tp) & (f > 0) & (tp > 0)
    if ok.sum() < 3:
        raise ValueError("Arrhenius fit needs at least 3 frequencies.")
    p, r2, _ = _lin(1.0 / tp[ok], np.log(f[ok]))
    return RelaxFit("Arrhenius", f0=float(np.exp(p[1])), tau0=float(1 / (2 * np.pi * np.exp(p[1]))),
                    ea_k=float(-p[0]), t0=0.0, r2=r2, n=int(ok.sum()), ea_ev=float(-p[0]) * KB_EV)


def vogel_fulcher_fit(f, tp) -> RelaxFit:
    """f = f0 exp(-Ea/(kB (T_p - T0))): for every T0 the ln f vs 1/(T_p - T0) fit is linear; T0 from
    a bounded 1-d minimisation of the residual (0 <= T0 < min T_p)."""
    from scipy.optimize import minimize_scalar
    f, tp = np.asarray(f, float), np.asarray(tp, float)
    ok = np.isfinite(f) & np.isfinite(tp) & (f > 0) & (tp > 0)
    if ok.sum() < 4:
        raise ValueError("Vogel–Fulcher fit (3 parameters) needs at least 4 frequencies.")
    t, lf = tp[ok], np.log(f[ok])

    def cost(t0):
        return _lin(1.0 / (t - t0), lf)[2]
    hi = 0.999 * float(t.min())
    grid = np.linspace(0, hi, 60)
    c = [cost(g) for g in grid]
    j = int(np.argmin(c))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    t0 = float(minimize_scalar(cost, bounds=(a, b), method="bounded").x) if b > a else float(grid[j])
    p, r2, _ = _lin(1.0 / (t - t0), lf)
    return RelaxFit("Vogel-Fulcher", f0=float(np.exp(p[1])), tau0=float(1 / (2 * np.pi * np.exp(p[1]))),
                    ea_k=float(-p[0]), t0=t0, r2=r2, n=int(ok.sum()), ea_ev=float(-p[0]) * KB_EV)


# ------------------------------------------------------------------ isotherms and Cole-Cole
def at_temperature(series: list[ACSeries], T: float, quantity_fn=None):
    """chi'(f), chi''(f) at temperature ``T`` by linear interpolation of T-sweeps (one series per
    frequency). ``quantity_fn(series) -> (chi', chi'', ...)`` converts the units. Frequencies whose
    sweep does not cover ``T`` are skipped. Returns (f, chi', chi'')."""
    fs, cr, ci = [], [], []
    for s in series:
        if s.mode != "T":
            raise ValueError("at_temperature needs chi(T) series (one per frequency).")
        lo, hi = float(np.nanmin(s.x)), float(np.nanmax(s.x))
        if not lo <= T <= hi:
            continue
        a, b = (quantity_fn(s)[:2] if quantity_fn else (s.mr, s.mi))
        fs.append(s.group)
        cr.append(float(np.interp(T, s.x, a)))
        ci.append(float(np.interp(T, s.x, b)))
    o = np.argsort(fs)
    return np.array(fs)[o], np.array(cr)[o], np.array(ci)[o]


@dataclass
class ColeColeResult:
    chi_s: float = float("nan")
    chi_t: float = float("nan")
    tau: float = float("nan")            # s
    alpha: float = float("nan")          # 0 = Debye, -> 1 broad distribution
    rms: float = float("nan")
    n: int = 0


def cole_cole_fit(f, chi_r, chi_i, fix_chi_s: float | None = None) -> ColeColeResult:
    """Fit chi'(f) + i chi''(f) with the generalised Debye (Cole-Cole) function; chi'' > 0 is the
    loss part, i.e. chi* = chi' - i chi''. Needs >= 4 frequencies."""
    from scipy.optimize import least_squares
    f, cr, ci = (np.asarray(a, float) for a in (f, chi_r, chi_i))
    ok = np.isfinite(f) & np.isfinite(cr) & np.isfinite(ci) & (f > 0)
    if ok.sum() < 4:
        raise ValueError("Cole–Cole fit needs at least 4 frequencies at one temperature.")
    f, cr, ci = f[ok], cr[ok], ci[ok]
    w = 2 * np.pi * f
    scale = max(float(np.max(np.abs(cr))), float(np.max(np.abs(ci))), 1e-30)

    def model(p):
        cs = fix_chi_s if fix_chi_s is not None else p[3]
        chi = cs + (p[0] - cs) / (1 + (1j * w * np.exp(p[1])) ** (1 - p[2]))
        return chi.real, -chi.imag

    def resid(p):
        r, i = model(p)
        return np.concatenate([(r - cr), (i - ci)]) / scale
    j = int(np.argmax(ci))
    tau0 = 1 / (2 * np.pi * f[j]) if 0 < j < len(f) - 1 else 1 / (2 * np.pi * np.sqrt(f[0] * f[-1]))
    p0 = [float(cr.max()), np.log(tau0), 0.2, float(cr.min())]
    lb = [-np.inf, np.log(1e-12), 0.0, -np.inf]
    ub = [np.inf, np.log(1e6), 0.999, np.inf]
    sol = least_squares(resid, p0, bounds=(lb, ub))
    p = sol.x
    cs = fix_chi_s if fix_chi_s is not None else float(p[3])
    return ColeColeResult(chi_s=cs, chi_t=float(p[0]), tau=float(np.exp(p[1])), alpha=float(p[2]),
                          rms=float(np.sqrt(np.mean(sol.fun ** 2)) * scale), n=int(len(f)))


def cole_cole_curve(r: ColeColeResult, f):
    """(chi', chi'') of the fitted function."""
    w = 2 * np.pi * np.asarray(f, float)
    chi = r.chi_s + (r.chi_t - r.chi_s) / (1 + (1j * w * r.tau) ** (1 - r.alpha))
    return chi.real, -chi.imag
