"""R(φ): angle scans (rotator) – AMR and planar Hall effect.

The resistance (or Hall voltage) of a sample rotated in a constant field is described by a
Fourier series in the angle,

    y(φ) = c0 + Σ_n A_n cos(n (φ − φ_n)),

with n = 2 for the anisotropic magnetoresistance (AMR, longitudinal channel) and the planar
Hall effect (PHE, transverse channel; the same 2φ term, shifted by 45° against the AMR);
n = 1 describes a misalignment of the rotation axis / the Hall of an out-of-plane component,
n = 4 higher-order anisotropy. The fit is linear (least squares on cos/sin), so it needs no
start values.

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401

# angle span (deg) from which a file counts as an angle scan
RPHI_MIN_SPAN = 5.0
RPHI_KINDS = {"AMR": "AMR (longitudinal, R_xx)", "PHE": "PHE (transverse, R_xy)"}
RPHI_ORDERS = {"2": (2,), "1+2": (1, 2), "2+4": (2, 4), "1+2+4": (1, 2, 4)}


@dataclass
class RPhiCurve:
    path: Path
    phi: np.ndarray              # deg, as measured (continuous, scan order)
    R: np.ndarray                # Ohm (1st harmonic ReZ / I)
    source: str
    T_K: float | None = None
    B_oe: float | None = None
    current_A: float | None = None
    rho_factor: float | None = None
    f_Hz: float | None = None
    meta: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)   # harmonic voltages [V] (column -> array, same order as phi)
    orientation: "Orientation | None" = None

    @property
    def key(self) -> str:
        return str(self.path) + "|phi"

    @property
    def label(self) -> str:
        return self.path.stem + " [R(φ)]"


def process_rphi(path: Path, df: pd.DataFrame, header: dict, s: Settings, log=print, note=None) -> RPhiCurve:
    """Angle scan (field and temperature constant, angle varies) of a measurement file."""
    if RE1 not in df.columns:
        raise ValueError("R(φ) file contains no ReZ 1f column.")
    I, _, _ = determine_current(df, header, s.current_source)
    f_Hz = frequency_of(header, df)
    T_K = column_mean(df, TEMP_COL)
    B_oe = column_mean(df, FIELD_COL)
    ok = np.isfinite(df[ANGLE_COL].to_numpy(float)) & np.isfinite(df[RE1].to_numpy(float))
    d = df[ok]
    if len(d) < 8:
        raise ValueError("Too few valid points in the R(φ) scan.")
    rp = RPhiCurve(path=Path(path), phi=d[ANGLE_COL].to_numpy(float), R=(d[RE1] / I).to_numpy(float),
                   source=f"measurement file, R = ReZ1f / I (I = {I:.4e} A)", T_K=T_K, B_oe=B_oe,
                   current_A=I, rho_factor=rho_factor_from(s), f_Hz=f_Hz,
                   signals={c: d[c].to_numpy(float) for c in VOLTAGE_COLS if c in d.columns},
                   orientation=getattr(s, "orientation", None))
    j, j_src = current_density(I, header, s)
    meta = base_meta(path, "Angle scan R(φ)", header, s, I, j, j_src, f_Hz, None)
    meta["Angle [deg]"] = f"{rp.phi.min():.2f} … {rp.phi.max():.2f}"
    if T_K is not None:
        meta["Temperature [K]"] = f"{T_K:.3f} ± {df[TEMP_COL].std():.3f}"
    meta["Magnetic field [T]"] = f"{(B_oe or 0) / OE_PER_T:.4g} (mean)"
    meta["Section"] = note
    rp.meta = meta
    log(f"  → angle scan: {len(rp.phi)} points, φ = {rp.phi.min():.1f} … {rp.phi.max():.1f}°, "
        f"B = {fmt((B_oe or 0) / OE_PER_T, '.3g')} T, T = {fmt(T_K, '.2f')} K (R(φ) section)")
    return rp


# ---------------------------------------------------------------- signal / binning
def rphi_signal(rp: RPhiCurve, col: str, quantity: str):
    """Signal ``col`` of an angle scan as V, R = V/I or rho. Returns (y, unit)."""
    if col not in rp.signals:
        raise ValueError("signal not present")
    v = rp.signals[col]
    if quantity == "V":
        return v, "V"
    if not rp.current_A:
        raise ValueError("no current known")
    R = v / rp.current_A
    if quantity == "R":
        return R, "Ω"
    if not rp.rho_factor:
        raise ValueError("no sample dimensions – rho cannot be calculated")
    return R * rp.rho_factor * RHO_OHM_M_TO_UOHM_CM, "µΩ cm"


def wrap_phi(phi) -> np.ndarray:
    """Angles folded into [0, 360)."""
    return np.mod(np.asarray(phi, float), 360.0)


def bin_phi(phi, y, bin_deg: float):
    """Mean and standard error of y in bins of the folded angle. Returns (phi_c, mean, sem, n)."""
    p = wrap_phi(phi)
    y = np.asarray(y, float)
    if bin_deg <= 0:
        o = np.argsort(p, kind="stable")
        return p[o], y[o], np.zeros(len(p)), np.ones(len(p), int)
    idx = np.floor(p / bin_deg).astype(int)
    out = []
    for k in np.unique(idx):
        m = idx == k
        n = int(m.sum())
        out.append((float(p[m].mean()), float(y[m].mean()),
                    float(y[m].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0, n))
    a = np.array(out, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(int)


# ---------------------------------------------------------------- Fourier fit
def fit_rphi(phi, y, orders=(2,)) -> dict:
    """Least squares y = c0 + Σ_n [a_n cos(nφ) + b_n sin(nφ)] = c0 + Σ A_n cos(n(φ − φ_n)).

    Returns c0, per order A (≥ 0) and φ (deg, 0 … 360/n) with errors, the fit function values
    at the data (``fit``), the R² and the rms residual."""
    phi = np.asarray(phi, float)
    y = np.asarray(y, float)
    ok = np.isfinite(phi) & np.isfinite(y)
    phi, y = phi[ok], y[ok]
    orders = tuple(sorted(set(int(n) for n in orders)))
    if len(phi) < 2 * len(orders) + 2:
        raise ValueError("Too few points for the angle fit.")
    x = np.deg2rad(phi)
    cols = [np.ones_like(x)]
    for n in orders:
        cols += [np.cos(n * x), np.sin(n * x)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = np.full((X.shape[1],) * 2, np.nan)
    out = {"orders": orders, "c0": float(coef[0]), "c0_err": float(np.sqrt(abs(cov[0, 0]))), "n": int(len(y)),
           "rms": float(np.sqrt(np.mean(resid ** 2))), "A": {}, "A_err": {}, "phi0": {}, "phi0_err": {}}
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out["R2"] = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    for i, n in enumerate(orders):
        a, b = coef[1 + 2 * i], coef[2 + 2 * i]
        A = float(np.hypot(a, b))
        ph = float(np.rad2deg(np.arctan2(b, a)) / n) % (360.0 / n)
        va, vb, vab = cov[1 + 2 * i, 1 + 2 * i], cov[2 + 2 * i, 2 + 2 * i], cov[1 + 2 * i, 2 + 2 * i]
        if A > 0:
            eA = np.sqrt(abs(a * a * va + b * b * vb + 2 * a * b * vab)) / A
            ePh = np.rad2deg(np.sqrt(abs(b * b * va + a * a * vb - 2 * a * b * vab)) / A ** 2) / n
        else:
            eA = ePh = float("nan")
        out["A"][n], out["A_err"][n], out["phi0"][n], out["phi0_err"][n] = A, float(eA), ph, float(ePh)
    out["coef"] = [float(c) for c in coef]
    return out


def eval_rphi(fit: dict, phi) -> np.ndarray:
    """Fit function at the angles ``phi`` (deg)."""
    x = np.deg2rad(np.asarray(phi, float))
    y = np.full_like(x, fit["c0"])
    for n in fit["orders"]:
        y = y + fit["A"][n] * np.cos(n * (x - np.deg2rad(fit["phi0"][n])))
    return y


def rphi_results(fit: dict, unit: str, kind: str = "AMR") -> list:
    """Result list (key, value, unit) of an angle fit. ``kind``: 'AMR' (longitudinal channel)
    or 'PHE' (transverse channel)."""
    res = [("R(φ) mean", fit["c0"], unit)]
    for n in fit["orders"]:
        res.append((f"A{n}φ", fit["A"][n], unit))
        res.append((f"φ{n}", fit["phi0"][n], "°"))
    A2 = fit["A"].get(2)
    if A2 is not None:
        # y = c0 + A2 cos 2(φ − φ2):  maximum (R∥) at φ2, minimum (R⊥) 90° further
        res.append(("R max", fit["c0"] + A2, unit))
        res.append(("R min", fit["c0"] - A2, unit))
        if kind == "PHE":
            res.append(("PHE amplitude", A2, unit))
        elif fit["c0"]:
            res.append(("AMR", 2 * A2 / abs(fit["c0"]) * 100.0, "%"))
    res.append(("fit rms", fit["rms"], unit))
    return res


# ---------------------------------------------------------------- plot / export
def rphi_ylabel(col: str, quantity: str) -> str:
    q = {"V": "", "R": "R ", "rho": "ρ "}.get(quantity, "")
    return f"{q}{short_name(col)}".strip()


def plot_rphi(fig: Figure, rp: RPhiCurve, col: str, quantity: str, fit: dict | None = None,
              bin_deg: float = 2.0, polar: bool = False, title: str = ""):
    y, unit = rphi_signal(rp, col, quantity)
    pc, ym, ye, _ = bin_phi(rp.phi, y, bin_deg)
    fig.clear()
    grid = np.linspace(0, 360, 721)
    lab = rphi_ylabel(col, quantity)
    if polar:
        ax = fig.add_subplot(111, projection="polar")
        ax.plot(np.deg2rad(wrap_phi(rp.phi)), y, ".", ms=2, color="0.7", label="measured")
        ax.plot(np.deg2rad(pc), ym, "o", ms=3, color="C0", label=f"{bin_deg:g}° bins" if bin_deg > 0 else "sorted")
        if fit is not None:
            ax.plot(np.deg2rad(grid), eval_rphi(fit, grid), "-", color="C3", label="fit")
        ax.set_title(f"{lab} [{unit}]" + (f"\n{title}" if title else ""))
        ax.legend(loc="lower left", bbox_to_anchor=(0.9, 0.9), fontsize=8)
        return
    ax = fig.add_subplot(111)
    ax.plot(wrap_phi(rp.phi), y, ".", ms=2, color="0.75", label="measured")
    if bin_deg > 0:
        ax.errorbar(pc, ym, yerr=ye, fmt="o", ms=3, color="C0", lw=0.8, label=f"{bin_deg:g}° bins")
    if fit is not None:
        ax.plot(grid, eval_rphi(fit, grid), "-", color="C3", lw=1.4, label="fit " + "+".join(f"{n}φ" for n in fit["orders"]))
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("angle φ (°)")
    ax.set_ylabel(f"{lab} ({unit})")
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)


def export_rphi(rp: RPhiCurve, col: str, quantity: str, fit: dict, kind: str = "AMR", bin_deg: float = 2.0,
                polar: bool = False, dpi: int = 200) -> Path:
    """Write the binned angle curve and the fit as origin CSV plus the figure. Returns the figure path."""
    y, unit = rphi_signal(rp, col, quantity)
    pc, ym, ye, nn = bin_phi(rp.phi, y, bin_deg)
    sym = {"V": "V", "R": "R", "rho": "rho"}[quantity]
    u = "µOhm cm" if unit == "µΩ cm" else unit.replace("Ω", "Ohm")
    meta = {**rp.meta, "Content": f"R(φ) angle scan, signal {short_name(col)} [{sym}], bins {bin_deg:g}°, "
                                  f"fit orders {fit['orders']}"}
    for k, v, un in rphi_results(fit, unit, kind):
        meta[f"fit {k}"] = f"{v:.6g} {un}".strip()
    stem = f"{rp.path.stem}_Rphi_{sym}"
    write_origin(out_dir(rp.path) / f"{stem}.csv", meta,
                 [("phi", "deg", "", pc), (sym, u, rp.label, ym), (f"{sym} sem", u, rp.label, ye),
                  ("n", "", "", nn), (f"{sym} fit", u, rp.label, eval_rphi(fit, pc))])
    path = img_dir(rp.path) / f"{stem}.png"
    save_figure(path, dpi, plot_rphi, rp, col, quantity, fit, bin_deg, polar, rp.path.stem)
    return path
