"""R(T) curves of the harmonics files and their comparison (all harmonics).

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401


# ============================================================
# R(T) curves
# ============================================================
def make_rt(path, T, R, source, signals: dict | None = None, **kw) -> RTCurve:
    T = np.asarray(T, float)
    R = np.asarray(R, float)
    ok = np.isfinite(T) & np.isfinite(R)
    T, R = T[ok], R[ok]
    order = np.argsort(T, kind="stable")
    T, R = T[order], R[order]
    if len(T) < 5 or np.ptp(T) <= 0:
        raise ValueError("Too few valid points in the R(T) curve.")
    sig = {c: np.asarray(v, float)[ok][order] for c, v in (signals or {}).items()}
    return RTCurve(path=Path(path), T=T, R=R, source=source, signals=sig, **kw)


# ---------------------------------------------------------------- R(T) comparison (all harmonics)
RT_PARAMS = {"B": ("Field", "T"), "I": ("Current", "µA"), "f": ("Frequency", "Hz"),
             "angle": ("Angle", "°"), "idx": ("Order", "")}
RT_PARAM_LABELS = {k: v[0] for k, v in RT_PARAMS.items()}
RT_NORMS = {"none": "none", "In": "÷ Iⁿ", "ref": "÷ S(T_ref)", "dref": "(S − S(T_ref))/S(T_ref) in %"}


def rt_param_value(rt: RTCurve, key: str):
    if key == "B":
        return (rt.B_oe or 0.0) / OE_PER_T
    if key == "I":
        return rt.current_A * 1e6 if rt.current_A else None
    if key == "f":
        return rt.f_Hz
    if key == "angle":
        return rt.angle
    return None


def rt_signal(rt: RTCurve, col: str, quantity: str):
    """Signal ``col`` (a harmonic voltage column) of an R(T) curve as V, R = V/I or rho.
    Imported tables only have R (= 1st harmonic). Returns (y, unit)."""
    I = rt.current_A
    if col in rt.signals:
        v = rt.signals[col]
        if quantity == "V":
            return v, "V"
        if not I:
            raise ValueError("no current known")
        R = v / I
    elif col == RE1:
        if quantity == "V":
            if not I:
                raise ValueError("no current known – only R available")
            return rt.R * I, "V"
        R = rt.R
    else:
        raise ValueError("signal not present (imported table: only the 1st harmonic)")
    if quantity == "R":
        return R, "Ω"
    if not rt.rho_factor:
        raise ValueError("no sample dimensions – rho cannot be calculated")
    return R * rt.rho_factor * RHO_OHM_M_TO_UOHM_CM, "µΩ cm"


def rt_norm(T, y, unit, norm: str, n: float, I, T_ref: float):
    if norm == "none":
        return y, unit
    if norm == "In":
        if not I:
            raise ValueError("no current known")
        return y / I ** n, f"{unit}/A^{n:g}"
    if T_ref < T.min() or T_ref > T.max():
        raise ValueError(f"T_ref = {T_ref:g} K outside the curve ({T.min():.1f} … {T.max():.1f} K)")
    y0 = float(np.interp(T_ref, T, y))
    if not np.isfinite(y0) or y0 == 0:
        raise ValueError("S(T_ref) is 0 – cannot normalise")
    if norm == "ref":
        return y / y0, "rel."
    return 100.0 * (y - y0) / y0, "%"


def build_rt_comparison(rts: list, col: str, quantity: str, norm: str, n: float, T_ref: float,
                        param: str, window: float, deriv: bool = True):
    """Curves for the R(T) comparison: dicts res (the RTCurve), T, y, p and, with ``deriv``,
    the smoothed curve grid/val/der (local polynomial ±window)."""
    curves, skipped, units = [], [], []
    for k, rt in enumerate(rts):
        try:
            y, unit = rt_signal(rt, col, quantity)
            y, unit = rt_norm(rt.T, y, unit, norm, n, rt.current_A, T_ref)
        except ValueError as e:
            skipped.append(f"{rt.label}: {e}")
            continue
        c = {"res": rt, "T": rt.T, "y": np.asarray(y, float),
             "p": k + 1 if param == "idx" else rt_param_value(rt, param)}
        if deriv:
            c["grid"], c["val"], c["der"] = smooth_derivative(rt.T, c["y"], window)
        curves.append(c)
        units.append(unit)
    return curves, " / ".join(dict.fromkeys(units)), skipped


def rt_ylabel(col: str, quantity: str, norm: str) -> str:
    q = {"V": "", "R": "R ", "rho": "ρ "}.get(quantity, "")
    lab = f"{q}{short_name(col)}".strip()
    return {"ref": f"{lab} / {lab}(T_ref)", "dref": f"Δ{lab}/{lab}(T_ref)"}.get(norm, lab)


def plot_rt_comparison(fig: Figure, curves: list, unit: str, ylabel: str, param: str,
                       style: dict | None = None, show_der: bool = True, show_raw: bool = True,
                       offset: float = 0.0, right: dict | None = None, marks: list | None = None,
                       title: str = "", window: float = 0.5):
    """R(T) of several curves (any harmonic) in the style of the R(H) comparison: colour by a
    parameter, legend with common values on top, optional second signal on a right y-axis and
    the smoothed derivative dS/dT below. ``right``: dict curves, unit, ylabel."""
    st = {**DEFAULT_STYLE, **(style or {})}
    pname, punit = RT_PARAMS[param]
    fields = st["legend_fields"]
    plot = []
    for c in curves:
        d = {"p": c["p"], "name": c["res"].path.stem,
             "parts": curve_parts({**c, "res": _RTLegend(c["res"])}, param, fields, RT_PARAMS)}
        if show_der:
            d.update(x=c["grid"], y=c["val"], der=(c["grid"], c["der"]))
            if show_raw:
                d["raw"] = (c["T"], c["y"])
        else:
            d.update(x=c["T"], y=c["y"])
        plot.append(d)
    rt = None
    if right and right.get("curves"):
        rt = {"curves": [{"x": c["T"], "y": c["y"]} for c in right["curves"]],
              "ylabel": f"{right['ylabel']} [{right['unit']}]"}
    ps.plot_curves(fig, plot, "T [K]", f"{ylabel} [{unit}]", f"{pname} [{punit}]" if punit else pname,
                   style=st, offset=offset, right=rt, title=title,
                   deriv_label=f"d/dT [{unit}/K]  (±{window:g} K)" if show_der else None, marks=marks)
    if marks:
        fig.axes[0].set_title("red dashed: temperatures of the loaded field sweeps", fontsize=9)


class _RTLegend:
    """Adapter so that the legend fields of the R(H) comparison work for R(T) curves
    ('T' there = field B here)."""

    def __init__(self, rt: RTCurve):
        self._rt = rt
        self.path = rt.path
        self.orientation = rt.orientation
        self.T_K = None
        self.current_A = rt.current_A
        self.f_Hz = rt.f_Hz
        self.angle = rt.angle


def export_rt_comparison(lc: dict, dpi: int = 200) -> str:
    """CSV of the shown R(T) curves (smoothed, derivative) and the figure."""
    curves, unit, ylabel = lc["curves"], lc["unit"], lc["ylabel"]
    first = curves[0]["res"].path
    base = f"RT_{safe_name(short_name(lc['col']))}_{lc['quantity']}_{stamp()}"
    unit_o = unit.replace("Ω", "Ohm")
    pname, punit = RT_PARAMS[lc["param"]]
    meta = {"Content": f"R(T) comparison: {ylabel}", "Evaluated": now(), "Signal": lc["col"],
            "Normalisation": RT_NORMS[lc["norm"]], "Parameter": f"{pname} [{punit}]" if punit else pname,
            "Smoothing": f"local polynomial ±{lc['window']:g} K",
            "Measurements": "; ".join(c["res"].path.name for c in curves)}
    cols = []
    for c in curves:
        leg = c["res"].label
        if "grid" in c:
            cols += [(f"T ({c['res'].path.stem})", "K", "", c["grid"]), (ylabel, unit_o, leg, c["val"]),
                     (f"d/dT {ylabel}", f"{unit_o}/K", leg, c["der"])]
        else:
            cols += [(f"T ({c['res'].path.stem})", "K", "", c["T"]), (ylabel, unit_o, leg, c["y"])]
    write_origin(out_dir(first) / f"{base}_curves.csv", meta, cols)
    save_figure(img_dir(first, "comparison") / f"{base}.png", dpi, plot_rt_comparison,
                *lc["args"], **lc["kw"])
    return base


def load_rt_table(path: Path, col_T: int, col_R: int, rho_factor=None) -> RTCurve:
    path = Path(path)
    tab = read_numeric_table(path)
    if tab.shape[1] < max(col_T, col_R):
        raise ValueError(f"R(T) table has only {tab.shape[1]} columns.")
    src = f"table, T = column {col_T}, R = column {col_R}"
    rt = make_rt(path, tab[:, col_T - 1], tab[:, col_R - 1], src, rho_factor=rho_factor, table=True)
    rt.meta = {"Measurement": path.name, "Type": "R(T) table (imported)", "Source": src,
               "Evaluated": now(), "Temperature [K]": f"{rt.T.min():.3f} … {rt.T.max():.3f}"}
    return rt


def smooth_derivative(T: np.ndarray, y: np.ndarray, window: float, n: int = 400):
    """Smoothed curve and derivative from local polynomial fits (±window) on n grid points."""
    grid = np.linspace(T[0], T[-1], n)
    val = np.full(n, np.nan)
    der = np.full(n, np.nan)
    lo = np.searchsorted(T, grid - window, "left")
    hi = np.searchsorted(T, grid + window, "right")
    for k in range(n):
        x = T[lo[k]:hi[k]] - grid[k]
        if x.size >= 5 and np.ptp(x) > 0:
            deg = 2 if x.size >= 7 else 1
            p = np.polyfit(x, y[lo[k]:hi[k]], deg)
            val[k], der[k] = p[-1], p[-2]
    return grid, val, der


def rt_table(rt: RTCurve, quantity: str, window: float) -> dict:
    if quantity == "rho":
        if not rt.rho_factor:
            raise ValueError("no sample dimensions – rho cannot be calculated")
        y = rt.R * rt.rho_factor * RHO_OHM_M_TO_UOHM_CM
        unit = "µΩ cm"
    else:
        y = rt.R
        unit = "Ω"
    grid, val, der = smooth_derivative(rt.T, y, window)
    return {"T": rt.T, "y": y, "grid": grid, "val": val, "der": der, "unit": unit}


def rt_local_fit(rt: RTCurve, T0: float, window: float):
    """Local polynomial fit around T0 -> R(T0), dR/dT(T0) and the points used."""
    T, R = rt.T, rt.R
    if T0 < T.min() - window or T0 > T.max() + window:
        raise ValueError(f"T = {T0:.2f} K is outside the R(T) curve ({T.min():.2f} … {T.max():.2f} K).")
    mask = np.abs(T - T0) <= window
    if mask.sum() < 7:   # too few points -> take the nearest 9
        mask = np.zeros(len(T), bool)
        mask[np.argsort(np.abs(T - T0))[:min(9, len(T))]] = True
    x = T[mask] - T0
    if np.ptp(x) <= 0:
        raise ValueError("R(T) curve has no temperature variation in the fit window.")
    deg = 2 if mask.sum() >= 7 else 1
    p = np.polyfit(x, R[mask], deg)
    return float(p[-1]), float(p[-2]), mask


def export_rt(items: list, window: float, marks: list, dpi: int = 200) -> Path:
    """Write smoothed R(T)/dR/dT CSVs for each curve and one figure. Returns the figure path."""
    for rt, d in items:
        sym = "rho" if d["unit"] == "µΩ cm" else "R"
        u = "µOhm cm" if sym == "rho" else "Ohm"
        meta = {**rt.meta, "Content": f"{sym}(T) smoothed and d{sym}/dT (local polynomial fit ±{window:g} K)"}
        write_origin(out_dir(rt.path) / f"{rt.path.stem}_RT_{sym}_smoothed.csv", meta,
                     [("T", "K", "", d["grid"]), (sym, u, rt.label, d["val"]),
                      (f"d{sym}/dT", f"{u}/K", rt.label, d["der"])])
    first = items[0][0].path
    unit = items[0][1]["unit"]
    if len(items) == 1:
        path = img_dir(first) / f"{first.stem}_RT_{'rho' if unit == 'µΩ cm' else 'R'}.png"
    else:
        path = img_dir(first, "comparison") / f"RT_comparison_{stamp()}.png"
    save_figure(path, dpi, plot_rt, items, marks)
    return path
