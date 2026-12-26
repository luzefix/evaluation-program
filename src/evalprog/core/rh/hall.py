"""Hall: subtract the normal Hall effect (R0·B [+ A·sgn(B)]), R_H and n.

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from ..lsq import inv_normal
from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401


# ============================================================
# Hall: subtract the normal Hall effect
# ============================================================
def fit_normal_hall(res: FileResult, col: str, bmin_T: float, model: str) -> dict:
    """Normal Hall fit of ``col`` as measured (φ = 0). The Re/Im partner is fitted too (``partner_*``):
    the fit is linear in the signal, so :func:`rotated_hall_fit` gives the fit at any phase φ."""
    fit = _fit_normal_hall(res, col, bmin_T, model)
    pr = pair_cols(col)
    other = next((c for c in pr if c != col), None) if pr else None
    if other and f"{other}_antisym" in res.vloop.columns:
        try:
            o = _fit_normal_hall(res, other, bmin_T, model)
            fit["partner_slope_V_per_Oe"], fit["partner_A_V"] = o["slope_V_per_Oe"], o["A_V"]
            fit["partner_slope_err"] = o["slope_err"]
        except ValueError:          # partner without enough valid points: only φ = 0 is possible
            pass
    return fit


def unrotated_hall_slope(res: FileResult, col: str) -> float | None:
    """Slope (V/Oe) of the normal Hall fit of ``col`` as measured; also if only its partner was chosen."""
    if col in res.hall:
        return res.hall[col]["slope_V_per_Oe"]
    other = next((c for c in pair_cols(col) or () if c != col), None)
    return (res.hall.get(other) or {}).get("partner_slope_V_per_Oe")


def rotated_hall_fit(res: FileResult, col: str, phi_deg: float | None = None) -> dict:
    """Normal Hall fit of ``col`` in the phase φ of the measurement (default: ``hall_phi``)."""
    fit = dict(res.hall[col])
    if phi_deg is None:
        phi_deg = res.hall_phi.get(pair_key(col), 0.0) if pair_cols(col) else 0.0
    if phi_deg:
        if "partner_slope_V_per_Oe" not in fit:
            raise ValueError("Phase rotation needs a Re/Im (or in-phase/quadrature) signal with its partner.")
        c, s = np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))
        sgn = 1.0 if col == pair_cols(col)[0] else -1.0         # Re' = Re·c + Im·s, Im' = Im·c − Re·s
        for k in ("slope_V_per_Oe", "A_V"):
            fit[k] = float(fit[k] * c + sgn * fit[f"partner_{k}"] * s)
        fit["slope_err"] = float(np.hypot(fit.get("slope_err", np.nan) * c, fit.get("partner_slope_err", np.nan) * s))
        fit.pop("rms_V", None)                                  # belongs to the unrotated signal
    fit["phi_deg"] = float(phi_deg)
    return {k: v for k, v in fit.items() if not k.startswith("partner_")}


def lstsq_errors(X, y, copies: float = 1.0):
    """(coefficients, standard errors) of y = X·p. ``copies``: how often every independent value is
    in the data (antisymmetrised loops hold each one twice)."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) / copies - X.shape[1]
    if dof <= 0:
        return coef, np.full(X.shape[1], np.nan)
    s2 = float(np.sum((y - X @ coef) ** 2)) / copies / dof
    return coef, np.sqrt(np.clip(np.diag(inv_normal(X)), 0, None) * copies * s2)


def _fit_normal_hall(res: FileResult, col: str, bmin_T: float, model: str) -> dict:
    v = res.vloop
    key = f"{col}_antisym"
    if key not in v.columns:
        raise ValueError("Signal not present.")
    B = v[FIELD_COL].to_numpy(float)
    y = v[key].to_numpy(float)
    m = (np.abs(B) >= bmin_T * OE_PER_T) & np.isfinite(y)
    if model == "sat":
        if (m & (B > 0)).sum() < 2 or (m & (B < 0)).sum() < 2:
            raise ValueError(f"Too few points with |B| ≥ {bmin_T:g} T for the fit.")
        X = np.column_stack([B[m], np.sign(B[m])])
    else:
        if m.sum() < 3:
            raise ValueError(f"Too few points with |B| ≥ {bmin_T:g} T for the fit.")
        X = B[m][:, None]
    coef, err = lstsq_errors(X, y[m], 2.0)
    resid = y[m] - X @ coef
    return {"slope_V_per_Oe": float(coef[0]), "A_V": float(coef[1]) if model == "sat" else 0.0,
            "slope_err": float(err[0]), "bmin_T": bmin_T, "model": model, "n_fit": int(m.sum()), "rms_V": float(np.sqrt(np.mean(resid ** 2)))}


def hall_numbers(res: FileResult, fit: dict, t_m) -> dict:
    out = {"dVxy/dB [V/T]": fit["slope_V_per_Oe"] * OE_PER_T}
    if res.resistive or res.current_A:           # old LabVIEW files hold Ω already
        Rs = out["dVxy/dB [V/T]"] / (1.0 if res.resistive else res.current_A)
        out["dRxy/dB [Ohm/T]"] = Rs
        if t_m:
            RH = Rs * t_m                      # Ohm m / T = m^3 / C
            out["R_H [m^3/C]"] = RH
            out["R_H [cm^3/C]"] = RH * 1e6
            if RH != 0:
                out["n [cm^-3]"] = 1.0 / (E_CHARGE * abs(RH)) * 1e-6
                out["Type"] = "holes (R_H > 0)" if RH > 0 else "electrons (R_H < 0)"
    return out


def hall_thickness(res: FileResult, t_um: float | None):
    """Thickness (m) for R_H: from the Hall geometry if set, else the given t (µm, or f(res) -> µm)."""
    if res.geometry == "xy" and res.rho_factor:
        return res.rho_factor
    t_um = t_um(res) if callable(t_um) else t_um
    return t_um * 1e-6 if t_um else None


def hall_item(res: FileResult, col: str, quantity: str):
    """Curves for :func:`plot_hall` in the phase of the measurement: (c, unit, quantity used).
    Without a normal Hall fit only the signal itself (``fit`` and ``corr`` are None)."""
    for q in (quantity, "R", "V"):
        try:
            sc, u = unit_scale(res, q)
            break
        except ValueError:
            continue
    B, br, anti, _ = get_curve(res, col, "antisym", q)
    c = {"B": B, BRANCH: br, "anti": anti, "fit": None, "corr": None,
         "phi": res.hall_phi.get(pair_key(col), 0.0) if pair_cols(col) else 0.0}
    if col in res.hall:
        f = rotated_hall_fit(res, col)
        c["fit"] = (f["slope_V_per_Oe"] * B + f["A_V"] * np.sign(B)) * sc
        c["corr"] = anti - f["slope_V_per_Oe"] * B * sc
    return c, u, q


def run_hall(sel: list, col: str, bmin: float, model: str, quantity: str, t_um=None,
             dpi: int = 200, log=print):
    """Fit and subtract the normal Hall effect for several sweeps; writes CSVs and a
    figure. Returns (items for plot_hall, unit)."""
    items, unit = [], None
    for res in sel:
        if res.geometry != "xy":
            log(f"  Note: {res.path.name} was evaluated with longitudinal geometry "
                f"(evaluate as Hall for rho_xy).")
        try:
            res.hall[col] = fit_normal_hall(res, col, bmin, model)
            fit = rotated_hall_fit(res, col)        # in the phase φ set for this measurement
            c, u, q = hall_item(res, col, quantity)
        except ValueError as e:
            res.hall.pop(col, None)
            log(f"Hall {res.path.name}: ✗ {e}")
            continue
        sc = unit_scale(res, q)[0]
        if q != quantity:
            log(f"  WARNING: {res.path.name}: {QUANTITIES[quantity]} not possible, showing {QUANTITIES[q]}")
        B = c["B"]
        nums = hall_numbers(res, fit, hall_thickness(res, t_um))
        name = short_name(col)
        meta = {**res.meta,
                "Content": f"Hall: {name} antisym; normal Hall effect R0·B subtracted",
                "Phase rotation [deg]": f"{c['phi']:g}" if c["phi"] else None,
                "Fit model": f"{HALL_MODELS[model]} for |B| ≥ {bmin:g} T ({fit['n_fit']} points)",
                f"R0 slope [{u}/T]": f"{fit['slope_V_per_Oe'] * OE_PER_T * sc:.6g}",
                f"A saturation anomalous [{u}]": f"{fit['A_V'] * sc:.6g}" if model == "sat" else None,
                "R_H [cm^3/C]": fmt(nums.get("R_H [cm^3/C]"), ".6g"),
                "n [cm^-3]": fmt(nums.get("n [cm^-3]"), ".4e"),
                "Carriers": nums.get("Type")}
        unit_o = u.replace("Ω", "Ohm")
        write_origin(out_dir(res.path) / f"{res.path.stem}_hall_{safe_name(name)}.csv", meta,
                     field_columns(B) + [("Field", "Oe", "", B), ("Branch", "", "", c[BRANCH]),
                                         (f"{name} antisym", unit_o, res.tag, c["anti"]),
                                         ("Fit R0·B + A·sgn(B)", unit_o, res.tag, c["fit"]),
                                         (f"{name} antisym − R0·B", unit_o, res.tag, c["corr"])])
        line = (f"Hall {res.path.name} ({name}, φ = {c['phi']:g}°, {HALL_MODELS[model]}, |B| ≥ {bmin:g} T, {fit['n_fit']} points): "
                f"R₀ slope = {fit['slope_V_per_Oe'] * OE_PER_T * sc:.4g} {u}/T")
        if model == "sat":
            line += f", A (saturation, anomalous) = {fit['A_V'] * sc:.4g} {u}"
        log(line)
        if "R_H [cm^3/C]" in nums:
            log(f"  R_H = {nums['R_H [cm^3/C]']:.4g} cm³/C, n = {nums.get('n [cm^-3]', float('nan')):.3e} cm⁻³ "
                f"→ {nums.get('Type', '')} (sign depends on the contact orientation)")
        elif "dRxy/dB [Ohm/T]" in nums:
            log("  enter the thickness t for R_H and n")
        if unit is None:
            unit = u
        if u != unit:
            log(f"  {res.path.name} not in the plot (different unit)")
            continue
        items.append((res, c))
    if items:
        first = items[0][0].path
        if len(items) == 1:
            path = img_dir(first) / f"{first.stem}_hall_{safe_name(short_name(col))}.png"
        else:
            path = img_dir(first, "comparison") / f"Hall_comparison_{stamp()}.png"
        save_figure(path, dpi, plot_hall, items, unit, bmin, col)
    return items, unit
