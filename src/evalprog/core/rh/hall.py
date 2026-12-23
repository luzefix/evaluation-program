"""Hall: subtract the normal Hall effect (R0·B [+ A·sgn(B)]), R_H and n.

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401


# ============================================================
# Hall: subtract the normal Hall effect
# ============================================================
def fit_normal_hall(res: FileResult, col: str, bmin_T: float, model: str) -> dict:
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
    coef, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    resid = y[m] - X @ coef
    return {"slope_V_per_Oe": float(coef[0]), "A_V": float(coef[1]) if model == "sat" else 0.0,
            "bmin_T": bmin_T, "model": model, "n_fit": int(m.sum()), "rms_V": float(np.sqrt(np.mean(resid ** 2)))}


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
    """Thickness (m) for R_H: from the Hall geometry if set, else the given t."""
    if res.geometry == "xy" and res.rho_factor:
        return res.rho_factor
    return t_um * 1e-6 if t_um else None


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
            fit = fit_normal_hall(res, col, bmin, model)
        except ValueError as e:
            log(f"Hall {res.path.name}: ✗ {e}")
            continue
        res.hall[col] = fit
        for q in (quantity, "R", "V"):
            try:
                sc, u = unit_scale(res, q)
                break
            except ValueError:
                continue
        if q != quantity:
            log(f"  WARNING: {res.path.name}: {QUANTITIES[quantity]} not possible, showing {QUANTITIES[q]}")
        v = res.vloop
        B = v[FIELD_COL].to_numpy(float)
        anti = v[f"{col}_antisym"].to_numpy(float)
        c = {"B": B, BRANCH: v[BRANCH].to_numpy(), "anti": anti * sc,
             "fit": (fit["slope_V_per_Oe"] * B + fit["A_V"] * np.sign(B)) * sc,
             "corr": (anti - fit["slope_V_per_Oe"] * B) * sc}

        nums = hall_numbers(res, fit, hall_thickness(res, t_um))
        name = short_name(col)
        meta = {**res.meta,
                "Content": f"Hall: {name} antisym; normal Hall effect R0·B subtracted",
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
        line = (f"Hall {res.path.name} ({name}, {HALL_MODELS[model]}, |B| ≥ {bmin:g} T, {fit['n_fit']} points): "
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
