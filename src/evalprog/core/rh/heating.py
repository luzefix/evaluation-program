"""Heating from the 3rd harmonic: dT_2w(B) = 2 |V_3f| / (I |dR/dT|).

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401


# ============================================================
# Heating from the 3rd harmonic
# ============================================================
def r1f_at_zero(res: FileResult):
    v = res.vloop
    key = f"{RE1}_sym"
    if key not in v.columns or not (res.resistive or res.current_A):
        return None
    B = v[FIELD_COL].to_numpy()
    return float(v[key].to_numpy()[np.argmin(np.abs(B))] / (1.0 if res.resistive else res.current_A))


def pick_rt(res: FileResult, rts: list) -> RTCurve:
    """Matching R(T) curve: covers T, same resistance (= same contacts), same angle,
    smallest field."""
    if res.T_K is None:
        raise ValueError("This measurement has no temperature column.")
    cands = [rt for rt in rts if rt.T.min() - 0.5 <= res.T_K <= rt.T.max() + 0.5]
    if not cands:
        raise ValueError(f"No loaded R(T) curve covers T = {res.T_K:.2f} K.")
    R1 = r1f_at_zero(res)

    def score(rt):
        dev = 0.0
        if R1:
            dev = abs(np.interp(res.T_K, rt.T, rt.R) - R1) / abs(R1)
        da = abs(rt.angle - res.angle) if rt.angle is not None and res.angle is not None else 0.0
        db = abs(rt.B_oe) if rt.B_oe is not None else 0.0
        return (dev > 0.2, round(da), db, dev)

    return min(cands, key=score)


def heating_analysis(res: FileResult, rt: RTCurve, window: float):
    if res.current_A is None:
        raise ValueError("No current known for this measurement (header / current columns).")
    if res.T_K is None:
        raise ValueError("This measurement has no temperature column.")
    v = res.vloop
    for c in (RE3, IM3):
        if f"{c}_sym" not in v.columns:
            raise ValueError("The measurement contains no 3rd harmonic.")

    R0, dRdT, mask = rt_local_fit(rt, res.T_K, window)
    if not np.isfinite(dRdT) or dRdT == 0:
        raise ValueError("dR/dT ≈ 0 – heating cannot be determined from the 3f signal.")

    I = res.current_A
    re_s = v[f"{RE3}_sym"].to_numpy()
    im_s = v[f"{IM3}_sym"].to_numpy()
    V3 = np.hypot(re_s, im_s)
    out = pd.DataFrame({
        FIELD_COL: v[FIELD_COL].to_numpy(),
        BRANCH: v[BRANCH].to_numpy(),
        "|V3f| sym [V]": V3,
        "dT_2w [K]": 2.0 * V3 / (I * abs(dRdT)),
        "Phase 3f [deg]": np.degrees(np.arctan2(im_s, re_s)),
    })
    fit = {"T0": res.T_K, "R0": R0, "dRdT": dRdT, "I": I, "mask": mask, "R_1f": r1f_at_zero(res)}
    return out, fit


def run_heating(targets: list, rts: list, window: float, fixed_rt: RTCurve | None = None,
                dpi: int = 200, log=print, write_summary=False):
    """Heating analysis for several sweeps, with CSV/figure output. Returns (summary rows,
    last (res, rt, out, fit) or None)."""
    summary, last = [], None
    for res in targets:
        try:
            rt = fixed_rt or pick_rt(res, rts)
            out, fit = heating_analysis(res, rt, window)
        except ValueError as e:
            log(f"Heating {res.path.name}: ✗ {e}")
            continue
        res.heating = out
        dT = out["dT_2w [K]"].to_numpy()
        dT0 = float(dT[np.argmin(np.abs(out[FIELD_COL].to_numpy()))])
        meta = {**res.meta,
                "Content": "Heating from the 3rd harmonic: dT_2w = 2 |V3f| / (I |dR/dT|)",
                "R(T) curve": f"{rt.label} ({rt.source})",
                "R(T0) [Ohm]": f"{fit['R0']:.6g}",
                "dR/dT [Ohm/K]": f"{fit['dRdT']:.6g} (fit window ±{window:g} K)",
                "dT_2w(B=0) [K]": f"{dT0:.4g}"}
        write_origin(out_dir(res.path) / f"{res.path.stem}_heating_3f.csv", meta,
                     field_columns(out[FIELD_COL]) + df_columns(out, res.tag))
        save_figure(img_dir(res.path) / f"{res.path.stem}_heating_3f.png", dpi, plot_heating,
                    res, rt, out, fit, window)
        summary.append({"File": res.path.name, "T [K]": res.T_K, "I [A]": res.current_A,
                        "j [A/m^2]": res.j_Am2, "f [Hz]": res.f_Hz, "Angle [deg]": res.angle,
                        "R(T) curve": rt.label, "dR/dT [Ohm/K]": fit["dRdT"],
                        "dT_2w(B=0) [K]": dT0, "dT_2w max [K]": float(np.nanmax(dT))})
        last = (res, rt, out, fit)
        log(f"Heating {res.path.name}: R(T) = {rt.label}, dR/dT = {fit['dRdT']:.4g} Ω/K, "
            f"ΔT₂ω(0) = {dT0 * 1e3:.3g} mK, max = {np.nanmax(dT) * 1e3:.3g} mK "
            f"({np.nanmax(dT) / fit['T0']:.2%} of T)")
        if fit["R_1f"]:
            dev = abs(fit["R_1f"] - fit["R0"]) / abs(fit["R0"])
            if dev > 0.2:
                log(f"  WARNING: R from 1f ({fit['R_1f']:.4g} Ω) deviates by {dev:.0%} from R(T0) = "
                    f"{fit['R0']:.4g} Ω – does the R(T) curve belong to these contacts?")
    if write_summary and summary:
        name = f"Heating_summary_{stamp()}.csv"
        write_origin(out_dir(targets[0].path) / name,
                     {"Content": "Summary heating from the 3rd harmonic: dT_2w = 2 |V3f| / (I |dR/dT|)",
                      "Evaluated": now(), "Fit window dR/dT [K]": f"±{window:g}"},
                     df_columns(pd.DataFrame(summary)))
        log(f"Heating: {len(summary)}/{len(targets)} measurements, summary: output/{name}")
    return summary, last
