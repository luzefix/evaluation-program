"""Emergent inductance from lock-in impedance data: phase rotation and parallel capacitance
(ported from the stand-alone ``induction_tool.py``).

Z = X + iY = (ReZ + i·ImZ of the 1st harmonic) / I in Ω. Corrected::

    Z_c = [1/Z − iωC]⁻¹ · exp(−iφ),   ω = 2πf

* φ: lock-in / cable phase offset (degrees);
* C: one parallel (cable / input) capacitance across the sample; iωC is removed from the
  admittance BEFORE the rotation. C = 0 → rotation only.

Result: R = Re Z_c, L = Im Z_c / ω (H). Inductive = positive Im Z_c.

The correction is applied to the raw up and down sweeps of an evaluated field sweep (it is
not linear in Z, so it must come before the symmetrisation); sym / antisym of R and L use
the evalprog convention ``sym_down(B) = [S_down(B) + S_up(−B)]/2``.

Caveat: real cabling also has series L/R and a frequency-dependent phase, so at a single
frequency φ and C are not independent (both rotate Z); fix them with a frequency series.

GUI-independent (matplotlib Figure API only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import harmonics as hh

COMPONENTS = {"raw": "raw up / down", "sym": "sym", "antisym": "antisym"}


def correct(X, Y, f, phi_deg: float, C_F: float):
    """Remove the parallel capacitance, then rotate by −φ. Returns complex Z_c."""
    Z = np.asarray(X, float) + 1j * np.asarray(Y, float)
    w = 2 * np.pi * np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        Yadm = 1.0 / Z - 1j * w * C_F
        return (1.0 / Yadm) * np.exp(-1j * np.deg2rad(phi_deg))


def phase_from_reference(X, Y, f, C_F: float, mask) -> float:
    """φ (degrees) such that the mean Im Z_c is 0 in the reference region (assumed purely
    resistive). Needs ≥ 3 points."""
    mask = np.asarray(mask, bool)
    if mask.sum() < 3:
        raise ValueError("The reference range needs at least 3 points.")
    fm = np.asarray(f, float)[mask] if np.ndim(f) else f
    z = correct(np.asarray(X)[mask], np.asarray(Y)[mask], fm, 0.0, C_F)
    z = z[np.isfinite(z)]
    if z.size < 3:
        raise ValueError("No valid points in the reference range.")
    return float(np.rad2deg(np.angle(np.mean(z))))


def harmonic_cols(res: "hh.FileResult", n: int = 1):
    key = {1: "1st", 2: "2nd", 3: "3rd"}[n]
    # vloop is always in volt, also when the output (value_cols) is ρ – take its own names
    cols = [c[:-4] for c in res.vloop.columns if c.endswith("_raw")]
    re_c = next((c for c in cols if c.startswith("ReZ") and key in c), None)
    im_c = next((c for c in cols if c.startswith("ImZ") and key in c), None)
    if re_c is None or im_c is None:
        raise ValueError(f"{res.path.name}: no ReZ/ImZ of the {key} harmonic.")
    return re_c, im_c


def raw_impedance(res: "hh.FileResult", f_Hz: float | None = None):
    """Raw (not symmetrised) complex impedance of both branches on the evalprog field grid.
    Returns dict with B (Oe), branch, X, Y (Ω) and f (Hz)."""
    # old LabVIEW files already hold resistances (Ω): never divide them by a current again
    div = 1.0 if res.resistive else res.current_A
    if not div:
        raise ValueError(f"{res.path.name}: no current known – Z = V/I needs the current.")
    f = f_Hz or res.f_Hz
    if not f or f <= 0:
        raise ValueError(f"{res.path.name}: no frequency known – enter it.")
    re_c, im_c = harmonic_cols(res, 1)
    v = res.vloop
    return {"B": v[hh.FIELD_COL].to_numpy(float), hh.BRANCH: v[hh.BRANCH].to_numpy(),
            "Bset": v[hh.SET_FIELD_COL].to_numpy(float) if hh.SET_FIELD_COL in v.columns else None,
            "X": v[f"{re_c}_raw"].to_numpy(float) / div,
            "Y": v[f"{im_c}_raw"].to_numpy(float) / div, "f": float(f)}


def _sym_parts(B, branch, values: dict, Bset=None) -> pd.DataFrame | None:
    """Sym/antisym of corrected values with the evalprog pairing. Averaged steps (down and up
    not on the same grid) are paired at their own step fields (``hh.symmetrize_steps``).
    None if that is not possible either."""
    d, u = branch == "down", branch == "up"
    Bd, Bu = B[d][::-1], B[u]                 # both ascending
    try:
        if Bd.shape == Bu.shape and np.allclose(Bd, Bu):
            down = pd.DataFrame({hh.FIELD_COL: Bd, **{k: v[d][::-1] for k, v in values.items()}})
            up = pd.DataFrame({hh.FIELD_COL: Bu, **{k: v[u] for k, v in values.items()}})
            return hh.symmetrize(down, up, list(values))
        extra = {hh.SET_FIELD_COL: Bset} if Bset is not None else {}
        fr = pd.DataFrame({hh.FIELD_COL: B, **extra, **values})
        return hh.symmetrize_steps(fr[d], fr[u], [hh.FIELD_COL, *extra, *values]).drop(
            columns=[f"{c}_{k}" for c in (hh.FIELD_COL, *extra) for k in ("raw", "sym", "antisym")],
            errors="ignore")
    except ValueError:
        return None


def subtract_nhe(df: pd.DataFrame, bmin_T: float, model: str = "lin") -> pd.DataFrame:
    """Subtract the normal Hall effect R0·B from raw and antisym of R, Im Z and L. R0 is the slope of
    the antisymmetric part for |B| ≥ bmin_T (``lin``: R0·B, ``sat``: R0·B + A·sgn B with a saturated
    anomalous part A). sym is unchanged. Slopes (per T) go to ``df.attrs['nhe']``."""
    B = df[hh.FIELD_COL].to_numpy(float)
    nhe = {}
    for q in COMP_Q:
        if f"{q}_antisym" not in df.columns:
            raise ValueError("NHE subtraction needs sym / antisym (down and up branches must pair).")
        y = df[f"{q}_antisym"].to_numpy(float)
        m = (np.abs(B) >= bmin_T * hh.OE_PER_T) & np.isfinite(y)
        if (m & (B > 0)).sum() < 2 or (m & (B < 0)).sum() < 2:
            raise ValueError(f"Too few points with |B| ≥ {bmin_T:g} T for the NHE fit – lower B_min.")
        X = np.column_stack([B[m], np.sign(B[m])]) if model == "sat" else B[m][:, None]
        coef, *_ = np.linalg.lstsq(X, y[m], rcond=None)
        for suffix in ("raw", "antisym"):
            df[f"{q}_{suffix}"] = df[f"{q}_{suffix}"].to_numpy(float) - coef[0] * B
        nhe[q] = float(coef[0] * hh.OE_PER_T)
    df.attrs["nhe"] = nhe
    return df


COMP_Q = ("R [Ohm]", "ImZ [Ohm]", "L [H]")


def corrected(res: "hh.FileResult", phi_deg: float, C_F: float, f_Hz: float | None = None,
              nhe_bmin_T: float | None = None, nhe_model: str = "lin") -> pd.DataFrame:
    """Corrected R, Im Z and L for both branches; columns ``<q>_raw``, ``<q>_sym``,
    ``<q>_antisym`` for q in R [Ohm], ImZ [Ohm], L [H] (sym/antisym missing for averaged
    steps that are not on a common grid)."""
    z = raw_impedance(res, f_Hz)
    zc = correct(z["X"], z["Y"], z["f"], phi_deg, C_F)
    w = 2 * np.pi * z["f"]
    vals = {"R [Ohm]": zc.real, "ImZ [Ohm]": zc.imag, "L [H]": zc.imag / w}
    df = _sym_parts(z["B"], z[hh.BRANCH], vals, z.get("Bset"))
    if df is None:
        df = pd.DataFrame({hh.FIELD_COL: z["B"], hh.BRANCH: z[hh.BRANCH],
                           **{f"{k}_raw": v for k, v in vals.items()}})
    df.attrs["f_Hz"] = z["f"]
    if nhe_bmin_T:
        df = subtract_nhe(df, nhe_bmin_T, nhe_model)
    return df


def _l_scale(L):
    m = np.nanmax(np.abs(L)) if np.isfinite(L).any() else 0
    for s, u in ((1e-12, "pH"), (1e-9, "nH"), (1e-6, "µH"), (1e-3, "mH")):
        if m < 1000 * s:
            return s, u
    return 1.0, "H"


def plot_induction(fig, df: pd.DataFrame, comp: str = "raw", title: str = "", ref=None, nhe_bmin=None):
    """Three panels over µ0H: R = Re Z_c, Im Z_c, L = Im Z_c / ω."""
    fig.clear()
    axs = fig.subplots(3, 1, sharex=True)
    if comp != "raw" and f"R [Ohm]_{comp}" not in df.columns:
        comp = "raw"
    Ls, Lu = _l_scale(df["L [H]_" + comp].to_numpy(float))
    for br, ls in (("down", "-"), ("up", "--")):
        part = df[df[hh.BRANCH] == br]
        B = part[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T
        lab = br if comp == "raw" else f"{comp} {br}"     # both branches, also for sym / antisym
        for ax, q, sc in zip(axs, ("R [Ohm]", "ImZ [Ohm]", "L [H]"), (1.0, 1.0, 1 / Ls)):
            ax.plot(B, part[f"{q}_{comp}"].to_numpy(float) * sc, ls, lw=1.2, label=lab)
    axs[0].set_ylabel("R = Re Z_c [Ω]")
    axs[1].set_ylabel("Im Z_c [Ω]")
    axs[2].set_ylabel(f"ΔL = Im Z_c / ω [{Lu}]   (rel. to zero field)")
    axs[2].set_xlabel("µ₀H [T]")
    for ax in axs:
        ax.grid(True, alpha=0.3)
        if ref:
            ax.axvspan(min(ref), max(ref), color="C2", alpha=0.1, lw=0)
        if nhe_bmin:                      # NHE fit range |B| ≥ B_min
            for s in (-1, 1):
                ax.axvline(s * nhe_bmin, color="C3", lw=0.8, ls=":")
    axs[0].legend(fontsize=7)
    if title:
        axs[0].set_title(title, fontsize=9)


def export_induction(res: "hh.FileResult", df: pd.DataFrame, phi_deg: float, C_F: float,
                     comp: str = "raw", dpi: int = 200) -> list:
    """CSV (all components) and figure of the corrected impedance in ``output/``."""
    stem = f"{res.path.stem}_induction"
    meta = {**res.meta, "Content": "Corrected impedance Z_c = [1/Z − iωC]^-1·exp(−iφ), Z = V_1f/I; "
                                   "R = Re Z_c, L = Im Z_c/ω",
            "phi [deg]": f"{phi_deg:.4f}", "C parallel [nF]": f"{C_F * 1e9:.5g}",
            "f [Hz]": f"{df.attrs.get('f_Hz', float('nan')):.6g}",
            "NHE subtracted [per T]": "; ".join(f"{k}: {v:.6g}" for k, v in df.attrs["nhe"].items())
            if df.attrs.get("nhe") else None,
            "Symmetrisation": "sym_down(B) = [S_down(B) + S_up(−B)]/2 (evalprog), applied after the correction"}
    cols = [("B", "T", "", df[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T), ("Branch", "", "", df[hh.BRANCH])]
    for c in df.columns:
        if c in (hh.FIELD_COL, hh.BRANCH):
            continue
        name, unit = hh.split_unit(c)
        cols.append((name, unit, res.tag, df[c].to_numpy(float)))
    p1 = hh.out_dir(res.path) / f"{stem}.csv"
    hh.write_origin(p1, meta, cols)
    p2 = hh.img_dir(res.path) / f"{stem}_{comp}.png"
    hh.save_figure(p2, dpi, plot_induction, df, comp,
                   f"{res.path.stem}: φ = {phi_deg:.2f}°, C = {C_F * 1e9:.4g} nF")
    return [p1, p2]
