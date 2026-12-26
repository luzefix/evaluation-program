"""Automatic phase assignment and peak search for symmetric 2theta-omega scans.

Workflow (:func:`auto_analyze`):

1. **Substrate**: given (typed in, or taken from the sample record in the database) or, if
   unknown, *proposed* by matching the strongest peaks of the scan to the reflections of every
   substrate / orientation in ``substrates.json``. The existing :func:`find_and_fit` then fits the
   substrate reflections and gives the 2theta correction.
2. **Film phase**: given, or derived from the sample name (``CIO9`` -> ``CIO`` -> CaIrO3, via the
   aliases of ``structures.json``), or *proposed* from the peaks (a ranked list).
3. **Film peaks**: for every expected reflection of the film phase (``films.json``, bulk ``c``
   within +/- ``c_tol``) the strongest detected peak inside that window is fitted; the substrate
   peaks (and their K-alpha2, K-beta and W-L-alpha ghosts) are removed first.

Assumptions (also written to ``AutoResult.notes``): Cu radiation, symmetric scan (reflections
``n * (hkl)`` of the substrate normal), film epitaxial with the same orientation as the substrate
(pseudocubic film cell, ``c`` = out-of-plane repeat), only the strongest peak per expected order
is taken (fringes are ignored), peaks are detected on a log scale.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.signal import find_peaks

from evalprog import materials
from evalprog.materials import Film, Substrate

from .film import make_film_peak
from .io import CU_KA1, CU_KA2, KA2_RATIO
from .peaks import (bragg_two_theta, d_from_two_theta, estimate_fwhm, fit_peaks, ka2_position,
                    split_pseudo_voigt)
from .substrate import (EMPYREAN_RADIUS_MM, Correction, SubstrateAnalysis, expected_peaks, find_and_fit,
                        fit_correction)

# unwanted lines of the tube that appear as ghosts of strong substrate peaks (wavelength, label)
GHOST_LINES = ((1.39222, "K-beta"), (1.47640, "W L-alpha"))
SUBSTRATE_TOL = 0.7          # deg: a substrate reflection is accepted this far from its calculated position


# --------------------------------------------------------------------------
# Name handling
# --------------------------------------------------------------------------
def _structures():
    from evalprog.materials import structure
    return structure


def material_key(text) -> str | None:
    """Key in ``structures.json`` for a material text ('CIO', 'CaIrO3', 'STO (001)'), or None."""
    if not text:
        return None
    try:
        return _structures().resolve(text)
    except Exception:
        return None


def prefix_of_name(sample_name) -> str:
    """Letters in front of the sample number: 'CIO9b' -> 'CIO', 'LSCO12' -> 'LSCO'."""
    m = re.match(r"\s*([A-Za-z][A-Za-z0-9]*?)[\s_\-]*\d+[a-z]?\b", str(sample_name or ""))
    return m.group(1) if m else ""


def film_from_names(material=None, sample_name=None) -> tuple[str | None, str]:
    """Film phase (key of ``films.json``) from the sample's material field, else from the sample
    name prefix. Returns (name or None, human readable source)."""
    films = set(materials.film_names())
    key = material_key(material)
    if key in films:
        return key, f"material '{material}' of the sample record"
    pre = prefix_of_name(sample_name)
    if pre:
        key = material_key(pre)
        if key in films:
            return key, f"sample name '{sample_name}' (prefix '{pre}')"
    return None, ""


def substrate_from_names(substrate=None, orientation=None) -> tuple[Substrate | None, str]:
    """Substrate from a name and optional orientation text; returns (Substrate or None, note)."""
    if not substrate:
        return None, ""
    key = material_key(substrate)
    if key not in materials.substrate_names():
        # the entry may be given by its key directly ('SrTiO3', 'LSAT')
        key = next((n for n in materials.substrate_names()
                    if re.sub(r"\W", "", n).lower() == re.sub(r"\W", "", str(substrate)).lower()), None)
    if key not in materials.substrate_names():
        return None, ""
    ors = materials.orientations(key)
    chosen, note = ors[0], ""
    if orientation and str(orientation).strip():
        want = re.sub(r"\s+", "", str(orientation))
        if not want.startswith("("):
            want = f"({want})"
        base = lambda s: re.sub(r"[A-Za-z]+$", "", s)
        match = next((o for o in ors if o == want), None) or next((o for o in ors if base(o) == base(want)), None)
        if match:
            chosen = match
        else:
            note = f" (orientation '{orientation}' not in the database, using {chosen})"
    return materials.get_substrate(key, chosen), note


# --------------------------------------------------------------------------
# Peak detection
# --------------------------------------------------------------------------
def detect_peaks(x, y, *, min_prominence=0.25, snr=5.0, min_distance=0.1) -> list[dict]:
    """Local maxima of ``y`` on a log scale.

    ``min_prominence``: required prominence in decades (0.25 = factor 1.8 above the surroundings).
    ``snr``: peak height above the local background must exceed ``snr`` times the counting noise.
    Returns dicts with ``tt``, ``height`` (above background), ``bg``, ``prom`` (decades).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 10:
        return []
    order = np.argsort(x)
    x, y = x[order], y[order]
    step = float(np.median(np.diff(x)))
    if not step > 0:
        return []
    n = max(1, int(round(0.03 / step)))
    n += (n + 1) % 2                                   # odd
    ys = np.convolve(y, np.ones(n) / n, mode="same") if n > 1 else y
    ly = np.log10(np.maximum(ys, 1.0))
    idx, props = find_peaks(ly, prominence=min_prominence, distance=max(1, int(min_distance / step)))
    out = []
    for i, prom in zip(idx, props["prominences"]):
        near = np.abs(x - x[i]) <= 2.0
        bg = float(np.percentile(y[near], 10))
        h = float(ys[i] - bg)
        if h < snr * math.sqrt(max(ys[i] + bg, 1.0)):
            continue
        out.append({"tt": float(x[i]), "height": h, "bg": bg, "prom": float(prom)})
    return out


def _main_model(fr, x):
    """Contribution of the main (first) peak of a fit, K-alpha2 satellite included."""
    pk, o = fr.main, fr.options
    wl = pk.fwhm_left or pk.fwhm
    wr = pk.fwhm_right or pk.fwhm
    y = split_pseudo_voigt(x, pk.center, pk.height, wl, wr, pk.eta)
    if o.get("wl2") and o.get("ratio", 0) > 0:
        c2 = ka2_position(pk.center, o["wl1"], o["wl2"])
        y = y + split_pseudo_voigt(x, c2, pk.height * o["ratio"], wl, wr, pk.eta)
    return y


def subtract_substrate(x, y, analysis: SubstrateAnalysis | None):
    """``y`` with the fitted main substrate peaks (and their K-alpha2) removed, plus the list of
    exclusion zones (centre, half width) around substrate peaks and their tube-line ghosts."""
    y = np.asarray(y, float).copy()
    zones = []
    if analysis is None:
        return y, zones
    for sp in analysis.peaks:
        fr = sp.fit
        m = (x >= fr.x.min()) & (x <= fr.x.max())
        y[m] = np.maximum(y[m] - _main_model(fr, x[m]), 0.0)
        c, w = sp.tt_meas, max(sp.fit.main.fwhm, 0.02)
        zones.append((c, 1.5 * w))
        for wl, _ in GHOST_LINES:
            s = math.sin(math.radians(c) / 2.0) * wl / CU_KA1
            if 0 < s < 1:
                zones.append((math.degrees(2 * math.asin(s)), 0.25))
    return y, zones


# --------------------------------------------------------------------------
# Substrate proposal
# --------------------------------------------------------------------------
def propose_substrate(x, y, *, wavelength=CU_KA1, tol=SUBSTRATE_TOL, peaks=None) -> list[dict]:
    """Rank all substrates / orientations of the database by how well their reflections match the
    detected peaks. Best first; each entry has ``substrate`` (Substrate), ``matched``, ``expected``,
    ``scatter`` (deg), ``labels``."""
    x = np.asarray(x, float)
    det = peaks if peaks is not None else detect_peaks(x, y)
    # a substrate reflection is among the strongest lines of the scan
    det = sorted(det, key=lambda p: -p["height"])[:25]
    out = []
    for name in materials.substrate_names():
        for ori in materials.orientations(name):
            sub = materials.get_substrate(name, ori)
            exp = expected_peaks(sub, float(x.min()) + 0.2, float(x.max()) - 0.2, wavelength)
            if not exp:
                continue
            used, rows = set(), []
            for n, d, tt, label in exp:
                cand = [(i, p) for i, p in enumerate(det) if i not in used and abs(p["tt"] - tt) <= tol]
                if not cand:
                    continue
                i, p = max(cand, key=lambda c: c[1]["height"])
                used.add(i)
                rows.append(SimpleNamespace(label=label, delta=p["tt"] - tt, tt_err=0.01, tt_calc=tt,
                                            height=p["height"]))
            if not rows:
                continue
            corr = fit_correction(rows)
            scatter = corr.residual_rms if len(rows) > 2 else (0.5 * abs(rows[0].delta) if len(rows) == 1
                                                                 else 0.5 * abs(rows[0].delta - rows[1].delta))
            out.append({"substrate": sub, "matched": len(rows), "expected": len(exp), "scatter": float(scatter),
                        "labels": [r.label for r in rows], "intensity": float(sum(np.log10(r.height) for r in rows))})
    # more matched reflections first, then small scatter, then strong lines
    out.sort(key=lambda r: (-r["matched"] / r["expected"] if r["expected"] > 1 else 0.0, -r["matched"],
                            r["scatter"], -r["intensity"]))
    return out


# --------------------------------------------------------------------------
# Film reflections and assignment
# --------------------------------------------------------------------------
def film_normal(substrate: Substrate) -> tuple[int, int, int]:
    """Direction of the film's out-of-plane axis in its pseudocubic cell for an epitaxial film on
    ``substrate`` (Pbnm substrates: (110)o -> [001]pc, (001)o -> [110]pc)."""
    base = re.sub(r"[A-Za-z]+$", "", substrate.orientation)
    if substrate.system == "orthorhombic":
        return (0, 0, 1) if base == "(110)" else (1, 1, 0)
    n = np.array(substrate.normal, int)
    g = int(np.gcd.reduce(np.abs(n))) or 1
    return tuple(int(v) for v in n // g)


def film_reflections(film: Film, substrate: Substrate, tt_min, tt_max, *, c_tol=0.05,
                     wavelength=CU_KA1, max_order=12) -> list[dict]:
    """Expected symmetric reflections of ``film`` on ``substrate`` inside [tt_min, tt_max].
    Each has the window (``tt_lo``, ``tt_hi``) for a bulk ``c`` +/- ``c_tol`` (relative)."""
    fn = film_normal(substrate)
    norm = math.sqrt(sum(v * v for v in fn))
    tetra = film.cell == "tetragonal"
    if tetra and fn != (0, 0, 1):
        return []                                   # only (00l) of tetragonal cells is tabulated
    out = []
    for n in range(1, max_order + 1):
        if tetra and n % 2:
            continue                                # I4/mmm: 00l with even l
        d0 = film.c / (n * norm)
        tt = float(bragg_two_theta(d0, wavelength))
        lo = float(bragg_two_theta(d0 * (1 + c_tol), wavelength))
        hi = float(bragg_two_theta(d0 * (1 - c_tol), wavelength))
        if not (np.isfinite(tt) and np.isfinite(lo)):
            break
        if hi < tt_min or lo > tt_max:
            continue
        hkl = tuple(n * v for v in fn)
        out.append({"order": n, "hkl": hkl, "norm": norm, "tt": tt, "tt_lo": lo,
                    "tt_hi": hi if np.isfinite(hi) else 180.0,
                    "model": "00l" if fn == (0, 0, 1) else "cubic"})
    return out


def assign_film_peaks(film: Film, substrate: Substrate, detected, zones, correction: Correction, tt_min, tt_max,
                      *, c_tol=0.05, wavelength=CU_KA1) -> dict:
    """Match detected peaks (raw 2theta) to the expected reflections of ``film``.

    Returns dict(matches=[(reflection, peak, c)], expected=int, c=float, strain=float, score=float)."""
    refl = film_reflections(film, substrate, correction.apply(tt_min), correction.apply(tt_max),
                            c_tol=c_tol, wavelength=wavelength)
    matches = []
    for r in refl:
        best = None
        for p in detected:
            tt_c = float(correction.apply(p["tt"]))
            if not (r["tt_lo"] <= tt_c <= r["tt_hi"]):
                continue
            if any(abs(p["tt"] - zc) <= zw for zc, zw in zones):
                continue
            if best is None or p["height"] > best["height"]:
                best = dict(p, tt_corr=tt_c)
        if best is not None:
            c = r["norm"] * r["order"] * float(d_from_two_theta(best["tt_corr"], wavelength))
            matches.append((r, best, c))
    # the orders must give one lattice parameter: drop outliers
    if len(matches) >= 3:
        cs = np.array([m[2] for m in matches])
        med = float(np.median(cs))
        matches = [m for m in matches if abs(m[2] - med) / med < 0.012]
    cval = float("nan")
    if matches:
        cval = float(np.average([m[2] for m in matches], weights=[m[1]["prom"] for m in matches]))
    # a single reflection is only weak evidence unless it is the only one in range
    frac = len(matches) / max(len(refl), 1)
    score = sum(m[1]["prom"] for m in matches) * (frac if len(refl) > 1 else 1.0)
    return {"film": film, "matches": matches, "expected": len(refl), "c": cval,
            "strain": (cval - film.c) / film.c if matches else float("nan"), "score": float(score)}


def propose_film(detected, zones, substrate: Substrate, correction: Correction, tt_min, tt_max, *,
                 c_tol=0.04, wavelength=CU_KA1) -> list[dict]:
    """Rank all films of ``films.json`` by their match with the detected peaks (best first)."""
    out = []
    for name in materials.film_names():
        a = assign_film_peaks(materials.get_film(name), substrate, detected, zones, correction, tt_min,
                              tt_max, c_tol=c_tol, wavelength=wavelength)
        if a["matches"]:
            a["name"] = name
            out.append(a)
    # more matched orders, then smaller strain relative to the bulk value
    out.sort(key=lambda a: (-len(a["matches"]), abs(a["strain"])))
    return out


# --------------------------------------------------------------------------
# Result container and driver
# --------------------------------------------------------------------------
@dataclass
class AutoResult:
    substrate: Substrate | None = None
    substrate_source: str = ""
    substrate_proposals: list = field(default_factory=list)
    sub_result: SubstrateAnalysis | None = None
    correction: Correction = field(default_factory=Correction)
    film_name: str | None = None
    film_source: str = ""
    film_proposals: list = field(default_factory=list)
    film_peaks: list = field(default_factory=list)      # same dicts as the XRD tab keeps
    unassigned: list = field(default_factory=list)      # detected peaks without a reflection
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = []
        if self.substrate is not None:
            lines.append(f"<b>Substrate:</b> {self.substrate.label} ({self.substrate_source}); "
                         f"{len(self.sub_result.peaks) if self.sub_result else 0} peak(s) fitted; "
                         f"{self.correction.describe()}")
        else:
            lines.append("<b>Substrate:</b> not identified")
        for p in self.substrate_proposals[:3]:
            if p["substrate"] is not self.substrate and p["substrate"].label != getattr(self.substrate, "label", ""):
                lines.append(f"&nbsp;&nbsp;also possible: {p['substrate'].label} "
                             f"({p['matched']}/{p['expected']} reflections, scatter {p['scatter'] * 1e3:.0f} m°)")
        if self.film_name:
            c, ce = (float("nan"),) * 2
            from .film import combine_lattice
            if self.film_peaks:
                c, ce = combine_lattice([fp["peak"] for fp in self.film_peaks])
            lines.append(f"<b>Film:</b> {self.film_name} ({self.film_source}); "
                         f"{len(self.film_peaks)} peak(s)" + (f", c = {c:.4f} Å" if np.isfinite(c) else ""))
        else:
            lines.append("<b>Film:</b> not identified")
        for a in self.film_proposals[:3]:
            lines.append(f"&nbsp;&nbsp;{'proposal' if not self.film_name or a['name'] != self.film_name else 'best match'}: "
                         f"{a['name']} – {len(a['matches'])}/{a['expected']} orders, c = {a['c']:.4f} Å "
                         f"(ε_zz {a['strain'] * 100:+.1f} % vs bulk)")
        if self.unassigned:
            lines.append("Unassigned peaks (2θ): " + ", ".join(f"{p['tt_corr']:.2f}°" for p in self.unassigned[:8]))
        lines += [f"<i>{n}</i>" for n in self.notes]
        return "<br>".join(lines)


def auto_analyze(two_theta, intensity, *, sample_name="", sample_info=None, substrate_name=None,
                 orientation=None, film_name=None, wavelength=CU_KA1, wavelength2=CU_KA2, ka2_ratio=KA2_RATIO,
                 search=1.0, split=True, max_peaks=4, extra_peaks=1, correction_model="auto",
                 radius_mm=EMPYREAN_RADIUS_MM, c_tol=0.05, progress=None) -> AutoResult:
    """Run the whole automatic analysis. ``substrate_name`` / ``film_name`` given explicitly win over
    the sample record (``sample_info`` = row of the sample table) and the sample name; whatever stays
    unknown is proposed from the data."""
    x = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    res = AutoResult()
    sample_info = sample_info or {}
    res.notes.append("Assumptions: Cu Kα radiation, symmetric scan, epitaxial film with the orientation of the "
                     "substrate, pseudocubic film cell; only the strongest peak per expected order is taken.")
    detected = detect_peaks(x, y)

    # ---- 1 substrate -------------------------------------------------------
    sub, src = None, ""
    if substrate_name:
        if orientation is None and material_key(sample_info.get("substrate")) == material_key(substrate_name):
            orientation = sample_info.get("orientation")
        sub, note = substrate_from_names(substrate_name, orientation)
        if sub is None:
            res.notes.append(f"Substrate '{substrate_name}' is not in the database.")
        else:
            src = "specified" + note
    if sub is None:
        sub, note = substrate_from_names(sample_info.get("substrate"), sample_info.get("orientation"))
        if sub is not None:
            src = "sample record" + note
    if sub is None:
        props = propose_substrate(x, y, wavelength=wavelength, peaks=detected)
        res.substrate_proposals = props
        if props:
            sub, src = props[0]["substrate"], "proposed from the peak positions"
            if len(props) > 1 and props[0]["matched"] == props[1]["matched"]:
                res.notes.append("Substrate proposal is ambiguous: check it or enter the substrate.")
        else:
            res.notes.append("No substrate reflection recognised; set the substrate and run again.")
    res.substrate, res.substrate_source = sub, src

    if sub is not None:
        res.sub_result = find_and_fit(x, y, sub, wavelength=wavelength, wavelength2=wavelength2,
                                      ka2_ratio=ka2_ratio, search=search, split=split, max_peaks=max_peaks,
                                      extra_peaks=extra_peaks, progress=progress)
        res.correction = (fit_correction(res.sub_result.peaks, radius_mm=radius_mm,
                                         model={"auto": "auto", "zero": "zero",
                                                "zero+height": "zero+height"}.get(correction_model, "auto"))
                          if res.sub_result.peaks and correction_model != "none"
                          else Correction(radius_mm=radius_mm))
        if not res.sub_result.peaks:
            res.notes.append("No substrate peak found in the scan: no 2θ correction applied.")
    else:
        res.correction = Correction(radius_mm=radius_mm)
        res.notes.append("Without a substrate no film orientation can be assumed: film search skipped.")
        return res

    # ---- 2 film phase ------------------------------------------------------
    if film_name and film_name in materials.film_names():
        res.film_name, res.film_source = film_name, "specified"
    elif film_name:
        key = material_key(film_name)
        if key in materials.film_names():
            res.film_name, res.film_source = key, "specified"
        else:
            res.notes.append(f"Film '{film_name}' is not in films.json: proposing from the data.")
    if res.film_name is None:
        name, src = film_from_names(sample_info.get("material"), sample_name)
        if name:
            res.film_name, res.film_source = name, src

    # ---- 3 film peaks ------------------------------------------------------
    residual, zones = subtract_substrate(x, y, res.sub_result)
    det_res = detect_peaks(x, residual)
    tt_min, tt_max = float(x.min()), float(x.max())
    if res.film_name is None:
        res.film_proposals = propose_film(det_res, zones, sub, res.correction, tt_min, tt_max,
                                          c_tol=min(c_tol, 0.04), wavelength=wavelength)
        if res.film_proposals:
            top = res.film_proposals[0]
            res.film_name, res.film_source = top["name"], "proposed from the peak positions"
            res.notes.append("Phase proposal: the 00l series only fixes c, so perovskites with similar lattice "
                             "parameters cannot be told apart reliably. Check it or enter the film.")
        else:
            res.notes.append("No film peak matched a phase of films.json: enter the film or check the list "
                             "of unassigned peaks.")
    if res.film_name is None:
        res.unassigned = [dict(p, tt_corr=float(res.correction.apply(p["tt"]))) for p in det_res
                          if not any(abs(p["tt"] - zc) <= zw for zc, zw in zones)]
        return res

    film = materials.get_film(res.film_name)
    a = assign_film_peaks(film, sub, det_res, zones, res.correction, tt_min, tt_max, c_tol=c_tol,
                          wavelength=wavelength)
    if not res.film_proposals:
        a["name"] = res.film_name
        res.film_proposals = [a] if a["matches"] else []
    if not a["matches"]:
        res.notes.append(f"No {res.film_name} peak found within ±{c_tol * 100:.0f} % of the bulk c ({film.c:.3f} Å).")
    if a["matches"] and len(a["matches"]) < a["expected"]:
        have = {m[0]["order"] for m in a["matches"]}
        missing = [r["order"] for r in film_reflections(film, sub, tt_min, tt_max, c_tol=c_tol, wavelength=wavelength)
                   if r["order"] not in have]
        res.notes.append("Orders without a clear peak: " + ", ".join(map(str, missing)))
    sub_peaks = [(sp.tt_meas, sp.fit.main.fwhm) for sp in (res.sub_result.peaks if res.sub_result else [])]
    used_tt = []
    for r, p, _c in a["matches"]:
        entry = _fit_film_peak(x, y, p["tt"], r, sub_peaks, res.correction, film.name, wavelength, wavelength2,
                               ka2_ratio)
        if entry is not None:
            res.film_peaks.append(entry)
            used_tt.append(p["tt"])
    res.film_peaks.sort(key=lambda e: e["raw_center"])
    res.unassigned = [dict(p, tt_corr=float(res.correction.apply(p["tt"]))) for p in det_res
                      if not any(abs(p["tt"] - zc) <= zw for zc, zw in zones)
                      and not any(abs(p["tt"] - t) < 0.3 for t in used_tt)]
    return res


def _fit_film_peak(x, y, guess, refl, sub_peaks, correction, phase, wl1, wl2, ratio):
    """Fit the film peak near ``guess`` (raw 2theta) like the manual 'Fit selected range'."""
    fw0 = 0.3
    near = np.abs(x - guess) <= 0.6
    if near.sum() > 5:
        fw0 = float(max(estimate_fwhm(x[near], y[near], int(np.argmax(y[near])), float(np.percentile(y[near], 10))),
                        0.05))
    half = min(max(1.0, 6 * fw0), 2.5)
    m = (x >= guess - half) & (x <= guess + half)
    xr, yr = x[m], y[m]
    if xr.size < 12:
        return None
    sub_c = [(c, w) for c, w in sub_peaks if xr.min() < c < xr.max()]
    kw = dict(split=False, wavelength=wl1, wavelength2=wl2, ka2_ratio=ratio)
    try:
        if sub_c:
            bounds = [(guess - 0.6, guess + 0.6)] + [(c - 0.05, c + 0.05) for c, _ in sub_c]
            fr = fit_peaks(xr, yr, [guess] + [c for c, _ in sub_c], center_bounds=bounds, **kw)
        else:
            fr = fit_peaks(xr, yr, [guess], center_bounds=[(guess - 0.6, guess + 0.6)], **kw)
    except Exception:
        return None
    pk = fr.main
    if not fr.success or abs(pk.center - guess) > 0.5 or not np.isfinite(pk.center_err):
        return None
    if pk.fwhm < float(np.median(np.diff(xr))) or pk.center_err > pk.fwhm:      # one noisy point, not a peak
        return None
    tt = float(correction.apply(pk.center))
    try:
        peak = make_film_peak(phase, refl["hkl"], tt, pk.center_err, pk.fwhm, wl1, refl["model"],
                              shift_err=correction.shift_err(pk.center))
    except Exception:
        return None
    return {"peak": peak, "raw_center": pk.center, "model": refl["model"], "fit": fr}
