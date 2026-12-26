"""Plausibility checks of an evaluation before it is saved.

``warnings_for(ms)`` returns short texts for results that should not go into the database or
the lab book unseen: a fit that does not describe the data (R² low), a main result whose error
is undefined (numerically zero) or larger than the value, a film peak fitted onto the substrate
peak (XRD), an implausibly large offset correction (RSM). An evaluation with warnings is not saved
automatically; *Save to database* asks first and keeps the warning in the entry's note.
"""

from __future__ import annotations

import math
import re

from . import labbook_config as cfg

OUTDATED = "⚠ "         # in front of results / curves whose measurement was evaluated differently afterwards
R2_MIN = 0.5            # below: the fit model does not describe the data
RWP_MAX = 0.5           # weighted misfit of a substrate peak (XRD); a good fit is below 0.2
REL_ERR_MAX = 1.0       # error larger than the value
REL_ERR_MIN = 1e-9      # error numerically zero: the fit parameter is not determined
STRAIN_MAX = {"XRD": 5.0, "RSM": 5.0, "TEM": 10.0}     # %; TEM from an image is less exact
RRR_MAX = 1000.0        # R at the lowest temperature is (nearly) zero: superconductor or no contact
FC_RANGE = 10.0         # f-Scan: fc further than this factor outside the measured frequencies
HALL_SLOPE_MAX = 50.0   # µΩ cm/T; a metallic film or crystal is far below (n = 1e19 cm^-3 gives about 60)
RE_MR_FILE = re.compile(r"(?<![A-Za-z])mr(?![A-Za-z])|rxx", re.I)
RSM_OFFSET_MAX = 1.0    # deg; larger corrections are almost always a wrong reference peak


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _match(key: str, pattern: str) -> bool:
    p = pattern.rstrip("*")
    return key == p or (pattern.endswith("*") and key.startswith(p))


def _name(r) -> str:
    return f"{r.key} [{r.label}]" if r.label else r.key


def warnings_for(ms, technique: str = "") -> list[str]:
    ms = ms if isinstance(ms, list) else [ms]
    out: list[str] = []
    for m in ms:
        tech = getattr(m, "technique", "") or technique
        pats = cfg.KEY_RESULTS.get(tech, [])
        res = list(getattr(m, "results", []) or [])
        for r in res:
            if r.key in ("R2", "R²", "r2") and _num(r.value) and r.value < R2_MIN:
                out.append(f"fit {r.label or ''} R² = {r.value:.2g}".replace("  ", " "))
            if not pats or not _num(r.value) or r.value == 0 or not any(_match(r.key, p) for p in pats):
                continue
            if _num(r.error) and r.error > 0:
                rel = r.error / abs(r.value)
                if rel > REL_ERR_MAX:
                    out.append(f"{_name(r)}: error larger than the value")
                elif rel < REL_ERR_MIN:
                    out.append(f"{_name(r)}: error undefined (parameter not determined by the data)")
        lim = STRAIN_MAX.get(tech)
        for r in res:
            if lim and r.key.startswith(("eps_", "strain_")) and _num(r.value) and abs(r.value) > lim:
                out.append(f"{_name(r)} = {r.value:.3g} %: too large for a strained film (wrong phase or reflection?)")
            if tech == "R(T)" and r.key.startswith("RRR") and _num(r.value) and abs(r.value) > RRR_MAX:
                out.append(f"{r.key} = {r.value:.3g}: R at the lowest temperature is almost zero")
        settings = getattr(m, "settings", None) or {}
        out += [str(t) for t in settings.get("check") or []]      # set by hand: look at this entry; gone when it is saved again
        for name in settings.get("outdated") or []:
            out.append(f"{name} is outdated (evaluated differently since: thickness, geometry or settings)")
        if settings.get("default_geometry"):
            out.append("resistivity without sample size (cross section and length were 1 in MultiVu)")
        if tech == "R(H)":
            xy = any(r.key == "geometry" and str(r.value) == "xy" for r in res) or \
                str(settings.get("Contact geometry", "")).startswith("Hall")
            name = re.split(r"[\\/]", str(getattr(m, "raw_path", "") or ""))[-1]
            if xy and RE_MR_FILE.search(name) and "hall" not in name.lower() and "rxy" not in name.lower():
                out.append("evaluated as Hall signal, but the file name says MR / Rxx")
            for r in res:
                if r.key in ("dRxy/dB", "drhoxy/dB", "R0") and "cm/T" in (r.unit or "") and _num(r.value) \
                        and abs(r.value) > HALL_SLOPE_MAX:
                    out.append(f"{_name(r)} = {r.value:.3g} µΩ cm/T: too large for a Hall signal "
                               "(thickness, current or longitudinal part?)")
        if tech == "XRR":
            for n in settings.get("at_bound") or []:
                out.append(f"{n} ended at its min or max: widen the limits")
            if not settings.get("at_bound"):
                for r in res:
                    if r.key in ("thickness", "roughness", "density") and _num(r.error) and r.error == 0:
                        out.append(f"{_name(r)} = {r.value:.3g} ± 0: sits at a fit limit")
        if tech == "f-Scan":
            x = [v for c in getattr(m, "curves", None) or [] if not c.fit_of for v in c.x if _num(float(v)) and v > 0]
            for r in res:
                if x and r.key == "fc" and _num(r.value) and not min(x) / FC_RANGE <= r.value <= max(x) * FC_RANGE:
                    out.append(f"fc = {r.value:.3g} Hz is far outside the measured {min(x):.3g} … {max(x):.3g} Hz")
        if tech == "XRD":
            name = str(getattr(m, "raw_path", "") or "").lower()
            if "ka2" not in settings and "monochromator" in name and " z = " in f" {settings.get('correction') or ''}".lower():
                out.append("evaluated with Kα2 although the monochromator removes it (older version): "
                           "2θ correction and c are inaccurate, evaluate again")
            if _num(settings.get("substrate_rwp")) and settings["substrate_rwp"] > RWP_MAX:
                out.append(f"the substrate fit does not describe the peak (Rwp = {settings['substrate_rwp']:.2f}): "
                           "2θ correction unreliable")
            subs = [r.value for r in res if r.key == "FWHM substrate" and _num(r.value) and r.value > 0]
            for r in res:
                if r.key == "FWHM" and _num(r.value) and r.label and \
                        any(abs(r.value - s) <= 1e-6 * s for s in subs):
                    out.append(f"film peak {r.label} sits on a substrate peak (same fit)")
        if tech == "RSM":
            for r in res:
                if r.key in ("delta 2theta", "delta omega") and _num(r.value) and abs(r.value) > RSM_OFFSET_MAX:
                    out.append(f"offset correction {r.key} = {r.value:.2f}° (wrong substrate reflection?)")
    return list(dict.fromkeys(out))


def flagged(db) -> dict[int, list[str]]:
    """{measurement id: warnings} for everything stored, also entries saved before a check existed.
    Nothing is written. Curves are not read, so fc of a frequency scan is only checked when saving."""
    import json

    from .store import Measurement, Result
    ms: dict[int, Measurement] = {}
    for mid, tech, st, raw in db.con.execute("SELECT id, technique, settings, raw_path FROM measurements"):
        try:
            settings = json.loads(st or "{}")
        except ValueError:
            settings = {}
        ms[mid] = Measurement(sample="", technique=tech, raw_path=raw or "", settings=settings if isinstance(settings, dict) else {})
    for mid, key, label, value, error, unit in db.con.execute(
            "SELECT measurement_id, key, label, value, error, unit FROM results WHERE value IS NOT NULL"):
        if mid in ms:
            ms[mid].results.append(Result(key, value, error, unit or "", label or ""))
    out = {mid: warnings_for(m) for mid, m in ms.items()}
    from .thickness import length_text, mismatches
    for x in mismatches(db):                # the thickness of the sample was changed after the evaluation
        if x.affected and x.id in out:
            out[x.id].append(f"evaluated with t = {length_text(x.used)}, the sample has {x.known.text()} "
                             "('Check thicknesses …')")
    return {mid: w for mid, w in out.items() if w}
