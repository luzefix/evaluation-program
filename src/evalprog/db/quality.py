"""Plausibility checks of an evaluation before it is saved.

``warnings_for(ms)`` returns short texts for results that should not go into the database or
the lab book unseen: a fit that does not describe the data (R² low), a main result whose error
is undefined (numerically zero) or larger than the value, a film peak fitted onto the substrate
peak (XRD), an implausibly large offset correction (RSM). An evaluation with warnings is not saved
automatically; *Save to database* asks first and keeps the warning in the entry's note.
"""

from __future__ import annotations

import math

from . import labbook_config as cfg

R2_MIN = 0.5            # below: the fit model does not describe the data
REL_ERR_MAX = 1.0       # error larger than the value
REL_ERR_MIN = 1e-9      # error numerically zero: the fit parameter is not determined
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
        if tech == "XRD":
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
