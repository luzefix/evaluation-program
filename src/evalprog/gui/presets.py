"""Settings taken over from the sample record when a file of a known sample is loaded.

Instead of the fixed defaults (SrTiO3 / SrRuO3, 20 nm) a tab starts with what the database
knows about the sample: substrate and orientation, film phase (material, else the letters of the
sample name: 'SIO83' -> SrIrO3), film thickness (sample record, else the latest XRR / TEM /
ellipsometry / Laue-fringe result of the sample). Only fields the database knows are changed, a
value the user typed for this sample stays (presets are applied once per sample and tab).
"""

from __future__ import annotations

import math

from evalprog import errlog

# result keys giving a film thickness, best first
_THICKNESS_KEYS = ("thickness", "total thickness", "thickness (Laue fit)")
_THICKNESS_TECHS = ("XRR", "TEM", "Ellipsometry", "XRD")


def sample_info(name) -> dict | None:
    if not name:
        return None
    try:
        from .db_widgets import current_db
        s = current_db().get_sample(name)
        return dict(s) if s else None
    except Exception:
        return None


def film_thickness_nm(name, info=None) -> tuple[float | None, str]:
    """(thickness in nm, where it comes from) of a sample; (None, '') if unknown."""
    info = info or sample_info(name) or {}
    t = info.get("thickness_nm")
    if isinstance(t, (int, float)) and math.isfinite(t) and t > 0:
        return float(t), "sample record"
    try:
        from .db_widgets import current_db
        db = current_db()
        q = ("SELECT r.key, r.value, r.unit, m.technique, m.saved_at FROM results r "
             "JOIN measurements m ON m.id = r.measurement_id JOIN samples s ON s.id = m.sample_id "
             "WHERE s.name = ? AND m.technique IN (%s) AND r.key IN (%s) AND r.value IS NOT NULL "
             "ORDER BY m.saved_at DESC" % (",".join("?" * len(_THICKNESS_TECHS)), ",".join("?" * len(_THICKNESS_KEYS))))
        rows = db.con.execute(q, (name, *_THICKNESS_TECHS, *_THICKNESS_KEYS)).fetchall()
    except Exception:
        return None, ""
    scale = {"nm": 1.0, "Å": 0.1, "A": 0.1, "µm": 1e3, "um": 1e3}
    for tech in _THICKNESS_TECHS:                 # XRR first, then TEM, …
        for r in rows:
            if r[3] == tech and isinstance(r[1], (int, float)) and r[1] > 0 and (r[2] or "nm") in scale:
                return float(r[1]) * scale[r[2] or "nm"], f"{tech} of {str(r[4])[:10]}"
    return None, ""


def substrate_and_film(name, info=None):
    """(substrate key or None, orientation or None, film phase or None, text)"""
    from evalprog.core.xrd import auto
    info = info or sample_info(name) or {}
    sub_txt, ori = info.get("substrate"), info.get("orientation")
    sub, _note = auto.substrate_from_names(sub_txt, ori)
    if sub is None and sub_txt:                    # 'STO001' -> 'STO', '(001)'
        import re
        m = re.match(r"\s*([A-Za-z][A-Za-z0-9]*?)\s*\(?(\d{3})\)?\s*$", str(sub_txt))
        if m:
            sub, _note = auto.substrate_from_names(m.group(1), ori or m.group(2))
    film, _src = auto.film_from_names(info.get("material"), name)
    return (getattr(sub, "name", None), getattr(sub, "orientation", None), film)


class Presets:
    """Applies the sample's settings to a tab once per sample (call :meth:`apply` from the
    tab's sample-changed hook)."""

    def __init__(self, tab, *, substrate=None, orientation=None, phase=None, thickness=None, nm_per_unit=1.0):
        self.tab = tab
        self.cb_sub, self.cb_orient, self.cb_phase = substrate, orientation, phase
        self.sp_t, self.nm_per_unit = thickness, nm_per_unit
        self._done = set()

    def apply(self, name, info=None):
        if not name or name.lower() in self._done:
            return
        self._done.add(name.lower())
        info = info if info is not None else sample_info(name)
        if info is None:
            return
        notes = []
        try:
            if self.cb_sub is not None or self.cb_phase is not None:
                sub, ori, film = substrate_and_film(name, info)
                if sub and self.cb_sub is not None and self.cb_sub.findText(sub) >= 0:
                    self.cb_sub.setCurrentText(sub)
                    notes.append(sub)
                    if ori and self.cb_orient is not None and self.cb_orient.findText(ori) >= 0:
                        self.cb_orient.setCurrentText(ori)
                        notes[-1] += f" {ori}"
                if film and self.cb_phase is not None:
                    self.cb_phase.setCurrentText(film)
                    notes.append(f"film {film}")
            if self.sp_t is not None:
                t, src = film_thickness_nm(name, info)
                if t:
                    self.sp_t.setValue(t / self.nm_per_unit)
                    notes.append(f"thickness {t:.1f} nm ({src})")
        except Exception:
            errlog.log.warning("sample presets failed", exc_info=True)
            return
        if notes and hasattr(self.tab, "log"):
            try:
                self.tab.log(f"Settings from sample {name}: " + ", ".join(notes))
            except Exception:
                pass
