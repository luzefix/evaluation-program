"""Settings taken over from the sample record when a file of a known sample is loaded.

Instead of the fixed defaults (SrTiO3 / SrRuO3) a tab starts with what the database
knows about the sample: substrate and orientation, film phase (material, else the letters of the
sample name: 'SIO83' -> SrIrO3). The thickness has its own field, see thickness.py. Only fields the database knows are changed, a
value the user typed for this sample stays (presets are applied once per sample and tab).
"""

from __future__ import annotations

from evalprog import errlog


def sample_info(name) -> dict | None:
    if not name:
        return None
    try:
        from .db_widgets import current_db
        s = current_db().get_sample(name)
        return dict(s) if s else None
    except Exception:
        return None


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

    def __init__(self, tab, *, substrate=None, orientation=None, phase=None):
        self.tab = tab
        self.cb_sub, self.cb_orient, self.cb_phase = substrate, orientation, phase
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
        except Exception:
            errlog.log.warning("sample presets failed", exc_info=True)
            return
        if notes and hasattr(self.tab, "log"):
            try:
                self.tab.log(f"Settings from sample {name}: " + ", ".join(notes))
            except Exception:
                pass
