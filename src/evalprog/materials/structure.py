"""Crystal structure defaults for the sample characterization columns of the database.

``structures.json`` lists structure type, crystal system, space group and bulk lattice
parameters of films and substrates. :func:`structure_info` finds an entry for a material
name as it is typed in the database ('CaIrO3', 'CIO', 'SrTiO3 (001)', 'sto', ...).
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache

from . import DATA_DIR, USER_DIR

# sample column -> key in structures.json
FIELD_KEYS = {"structure_type": "structure", "crystal_system": "system", "space_group": "space_group",
              "bulk_a": "a", "bulk_b": "b", "bulk_c": "c"}


@lru_cache(maxsize=1)
def _tables() -> tuple[dict, dict]:
    data = json.loads((DATA_DIR / "structures.json").read_text(encoding="utf-8"))
    user = USER_DIR / "structures.json"
    if user.is_file():
        try:
            extra = json.loads(user.read_text(encoding="utf-8"))
            aliases = {**data.get("_aliases", {}), **extra.pop("_aliases", {})}
            data.update(extra)
            data["_aliases"] = aliases
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    aliases = {_norm(k): v for k, v in data.get("_aliases", {}).items()}
    entries = {k: v for k, v in data.items() if not k.startswith("_") and isinstance(v, dict)}
    return entries, aliases


def reload():
    _tables.cache_clear()


def _norm(name) -> str:
    return re.sub(r"[\s_\-]+", "", str(name or "")).lower()


def resolve(name) -> str | None:
    """Key of ``name`` in structures.json (case, blanks, an orientation suffix and short
    names are tolerated), or None."""
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return None
    entries, aliases = _tables()
    raw = re.sub(r"\(.*?\)|\[.*?\]", "", str(name)).strip()     # 'STO(001)' -> 'STO'
    n = _norm(raw)
    if not n:
        return None
    by_norm = {_norm(k): k for k in entries}
    if n in by_norm:
        return by_norm[n]
    if n in aliases and aliases[n] in entries:
        return aliases[n]
    return None


def structure_info(name) -> dict:
    """Default characterization fields for material ``name`` (keys of :data:`FIELD_KEYS`;
    empty dict if unknown). Missing b or c of a cubic / tetragonal cell are filled in."""
    key = resolve(name)
    if key is None:
        return {}
    e = _tables()[0][key]
    out = {col: e[k] for col, k in FIELD_KEYS.items() if e.get(k) not in (None, "")}
    if "bulk_a" in out:
        sys_ = str(e.get("system", "")).lower()
        if "bulk_b" not in out and sys_ in ("cubic", "tetragonal", "trigonal", "hexagonal"):
            out["bulk_b"] = out["bulk_a"]
        if "bulk_c" not in out and sys_ == "cubic":
            out["bulk_c"] = out["bulk_a"]
    if e.get("note"):
        out["note"] = e["note"]
    return out


def lattice_mismatch(film, substrate, orientation=None) -> float | None:
    """In-plane lattice mismatch (a_substrate - a_film) / a_film in percent, from the
    pseudocubic spacings used by the strain analysis (films.json, substrates.json).
    Positive = tensile strain. None if film or substrate is unknown."""
    from . import film_names, get_film, get_substrate, orientations, substrate_names
    f_key, s_key = resolve(film), resolve(substrate)
    if f_key not in film_names() or s_key not in substrate_names():
        return None
    o = None
    if orientation and str(orientation).strip():
        want = re.sub(r"\s+", "", str(orientation))
        if not want.startswith("("):
            want = f"({want})"
        o = want if want in orientations(s_key) else None
    try:
        a_f = get_film(f_key).a
        a_s = get_substrate(s_key, o).inplane_spacing()
    except Exception:
        return None
    if not (a_f > 0 and a_s > 0):
        return None
    return round(100.0 * (a_s - a_f) / a_f, 3)
