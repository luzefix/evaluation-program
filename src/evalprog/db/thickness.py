"""One film / lamella thickness per sample, with its origin.

Every tab that needs a thickness (ρ, j, R_H, n, M per volume) takes it from here. Order: the value
set for the sample (Database), 'd' of the lab book, XRR, TEM, ellipsometry, XRD fringes. For a
heterostructure the total thickness is used until a layer is chosen for the sample.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .quality import OUTDATED

NOTE = "thickness source"          # sample parameter: what the value set for the sample is
OWN = "other"                      # settings["thickness_source"] starts with it: another value on purpose
TOLERANCE = 0.02                   # relative difference that counts as another thickness
MICRO_NM = 1000.0                  # from here on shown in µm (lamellae, crystals)
_SCALE = {"nm": 1.0, "Å": 0.1, "A": 0.1, "µm": 1e3, "um": 1e3, "": 1.0}
_TECHS = ("XRR", "TEM", "Ellipsometry", "XRD")
_KEYS = {"XRR": ("total thickness", "thickness"), "TEM": ("thickness",), "Ellipsometry": ("thickness", "total thickness"),
         "XRD": ("thickness (Laue fit)", "thickness (Laue fringes)")}


@dataclass
class Thickness:
    nm: float
    error: float | None = None
    source: str = ""
    layers: int = 1                # > 1: total of several layers, none chosen yet

    def text(self) -> str:
        return f"{length_text(self.nm, self.error)} ({self.source})" if self.source else length_text(self.nm, self.error)


def length_text(nm: float, error: float | None = None) -> str:
    f, u = (1e-3, "µm") if nm >= MICRO_NM else (1.0, "nm")
    if error:
        return f"{nm * f:.4g} ± {error * f:.2g} {u}"
    return f"{nm * f:.4g} {u}"


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _measured(db, name) -> list:
    """[(technique, id, day, key, label, nm, error)], newest measurement first."""
    keys = sorted({k for ks in _KEYS.values() for k in ks})
    rows = db.con.execute(
        "SELECT m.technique, m.id, m.saved_at, r.key, r.label, r.value, r.error, r.unit FROM results r "
        "JOIN measurements m ON m.id = r.measurement_id JOIN samples s ON s.id = m.sample_id "
        f"WHERE s.name = ? AND m.technique IN ({','.join('?' * len(_TECHS))}) AND r.key IN ({','.join('?' * len(keys))}) "
        "ORDER BY m.saved_at DESC, m.id DESC", (name, *_TECHS, *keys)).fetchall()
    out = []
    for t, i, day, k, lab, v, e, u in rows:
        f = _SCALE.get(u or "")
        if f and _ok(v) and k in _KEYS[t]:
            out.append((t, i, str(day)[:10], k, lab or "", v * f, e * f if _ok(e) else None))
    return out


def choices(db, name: str) -> list[Thickness]:
    """All known thicknesses of a sample, the one used without a choice first; then the single layers."""
    from .explore import parse_value
    s = db.get_sample(name) if name else None
    if s is None:
        return []
    s = dict(s)
    out = []
    par = {r[0]: (r[1], r[2]) for r in db.con.execute(
        "SELECT p.key, p.value, p.unit FROM sample_params p JOIN samples s ON s.id = p.sample_id "
        "WHERE s.name = ? AND p.key IN ('result: d', ?)", (name, NOTE))}
    if _ok(s.get("thickness_nm")):
        out.append(Thickness(float(s["thickness_nm"]), None, par.get(NOTE, ("",))[0] or "set for the sample"))
    rows = _measured(db, name)
    newest = {}                                        # technique -> id of its newest measurement
    for r in rows:
        newest.setdefault(r[0], r[1])
    single = [r for r in rows if r[1] == newest[r[0]]]
    layers = [r for r in single if r[0] == "XRR" and r[3] == "thickness"]
    n = max(1, len(layers))
    if "result: d" in par:
        text, unit = par["result: d"]
        v, e = parse_value(text)
        f = _SCALE.get(unit or "")
        if f and _ok(v):
            out.append(Thickness(v * f, e * f if _ok(e) else None, "lab book", n))
    for t in _TECHS:
        for k in _KEYS[t]:
            hit = [r for r in single if r[0] == t and r[3] == k]
            if hit and not (k == "thickness" and len(hit) > 1):
                out.append(Thickness(hit[0][5], hit[0][6], f"{t} of {hit[0][2]}", n))
                break
    if len(layers) > 1:
        out += [Thickness(r[5], r[6], f"layer {r[4] or i + 1}, XRR of {r[2]}") for i, r in enumerate(layers)]
    return out


def of_sample(db, name: str) -> Thickness | None:
    """The thickness all tabs use for a sample; None if unknown (a single layer only if chosen)."""
    c = choices(db, name)
    if not c:
        return None
    chosen = _ok(dict(db.get_sample(name)).get("thickness_nm"))
    return c[0] if chosen or not c[0].source.startswith("layer ") else None


def set_for_sample(db, name: str, nm: float | None, source: str = ""):
    """Fix the thickness of a sample (None: back to the lab book / measured value)."""
    db.update_sample(name, thickness_nm=nm)
    db.set_params(name, {NOTE: source if nm else ""})


_LWT = re.compile(r"([\d.eE+-]+|–|-)\s*$")


def used_nm(settings) -> float | None:
    """Thickness a stored or new evaluation was made with, from its settings."""
    st = settings or {}
    v = st.get("thickness_nm")
    if _ok(v):
        return float(v)
    m = _LWT.search(str(st.get("Sample L / w / t [um]") or "").split("/")[-1].strip())
    try:
        v = float(m.group(1)) * 1e3 if m else 0.0
    except ValueError:
        return None
    return v if _ok(v) else None


def differs(a, b) -> bool:
    return _ok(a) and _ok(b) and abs(a - b) > TOLERANCE * b


def warning(settings, known: Thickness | None) -> str:
    """'' or why the thickness of an evaluation does not fit its sample (not for a value chosen on purpose)."""
    t = used_nm(settings)
    if known is None or t is None or not differs(t, known.nm) or \
            str((settings or {}).get("thickness_source") or "").startswith(OWN):
        return ""
    return f"evaluated with t = {length_text(t)}, the sample has {known.text()}"


# ---------------------------------------------------------------- stored entries after a change
_RHO_UNIT = re.compile(r"(Ω|Ohm)\s*[·*]?\s*c?m\b", re.I)


@dataclass
class Mismatch:
    id: int
    sample: str
    technique: str
    file: str
    used: float
    known: Thickness
    problem: str = ""              # why it cannot be converted
    affected: bool = True          # some stored number depends on t


def mismatches(db, sample: str | None = None) -> list[Mismatch]:
    """Stored R(H) / R(T) entries evaluated with another thickness than the one of their sample."""
    import json
    known, out = {}, []
    q = ("SELECT m.id, s.name, m.technique, m.raw_path, m.settings FROM measurements m JOIN samples s "
         "ON s.id = m.sample_id WHERE m.technique IN ('R(H)', 'R(T)')")
    for mid, name, tech, raw, st in db.con.execute(q + (" AND s.name = ?" if sample else "") + " ORDER BY m.id",
                                                   (sample,) if sample else ()).fetchall():
        try:
            st = json.loads(st or "{}")
        except ValueError:
            continue
        if name not in known:
            known[name] = of_sample(db, name)
        t, k = used_nm(st), known[name]
        if k is None or t is None or not differs(t, k.nm) or str(st.get("thickness_source") or "").startswith(OWN):
            continue
        m = Mismatch(mid, name, tech, re.split(r"[\\/]", raw or "")[-1], t, k)
        if st.get("_mr_fit"):
            m.problem = "has a two-band / HLN fit: evaluate again"
        elif tech == "R(T)" and st.get("fits"):
            m.problem = "has R(T) fits: evaluate again"
        res = db.con.execute("SELECT key, unit FROM results WHERE measurement_id = ?", (mid,)).fetchall()
        labels = db.con.execute("SELECT y_label FROM curves WHERE measurement_id = ?", (mid,)).fetchall()
        m.affected = any(_power(k_, u) for k_, u in res) or any(_RHO_UNIT.search(x[0] or "") for x in labels)
        out.append(m)
    return out


def _power(key: str, unit: str | None) -> int:
    """How a result scales with t: 1, -1 or 0."""
    if key.startswith(OUTDATED):            # made with another evaluation: the thickness is not known
        return 0
    if key == "n" and "cm^-3" in (unit or ""):
        return -1
    return 1 if key == "R_H" or _RHO_UNIT.search(unit or "") else 0


def _new_settings(st: dict, f: float, old: float, new: Thickness, when: str) -> dict:
    st = dict(st)
    if "thickness_nm" in st:
        st["thickness_nm"] = new.nm
        if isinstance(st.get("geometry"), str):
            st["geometry"] = re.sub(r"thickness_nm=[\d.eE+-]+", f"thickness_nm={new.nm:g}", st["geometry"])
    k = "Sample L / w / t [um]"
    if k in st:
        st[k] = " / ".join([*[x.strip() for x in str(st[k]).split("/")[:-1]], f"{new.nm * 1e-3:g}"])
    k = "Current density j [A/m^2]"
    m = re.match(r"\s*([\d.]+(?:e[+-]?\d+)?)(.*w·t.*)$", str(st.get(k) or ""), re.I)
    if m:
        st[k] = f"{float(m.group(1)) / f:.4e}{m.group(2)}"
    ctl = st.get("_controls")
    if isinstance(ctl, dict) and "sp_t" in ctl:
        st["_controls"] = dict(ctl, sp_t=ctl["sp_t"] * f)
    if isinstance(st.get("_hall_fit"), list):             # start values: R0, then (A, Hc, w) of each channel
        fits = []
        for h in st["_hall_fit"]:
            if h.get("quantity") == "rho" and not h.get("outdated"):
                h = dict(h, stages=[{**{a: b for a, b in s.items() if a != "errors"},
                                     "p": [p * f if i == 0 or i % 3 == 1 else p for i, p in enumerate(s["p"])]}
                                    for s in h.get("stages") or []])
            fits.append(h)
        st["_hall_fit"] = fits
    st["thickness_source"] = new.source
    st["thickness_history"] = [*(st.get("thickness_history") or []),
                               {"from_nm": old, "to_nm": new.nm, "source": new.source, "when": when}]
    return st


def rescale(db, ids) -> int:
    """Convert stored entries to the thickness of their sample: ρ, R0, dρ/dB, R_H ∝ t, n ∝ 1/t; the
    change is noted in the entry. All or nothing. Returns the number of changed entries."""
    from .store import _writes
    ids = {int(i) for i in ids}
    todo = [m for m in mismatches(db) if m.id in ids and not m.problem]
    _writes(_rescale)(db, todo)
    return len(todo)


def _rescale(db, todo):
    import io
    import json

    import numpy as np

    from .store import _now, _pack
    when = _now()
    with db.con:
        for m in todo:
            f = m.known.nm / m.used
            st = json.loads(db.con.execute("SELECT settings FROM measurements WHERE id = ?", (m.id,)).fetchone()[0])
            notes = db.con.execute("SELECT notes FROM measurements WHERE id = ?", (m.id,)).fetchone()[0]
            note = f"converted from t = {length_text(m.used)} to {m.known.text()} on {when[:10]}"
            db.con.execute("UPDATE measurements SET settings = ?, notes = ? WHERE id = ?",
                           (json.dumps(_new_settings(st, f, m.used, m.known, when), default=str),
                            f"{notes} · {note}" if notes else note, m.id))
            for key, label, unit, v, e in db.con.execute(
                    "SELECT key, label, unit, value, error FROM results WHERE measurement_id = ?", (m.id,)).fetchall():
                p = _power(key, unit)
                if p and v is not None:
                    db.con.execute("UPDATE results SET value = ?, error = ? WHERE measurement_id = ? AND key = ? "
                                   "AND label = ?", (v * f ** p, None if e is None else e * f ** p, m.id, key, label))
            for name, yl, data in db.con.execute(
                    "SELECT name, y_label, data FROM curves WHERE measurement_id = ?", (m.id,)).fetchall():
                if _RHO_UNIT.search(yl or "") and not name.startswith(("Phi", OUTDATED)):      # Phi is an angle
                    with np.load(io.BytesIO(data)) as z:
                        x, y = z["x"], z["y"]
                    db.con.execute("UPDATE curves SET data = ? WHERE measurement_id = ? AND name = ?",
                                   (_pack(x, y * f, y.dtype == np.float32), m.id, name))
