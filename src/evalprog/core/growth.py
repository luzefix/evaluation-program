"""Start values for XRR (and other) fits from the growth parameters of a sample.

The elabFTW sync stores the 'Thin Film Growth' table of every sample as sample
parameters: 'Material', 'Dep volume' (µl), precursor masses 'Prec1 m' … (mg) and
'Solvent volume' (ml) of the first layer, 'L2 …', 'L3 …' for further layers, and earlier
thicknesses as 'result: d' (nm). Saved XRR fits add 'total thickness' results.

Calibration per material from single-layer samples with a known thickness::

    d = k · V_dep · c        c = Σ precursor mass / solvent volume (mg/ml)

k is the mean of d / (V c) over the calibration samples (spread = its standard deviation),
so a solution of different concentration scales the prediction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

# names used in the growth table -> formula (keys compared in upper case without spaces)
MATERIALS = {
    "CIO": "CaIrO3", "CAIRO3": "CaIrO3", "SIO": "SrIrO3", "SRIRO3": "SrIrO3", "SRO": "SrRuO3", "SRRUO3": "SrRuO3",
    "NNO": "NdNiO3", "NDNIO3": "NdNiO3", "LCO": "La2CuO4", "LA2CUO4": "La2CuO4",
    "LSCO": "La1.85Sr0.15CuO4", "LA1.85SR0.15CUO4": "La1.85Sr0.15CuO4",
}
SUBSTRATES = {"STO": "SrTiO3", "SRTIO3": "SrTiO3", "LSAO": "SrLaAlO4", "SRLAALO4": "SrLaAlO4", "LAO": "LaAlO3",
              "LAALO3": "LaAlO3", "LSAT": "LSAT", "NGO": "NdGaO3", "NDGAO3": "NdGaO3", "DSO": "DyScO3",
              "DYSCO3": "DyScO3", "GSO": "GdScO3", "GDSCO3": "GdScO3", "MGO": "MgO"}


def _num(v):
    try:
        return float(str(v).replace(",", ".").split()[0])
    except (ValueError, IndexError, TypeError):
        return None


def material_formula(name: str | None) -> str | None:
    if not name:
        return None
    k = name.strip().replace(" ", "").upper()
    return MATERIALS.get(k) or next((v for kk, v in MATERIALS.items() if k.startswith(kk) and len(kk) > 2), None)


def substrate_formula(text: str | None) -> str | None:
    if not text:
        return None
    m = re.match(r"\s*([A-Za-z0-9.]+)", text)
    return SUBSTRATES.get(m.group(1).upper()) if m else None


@dataclass
class GrownLayer:
    index: int               # 1 = first deposited (on the substrate)
    material: str            # as written in the growth table
    formula: str | None
    volume_ul: float | None
    conc: float | None       # mg/ml
    d_nm: float | None = None        # prediction
    d_err_nm: float | None = None
    note: str = ""


def grown_layers(params: dict) -> list[GrownLayer]:
    """Layers in deposition order from the growth parameters of one sample."""
    out = []
    for i, pre in enumerate(("", "L2 ", "L3 ", "L4 "), start=1):
        mat = params.get(f"{pre}Material")
        vol = _num(params.get(f"{pre}Dep volume"))
        if mat is None and vol is None:
            if i > 1:
                break
            continue
        masses = [_num(v) for k, v in params.items() if re.fullmatch(rf"{pre}Prec\d+ m", k)]
        masses = [m for m in masses if m]
        solv = _num(params.get(f"{pre}Solvent volume"))
        conc = sum(masses) / solv if masses and solv else None
        out.append(GrownLayer(i, mat or "?", material_formula(mat), vol, conc))
    return out


def sample_params(db, sample: str) -> dict:
    return {r[0]: r[1] for r in db.con.execute(
        "SELECT p.key, p.value FROM sample_params p JOIN samples s ON s.id = p.sample_id WHERE s.name = ?",
        (sample,))}


def _known_thickness(db, sample: str, params: dict):
    """Thickness in nm: latest saved XRR fit, else 'result: d' of the growth entry."""
    r = db.con.execute(
        "SELECT r.value FROM results r JOIN measurements m ON m.id = r.measurement_id JOIN samples s "
        "ON s.id = m.sample_id WHERE s.name = ? AND m.technique = 'XRR' AND r.key = 'total thickness' "
        "ORDER BY m.saved_at DESC LIMIT 1", (sample,)).fetchone()
    if r and r[0]:
        return float(r[0]), "XRR fit"
    d = _num(params.get("result: d"))
    return (d, "growth entry") if d else (None, "")


@dataclass
class Calibration:
    formula: str
    k: float                 # nm per (µl · mg/ml)
    k_std: float
    points: list = field(default_factory=list)      # (sample, V, c, d, source)

    def describe(self):
        rates = [d / v for _s, v, _c, d, _src in self.points]
        return (f"{self.formula}: {np.mean(rates):.4f} nm/µl (n = {len(self.points)}, "
                f"spread {100 * self.k_std / self.k:.0f} %; " +
                ", ".join(f"{s} {d:g} nm/{v:g} µl" for s, v, _c, d, _src in self.points) + ")")


def calibrations(db) -> dict[str, Calibration]:
    """Deposition rate per material from single-layer samples with a known thickness."""
    names = [r[0] for r in db.con.execute("SELECT name FROM samples")]
    pts: dict[str, list] = {}
    for name in names:
        p = sample_params(db, name)
        layers = grown_layers(p)
        if len(layers) != 1:
            continue
        L = layers[0]
        if not (L.formula and L.volume_ul and L.conc):
            continue
        d, src = _known_thickness(db, name, p)
        if d:
            pts.setdefault(L.formula, []).append((name, L.volume_ul, L.conc, d, src))
    out = {}
    for f, ps in pts.items():
        ks = np.array([d / (v * c) for _n, v, c, d, _s in ps])
        out[f] = Calibration(f, float(ks.mean()), float(ks.std(ddof=1)) if ks.size > 1 else float(0.2 * ks.mean()),
                             ps)
    return out


def predict(db, sample: str):
    """(substrate formula or None, layers in deposition order with d_nm filled where calibrated, calibrations)."""
    p = sample_params(db, sample)
    if not p:
        raise ValueError(f"No growth parameters for '{sample}' in the database (elabFTW sync).")
    cal = calibrations(db)
    layers = grown_layers(p)
    if not layers:
        raise ValueError(f"'{sample}' has no 'Material' / 'Dep volume' in its growth entry.")
    for L in layers:
        c = cal.get(L.formula)
        if c is None:
            L.note = "no calibration sample for this material"
        elif not (L.volume_ul and L.conc):
            L.note = "deposition volume or concentration missing"
        else:
            L.d_nm = c.k * L.volume_ul * L.conc
            L.d_err_nm = c.k_std * L.volume_ul * L.conc
    return substrate_formula(p.get("Substrate")), layers, cal
