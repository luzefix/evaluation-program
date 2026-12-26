"""Search over all samples: one row per sample with comparable quantities (GUI-independent).

The Database tab lists every stored column. To compare samples one needs *one* thickness, *one*
Tc … per sample, whatever method it came from. :func:`build` therefore adds combined quantities
(:data:`QUANTITIES`): the first source of the list that has a value is used, within a source the
latest saved measurement. Where a value came from and its error are kept next to it.

Rules that decide about a value:

* Tc is only taken from measurements without a stored field, or with |µ0H| ≤ 0.01 T.
* A measurement with results for several phases (bilayer) gives no combined c or strain, since
  one number would be arbitrary; the single columns ('XRD c mean [CaIrO3] (Å)') stay available.
* Several reflections of one phase are averaged.
* RRR > 1000 was divided by the zero resistance of a superconductor and is left out.
* |strain| > 10 % is a wrong assignment of the peak and is left out (listed in ``ignored``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .overview import per_sample
from .store import MISMATCH_COLUMN

LAB = "lab book"
MAX_STRAIN = 10.0         # %
ZERO_FIELD = 0.01         # T
TC_FAMILY = "Tc"


@dataclass(frozen=True)
class Quantity:
    name: str
    family: str           # quantities of one family are not compared with each other
    sources: tuple        # ((technique or LAB, key), ...) in order of preference
    limit: float | None = None      # larger |values| are ignored


QUANTITIES = [
    Quantity("Tc mid (K)", TC_FAMILY, (("R(T)", "Tc_mid"), (LAB, "result: T_c"), (LAB, "result: RRR or T_c"))),
    Quantity("Tc onset (K)", TC_FAMILY, (("R(T)", "Tc_onset"),)),
    Quantity("Tc zero (K)", TC_FAMILY, (("R(T)", "Tc_zero"),)),
    Quantity("RRR (300 K)", "RRR", (("R(T)", "RRR (300 K)"), (LAB, "result: RRR")), 1000.0),       # above: R(T_min) of a superconductor
    # TEM last: its 'thickness' is often a single layer of a stack
    Quantity("Thickness (nm)", "thickness", (("XRR", "total thickness"), (LAB, "result: d"),
                                             ("XRR", "Kiessig thickness"), ("XRD", "thickness (Laue fit)"),
                                             ("XRD", "thickness (Laue fringes)"), ("TEM", "thickness"))),
    Quantity("Strain in-plane ε_xx (%)", "strain in-plane", (("RSM", "eps_xx"),), MAX_STRAIN),
    Quantity("Strain out-of-plane ε_zz (%)", "strain out-of-plane", (("XRD", "eps_zz"), ("RSM", "eps_zz")),
             MAX_STRAIN),
    Quantity("Lattice parameter c (Å)", "c", (("XRD", "c"), ("RSM", "c"), (LAB, "result: c"))),
    Quantity("Roughness Sq (nm)", "roughness", (("AFM", "Sq"), (LAB, "result: R"))),
    Quantity("Growth temperature, layer 1 (°C)", "growth temperature", ((LAB, "T_Dep"),)),
]
BY_NAME = {q.name: q for q in QUANTITIES}
SAMPLE_COLS = ["sample", "sample_type", "material", "series", "substrate", "orientation"]

_NUM = r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?"
_VALUE = re.compile(rf"^(?:T_?c\s*=\s*)?[~≈]?\s*({_NUM})\s*(?:(?:±|\+/-|\+-)\s*({_NUM}))?\s*(\S*)$", re.I)


def parse_value(text, unit: str = "") -> tuple[float, float]:
    """(value, error) of a lab-book entry such as '29.1', '39.878 ± 0.038', '1,94 nm' or
    'T_c = 21\\,K'; NaN if it is no single number or has another unit than ``unit``."""
    s = str(text if text is not None else "").replace("\\,", " ").replace("$", "").strip()
    m = _VALUE.match(s)
    if not m or (m.group(3) and unit and m.group(3) != unit):
        return np.nan, np.nan
    v, e = (float(g.replace(",", ".")) if g else np.nan for g in m.group(1, 2))
    return v, e


@dataclass
class Samples:
    values: pd.DataFrame                              # one row per sample, index 0..n-1
    errors: dict = field(default_factory=dict)        # quantity -> Series (NaN: no error stored)
    sources: dict = field(default_factory=dict)       # quantity -> Series of str ('' : no value)
    numeric: list = field(default_factory=list)       # columns that can be an axis
    growth: list = field(default_factory=list)        # numeric synthesis parameters
    ignored: list = field(default_factory=list)       # texts: values left out on purpose


def _unit(name: str) -> str:
    m = re.search(r"\(([^()]*)\)$", name)
    return m.group(1) if m else ""


def _from_measurements(rows, limit, note):
    """rows of one (sample, technique, key), any order -> (value, error, measurement id) or None."""
    by_m: dict[int, list] = {}
    for r in sorted(rows, key=lambda r: (r["saved_at"] or "", r["id"]), reverse=True):
        by_m.setdefault(r["id"], []).append(r)
    for mid, rs in by_m.items():
        if len({(r["label"] or "").split(" (")[0] for r in rs}) > 1:
            continue                                      # several phases
        mean = [r for r in rs if "(" not in (r["label"] or "")]
        rs = mean or rs                                   # value averaged over reflections, else average here
        v = float(np.mean([r["value"] for r in rs]))
        if limit is not None and abs(v) > limit:
            note(f"{rs[0]['key']} = {v:.3g} (measurement {mid})")
            continue
        e = rs[0]["error"] if len(rs) == 1 else None
        return v, (float(e) if e is not None else np.nan), mid
    return None


def build(db) -> Samples:
    """All samples of the database with the combined quantities, results and growth parameters."""
    table = db.table(all_samples=True)
    attrs = dict(table.attrs)
    ps = per_sample(table).drop(columns=["ids", "measurements", "thickness_nm"], errors="ignore")
    ps = ps.reset_index(drop=True)
    typed = dict(db.con.execute("SELECT name, thickness_nm FROM samples WHERE thickness_nm IS NOT NULL").fetchall())

    field_of: dict[int, float] = {}
    for mid, v in db.con.execute("SELECT measurement_id, value FROM results WHERE key IN ('B', 'H', 'field') "
                                 "AND value IS NOT NULL AND (label IS NULL OR label = '')"):
        field_of[mid] = max(abs(v), field_of.get(mid, 0.0))
    res: dict[tuple, list] = {}
    for r in db.con.execute("SELECT s.name, m.id, m.technique, m.saved_at, r.key, r.label, r.value, r.error "
                            "FROM results r JOIN measurements m ON m.id = r.measurement_id "
                            "JOIN samples s ON s.id = m.sample_id WHERE r.value IS NOT NULL"):
        res.setdefault((r["name"], r["technique"], r["key"]), []).append(r)
    par = {(r[0], r[1]): (r[2], r[3], r[4]) for r in db.con.execute(
        "SELECT s.name, p.key, p.value, p.num, p.unit FROM sample_params p JOIN samples s ON s.id = p.sample_id")}

    out = Samples(ps)
    combined = {}
    for q in QUANTITIES:
        val, err, src = [], [], []
        for name in ps["sample"]:
            got = (np.nan, np.nan, "")
            if q.family == "thickness" and typed.get(name) is not None:     # the value all tabs use
                val.append(float(typed[name]))
                err.append(np.nan)
                src.append("set for the sample")
                continue
            for tech, key in q.sources:
                if tech == LAB:
                    text, num, unit = par.get((name, key), (None, None, ""))
                    v, e = (float(num), np.nan) if num is not None else parse_value(text, unit or _unit(q.name))
                    if np.isfinite(v):
                        got = (v, e, LAB)
                        break
                    continue
                rows = res.get((name, tech, key), [])
                if q.family == TC_FAMILY:
                    rows = [r for r in rows if field_of.get(r["id"], 0.0) <= ZERO_FIELD]
                hit = _from_measurements(rows, q.limit, lambda t, n=name: out.ignored.append(f"{n}: {t}"))
                if hit:
                    got = (hit[0], hit[1], f"{tech} {key}")
                    break
            for lst, x in zip((val, err, src), got):
                lst.append(x)
        combined[q.name] = pd.Series(val, dtype=float)
        out.errors[q.name] = pd.Series(err, dtype=float)
        out.sources[q.name] = pd.Series(src, dtype=object)

    if "syn: Material" in ps.columns:
        ps["material"] = ps["material"].where(ps["material"].notna(), ps["syn: Material"])
    ps.insert(1, "series", ps["sample"].astype(str).str.extract(r"^([A-Za-z]+)", expand=False))
    results = [c for c in attrs.get("main", []) if c in ps.columns]
    syn = [c for c in attrs.get("syn_key", []) + attrs.get("syn", []) if c in ps.columns]
    ps = ps[[c for c in SAMPLE_COLS if c in ps.columns] + [c for c in ps.columns if c not in SAMPLE_COLS]]
    out.values = pd.concat([ps[[c for c in SAMPLE_COLS if c in ps.columns]], pd.DataFrame(combined),
                            ps[[c for c in ps.columns if c not in SAMPLE_COLS]]], axis=1)

    def is_num(c):
        return c in out.values and pd.api.types.is_numeric_dtype(out.values[c]) and out.values[c].notna().any()
    out.growth = [c for c in syn if is_num(c) and not c.startswith(("syn: elab:", "syn: result:"))]
    out.numeric = [q.name for q in QUANTITIES] + [c for c in [MISMATCH_COLUMN] if is_num(c)] + out.growth + \
        [c for c in results if is_num(c)]
    return out


def parameter_overview(s: Samples, y: str, index=None) -> pd.DataFrame:
    """What is known about ``y`` against every growth / structure parameter, for the rows ``index``.

    Columns: parameter, ``both`` (samples with parameter and y), ``only`` (samples with the
    parameter but without y: candidates to measure), min, max and number of distinct values of the
    parameter among ``both``, and Spearman's rank correlation (NaN below 5 samples, or if one of
    the two does not vary). A correlation here is a hint: parameters are often changed together."""
    df = s.values if index is None else s.values.loc[index]
    fam = BY_NAME[y].family if y in BY_NAME else y
    cand = [q.name for q in QUANTITIES if q.family != fam]
    cand += [c for c in [MISMATCH_COLUMN] + s.growth if c in df.columns and c != y and
             not (c.startswith("syn: T_Dep") )]          # = 'Growth temperature, layer 1'
    yv = pd.to_numeric(df[y], errors="coerce")
    rows = []
    for c in cand:
        x = pd.to_numeric(df[c], errors="coerce")
        both = x.notna() & yv.notna()
        n, xb = int(both.sum()), x[both]
        rho = np.nan
        if n >= 5 and xb.nunique() > 1 and yv[both].nunique() > 1:
            rho = float(xb.rank().corr(yv[both].rank()))        # Spearman = Pearson of the ranks
        rows.append((c, n, int((x.notna() & yv.isna()).sum()), xb.min() if n else np.nan,
                     xb.max() if n else np.nan, int(xb.nunique()), rho))
    out = pd.DataFrame(rows, columns=["parameter", "both", "only", "min", "max", "distinct", "rho"])
    out = out[(out["both"] > 0) | (out["only"] > 0)]
    return out.assign(_a=out["rho"].abs().fillna(-1)).sort_values(["_a", "both", "only"], ascending=False,
                                                                 kind="stable").drop(columns="_a").reset_index(drop=True)
