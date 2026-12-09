"""H–T phase diagram from the results stored in the database (GUI-independent).

Every saved evaluation that carries a transition becomes one point:

* a temperature result (unit K, e.g. Tc_mid, T_MI, T_C, T_irr) at the field of that
  measurement (result 'B' or 'H' in T; R(T) at zero field when none is stored);
* a field result (unit T, e.g. Hall fit Hc1, a coercive field, B_c2) at the temperature
  of that measurement (result 'T' in K).

Points are grouped into series 'technique · key [label]' so that the user can choose which
ones belong to the diagram.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# conditions of a measurement, never transitions
T_COND = {"T"}
H_COND = {"B", "H", "B_max", "B max", "field"}
# widths, steps and fit by-products that carry the unit K or T but are no transition
NOT_TRANSITION = re.compile(r"^(d|Δ|delta|w\d*$|width|sigma|FWHM|excluded|R0|step|T_manual_err)", re.I)


@dataclass
class Point:
    sample: str
    technique: str
    series: str
    key: str
    T: float
    H: float
    err: float | None
    measurement_id: int
    measurement: str
    measured_at: str
    axis: str           # 'T' (temperature result) or 'H' (field result)


def _series(technique, key, label):
    return f"{technique} · {key}" + (f" [{label}]" if label else "")


def collect(db, sample_id: int | None = None, zero_field_rt: bool = True) -> list[Point]:
    """All transition points of one sample (or of all samples)."""
    q = ("SELECT m.id, m.technique, m.raw_path, m.label AS mlabel, m.measured_at, s.name AS sample, "
         "r.key, r.label, r.value, r.error, r.unit FROM results r "
         "JOIN measurements m ON m.id = r.measurement_id LEFT JOIN samples s ON s.id = m.sample_id "
         "WHERE r.value IS NOT NULL")
    args = ()
    if sample_id is not None:
        q += " AND m.sample_id = ?"
        args = (int(sample_id),)
    rows = [dict(r) for r in db.con.execute(q, args)]
    by_m: dict[int, list] = {}
    for r in rows:
        by_m.setdefault(r["id"], []).append(r)
    out = []
    for mid, rs in by_m.items():
        cond = {r["key"]: r["value"] for r in rs if r["key"] in T_COND | H_COND and not r["label"]}
        T_m = cond.get("T")
        H_m = next((cond[k] for k in ("B", "H", "field") if k in cond), None)
        tech = rs[0]["technique"]
        if H_m is None and tech == "R(T)" and zero_field_rt:
            H_m = 0.0
        name = rs[0]["mlabel"] or (rs[0]["raw_path"] or "").replace("\\", "/").rsplit("/", 1)[-1]
        for r in rs:
            k, u, v = r["key"], (r["unit"] or "").strip(), r["value"]
            if k in T_COND | H_COND or NOT_TRANSITION.match(k) or not np.isfinite(v):
                continue
            if u == "K" and H_m is not None:
                T, H, axis = v, H_m, "T"
            elif u == "T" and T_m is not None:
                T, H, axis = T_m, abs(v), "H"
            else:
                continue
            out.append(Point(rs[0]["sample"] or "?", tech, _series(tech, k, r["label"]), k, float(T), float(H),
                             r["error"], mid, name, rs[0]["measured_at"] or "", axis))
    out.sort(key=lambda p: (p.series, p.T, p.H))
    return out


def samples_with_points(db) -> list[tuple[int, str, int]]:
    """(sample id, name, number of measurements with results) of every sample with results."""
    q = ("SELECT s.id, s.name, COUNT(DISTINCT m.id) FROM samples s JOIN measurements m ON m.sample_id = s.id "
         "JOIN results r ON r.measurement_id = m.id GROUP BY s.id ORDER BY s.name")
    return [(r[0], r[1], r[2]) for r in db.con.execute(q)]


COLUMNS = ["series", "T [K]", "H [T]", "error", "from", "measurement", "measured", "id"]


def frame(points: list[Point]) -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS, data=[{"series": p.series, "T [K]": p.T, "H [T]": p.H, "error": p.err,
                          "from": "T result" if p.axis == "T" else "H result", "measurement": p.measurement,
                          "measured": p.measured_at, "id": p.measurement_id} for p in points] or None)


def draw(fig, points: list[Point], series: list[str], title: str = "", connect: bool = True,
         swap: bool = False, manual: list | None = None):
    """H (y) against T (x), one marker style per series; ``swap`` puts T on the y axis.
    ``manual``: extra points [(T, H, name)]."""
    fig.clear()
    ax = fig.subplots()
    markers = "osD^v<>ph*"
    for i, s in enumerate(series):
        ps = sorted((p for p in points if p.series == s), key=lambda p: (p.T, p.H))
        if not ps:
            continue
        T = np.array([p.T for p in ps])
        H = np.array([p.H for p in ps])
        e = np.array([p.err if p.err is not None else np.nan for p in ps], float)
        x, y = (H, T) if swap else (T, H)
        ls = "-" if connect and len(ps) > 1 else "none"
        ax.plot(x, y, marker=markers[i % len(markers)], ls=ls, lw=1.2, ms=6, label=s, color=f"C{i % 10}")
        if np.isfinite(e).any():
            err = np.nan_to_num(e)
            if all(p.axis == "T" for p in ps):
                (ax.errorbar(x, y, yerr=err, fmt="none", color=f"C{i % 10}") if swap
                 else ax.errorbar(x, y, xerr=err, fmt="none", color=f"C{i % 10}"))
            elif all(p.axis == "H" for p in ps):
                (ax.errorbar(x, y, xerr=err, fmt="none", color=f"C{i % 10}") if swap
                 else ax.errorbar(x, y, yerr=err, fmt="none", color=f"C{i % 10}"))
    for T, H, nm in manual or []:
        x, y = (H, T) if swap else (T, H)
        ax.plot([x], [y], "x", ms=8, mew=2, color="k")
        ax.annotate(nm, (x, y), textcoords="offset points", xytext=(5, 5), fontsize="small")
    ax.set_xlabel("μ₀H (T)" if swap else "T (K)")
    ax.set_ylabel("T (K)" if swap else "μ₀H (T)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    if series:
        ax.legend(loc="best", fontsize="small")
    ax.set_title(title)
