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
NOT_TRANSITION = re.compile(r"^(d|Δ|delta|w\d*$|width|sigma|FWHM|excluded|R0|step|T_manual_err|theta|θ)", re.I)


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


def the_maps(db, sample_id: int) -> dict[str, list]:
    """Stored topological-Hall residuals (curves '<…> THE residual' saved by the Hall fit of R(H))
    of one sample, grouped by fit ('Hall fit Re1 up', …): {name: [(T, |H|, ρxy^unc·sign(H)), …]}.
    Of each branch the field half with the larger hump is kept and folded to |H| ≥ 0 (the hump
    of one branch sits at one field sign), so the map lies on the same axes as the points."""
    q = ("SELECT c.measurement_id AS mid, c.name FROM curves c JOIN measurements m ON m.id = c.measurement_id "
         "WHERE m.sample_id = ? AND c.name LIKE '% THE residual'")
    out: dict[str, list] = {}
    for r in db.con.execute(q, (int(sample_id),)).fetchall():
        t = db.con.execute("SELECT value FROM results WHERE measurement_id = ? AND key = 'T' "
                           "AND (label IS NULL OR label = '')", (r["mid"],)).fetchone()
        if t is None or t[0] is None:
            continue
        c = next((c for c in db.curves(r["mid"]) if c.name == r["name"]), None)
        if c is None:
            continue
        H, y = np.asarray(c.x, float), np.asarray(c.y, float)
        ok = np.isfinite(H) & np.isfinite(y)
        H, y = H[ok], y[ok]
        pos, neg = H >= 0, H < 0
        half = pos if (np.abs(y[pos]).max(initial=0) >= np.abs(y[neg]).max(initial=0)) else neg
        o = np.argsort(np.abs(H[half]))
        out.setdefault(r["name"][:-len(" THE residual")], []).append(
            (float(t[0]), np.abs(H[half])[o], (y[half] * np.sign(H[half] + 1e-300))[o]))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


class FitMap(list):
    """Fit-series parameter map: [(H, T array, value array), …] sorted by field (see fit_maps)."""
    parameter = ""


def fit_maps(db, sample_id: int) -> dict[str, FitMap]:
    """Parameters of R(T) fit series (curves 'fit series n', 'fit series A', … saved by the R(T) fit
    window) of one sample against T, one curve per measurement at the field of that measurement
    (result B / H, 0 T when none is stored): {'fit series n': FitMap}."""
    q = ("SELECT c.measurement_id AS mid, c.name FROM curves c JOIN measurements m ON m.id = c.measurement_id "
         "WHERE m.sample_id = ? AND c.name LIKE 'fit series %'")
    out: dict[str, FitMap] = {}
    for r in db.con.execute(q, (int(sample_id),)).fetchall():
        h = db.con.execute("SELECT value FROM results WHERE measurement_id = ? AND key IN ('B', 'H', 'field') "
                           "AND (label IS NULL OR label = '') AND value IS NOT NULL", (r["mid"],)).fetchone()
        c = next((c for c in db.curves(r["mid"]) if c.name == r["name"]), None)
        if c is None:
            continue
        T, y = np.asarray(c.x, float), np.asarray(c.y, float)
        ok = np.isfinite(T) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        o = np.argsort(T[ok])
        m = out.setdefault(r["name"], FitMap())
        m.parameter = r["name"][len("fit series "):]
        m.append((abs(float(h[0])) if h is not None else 0.0, T[ok][o], y[ok][o]))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def draw_fit_map(ax, curves: FitMap, swap: bool = False):
    """Colour map of a fit-series parameter (e.g. the exponent n) over T and field: one row per
    measured field, values on a common T grid; no extrapolation beyond each series."""
    if not curves:
        return None
    Hs = np.array([c[0] for c in curves])
    tlo, thi = min(float(c[1].min()) for c in curves), max(float(c[1].max()) for c in curves)
    grid = np.linspace(tlo, thi, 300)
    Z = np.array([np.interp(grid, c[1], c[2], left=np.nan, right=np.nan) for c in curves])
    if len(Hs) == 1:
        He = np.array([max(Hs[0] - 0.25, 0.0), Hs[0] + 0.25])
    else:
        mid = (Hs[1:] + Hs[:-1]) / 2
        He = np.concatenate([[max(Hs[0] - (mid[0] - Hs[0]), 0.0)], mid, [Hs[-1] + (Hs[-1] - mid[-1])]])
    Te = np.concatenate([[tlo], (grid[1:] + grid[:-1]) / 2, [thi]])
    if swap:
        m = ax.pcolormesh(He, Te, Z.T, cmap="viridis", shading="flat", zorder=0)
        ax.set_xlim(0, He[-1])
        ax.set_ylim(0, thi)
    else:
        m = ax.pcolormesh(Te, He, Z, cmap="viridis", shading="flat", zorder=0)
        ax.set_xlim(0, thi)
        ax.set_ylim(0, He[-1])
    ax.figure.colorbar(m, ax=ax, label=curves.parameter)
    return m


def draw_map(ax, curves: list, swap: bool = False, unit: str = ""):
    """Colour map ρxy^unc(T, H) under the points: one column per temperature (edges halfway
    between neighbouring temperatures), values on a common field grid."""
    if not curves:
        return None
    Ts = np.array([c[0] for c in curves])
    hmax = max(float(c[1].max()) for c in curves if len(c[1]))
    grid = np.linspace(0, hmax, 300)
    Z = np.array([np.interp(grid, c[1], c[2], left=np.nan, right=np.nan) for c in curves])
    if len(Ts) == 1:
        Te = np.array([Ts[0] - 0.5, Ts[0] + 0.5])
    else:
        mid = (Ts[1:] + Ts[:-1]) / 2
        Te = np.concatenate([[Ts[0] - (mid[0] - Ts[0])], mid, [Ts[-1] + (Ts[-1] - mid[-1])]])
    He = np.concatenate([[0], (grid[1:] + grid[:-1]) / 2, [hmax]])
    lim = np.nanmax(np.abs(Z)) if np.isfinite(Z).any() else 1.0
    if swap:
        m = ax.pcolormesh(He, Te, Z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat", zorder=0)
    else:
        m = ax.pcolormesh(Te, He, Z.T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat", zorder=0)
    tlo, thi = min(0.0, ax.get_xlim()[0] if not swap else ax.get_ylim()[0]), max(Te[-1], (ax.get_ylim() if swap else ax.get_xlim())[1])
    if swap:
        ax.set_xlim(0, hmax)
        ax.set_ylim(tlo, thi)
    else:
        ax.set_ylim(0, hmax)
        ax.set_xlim(tlo, thi)
    ax.figure.colorbar(m, ax=ax, label=f"ρxy^unc (THE){' [' + unit + ']' if unit else ''}")
    return m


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
