"""Evaluation of IV characteristics (no GUI): critical currents, diode effect, symmetry analysis.

Conventions (V(I, H) measured on the symmetric grid ``I_set``)::

    V_odd(I)  = [V(I) - V(-I)] / 2          V_even(I) = [V(I) + V(-I)] / 2
    V_oe = [V_odd(H) + V_odd(-H)] / 2       (odd in I, even in H: R*I)
    V_oo = [V_odd(H) - V_odd(-H)] / 2       (Hall-like)
    V_ee = [V_even(H) + V_even(-H)] / 2     (heating, offset)
    V_eo = [V_even(H) - V_even(-H)] / 2     (non-reciprocal)
    gamma = V_eo / (V_oe * I * |H|)         [1/(A T)], H != 0, only meaningful in the roughly linear
                                            range (not around Ic)
    Ic+ , Ic- (negative) from |V| >= V_crit on the outward branch, linear interpolation;
    dIc = Ic+ - |Ic-|,  eta = dIc / (Ic+ + |Ic-|),  dIc_anti(H) = [dIc(H) - dIc(-H)] / 2

Branch numbers count the segments of ``iv_params["path"]`` from 1; the default path
[0, 1, 0, -1, 0] gives 1 = 0 -> +I (switching), 2 = +I -> 0 (retrapping), 3 = 0 -> -I, 4 = -I -> 0.
Everything here works on :class:`evalprog.core.iv.io.IVRun` and never extrapolates: only |I| that
exist on both sides are paired. Points with ``compliance = 1`` are excluded from fits and pairs.
"""

from __future__ import annotations

import math

import numpy as np

from .io import H_TOL

VOLTAGE_COLUMNS = ("V_V", "V_smu_V", "V_vm_V")
SWITCHING, RETRAPPING, BOTH = "sw", "ret", "all"


# --------------------------------------------------------------------------------------- branches
def segments(path) -> dict:
    """{branch number: (sign, direction)} for a sweep path. direction: 'out' (|I| grows), 'in' (|I|
    shrinks), 'cross' (changes sign inside the segment) or 'hold'."""
    out = {}
    p = [float(x) for x in path]
    for k in range(1, len(p)):
        a, b = p[k - 1], p[k]
        if a * b < 0:
            out[k] = (1 if b > 0 else -1, "cross")
        elif abs(b) > abs(a):
            out[k] = (1 if b > 0 else -1, "out")
        elif abs(b) < abs(a):
            out[k] = (1 if a > 0 else -1, "in")
        else:
            out[k] = (1 if (a > 0 or b > 0) else -1, "hold")
    return out


def branch_roles(run_or_path) -> dict:
    """{'sw+': n, 'ret+': n, 'sw-': n, 'ret-': n}: first branch of each role (missing roles left out)."""
    path = getattr(run_or_path, "path_segments", run_or_path)
    roles = {}
    for n, (sg, d) in sorted(segments(path).items()):
        name = {"out": "sw", "in": "ret"}.get(d)
        if name:
            roles.setdefault(f"{name}{'+' if sg > 0 else '-'}", n)
    return roles


def pick_voltage(run, vcol: str = "V_V") -> str:
    """The requested voltage column, or V_V if it is empty (e.g. no external voltmeter)."""
    if vcol in run.data and run.has(vcol):
        return vcol
    return "V_V"


def pick_current(run) -> str:
    return "I_A" if run.has("I_A") else "I_set_A"


def _ordered(run, vcol, icol=None):
    """Arrays in acquisition order: I, V, branch, compliance (rows with NaN I or V are dropped)."""
    vcol = pick_voltage(run, vcol)
    icol = icol or pick_current(run)
    I, V = run.col(icol), run.col(vcol)
    n = min(len(I), len(V))
    if n == 0:
        z = np.empty(0)
        return z, z, z, z, z
    I, V = I[:n], V[:n]
    br = run.col("branch")[:n] if len(run.col("branch")) >= n else np.full(n, np.nan)
    cp = run.col("compliance")[:n] if len(run.col("compliance")) >= n else np.zeros(n)
    Iset = run.col("I_set_A")[:n] if len(run.col("I_set_A")) >= n else I
    ok = np.isfinite(I) & np.isfinite(V)
    return I[ok], V[ok], br[ok], np.nan_to_num(cp[ok]), Iset[ok]


def branch_xy(run, b: int, vcol: str = "V_V", icol=None):
    """I, V, compliance of branch ``b`` in acquisition order."""
    I, V, br, cp, _ = _ordered(run, vcol, icol)
    m = br == b
    return I[m], V[m], cp[m]


def branches_present(run) -> list:
    br = run.col("branch")
    return [int(b) for b in np.unique(br[np.isfinite(br)])]


# --------------------------------------------------------------------------------------- Ic
def crossing(I, V, vcrit: float, direction: str = "out", compliance=None) -> tuple:
    """Current where |V| reaches V_crit. -> (value, sigma, at_compliance).

    'out': first point (in sweep order) with |V| >= vcrit, linear between it and its predecessor.
    'in' : first point with |V| < vcrit after the branch started above it (retrapping current).
    sigma is half the step between the two points used. NaN: criterion not reached (no switching up to
    the largest current of the branch) or no predecessor point to interpolate from."""
    I, V = np.asarray(I, float), np.abs(np.asarray(V, float))
    cp = np.zeros(len(I)) if compliance is None else np.asarray(compliance, float)
    if len(I) < 2:
        return math.nan, math.nan, False
    if direction == "out":
        idx = np.flatnonzero(V >= vcrit)
    else:
        if V[0] < vcrit:
            return math.nan, math.nan, False
        idx = np.flatnonzero(V < vcrit)
    if len(idx) == 0 or idx[0] == 0:
        return math.nan, math.nan, False
    j = int(idx[0])
    i0, i1, v0, v1 = I[j - 1], I[j], V[j - 1], V[j]
    val = i1 if v1 == v0 else i0 + (vcrit - v0) * (i1 - i0) / (v1 - v0)
    return float(val), 0.5 * abs(i1 - i0), bool(cp[j] > 0.5 or cp[j - 1] > 0.5)


def _branch_with_predecessor(run, b, vcol, icol):
    """Branch data; for a retrapping branch the last point of the preceding branch is put in front
    (the start point of a branch is not recorded from branch 2 on)."""
    I, V, br, cp, _ = _ordered(run, vcol, icol)
    m = br == b
    Ib, Vb, Cb = I[m], V[m], cp[m]
    prev = np.flatnonzero(br == b - 1)
    if len(prev) and len(Ib):
        k = prev[-1]
        Ib, Vb, Cb = np.r_[I[k], Ib], np.r_[V[k], Vb], np.r_[cp[k], Cb]
    return Ib, Vb, Cb


def ic_run(run, vcrit: float, vcol: str = "V_V", icol=None) -> dict:
    """Ic+/Ic- (negative) and retrapping currents Ir+/Ir- of one IV measurement."""
    res = {"Ic_plus_A": math.nan, "Ic_minus_A": math.nan, "s_Ic_plus_A": math.nan, "s_Ic_minus_A": math.nan,
           "Ir_plus_A": math.nan, "Ir_minus_A": math.nan, "s_Ir_plus_A": math.nan, "s_Ir_minus_A": math.nan,
           "flags": []}
    if run.kind != "iv":
        return res
    roles = branch_roles(run)
    for role, key, direction in (("sw+", "Ic_plus_A", "out"), ("sw-", "Ic_minus_A", "out"),
                                 ("ret+", "Ir_plus_A", "in"), ("ret-", "Ir_minus_A", "in")):
        b = roles.get(role)
        if b is None:
            continue
        I, V, C = _branch_with_predecessor(run, b, vcol, icol) if direction == "in" else \
            branch_xy(run, b, vcol, icol)
        val, sig, at_c = crossing(I, V, vcrit, direction, C)
        res[key], res["s_" + key] = val, sig
        if at_c and math.isfinite(val):
            res["flags"].append(f"{key[:-2]} reached at a compliance point")
    return res


# --------------------------------------------------------------------------------------- fits
def _in_window(x, window):
    lo, hi = window if window else (0.0, 0.0)
    m = np.ones(len(x), bool)
    if hi and hi > 0:
        m &= np.abs(x) <= hi
    if lo and lo > 0:
        m &= np.abs(x) >= lo
    return m


def power_law_n(I, V, window=None, compliance=None) -> tuple:
    """Exponent n of V ~ I^n (log-log fit of |V| against |I|, |I| inside ``window`` = (lo, hi) in A,
    hi = 0: no upper limit). -> (n, sigma_n, points). NaN with fewer than 3 usable points."""
    I, V = np.abs(np.asarray(I, float)), np.abs(np.asarray(V, float))
    ok = np.isfinite(I) & np.isfinite(V) & (I > 0) & (V > 0) & _in_window(I, window)
    if compliance is not None:
        ok &= np.asarray(compliance, float) < 0.5
    if ok.sum() < 3:
        return math.nan, math.nan, int(ok.sum())
    x, y = np.log10(I[ok]), np.log10(V[ok])
    if np.ptp(x) == 0:
        return math.nan, math.nan, int(ok.sum())
    p, cov = np.polyfit(x, y, 1, cov=True) if ok.sum() > 3 else (np.polyfit(x, y, 1), np.full((2, 2), np.nan))
    return float(p[0]), float(math.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) else math.nan, int(ok.sum())


def n_run(run, window=None, vcol="V_V", icol=None) -> dict:
    """n+ and n- of a measurement (switching branches)."""
    out = {"n_plus": math.nan, "n_minus": math.nan, "s_n_plus": math.nan, "s_n_minus": math.nan}
    roles = branch_roles(run)
    for role, key in (("sw+", "n_plus"), ("sw-", "n_minus")):
        if role in roles:
            I, V, C = branch_xy(run, roles[role], vcol, icol)
            n, s, _ = power_law_n(I, V, window, C)
            out[key], out["s_" + key] = n, s
    return out


def linear_fit(I, V, window=None, through_origin=False) -> tuple:
    """V = R I (+ V0) in a current window. -> (R, sigma_R, V0, points)."""
    I, V = np.asarray(I, float), np.asarray(V, float)
    ok = np.isfinite(I) & np.isfinite(V) & _in_window(I, window)
    n = int(ok.sum())
    if n < 2 or np.ptp(I[ok]) == 0 and not through_origin:
        return math.nan, math.nan, math.nan, n
    x, y = I[ok], V[ok]
    if through_origin:
        R = float(np.sum(x * y) / np.sum(x * x))
        dof = n - 1
        s = math.sqrt(np.sum((y - R * x) ** 2) / dof / np.sum(x * x)) if dof > 0 else math.nan
        return R, s, 0.0, n
    if n == 2:
        p = np.polyfit(x, y, 1)
        return float(p[0]), math.nan, float(p[1]), n
    p, cov = np.polyfit(x, y, 1, cov=True)
    return float(p[0]), float(math.sqrt(cov[0, 0])), float(p[1]), n


def resistance(run, window=None, vcol="V_V", mode=SWITCHING, use_odd=True) -> dict:
    """R from a linear fit in a current window. With ``use_odd`` (default) on V_odd of the +/-I pairs
    (offset free, through the origin); otherwise on V(I) of the switching branches with offset."""
    if use_odd:
        c = symmetric_curve(run, mode, vcol)
        if len(c["I"]) >= 2:
            R, s, _v0, n = linear_fit(c["I"], c["odd"], window, through_origin=True)
            return {"R_Ohm": R, "s_R_Ohm": s, "points": n, "source": "V_odd"}
    roles = branch_roles(run)
    I, V = [], []
    for role in ("sw+", "sw-"):
        if role in roles:
            i, v, cp = branch_xy(run, roles[role], vcol)
            I.append(i[cp < 0.5]); V.append(v[cp < 0.5])
    if not I:
        return {"R_Ohm": math.nan, "s_R_Ohm": math.nan, "points": 0, "source": ""}
    R, s, _v0, n = linear_fit(np.concatenate(I), np.concatenate(V), window)
    return {"R_Ohm": R, "s_R_Ohm": s, "points": n, "source": "V(I)"}


def didv(I, V, smooth: int = 1) -> tuple:
    """dV/dI along a branch (acquisition order). ``smooth``: moving average over that many points
    of V and I before differentiating. -> (I, dV/dI)."""
    I, V = np.asarray(I, float), np.asarray(V, float)
    if len(I) < 3:
        return I, np.full(len(I), np.nan)
    k = max(1, int(smooth))
    if k > 1 and len(I) > k:
        ker = np.ones(k) / k
        pad = k // 2
        Ip = np.r_[np.full(pad, I[0]), I, np.full(k - 1 - pad, I[-1])]
        Vp = np.r_[np.full(pad, V[0]), V, np.full(k - 1 - pad, V[-1])]
        I, V = np.convolve(Ip, ker, "valid"), np.convolve(Vp, ker, "valid")
    with np.errstate(all="ignore"):
        dI, dV = np.gradient(I), np.gradient(V)
        d = np.where(dI != 0, dV / dI, np.nan)
    return I, d


# --------------------------------------------------------------------------------------- symmetry in I
def _levels(I, scale):
    return np.round(np.abs(I) / scale, 7)


def symmetric_curve(run, mode: str = SWITCHING, vcol: str = "V_V") -> dict:
    """V_odd(|I|) and V_even(|I|) of one measurement from the +I and -I branches that go outward
    (mode 'sw'), inward ('ret') or both averaged ('all'). Only |I| present on both sides are used;
    compliance points are left out. dc_nr: the stored V_odd_V / V_even_V with sem_V.
    -> {'I': |I| ascending, 'odd', 'even', 'sem', 'n_pairs'}"""
    empty = {"I": np.empty(0), "odd": np.empty(0), "even": np.empty(0), "sem": np.empty(0), "n_pairs": 0}
    if run.kind == "dc_nr":
        A, o, e = run.col("amplitude_A", "steps"), run.col("V_odd_V", "steps"), run.col("V_even_V", "steps")
        n = min(len(A), len(o), len(e))
        if n == 0:
            return empty
        s = run.col("sem_V", "steps")
        s = s[:n] if len(s) >= n else np.full(n, np.nan)
        A, o, e = A[:n], o[:n], e[:n]
        ok = np.isfinite(A) & np.isfinite(o) & np.isfinite(e) & (A > 0)
        srt = np.argsort(A[ok])
        return {"I": A[ok][srt], "odd": o[ok][srt], "even": e[ok][srt], "sem": s[ok][srt], "n_pairs": int(ok.sum())}
    if run.kind != "iv":
        return empty
    roles = branch_roles(run)
    pos = [roles[r] for r in (("sw+",) if mode == SWITCHING else ("ret+",) if mode == RETRAPPING else ("sw+", "ret+"))
           if r in roles]
    neg = [roles[r] for r in (("sw-",) if mode == SWITCHING else ("ret-",) if mode == RETRAPPING else ("sw-", "ret-"))
           if r in roles]
    I, V, br, cp, Iset = _ordered(run, vcol)
    if not pos or not neg or len(I) == 0:
        return empty
    key = Iset if np.isfinite(Iset).any() else I
    key = np.where(np.isfinite(key), key, I)
    scale = float(np.nanmax(np.abs(key))) or 1.0

    def side(bs, sign):
        m = np.isin(br, bs) & (cp < 0.5) & (np.sign(key) == sign)
        lv = _levels(key[m], scale)
        out = {}
        for l, i, v in zip(lv, key[m], V[m]):
            out.setdefault(l, []).append((abs(i), v))
        return {l: (np.mean([x[0] for x in p]), np.mean([x[1] for x in p])) for l, p in out.items()}

    p, m = side(pos, 1), side(neg, -1)
    common = sorted(set(p) & set(m))
    if not common:
        return empty
    Ia = np.array([0.5 * (p[l][0] + m[l][0]) for l in common])
    vp, vm = np.array([p[l][1] for l in common]), np.array([m[l][1] for l in common])
    return {"I": Ia, "odd": 0.5 * (vp - vm), "even": 0.5 * (vp + vm), "sem": np.full(len(Ia), np.nan),
            "n_pairs": len(common)}


# --------------------------------------------------------------------------------------- grouping helpers
def cluster(values, tol: float) -> np.ndarray:
    """Cluster index of every value (values closer than ``tol`` to the start of a cluster belong to it);
    NaN gets -1."""
    v = np.asarray(values, float)
    lab = np.full(len(v), -1, int)
    idx = [i for i in np.argsort(v) if np.isfinite(v[i])]
    c, start = -1, None
    for i in idx:
        if start is None or v[i] - start > tol:
            c += 1
            start = v[i]
        lab[i] = c
    return lab


def same_field(a, b, tol: float = H_TOL) -> bool:
    return abs(a - b) <= tol


def temperatures(runs, tol: float = 0.05) -> list:
    """Distinct set temperatures (cluster means) of the runs."""
    T = np.array([r.T_set for r in runs], float)
    lab = cluster(T, tol)
    return [float(np.mean(T[lab == c])) for c in range(lab.max() + 1)] if len(T) and lab.max() >= 0 else []


# --------------------------------------------------------------------------------------- full decomposition
def decompose(runs, T_sel: float, tol_T: float = 0.05, mode: str = SWITCHING, vcol: str = "V_V") -> dict:
    """V(I, H) at one temperature -> the four symmetry components V_oe, V_oo, V_ee, V_eo on the
    common |I| grid and gamma, for every H >= 0 that has its -H partner (H = 0 is its own partner).

    Several measurements of the same field are averaged. Fields without a partner are listed in
    ``unpaired`` (signed values) and not silently dropped. dc_nr: ``sem`` is propagated.
    -> dict(I, H, oe, oo, ee, eo, sem, gamma, unpaired, n_runs)  (arrays H x I)"""
    sets = {}                                           # rounded field -> [curves]
    fields = {}
    n_runs = 0
    for r in runs:
        if r.kind not in ("iv", "dc_nr") or not math.isfinite(r.T_set) or abs(r.T_set - T_sel) > tol_T:
            continue
        H = r.H_set
        if not math.isfinite(H):
            continue
        c = symmetric_curve(r, mode, vcol)
        if len(c["I"]) == 0:
            continue
        k = next((q for q in fields if same_field(q, H)), None)
        if k is None:
            k = H
            fields[k] = []
        fields[k].append(c)
        n_runs += 1
    if not fields:
        return {"I": np.empty(0), "H": np.empty(0), "unpaired": [], "n_runs": 0}
    grid = np.unique(np.round(np.concatenate([c["I"] for cs in fields.values() for c in cs]), 15))

    def mean_at(h):
        od, ev, se = [], [], []
        for c in fields[h]:
            ok = (grid >= c["I"].min() * (1 - 1e-9)) & (grid <= c["I"].max() * (1 + 1e-9))
            od.append(np.where(ok, np.interp(grid, c["I"], c["odd"]), np.nan))
            ev.append(np.where(ok, np.interp(grid, c["I"], c["even"]), np.nan))
            se.append(np.where(ok, np.interp(grid, c["I"], c["sem"]), np.nan))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                n = np.sum(np.isfinite(od), 0)
                sem = np.sqrt(np.nansum(np.square(se), 0)) / np.maximum(n, 1)
                sem = np.where(np.isfinite(se).any(0), sem, np.nan)
                return np.nanmean(od, 0), np.nanmean(ev, 0), sem

    def partner(h):
        return next((q for q in fields if same_field(q, -h)), None)

    pos = sorted({round(abs(h), 9) for h in fields})
    Hs, rows = [], {k: [] for k in ("oe", "oo", "ee", "eo", "sem")}
    unpaired = []
    for hp in pos:
        a = next((q for q in fields if same_field(q, hp)), None)
        b = a if hp == 0 else next((q for q in fields if same_field(q, -hp)), None)
        if a is None or b is None:
            unpaired.extend(sorted(q for q in fields if same_field(abs(q), hp)))
            continue
        po, pe, ps = mean_at(a)
        mo, me, ms = (po, pe, ps) if a is b else mean_at(b)
        rows["oe"].append(0.5 * (po + mo)); rows["oo"].append(0.5 * (po - mo))
        rows["ee"].append(0.5 * (pe + me)); rows["eo"].append(0.5 * (pe - me))
        rows["sem"].append(0.5 * np.hypot(ps, ms))
        Hs.append(hp)
    res = {"I": grid, "H": np.array(Hs), "unpaired": unpaired, "n_runs": n_runs}
    for k, v in rows.items():
        res[k] = np.array(v).reshape(len(Hs), len(grid))
    with np.errstate(all="ignore"):
        g = res["eo"] / (res["oe"] * grid[None, :] * res["H"][:, None])
    g[~np.isfinite(g)] = np.nan
    res["gamma"] = g
    return res


def gamma_summary(dec: dict, I_max: float) -> list:
    """gamma per field as the median over |I| <= I_max (the roughly linear range): [(H, gamma, spread)]."""
    out = []
    if not len(dec.get("H", [])):
        return out
    m = dec["I"] <= I_max
    for h, g in zip(dec["H"], dec["gamma"]):
        v = g[m]
        v = v[np.isfinite(v)]
        if h == 0 or len(v) == 0:
            continue
        out.append((float(h), float(np.median(v)), float(np.median(np.abs(v - np.median(v))) * 1.4826)))
    return out


# --------------------------------------------------------------------------------------- diode effect
def ic_points(runs, vcrit: float, vcol: str = "V_V", n_window=None) -> list:
    """One entry per IV measurement (or per repeat row of an ``ic`` file): T, H, Ic+, Ic-, sigmas, Ir."""
    pts = []
    for r in runs:
        if r.kind == "iv":
            q = ic_run(r, vcrit, vcol)
            n = n_run(r, n_window, vcol) if n_window is not None else {}
            pts.append({"T": r.T_set, "H": r.H_set, "Ic_plus": q["Ic_plus_A"], "Ic_minus": q["Ic_minus_A"],
                        "s_Ic_plus": q["s_Ic_plus_A"], "s_Ic_minus": q["s_Ic_minus_A"],
                        "Ir_plus": q["Ir_plus_A"], "Ir_minus": q["Ir_minus_A"],
                        "s_Ir_plus": q["s_Ir_plus_A"], "s_Ir_minus": q["s_Ir_minus_A"],
                        "n_plus": n.get("n_plus", math.nan), "n_minus": n.get("n_minus", math.nan),
                        "flags": q["flags"], "run": r.key, "kind": "iv"})
        elif r.kind == "ic":
            icp, icm = r.col("Ic_plus_A"), r.col("Ic_minus_A")
            n = min(len(icp), len(icm))
            T = r.col("T_set_K")[:n] if len(r.col("T_set_K")) >= n else np.full(n, np.nan)
            H = r.col("H_set_T")[:n] if len(r.col("H_set_T")) >= n else np.full(n, np.nan)
            Tm = r.col("T_K")[:n] if len(r.col("T_K")) >= n else np.full(n, np.nan)
            Hm = r.col("H_T")[:n] if len(r.col("H_T")) >= n else np.full(n, np.nan)
            for k in range(n):
                t = T[k] if math.isfinite(T[k]) else Tm[k]
                h = H[k] if math.isfinite(H[k]) else Hm[k]
                pts.append({"T": float(t) if math.isfinite(t) else r.T_set, "H": float(h) if math.isfinite(h) else r.H_set,
                            "Ic_plus": float(icp[k]), "Ic_minus": float(icm[k]), "s_Ic_plus": math.nan,
                            "s_Ic_minus": math.nan, "Ir_plus": math.nan, "Ir_minus": math.nan, "s_Ir_plus": math.nan,
                            "s_Ir_minus": math.nan, "n_plus": math.nan, "n_minus": math.nan, "flags": [],
                            "run": r.key, "kind": "ic"})
    return pts


def _nanmean(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else math.nan


def _std(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1)) if len(a) > 1 else math.nan


def eta_of(icp, icm_abs, s_p=math.nan, s_m=math.nan) -> tuple:
    """(dIc, sigma_dIc, eta, sigma_eta) from Ic+ and |Ic-| (sigma NaN where unknown)."""
    d = icp - icm_abs
    s = sum_(s_p, s_m)
    tot = icp + icm_abs
    with np.errstate(all="ignore"):
        eta = d / tot if tot not in (0.0,) and math.isfinite(tot) else math.nan
        se = 2.0 / tot ** 2 * math.hypot(icm_abs * s_p, icp * s_m) if math.isfinite(s_p) and math.isfinite(s_m) and tot else math.nan
    return d, s, eta, se


def sum_(a, b):
    return math.hypot(a, b) if math.isfinite(a) and math.isfinite(b) else math.nan


COLS = ("T", "H", "n", "Ic_plus", "Ic_minus", "s_Ic_plus", "s_Ic_minus", "Ir_plus", "Ir_minus", "dIc", "s_dIc",
        "eta", "s_eta", "dIc_anti", "eta_anti", "eta_sym", "has_partner")


def diode_table(points: list, tol_T: float = 0.05) -> dict:
    """Average the points of the same (T, H) -> Ic+, |Ic-|, dIc, eta, and with the -H partner dIc_anti(H) =
    [dIc(H) - dIc(-H)]/2, eta_anti(H) and eta_sym(H) = [eta(H) + eta(-H)]/2. Rows without partner stay in
    the table (``has_partner`` False, anti/sym NaN). Spread of repeats = standard deviation (else the
    interpolation uncertainty). -> dict of arrays (see COLS) sorted by T, H, plus 'Ic_minus' as negative."""
    if not points:
        return {k: np.empty(0) for k in COLS}
    T = np.array([p["T"] for p in points], float)
    lab = cluster(T, tol_T)
    rows = []
    done = set()
    for i, p in enumerate(points):
        if i in done:
            continue
        grp = [j for j, q in enumerate(points) if lab[j] == lab[i] and same_field(q["H"], p["H"])
               and (math.isfinite(q["H"]) == math.isfinite(p["H"]))]
        done.update(grp)
        g = [points[j] for j in grp]
        icp = [q["Ic_plus"] for q in g]
        icm = [abs(q["Ic_minus"]) for q in g]
        n_ok = int(np.sum(np.isfinite(icp) & np.isfinite(icm)))
        sp = _std(icp) if len([x for x in icp if math.isfinite(x)]) > 1 else _nanmean([q["s_Ic_plus"] for q in g])
        sm = _std(icm) if len([x for x in icm if math.isfinite(x)]) > 1 else _nanmean([q["s_Ic_minus"] for q in g])
        ap, am = _nanmean(icp), _nanmean(icm)
        d, sd, eta, se = eta_of(ap, am, sp, sm)
        rows.append({"T": float(np.mean(T[grp])), "H": float(p["H"]), "n": n_ok, "Ic_plus": ap, "Ic_minus": -am,
                     "s_Ic_plus": sp, "s_Ic_minus": sm,
                     "Ir_plus": _nanmean([q["Ir_plus"] for q in g]), "Ir_minus": _nanmean([q["Ir_minus"] for q in g]),
                     "dIc": d, "s_dIc": sd, "eta": eta, "s_eta": se,
                     "dIc_anti": math.nan, "eta_anti": math.nan, "eta_sym": math.nan, "has_partner": False,
                     "_lab": int(lab[i])})
    for r in rows:
        for q in rows:
            if q is not r and q["_lab"] == r["_lab"] and same_field(q["H"], -r["H"]) and r["H"] != 0:
                r["dIc_anti"] = 0.5 * (r["dIc"] - q["dIc"])
                r["eta_anti"] = 0.5 * (r["eta"] - q["eta"])
                r["eta_sym"] = 0.5 * (r["eta"] + q["eta"])
                r["has_partner"] = True
                break
        else:
            if r["H"] == 0:
                r["dIc_anti"], r["eta_anti"], r["eta_sym"], r["has_partner"] = 0.0, 0.0, r["eta"], True
    rows.sort(key=lambda r: (r["T"], r["H"]))
    return {k: np.array([r[k] for r in rows], dtype=bool if k == "has_partner" else float) for k in COLS}


def vcrit_scan(runs, vcrits, vcol="V_V", tol_T=0.05) -> list:
    """diode_table for several voltage criteria (to see whether eta survives a change of V_crit)."""
    return [diode_table(ic_points(runs, float(v), vcol), tol_T) for v in vcrits]


# --------------------------------------------------------------------------------------- warnings
def warn_vcrit(tables: list, vcrits, min_eta: float = 1e-3) -> list:
    """Sign change of eta with V_crit: an offset even in I (thermovoltage, V_ee) shifts Ic+ and Ic-
    in opposite directions and fakes a diode effect -> not reliable."""
    out = []
    if len(tables) < 2:
        return out
    n = len(tables[0]["T"])
    for k in range(n):
        eta = np.array([t["eta"][k] for t in tables if len(t["eta"]) == n])
        e = eta[np.isfinite(eta) & (np.abs(eta) > min_eta)]
        if len(e) >= 2 and (e > 0).any() and (e < 0).any():
            out.append(f"T = {tables[0]['T'][k]:.3g} K, mu0H = {tables[0]['H'][k]:+.4g} T: eta changes sign with V_crit "
                       f"({', '.join(f'{100 * x:+.2f} %' for x in eta if np.isfinite(x))} for "
                       f"{', '.join(f'{v * 1e6:.3g} uV' for v in vcrits)}) - not reliable; an offset even in I "
                       f"(thermovoltage) shifts Ic+ and Ic- in opposite directions.")
    return out


def warn_remanence(table: dict, eta_tol: float = 0.005) -> list:
    """eta(H = 0) != 0 or eta_sym(H) != 0: offset, remanent field of the SC magnet or trapped vortices
    (reported, not corrected). eta_tol: smaller values are taken as zero unless sigma is smaller still."""
    out = []
    for k in range(len(table.get("T", []))):
        s = table["s_eta"][k] if np.isfinite(table["s_eta"][k]) else 0.0
        lim = max(eta_tol, 2 * s)
        if table["H"][k] == 0 and np.isfinite(table["eta"][k]) and abs(table["eta"][k]) > lim:
            out.append(f"T = {table['T'][k]:.3g} K: eta(H = 0) = {100 * table['eta'][k]:+.2f} % is not zero - offset, "
                       f"remanent field of the magnet or trapped vortices.")
        elif table["H"][k] > 0 and table["has_partner"][k] and np.isfinite(table["eta_sym"][k]) \
                and abs(table["eta_sym"][k]) > lim:
            out.append(f"T = {table['T'][k]:.3g} K, |mu0H| = {table['H'][k]:.4g} T: eta_sym = "
                       f"{100 * table['eta_sym'][k]:+.2f} % is not zero - offset, remanent field or trapped vortices; "
                       f"eta is not purely odd in H.")
    return out


def warn_hysteresis(points: list) -> list:
    """Ir < Ic (hysteresis) points to Joule heating: never pair switching and retrapping branches."""
    out = []
    for p in points:
        for s, ic, ir, sg in (("+", p["Ic_plus"], p["Ir_plus"], p["s_Ic_plus"]),
                              ("-", abs(p["Ic_minus"]), abs(p["Ir_minus"]), p["s_Ic_minus"])):
            if np.isfinite(ic) and np.isfinite(ir) and ir < ic - 2 * (sg if np.isfinite(sg) else 0.0) \
                    and ir < 0.98 * ic:
                out.append(f"T = {p['T']:.3g} K, mu0H = {p['H']:+.4g} T: |Ir{s}| = {ir * 1e3:.4g} mA < |Ic{s}| = "
                           f"{ic * 1e3:.4g} mA - hysteresis, probably Joule heating; switching and retrapping "
                           f"branches are never combined.")
    return out


def warn_points(runs) -> list:
    """Hints about the data: compliance, branches aborted early, runs not stable."""
    out = []
    for r in runs:
        if r.kind in ("iv", "dc_nr") and r.n_compliance:
            out.append(f"{r.name}: {r.n_compliance} point(s) at compliance - excluded from fits and pairs.")
        if not r.stable and r.attrs:
            out.append(f"{r.name}: T or H was not stable when the measurement started.")
        for p in r.problems:
            out.append(f"{r.name}: {p}")
        if r.kind == "iv":
            roles = branch_roles(r)
            for a, b in (("sw+", "sw-"), ("ret+", "ret-")):
                if a in roles and b in roles:
                    ia, _, _ = branch_xy(r, roles[a])
                    ib, _, _ = branch_xy(r, roles[b])
                    if len(ia) and len(ib) and abs(np.max(np.abs(ia)) - np.max(np.abs(ib))) > 1e-9 * max(np.max(np.abs(ia)), 1e-30):
                        out.append(f"{r.name}: branches {roles[a]} and {roles[b]} reach different currents "
                                   f"(aborted by compliance / v_stop) - only common |I| are paired.")
    return out


# --------------------------------------------------------------------------------------- other kinds
def rt_curve(run) -> dict:
    """kind rt: T, H, R (and V+/V-) for the R(T) evaluation."""
    return {"T_K": run.col("T_K"), "H_T": run.col("H_T"), "R_Ohm": run.col("R_Ohm"),
            "V_plus_V": run.col("V_plus_V"), "V_minus_V": run.col("V_minus_V")}


def rectify_dc(run) -> dict:
    """kind rectify: V_dc(amplitude) = [<V(+I)> + <V(-I)>] / 2 with the current sign from I_A."""
    A, I, V = run.col("amplitude_A"), run.col("I_A"), run.col("V_V")
    n = min(len(A), len(I), len(V))
    A, I, V = A[:n], I[:n], V[:n]
    amps, vdc, sem = [], [], []
    for a in np.unique(A[np.isfinite(A)]):
        m = (A == a) & np.isfinite(V) & np.isfinite(I)
        vp, vm = V[m & (I > 0)], V[m & (I < 0)]
        if len(vp) == 0 or len(vm) == 0:
            continue
        amps.append(float(a)); vdc.append(0.5 * (vp.mean() + vm.mean()))
        sp = vp.std(ddof=1) / math.sqrt(len(vp)) if len(vp) > 1 else math.nan
        sm = vm.std(ddof=1) / math.sqrt(len(vm)) if len(vm) > 1 else math.nan
        sem.append(0.5 * math.hypot(sp, sm))
    return {"amplitude_A": np.array(amps), "V_dc_V": np.array(vdc), "sem_V": np.array(sem)}
