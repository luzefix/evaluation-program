"""Anomalous / topological Hall decomposition: multi-channel tanh fit of one branch of the
antisymmetrised Hall loop (ported from the stand-alone ``hall_tool.py``).

Model of one branch (field µ0H in tesla, signal y in the unit of the shown quantity)::

    y(H) = R0·H + Σ_i A_i · tanh((H − Hc_i) / w_i),   i = 1 … n

R0·H is the ordinary Hall effect (free slope), each tanh an anomalous Hall channel. An
excluded field window (zero crossing → saturation, where a topological Hall hump would sit)
can be left out of the fit; the residual ``ρxy^unc = data − fit`` is given over the whole
range, i.e. inside the window it is the deviation from the extrapolated tanh model.

Reading, up/down separation, field grid and antisymmetrisation are NOT done here: the data
come from :mod:`evalprog.core.harmonics` (``FileResult.vloop``), whose convention is the one
of the stand-alone tool::

    anti_up(B) = [S_up(B) − S_down(−B)] / 2,   anti_down(B) = −anti_up(−B)

Sequential fitting (stages): each stage starts from the parameters of the previous one
(warm start); a new channel starts where the residual is largest. With ``tight`` > 0 the
channels of the previous stage get narrow bounds around their old values (A ± tight·|A|,
w within a factor 1 + tight, Hc ± tight·max(w, 0.02·Hmax)); the new channel has wide
bounds. User bounds (:func:`parse_bounds`) are absolute and override both.

Caveats (also shown in the GUI): 2-3 channels are strongly correlated (10 parameters for
3 channels); sign-reversed or extra channels can reproduce a THE hump when no window is
excluded; AIC/BIC count interpolated (correlated) grid points and are only comparable
between fits with the same fit range (same N).

GUI-independent (matplotlib Figure API only).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from .lsq import inv_normal
from . import boot as bt
from . import harmonics as hh

PAR_NAMES = ("A", "Hc", "w")


# ============================================================ model
def model(p, H, n: int):
    p = np.asarray(p, float)
    out = p[0] * H
    for i in range(n):
        A, Hc, w = p[1 + 3 * i: 4 + 3 * i]
        out = out + A * np.tanh((H - Hc) / w)
    return out


def channels(p, H, n: int) -> list:
    return [p[1 + 3 * i] * np.tanh((H - p[2 + 3 * i]) / p[3 + 3 * i]) for i in range(n)]


def n_channels(p) -> int:
    return (len(p) - 1) // 3


def param_names(n: int) -> list:
    return ["R0"] + [f"{q}{i + 1}" for i in range(n) for q in PAR_NAMES]


def make_mask(H, exclude) -> np.ndarray:
    """True = used in the fit. ``exclude``: [(lo, hi), ...] in T; NaN data are excluded too."""
    m = np.ones(np.shape(H), bool)
    for lo, hi in exclude or []:
        m &= ~((H >= min(lo, hi)) & (H <= max(lo, hi)))
    return m


# ============================================================ windows / bounds parsing
def parse_windows(text: str) -> list:
    """'0.4, 1.2; -1.2, -0.4' -> [(0.4, 1.2), (-1.2, -0.4)] (tesla)."""
    out = []
    for part in re.split(r"[;\n]", text or ""):
        part = part.strip()
        if not part:
            continue
        nums = [float(x) for x in re.split(r"[,\s]+", part) if x]
        if len(nums) != 2:
            raise ValueError(f"Window '{part}': give two numbers 'lo, hi' (T).")
        out.append((min(nums), max(nums)))
    return out


def format_windows(windows) -> str:
    return "; ".join(f"{lo:.4g}, {hi:.4g}" for lo, hi in windows or [])


_BOUND_RE = re.compile(r"^\s*(?:(\d+)\s*:\s*)?(A|Hc|w|R0)\s*=\s*([^,]+?)\s*,\s*(.+?)\s*$", re.I)


def parse_bounds(text: str) -> dict:
    """User bounds, absolute, for all stages: '1:Hc=0.1,0.5; 2:A=-1e-8,1e-8; R0=-1,1'.
    Channel numbers are 1-based; A in the unit of the shown quantity, Hc and w in T, R0 in
    unit/T. Returns {(channel or 0, name): (lo, hi)}; channel 0 = R0."""
    out = {}
    for part in re.split(r"[;\n]", text or ""):
        if not part.strip():
            continue
        m = _BOUND_RE.match(part)
        if not m:
            raise ValueError(f"Bound '{part.strip()}': use e.g. '2:Hc=0.1,0.5' or 'R0=-1e-9,1e-9'.")
        ch, name, lo, hi = m.groups()
        name = {"a": "A", "hc": "Hc", "w": "w", "r0": "R0"}[name.lower()]
        if name == "R0":
            key = (0, "R0")
        else:
            if not ch or int(ch) < 1:
                raise ValueError(f"Bound '{part.strip()}': channel number (1, 2, …) missing.")
            key = (int(ch), name)
        lo, hi = float(lo), float(hi)
        if lo >= hi:
            raise ValueError(f"Bound '{part.strip()}': lower ≥ upper.")
        out[key] = (lo, hi)
    return out


# ============================================================ fit
@dataclass(eq=False)      # identity comparison (numpy arrays inside)
class HallFit:
    n: int
    p: np.ndarray
    err: np.ndarray
    corr: np.ndarray
    cond: float
    N: int
    k: int
    rss: float
    rms: float
    AIC: float
    BIC: float
    AICc: float
    lo: np.ndarray
    hi: np.ndarray
    exclude: list = field(default_factory=list)
    at_bound: list = field(default_factory=list)      # parameter names at a bound
    boot: "bt.Boot | None" = None                     # robust errors (:func:`robust_errors`)
    band: tuple | None = None                         # (16 %, 84 %) of the fit curve on the field grid

    @property
    def best_err(self) -> np.ndarray:
        """1σ errors: from repeated fits if they were computed, else from the covariance matrix."""
        if self.boot is None:
            return self.err
        e = np.asarray(self.boot.err[:self.k], float)
        return np.where(np.isfinite(e), e, self.err)

    def as_row(self) -> dict:
        return {"n_ch": self.n, "k": self.k, "N": self.N, "rms": self.rms, "AIC": self.AIC,
                "BIC": self.BIC, "AICc": self.AICc, "cond": self.cond}


def _par_scale(n: int, s: float) -> np.ndarray:
    """Factors of the parameters when the signal is multiplied by ``s`` (R0 and A scale, Hc and w not)."""
    return np.array([s] + [s, 1.0, 1.0] * n)


def _start_values(H, y, mask):
    Hm = float(np.abs(H).max())
    hi = np.abs(H) > 0.8 * Hm
    sel = hi & mask
    R0 = float(np.polyfit(H[sel], y[sel], 1)[0]) if sel.sum() > 3 else 0.0
    res0 = y - R0 * H
    pos = mask & (H > 0.8 * Hm)
    Atot = float(np.mean(res0[pos])) if pos.any() else 0.5 * float(np.ptp(y[mask]))
    Hmask, rmask = H[mask], res0[mask]
    sgn = np.sign(rmask[:-1] * rmask[1:])
    zc = Hmask[:-1][sgn < 0]
    Hc0 = float(zc[np.argmin(np.abs(zc))]) if len(zc) else 0.0
    return Hm, R0, Atot, Hc0


def _bounds(n, Hm, Ascale, p_prev, tight, user):
    lo = [-np.inf] + [-10 * Ascale, -Hm, 1e-4 * Hm] * n
    hi = [np.inf] + [10 * Ascale, Hm, 2 * Hm] * n
    if p_prev is not None and tight > 0:
        for i in range(min(n_channels(p_prev), n)):
            A, Hc, w = p_prev[1 + 3 * i: 4 + 3 * i]
            j = 1 + 3 * i
            dA = tight * abs(A) or 1e-12 * Ascale
            lo[j], hi[j] = A - dA, A + dA
            dH = tight * max(w, 0.02 * Hm)
            lo[j + 1], hi[j + 1] = Hc - dH, Hc + dH
            lo[j + 2], hi[j + 2] = w / (1 + tight), w * (1 + tight)
    for (ch, name), (a, b) in (user or {}).items():
        if ch == 0:
            lo[0], hi[0] = a, b
        elif ch <= n:
            j = 1 + 3 * (ch - 1) + PAR_NAMES.index(name)
            lo[j], hi[j] = a, b
    lo, hi = np.array(lo, float), np.array(hi, float)
    if np.any(lo >= hi):
        raise ValueError("Inconsistent bounds (lower ≥ upper) – check the user bounds.")
    return lo, hi


def fit_branch(H, y, mask, n: int, n_starts: int = 40, seed: int = 1, p_init=None,
               tight: float = 0.0, bounds: dict | None = None) -> HallFit:
    """Multistart bounded least squares of :func:`model` with ``n`` channels on the points
    ``mask``. ``p_init``: parameters of the previous stage (≤ n channels) → warm start.

    The signal is scaled to about 1 for the fit: the stop criteria of the solver are absolute, so
    signals in volt would end at the start values."""
    H, y = np.asarray(H, float), np.asarray(y, float)
    mask = np.asarray(mask, bool) & np.isfinite(y) & np.isfinite(H)
    k = 1 + 3 * n
    if mask.sum() <= k + 1:
        raise ValueError(f"Too few points in the fit range ({mask.sum()}) for {n} channel(s).")
    y_scale = float(np.abs(y[mask]).max()) or 1.0
    to_y = _par_scale(n, y_scale)              # parameters of the scaled fit -> unit of y
    y = y / y_scale
    if p_init is not None:
        p_init = np.asarray(p_init, float) / _par_scale(n_channels(p_init), y_scale)
    bounds = {key: (a / y_scale, b / y_scale) if key[1] in ("A", "R0") else (a, b)
              for key, (a, b) in (bounds or {}).items()}
    rng = np.random.default_rng(seed)
    Hm, R0, Atot, Hc0 = _start_values(H, y, mask)
    Ascale = max(abs(Atot), 0.5 * float(np.ptp(y[mask])), 1e-300)
    if not abs(Atot) > 0:
        Atot = Ascale
    p_prev = None if p_init is None else np.asarray(p_init, float)
    lo_b, hi_b = _bounds(n, Hm, Ascale, p_prev, tight, bounds)
    span = hi_b - lo_b
    eps = np.where(np.isfinite(span), 1e-9 * span, 0.0)
    best = None
    for s in range(max(1, n_starts)):
        if p_prev is not None:
            npv = min(n_channels(p_prev), n)
            p0 = list(p_prev[:1 + 3 * npv])
            if s > 0:          # perturb the old channels slightly
                for i in range(npv):
                    j = 1 + 3 * i
                    p0[j] *= 1 + 0.1 * rng.normal()
                    p0[j + 1] += 0.02 * Hm * rng.normal()
                    p0[j + 2] *= np.exp(0.1 * rng.normal())
            for _ in range(npv, n):   # new channel where the current residual is largest
                r = (y - model(np.array(p0), H, n_channels(p0)))[mask]
                i_max = int(np.argmax(np.abs(r)))
                p0 += [r[i_max] * rng.uniform(0.5, 1.5), H[mask][i_max] + 0.05 * Hm * rng.normal(),
                       Hm * 10 ** rng.uniform(-2.5, -0.5)]
        else:
            p0 = [R0]
            for i in range(n):
                frac = 1.0 / n if (s == 0 or n == 1) else rng.uniform(-0.5, 1.5) / n
                p0 += [Atot * frac, Hc0 + rng.normal(0, 0.1 * Hm), Hm * 10 ** rng.uniform(-2.5, -0.5)]
        p0 = np.clip(np.array(p0, float), lo_b + eps, hi_b - eps)
        try:
            r = least_squares(lambda p: model(p, H[mask], n) - y[mask], p0, bounds=(lo_b, hi_b),
                              x_scale="jac")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise ValueError("The fit failed for all start values.")
    p, N = best.x, int(mask.sum())
    rss = float(2 * best.cost)
    s2 = rss / max(N - k, 1)
    J = best.jac
    with np.errstate(all="ignore"):
        try:
            cov = inv_normal(J) * s2
        except np.linalg.LinAlgError:
            cov = inv_normal(J) * s2
        err = np.sqrt(np.abs(np.diag(cov)))
        corr = cov / np.outer(err, err)
        try:
            cond = float(np.linalg.cond(J))
        except np.linalg.LinAlgError:
            cond = np.inf
        rss *= y_scale ** 2
        rss_n = max(rss / N, 1e-300)
        aic = N * np.log(rss_n) + 2 * k
        bic = N * np.log(rss_n) + k * np.log(N)
    aicc = aic + 2 * k * (k + 1) / (N - k - 1) if N > k + 1 else np.nan
    tol = 1e-6 * np.where(np.isfinite(span), span, 0.0)
    names = param_names(n)
    at_bound = [names[i] for i in range(k)
                if (np.isfinite(lo_b[i]) and p[i] - lo_b[i] <= tol[i])
                or (np.isfinite(hi_b[i]) and hi_b[i] - p[i] <= tol[i])]
    p, err, lo_b, hi_b = p * to_y, err * to_y, lo_b * to_y, hi_b * to_y
    return HallFit(n=n, p=p, err=err, corr=corr, cond=cond, N=N, k=k, rss=rss, rms=float(np.sqrt(rss / N)),
                   AIC=float(aic), BIC=float(bic), AICc=float(aicc), lo=lo_b, hi=hi_b, at_bound=at_bound)


def _jacobian(p, H, n):
    J = np.empty((len(H), 1 + 3 * n))
    J[:, 0] = H
    for i in range(n):
        A, Hc, w = p[1 + 3 * i: 4 + 3 * i]
        u = (H - Hc) / w
        t = np.tanh(u)
        d = A * (1 - t ** 2) / w
        J[:, 1 + 3 * i], J[:, 2 + 3 * i], J[:, 3 + 3 * i] = t, -d, -d * u
    return J


THE_KEYS = ("THE_max", "H_THE_peak", "H_THE_onset", "H_THE_end")


def robust_errors(H, y, f: HallFit, n_fits: int = 200, seed: int = 1, max_seconds: float = 60.0):
    """Errors of the parameters and of the THE hump from repeated fits (:mod:`evalprog.core.boot`).
    Returns (Boot, band); the caller stores them in ``f``.

    Each synthetic data set is fitted from the best fit and, for several channels, also from a
    disturbed start; channels are matched to those of the best fit, since their numbering is
    arbitrary. The hump is only evaluated with an excluded window (without one it is part of the
    fitted noise): its errors contain the uncertainty of the tanh model extrapolated into the window."""
    H, y = np.asarray(H, float), np.asarray(y, float)
    used = make_mask(H, f.exclude) & np.isfinite(y) & np.isfinite(H)
    fit = model(f.p, H, f.n)
    res = np.where(np.isfinite(y), y - fit, 0.0)
    hump = np.where(used, 0.0, res)
    hump_values = the_features(H, y, f) if f.exclude else {}
    keys = [k for k in THE_KEYS if k in hump_values]
    Hu, Hm = H[used], float(np.abs(H).max())
    span = f.hi - f.lo
    eps = np.where(np.isfinite(span), 1e-9 * span, 0.0)
    tol = np.where(np.isfinite(span), 1e-6 * span, 0.0)
    names = param_names(f.n)
    A0 = max(float(np.abs(f.p[1::3]).max()), 1e-300)
    perms = list(itertools.permutations(range(f.n)))

    y_scale = float(np.abs(y[used]).max()) or 1.0          # as in fit_branch
    to_y = _par_scale(f.n, y_scale)

    def solve(d, p0):
        r = least_squares(lambda p: model(p, Hu, f.n) - d / y_scale, np.clip(p0, f.lo + eps, f.hi - eps) / to_y,
                          jac=lambda p: _jacobian(p, Hu, f.n), bounds=(f.lo / to_y, f.hi / to_y), x_scale="jac",
                          max_nfev=300)
        r.x = r.x * to_y
        return r

    def matched(p):
        c, c0 = p[1:].reshape(-1, 3), f.p[1:].reshape(-1, 3)

        def dist(o):
            d = c[list(o)]
            return float((((d[:, 0] - c0[:, 0]) / A0) ** 2 + ((d[:, 1] - c0[:, 1]) / Hm) ** 2 +
                          (0.2 * np.log(d[:, 2] / c0[:, 2])) ** 2).sum())
        return np.r_[p[0], c[list(min(perms, key=dist))].ravel()]

    def refit(data, rng):
        d = data[0] + hump
        r = solve(d[used], f.p)
        if f.n > 1:
            p0 = f.p.copy()
            p0[1::3] *= 1 + 0.2 * rng.normal(size=f.n)
            p0[2::3] += 0.03 * Hm * rng.normal(size=f.n)
            p0[3::3] *= np.exp(0.3 * rng.normal(size=f.n))
            r2 = solve(d[used], p0)
            r = r2 if r2.cost < r.cost else r
        bound = [names[i] for i in range(f.k) if (np.isfinite(f.lo[i]) and r.x[i] - f.lo[i] <= tol[i])
                 or (np.isfinite(f.hi[i]) and f.hi[i] - r.x[i] <= tol[i])]
        p = matched(r.x) if f.n > 1 else r.x
        the = the_features(H, d, replace(f, p=p)) if keys else {}
        return np.r_[p, [the.get(k, np.nan) for k in keys]], bound

    b = bt.run(names + keys, np.r_[f.p, [hump_values[k] for k in keys]], [(fit, res, used)], f.k, refit,
               n_fits, seed, max_seconds, centred=keys)
    curves = np.array([model(s[:f.k], H, f.n) for s in b.samples])
    return b, tuple(np.percentile(curves, [16, 84], axis=0))


def warnings_for(f: HallFit) -> list:
    w = []
    if f.boot is not None:
        w += f.boot.warnings()
    if f.cond > 1e8:
        w.append(f"ill-conditioned Jacobian (cond = {f.cond:.1e}): parameters not identifiable")
    c = np.abs(f.corr - np.eye(f.k))
    if np.isfinite(c).any() and np.nanmax(c) > 0.95:
        w.append(f"parameter correlation > 0.95 (max {np.nanmax(c):.3f})")
    if f.at_bound:
        w.append("at a bound: " + ", ".join(f.at_bound) + " (loosen 'tight' / bounds)")
    if f.n > 1:
        A = f.p[1::3]
        if np.any(A * np.sign(A[np.argmax(np.abs(A))]) < 0):
            w.append("channels with opposite sign (a sign-reversed channel can mimic a THE hump)")
    return w


def comparable(fits: list) -> bool:
    """AIC/BIC/RMS are only comparable between fits with the same fit range (same N)."""
    return len({f.N for f in fits}) <= 1


# ============================================================ THE residual, save / restore
def the_features(H, y, fit: "HallFit", frac: float = 0.5) -> dict:
    """Topological-Hall hump in the residual ρxy^unc = data − fit: its largest |value|
    ('THE_max', signed, unit of y), the field of that maximum ('H_THE_peak', T) and the field
    range around it where |ρxy^unc| ≥ ``frac``·max ('H_THE_onset' < 'H_THE_end', T).
    Searched inside the excluded windows if there are any (that is where the hump is),
    otherwise over the whole branch. Fields are signed (the hump of one branch sits at one sign).
    Empty when the largest deviation is below 3× the RMS of the fit (no hump above the noise)."""
    H, y = np.asarray(H, float), np.asarray(y, float)
    r = y - model(fit.p, H, fit.n)
    m = np.isfinite(r) & np.isfinite(H)
    if fit.exclude:
        m &= ~make_mask(H, fit.exclude)
    if m.sum() < 3:
        return {}
    idx = np.flatnonzero(m)
    i0 = idx[np.argmax(np.abs(r[idx]))]
    amp = float(r[i0])
    if amp == 0 or abs(amp) < 3 * fit.rms:      # no hump above the noise of the fitted points
        return {}
    above = m & (np.abs(r) >= frac * abs(amp)) & (np.sign(r) == np.sign(amp))
    lo = hi = i0
    while lo - 1 >= 0 and above[lo - 1]:
        lo -= 1
    while hi + 1 < len(H) and above[hi + 1]:
        hi += 1
    return {"THE_max": amp, "H_THE_peak": float(H[i0]), "H_THE_onset": float(min(H[lo], H[hi])),
            "H_THE_end": float(max(H[lo], H[hi]))}


def stage_state(f: "HallFit") -> dict:
    """What is needed to rebuild a stage after reopening (JSON-able)."""
    d = {"n": int(f.n), "p": [float(v) for v in f.p], "exclude": [list(map(float, w)) for w in f.exclude]}
    if f.boot is not None:
        d["errors"] = f.boot.state()
    return d


def rebuild_stage(H, y, st: dict, bounds: dict | None = None) -> "HallFit":
    """Stage from :func:`stage_state`: a warm-started fit from the stored parameters (one start,
    converges at once to the stored result)."""
    win = [tuple(w) for w in st.get("exclude") or []]
    f = fit_branch(H, y, make_mask(H, win), int(st["n"]), 1, 0, p_init=np.asarray(st["p"], float),
                   tight=0.0, bounds=bounds)
    f.exclude = list(win)
    if st.get("errors"):
        f.boot = bt.Boot.from_state(st["errors"])
    return f


# ============================================================ data from evalprog
def signal_pair(res: "hh.FileResult", col: str):
    """(first, second) = (Re-like, Im-like) signal of the complex pair ``col`` belongs to
    (ReZ/ImZ of one harmonic, or in-phase/quadrature), or None if there is no partner."""
    cols = res.vloop.columns
    if col.startswith(("ReZ", "ImZ")):
        pr = ("ReZ" + col[3:], "ImZ" + col[3:])
    elif col in (hh.ROT_R, hh.ROT_Q):
        pr = (hh.ROT_R, hh.ROT_Q)
    else:
        return None
    return pr if all(f"{c}_antisym" in cols for c in pr) else None


def _anti_branch(res, part, col, nhe):
    """Antisymmetrised signal of ``col`` on ``part`` in volts, optionally minus the normal Hall fit."""
    y_v = part[f"{col}_antisym"].to_numpy(float)
    if nhe:     # normal Hall effect of the Hall tab ('Hall' sub-tab fit) subtracted
        slope = hh.unrotated_hall_slope(res, col)
        if slope is None:
            raise ValueError("no normal Hall fit for this signal yet (sub-tab 'Hall': fit and subtract the "
                             "normal Hall effect first).")
        y_v = y_v - slope * part[hh.FIELD_COL].to_numpy(float)      # only R0·B: the AHE step stays
    return y_v


def branch_data(res: "hh.FileResult", col: str, branch: str, quantity: str, nhe: bool = False,
                phi_deg: float = 0.0):
    """Antisymmetrised Hall signal of one branch of an evaluated sweep, sorted by field.
    Returns (H in T, y, unit). ``nhe``: subtract the normal Hall fit of the Hall tab. ``quantity``: 'V', 'R' or 'rho' (µΩ cm, as everywhere in evalprog).

    ``phi_deg`` rotates the complex signal Z = first + i·second of the pair of ``col`` by
    Z' = Z·e^(−iφ) before the fit (first' = first·cosφ + second·sinφ, second' = second·cosφ −
    first·sinφ); ``col`` selects first' or second'. A field-independent φ commutes with the
    antisymmetrisation; with ``nhe`` the Hall-tab fits of both signals are subtracted before the rotation."""
    v = res.vloop
    key = f"{col}_antisym"
    if key not in v.columns:
        raise ValueError(f"Signal {col} not present in {res.path.name}.")
    part = v[v[hh.BRANCH] == branch]
    if part.empty:
        raise ValueError(f"No {branch} branch in {res.path.name}.")
    sc, unit = hh.unit_scale(res, quantity)
    H = part[hh.FIELD_COL].to_numpy(float) / hh.OE_PER_T
    if phi_deg:
        pr = signal_pair(res, col)
        if pr is None:
            raise ValueError("Phase rotation needs a Re/Im (or in-phase/quadrature) signal with its partner.")
        a, b = (_anti_branch(res, part, c, nhe) for c in pr)
        c_, s_ = np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))
        y_v = a * c_ + b * s_ if col == pr[0] else b * c_ - a * s_
    else:
        y_v = _anti_branch(res, part, col, nhe)
    y = y_v * sc
    o = np.argsort(H, kind="stable")
    H, y = H[o], y[o]
    ok = np.isfinite(H) & np.isfinite(y)
    return H[ok], y[ok], unit


def pair_slopes(res: "hh.FileResult", col: str, branch: str, phi_deg: float, frac: float = 0.6):
    """High-field slopes (V/T) of the rotated pair (first', second') — control of a chosen φ:
    second' should be small against first' if the linear Hall term is real. None without partner."""
    pr = signal_pair(res, col)
    if pr is None:
        return None
    out = []
    for c in pr:
        H, y, _ = branch_data(res, c, branch, "V", False, phi_deg)
        m = np.abs(H) >= frac * np.nanmax(np.abs(H))
        if m.sum() < 6 or np.ptp(H[m]) <= 0:
            return None
        out.append(float(np.polyfit(H[m], y[m], 1)[0]))
    return tuple(out)


def sat_step(H, y, frac: float = 0.6):
    """Step of the saturated branch: lines a·H + b through the points of |µ0H| ≥ frac·max on each side,
    step = (b₊ − b₋)/2 (the A of R0·H + A·sgn(H)); also returns the two lines (a₊, b₊, a₋, b₋).
    None if a side has too few points."""
    H, y = np.asarray(H, float), np.asarray(y, float)
    if H.size < 12:
        return None
    lim = frac * np.nanmax(np.abs(H))
    out = []
    for m in (H >= lim, H <= -lim):
        if m.sum() < 4 or np.ptp(H[m]) <= 0:
            return None
        out.extend(np.polyfit(H[m], y[m], 1))
    return (out[1] - out[3]) / 2, tuple(out)


def auto_phase(res: "hh.FileResult", col: str, branch: str, frac: float = 0.6) -> float:
    """Rotation angle (deg) that makes the linear (ordinary Hall) slope of the range
    |µ0H| ≥ frac·max purely real: tan φ = slope(Im)/slope(Re), each fitted as a·H + b so that a
    saturated AHE offset does not bias it. This is an assumption (the linear high-field slope is
    real), not a measurement: an inductive part of it is attributed to the phase. Result in
    (−180°, 180°]; the 180° ambiguity (AHE sign) is for the user to settle."""
    pr = signal_pair(res, col)
    if pr is None:
        raise ValueError("Auto φ needs a Re/Im (or in-phase/quadrature) signal with its partner.")
    H, re, _ = branch_data(res, pr[0], branch, "V")
    H2, im, _ = branch_data(res, pr[1], branch, "V")
    if len(H) != len(H2) or len(H) < 6:
        raise ValueError("Too few points for an automatic phase.")
    m = np.abs(H) >= frac * np.nanmax(np.abs(H))
    if m.sum() < 6 or np.ptp(H[m]) <= 0:
        raise ValueError("Too few points in the high-field range for an automatic phase.")
    a_re = np.polyfit(H[m], re[m], 1)[0]
    a_im = np.polyfit(H[m], im[m], 1)[0]
    phi = float(np.degrees(np.arctan2(a_im, a_re)))
    return phi


# ============================================================ plotting
def _shade(ax, windows):
    for lo, hi in windows or []:
        ax.axvspan(lo, hi, color="C1", alpha=0.12, lw=0)


def plot_fit(fig, H, y, fit: HallFit | None, unit: str, title: str = "", others: list | None = None,
             windows=None, ylabel: str = "ρxy antisym"):
    """Upper panel: data (fitted black, excluded grey), fit, channels, ordinary Hall.
    Lower panel: residual ρxy^unc = data − fit of ``fit`` (and of ``others``, thin)."""
    fig.clear()
    ax, axr = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    win = fit.exclude if fit is not None else (windows or [])
    m = make_mask(H, win)
    ax.plot(H[m], y[m], ".", ms=2.5, color="k", label="fitted data")
    if (~m).any():
        ax.plot(H[~m], y[~m], ".", ms=2.5, color="0.6", label="excluded")
    _shade(ax, win)
    _shade(axr, win)
    for j, f in enumerate(others or []):
        if f is fit:
            continue
        axr.plot(H, y - model(f.p, H, f.n), lw=0.7, alpha=0.6, color=f"C{(j + 2) % 10}",
                 label=f"{f.n} ch (other stage)")
    if fit is not None:
        ax.plot(H, model(fit.p, H, fit.n), "-", color="C3", lw=1.3, label=f"{fit.n}-channel fit")
        for i, c in enumerate(channels(fit.p, H, fit.n)):
            ax.plot(H, c, "--", lw=0.9, label=f"AHE ch {i + 1}")
        ax.plot(H, fit.p[0] * H, ":", color="C0", lw=1.0, label="ordinary Hall R₀·H")
        axr.plot(H, y - model(fit.p, H, fit.n), "-", color="C3", lw=1.1, label=f"{fit.n} ch")
        if fit.band is not None:
            axr.fill_between(H, y - fit.band[1], y - fit.band[0], color="C3", alpha=0.25, lw=0, zorder=0.5,
                             label="68 % range of the fit")
            axr.legend(fontsize=7)
    axr.axhline(0, color="0.5", lw=0.7, zorder=0)
    ax.set_ylabel(f"{ylabel} [{unit}]")
    axr.set_ylabel(f"ρxy^unc = data − fit [{unit}]")
    axr.set_xlabel("µ₀H [T]")
    for a in (ax, axr):
        a.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    if others and len(others) > 1:
        axr.legend(fontsize=7)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


# ============================================================ export
def export_fits(res: "hh.FileResult", col: str, branch: str, H, y, unit: str, stages: list,
                selected: int | None = None, dpi: int = 200, nhe: bool = False,
                phi_deg: float = 0.0, outdated: bool = False) -> list:
    """CSV of data, fits and residuals of all stages, a comparison table and a figure.
    Written next to the measurement (``output/``). Returns the written paths."""
    if not stages:
        raise ValueError("No fit yet.")
    sel = stages[selected if selected is not None else -1]
    name = hh.short_name(col)
    rot = f"_rot{phi_deg:+.1f}deg" if phi_deg else ""
    stem = f"{res.path.stem}_hallfit_{hh.safe_name(name)}{rot}_{branch}{'_noNHE' if nhe else ''}"
    u = unit.replace("Ω", "Ohm")
    d = hh.out_dir(res.path)
    meta = {**res.meta,
            "Content": f"Hall decomposition, {name} antisym, {branch} branch: "
                       f"y = R0·H + sum A_i·tanh((H − Hc_i)/w_i)",
            "Phase rotation": f"Z' = Z*exp(-i*phi), phi = {phi_deg:g} deg" if phi_deg else "none",
            "Symmetrisation": "anti_up(B) = [S_up(B) − S_down(−B)]/2 (evalprog)",
            "Residual": "rho_xy^unc = data − fit over the whole range (extrapolated inside excluded windows)",
            "Comparable": "yes" if comparable(stages) else "no: stages with different fit ranges (N)"}
    if outdated:
        meta["Outdated"] = "the measurement was evaluated differently after this fit"
    cols = [("µ0H", "T", "", H), (f"{name} antisym {branch}", u, res.tag, y)]
    for i, f in enumerate(stages, 1):
        cols.append((f"fit stage {i} ({f.n} ch)", u, format_windows(f.exclude) or "no window",
                     model(f.p, H, f.n)))
        cols.append((f"residual stage {i}", u, f"{f.n} ch", y - model(f.p, H, f.n)))
    for i, c in enumerate(channels(sel.p, H, sel.n), 1):
        cols.append((f"channel {i} (selected stage)", u, "", c))
    cols.append(("ordinary Hall R0·H (selected stage)", u, "", sel.p[0] * H))
    cols.append(("data without R0·H (selected stage)", u, "", y - sel.p[0] * H))
    p1 = d / f"{stem}.csv"
    hh.write_origin(p1, meta, cols)

    rows = []
    for i, f in enumerate(stages, 1):
        r = {"stage": i, **f.as_row(), "excluded [T]": format_windows(f.exclude) or "none"}
        r["errors from"] = f.boot.method() if f.boot is not None else "covariance matrix"
        for nm, v, e in zip(param_names(f.n), f.p, f.best_err):
            r[nm] = v
            r[f"{nm} err"] = e
        r["warnings"] = " | ".join(warnings_for(f))
        rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tcols = []
    for k in keys:
        vals = [r.get(k) for r in rows]
        unit_k = ""
        base = k.replace(" err", "")
        if base == "R0":
            unit_k = f"{u}/T"
        elif base[:1] == "A" and base[1:].isdigit():
            unit_k = u
        elif base[:2] == "Hc" or (base[:1] == "w" and base[1:].isdigit()):
            unit_k = "T"
        elif k == "rms":
            unit_k = u
        tcols.append((k, unit_k, "", vals))
    p2 = d / f"{stem}_comparison.csv"
    hh.write_origin(p2, {**meta, "Content": "Hall decomposition: stage comparison (lower AIC/BIC = better; "
                                             "N counts interpolated, correlated grid points)"}, tcols)
    p3 = hh.img_dir(res.path) / f"{stem}.png"
    hh.save_figure(p3, dpi, plot_fit, H, y, sel, unit,
                   ("! OUTDATED !  " if outdated else "") + f"{res.path.stem}  {name}  {branch}", stages)
    return [p1, p2, p3]
