"""MPMS analysis: sweep segmentation (implemented) and evaluation routines
(prepared: signatures + TODO, raise ``NotImplementedError``).

Segmentation
------------
A measurement file is cut into contiguous blocks in which either the field is
constant and the temperature sweeps (``M(T)``), the temperature is constant and
the field sweeps (``M(H)``), or both are constant (``M(t)``, relaxation / waiting).
Each block is then split into monotonic runs (branches):

* M(T): ``cooling`` / ``warming``; warming runs are labelled ``ZFC`` / ``FC``
  from the ``Comment`` column if it says so, else by the standard protocol
  (1st warming run at a field = ZFC, 2nd = FC (FCW); a cooling run in field = FCC).
  Guessed labels carry ``guessed=True``.
* M(H): ``virgin`` (first run starting near H = 0 going up), ``down``, ``up``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Segment:
    kind: str                    # 'M(T)', 'M(H)' or 'M(t)'
    branch: str                  # 'cooling', 'warming', 'ZFC', 'FC', 'FCC', 'virgin', 'up', 'down', ''
    start: int                   # row indices into the data table: [start, stop)
    stop: int
    fixed: float = float("nan")  # constant field (Oe) for M(T), constant temperature (K) for M(H)/M(t)
    guessed: bool = False        # branch label from protocol heuristics, not from the file comment
    comment: str = ""            # last non-empty comment before / in the segment
    extra: dict = field(default_factory=dict)

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)

    @property
    def n(self) -> int:
        return self.stop - self.start

    @property
    def label(self) -> str:
        if self.kind == "M(T)":
            fx = f" @ {self.fixed:g} Oe"
        elif np.isfinite(self.fixed):
            fx = f" @ {self.fixed:.4g} K"
        else:
            fx = ""
        b = f", {self.branch}{'?' if self.guessed else ''}" if self.branch else ""
        return f"{self.kind}{fx}{b}"


# ------------------------------------------------------------------ helpers
def _monotonic_runs(x, tol, min_pts=4):
    """Split ``x`` into runs of constant sweep direction. Steps smaller than ``tol`` do not
    count as a direction. Runs shorter than ``min_pts`` are merged into their neighbour.
    Returns [(start, stop, sign)] with sign +1 / -1 / 0 (no movement)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return [(0, n, 0)]
    d = np.diff(x)
    s = np.where(np.abs(d) > tol, np.sign(d), 0.0)
    s = np.where(np.isfinite(d), s, 0.0)
    # carry the last direction over pauses (step-wise sweeps with settling points)
    last = 0.0
    for i in range(len(s)):
        if s[i] == 0:
            s[i] = last
        else:
            last = s[i]
    # leading zeros take the first direction
    nz = np.flatnonzero(s)
    if nz.size:
        s[:nz[0]] = s[nz[0]]
    # diff k connects points k and k+1; a direction change at diff k makes point k the
    # turning point, which ends the previous run
    change = np.flatnonzero(s[1:] != s[:-1]) + 1
    bounds = [0] + [int(k) + 1 for k in change] + [n]
    pts = [[bounds[i], bounds[i + 1], int(s[max(bounds[i] - 1, 0)] if i else s[0])]
           for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    # merge short runs (noise) into the previous one and join equal directions
    merged = []
    for r in pts:
        if merged and (r[1] - r[0] < min_pts or merged[-1][2] == r[2]):
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_pts:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(r) for r in merged]


def _const_blocks(v, tol, min_pts):
    """Contiguous blocks where ``v`` stays within ±tol of the block's first value.
    Returns [(start, stop, const)]
    for blocks with >= min_pts points; ``const`` is False for the gaps between them."""
    v = np.asarray(v, float)
    n = len(v)
    out, a = [], 0
    while a < n:
        ref = v[a]
        b = a + 1
        while b < n and np.isfinite(v[b]) and np.isfinite(ref) and abs(v[b] - ref) <= tol:
            b += 1
        out.append((a, b, b - a >= min_pts))
        a = b
    # join neighbouring non-constant pieces
    joined = []
    for blk in out:
        if joined and not blk[2] and not joined[-1][2]:
            joined[-1] = (joined[-1][0], blk[1], False)
        else:
            joined.append(blk)
    return joined


def _segment_comment(comments, has_data, start, stop):
    """Comment belonging to a segment: the first non-empty comment inside it, else one in the
    comment-only rows (no data) directly before it. Earlier comments are not used, so a
    'ZFC' comment does not carry over to the following FC sweep."""
    if comments is None:
        return ""
    for i in range(start, stop):
        c = str(comments[i]).strip()
        if c:
            return c
    i = start - 1
    while i >= 0 and not has_data[i]:
        c = str(comments[i]).strip()
        if c:
            return c
        i -= 1
    return ""


def segment(T, H, comments=None, t_tol=None, h_tol=None, min_pts=5) -> list[Segment]:
    """Cut a measurement into M(T) / M(H) / M(t) segments and branches.

    ``t_tol`` (K) and ``h_tol`` (Oe): what counts as 'constant'. Defaults:
    max(0.5 K, 1 % of the T span) and max(5 Oe, 0.2 % of the field span).
    Rows with non-finite T or H are kept inside the segment they fall into.
    """
    T = np.asarray(T, float)
    H = np.asarray(H, float)
    n = len(T)
    if n == 0:
        return []
    ft, fh = np.isfinite(T), np.isfinite(H)
    t_span = np.ptp(T[ft]) if ft.any() else 0.0
    h_span = np.ptp(H[fh]) if fh.any() else 0.0
    t_tol = t_tol if t_tol is not None else max(0.5, 0.01 * t_span)
    h_tol = h_tol if h_tol is not None else max(5.0, 0.002 * h_span)
    # fill gaps so that NaN rows do not break blocks
    Tf = _ffill(T)
    Hf = _ffill(H)

    # constant-field blocks count only if the temperature sweeps in them (M(T)); a constant-
    # field block at constant T (settling / several points per field step of an M(H)) is
    # joined with its neighbours and classified below
    blocks = []
    for a, b, h_const in _const_blocks(Hf, h_tol, min_pts):
        is_mt = h_const and np.ptp(Tf[a:b]) > 2 * t_tol
        if blocks and not is_mt and not blocks[-1][2]:
            blocks[-1] = (blocks[-1][0], b, False)
        else:
            blocks.append((a, b, is_mt))

    segs: list[Segment] = []
    for a, b, is_mt in blocks:
        if is_mt:
            h0 = float(np.nanmedian(Hf[a:b]))
            for ra, rb, sg in _monotonic_runs(Tf[a:b], t_tol / 5, min_pts):
                br = {1: "warming", -1: "cooling"}.get(sg, "")
                segs.append(Segment("M(T)", br, a + ra, a + rb, fixed=_round_field(h0)))
            continue
        # field moves (or nothing moves): split by temperature plateaus inside (normally one)
        for ta, tb, _ in _const_blocks(Tf[a:b], t_tol, 1):
            aa, bb = a + ta, a + tb
            t0 = float(np.nanmedian(Tf[aa:bb]))
            if np.ptp(Hf[aa:bb]) <= 2 * h_tol:
                segs.append(Segment("M(t)", "", aa, bb, fixed=t0))
                continue
            for ra, rb, sg in _monotonic_runs(Hf[aa:bb], h_tol / 5, min_pts):
                br = {1: "up", -1: "down"}.get(sg, "")
                segs.append(Segment("M(H)", br, aa + ra, aa + rb, fixed=t0))
    segs = _merge_tiny(segs, min_pts)
    _label_branches(segs, Hf, comments, ft & fh)
    return segs


def _ffill(v):
    v = np.array(v, float)
    ok = np.isfinite(v)
    if not ok.any():
        return v
    idx = np.where(ok, np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = v[idx]
    first = np.flatnonzero(ok)[0]
    out[:first] = v[first]
    return out


def _round_field(h):
    """Nominal set field: round to 1 Oe (to 10 Oe above 1 kOe)."""
    return float(np.round(h, -1 if abs(h) >= 1000 else 0))


def _merge_tiny(segs, min_pts):
    out = []
    for s in segs:
        if out and s.n < min_pts and out[-1].kind == s.kind:
            out[-1].stop = s.stop
        else:
            out.append(s)
    return out


def _label_branches(segs, H, comments, has_data):
    seen_warm: dict = {}
    first_mh = True
    for s in segs:
        s.comment = _segment_comment(comments, has_data, s.start, s.stop)
        c = s.comment.lower()
        if s.kind == "M(T)":
            zfc = re.search(r"\bzfc\b|zero.?field.?cool", c)
            fc = re.search(r"\bfc[cw]?\b|(?<!zero.)field.?cool", c)
            if zfc and s.branch == "warming":
                s.branch, s.guessed = "ZFC", False
            elif fc and not zfc:
                s.branch = "FCC" if s.branch == "cooling" else "FC"
                s.guessed = False
            elif s.branch == "warming":
                k = seen_warm.get(s.fixed, 0)
                s.branch, s.guessed = ("ZFC" if k == 0 else "FC"), True
                seen_warm[s.fixed] = k + 1
            elif s.branch == "cooling" and abs(s.fixed) > 0:
                s.branch, s.guessed = "FCC", True
        elif s.kind == "M(H)":
            if first_mh and s.branch == "up" and abs(H[s.start]) < 0.05 * max(np.nanmax(np.abs(H)), 1.0):
                s.branch = "virgin"
            first_mh = False


def segment_data(d, **kw) -> list[Segment]:
    """:func:`segment` for an :class:`evalprog.core.mpms.io.MPMSData`."""
    T, H = d.temperature, d.field_oe
    n = len(d.table)
    if T is None:
        T = np.zeros(n)
    if H is None:
        H = np.zeros(n)
    return segment(T, H, d.comments(), **kw)


def classify(T, H) -> str:
    """Whole-file guess: 'M(T)', 'M(H)', 'mixed' or 'M(t)'."""
    kinds = {s.kind for s in segment(T, H) if s.n >= 5}
    kinds.discard("M(t)")
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if kinds else "M(t)"


# ------------------------------------------------------------------ prepared (not implemented)
@dataclass
class BackgroundResult:
    slope: float = float("nan")          # chi_bg in (y unit)/(x unit), e.g. emu/Oe
    offset: float = float("nan")
    h_range: tuple = (float("nan"), float("nan"))
    method: str = ""


def linear_background(H, m, h_min_abs: float, branches=None) -> BackgroundResult:
    """Diamagnetic / paramagnetic background of substrate and holder from the high-field
    part of an M(H) loop: linear fit of m(H) for |H| >= ``h_min_abs`` (both polarities,
    common slope, separate offsets per branch to keep the loop centred).

    TODO: implement (np.polyfit on |H| >= h_min_abs, check saturation by comparing the
    slopes of positive and negative high-field parts, return slope and residual)."""
    raise NotImplementedError("Linear high-field background subtraction is not implemented yet.")


def subtract_background(H, m, bg: BackgroundResult):
    """m - slope · H (- offset). TODO: implement together with :func:`linear_background`."""
    raise NotImplementedError("Background subtraction is not implemented yet.")


def subtract_reference(x, m, x_ref, m_ref, scale: float = 1.0, mode: str = "interp"):
    """Subtract a reference measurement (bare substrate / empty holder) measured with the same
    protocol: interpolate m_ref(x_ref) onto x and subtract ``scale`` × it (scale e.g. the ratio
    of substrate masses or areas).

    TODO: implement (np.interp per branch, refuse if x ranges do not overlap)."""
    raise NotImplementedError("Reference-measurement subtraction is not implemented yet.")


@dataclass
class LoopResult:
    hc_plus: float = float("nan")        # coercive field of the descending / ascending branch
    hc_minus: float = float("nan")
    hc: float = float("nan")             # (hc_plus - hc_minus) / 2
    h_exchange_bias: float = float("nan")  # (hc_plus + hc_minus) / 2
    mr_plus: float = float("nan")        # remanence (m at H = 0) of the down / up branch
    mr_minus: float = float("nan")
    ms: float = float("nan")             # saturation from the high-field part
    squareness: float = float("nan")     # Mr / Ms


def loop_parameters(H, m, branches=None, n_interp: int = 3) -> LoopResult:
    """Coercive field, exchange bias, remanence, saturation and squareness of an M(H) loop
    (after background subtraction).

    TODO: implement: per branch (down/up) find the zero crossing of m(H) by local linear
    interpolation over ``n_interp`` points on each side -> Hc±; m at H = 0 -> Mr±;
    Ms from the mean of the high-field plateau."""
    raise NotImplementedError("Coercive field / remanence extraction is not implemented yet.")


@dataclass
class CurieWeissResult:
    C: float = float("nan")              # Curie constant (emu K / (Oe ...)) in the units of chi
    theta: float = float("nan")          # Weiss temperature (K)
    chi0: float = float("nan")           # temperature-independent part
    mu_eff: float = float("nan")         # effective moment (µB per formula unit) if n_fu given
    t_range: tuple = (float("nan"), float("nan"))
    r2: float = float("nan")


def curie_weiss_fit(T, chi, t_range, with_chi0: bool = True, n_fu_per_mol: float | None = None
                    ) -> CurieWeissResult:
    """Fit chi(T) = C / (T - theta) + chi0 in ``t_range`` (paramagnetic region).
    chi = M / H (molar or volume susceptibility, the caller chooses the normalisation).
    mu_eff = sqrt(8 C) µB for C in emu K / (mol Oe).

    TODO: implement (linear fit of 1/(chi - chi0) vs T as start, then scipy curve_fit)."""
    raise NotImplementedError("Curie-Weiss fit is not implemented yet.")


@dataclass
class TcResult:
    tc_inflection: float = float("nan")  # minimum of dM/dT
    tc_extrapolated: float = float("nan")  # intersection of the steepest tangent with M = 0
    t_irr: float = float("nan")          # ZFC/FC bifurcation (irreversibility temperature)
    t_peak_zfc: float = float("nan")     # ZFC maximum (blocking / freezing / T_N)


def transition_temperature(T, m, window_K: float = 2.0, zfc=None, fc=None) -> TcResult:
    """Ordering temperature from M(T): inflection point (min dM/dT on a smoothed grid),
    tangent extrapolation, and – if ZFC and FC branches are given as (T, m) tuples – the
    irreversibility temperature (where |FC - ZFC| exceeds a threshold) and the ZFC peak.

    TODO: implement; reuse evalprog.core.rt.analysis.derivatives for the smoothed
    derivative (same windowed approach as the R(T) tab)."""
    raise NotImplementedError("T_C determination from M(T) is not implemented yet.")
