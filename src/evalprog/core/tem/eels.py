"""EELS (electron energy-loss spectroscopy) analysis of TEM spectra, spectrum images and line scans.

Low loss
    * zero-loss peak: position, FWHM (energy resolution), integral (mirror method),
    * relative thickness t/λ = ln(I_total / I_zero-loss) (log-ratio method), absolute thickness
      with λ either entered or estimated with the Malis formula from the composition,
    * plasmon peak after removing the zero-loss tail (mirrored).

Core loss
    * edge table (K, L2,3, M4,5 onsets) and automatic edge detection,
    * background: power law A·E^-r fitted in a pre-edge window (weighted fit in log-log space
      with the covariance of the fit), extrapolated under the edge and integrated,
    * edge intensity I(β, Δ) = Σ (counts − background) in a window of Δ after the onset, with
      the error from counting statistics and the background fit,
    * quantification n_i ∝ κ_i · I_i / σ_i(β, Δ). The built-in cross sections are a *rough*
      dipole-Bethe model (:func:`sigma_model`, ±30–50 %); for numbers that can be quoted give
      cross sections (``Settings.sigma_barn``) or calibrate κ on a reference of known
      composition (:func:`calibrate_kappa`), e.g. the substrate,
    * white-line ratio L3/L2 of transition-metal L2,3 and rare-earth M4,5 edges.

Spectrum images: :func:`edge_map` (vectorised power-law background per pixel),
:func:`thickness_map` and :func:`composition_profile` (profile across a film).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import analysis as A
from .spectra import Cube, Spectrum, fit_power_law, power_law

# symbol Z shell onset(eV) L3-L2 or M5-M4 splitting (eV, 0 = not used)
_TABLE = """
Li 3 K 55 0
Be 4 K 111 0
B 5 K 188 0
C 6 K 284 0
N 7 K 401 0
O 8 K 532 0
F 9 K 685 0
Ne 10 K 867 0
Na 11 K 1072 0
Mg 12 L 51 0
Mg 12 K 1305 0
Al 13 L 73 0
Al 13 K 1560 0
Si 14 L 99 0
Si 14 K 1839 0
P 15 L 132 0
P 15 K 2146 0
S 16 L 165 0
S 16 K 2472 0
Cl 17 L 200 0
Cl 17 K 2822 0
K 19 L 294 2.8
Ca 20 L 346 3.5
Sc 21 L 402 4.6
Ti 22 L 456 5.5
V 23 L 513 7.5
Cr 24 L 575 9.0
Mn 25 L 640 11.0
Fe 26 L 708 13.0
Co 27 L 779 15.0
Ni 28 L 855 17.2
Cu 29 L 931 20.0
Zn 30 L 1020 0
Ga 31 L 1115 0
Ge 32 L 1217 0
As 33 L 1323 0
Se 34 L 1436 0
Sr 38 L 1940 0
Y 39 L 2080 0
Zr 40 L 2222 0
Nb 41 L 2370 0
Mo 42 L 2520 0
Ba 56 M 781 15.0
La 57 M 832 17.0
Ce 58 M 883 18.0
Pr 59 M 931 20.0
Nd 60 M 978 22.5
Sm 62 M 1080 27.0
Eu 63 M 1131 29.0
Gd 64 M 1185 31.0
Tb 65 M 1241 0
Dy 66 M 1295 0
Ho 67 M 1351 0
Er 68 M 1409 0
Yb 70 M 1528 0
Lu 71 M 1589 0
Hf 72 M 1662 0
Ta 73 M 1735 0
W 74 M 1809 0
Re 75 M 1883 0
Ir 77 M 2040 0
Pt 78 M 2122 0
Au 79 M 2206 0
Pb 82 M 2484 0
Bi 83 M 2580 0
"""

SHELL_NAME = {"K": "K", "L": "L2,3", "M": "M4,5"}
N_ELECTRONS = {"K": 2, "L": 6, "M": 10}
ETA = {"K": 1.0, "L": 0.7, "M": 0.5}                  # effective fraction of the oscillator strength
A0 = 5.29177e-11                                       # Bohr radius (m)
RYD = 13.6057                                          # eV
M0C2 = 511e3                                           # eV
BARN = 1e-28                                           # m²


@dataclass(frozen=True)
class Edge:
    symbol: str
    Z: int
    shell: str            # 'K', 'L' (L2,3), 'M' (M4,5)
    onset: float          # eV
    split: float = 0.0    # eV between the two white lines (0: not used)

    @property
    def label(self) -> str:
        return f"{self.symbol} {self.shell}"

    @property
    def name(self) -> str:
        return f"{self.symbol} {SHELL_NAME[self.shell]}"


def _parse() -> list:
    out = []
    for row in _TABLE.strip().splitlines():
        s, z, sh, on, sp = row.split()
        out.append(Edge(s, int(z), sh, float(on), float(sp)))
    return out


EDGES: list = _parse()
Z_OF = {e.symbol: e.Z for e in EDGES}


def find_edge(symbol: str, shell: str | None = None) -> Edge:
    sym = symbol[:1].upper() + symbol[1:].lower()
    cand = [e for e in EDGES if e.symbol == sym]
    if not cand:
        raise ValueError(f"no EELS edge of element {symbol!r} in the table")
    if shell:
        sh = shell.upper()[:1]
        c = [e for e in cand if e.shell == sh]
        if not c:
            raise ValueError(f"{sym} has no {shell} edge in the table "
                             f"(available: {', '.join(e.shell for e in cand)})")
        return c[0]
    c = [e for e in cand if e.onset >= 150]              # lowest edge that is practical in core-loss
    return (c or cand)[0]


def parse_edges(text: str) -> list:
    """'C K, O K, Ti L' -> [Edge]; without a shell letter the lowest edge above 150 eV is used."""
    out = []
    for tok in text.replace(";", ",").split(","):
        parts = tok.replace(":", " ").split()
        if not parts:
            continue
        out.append(find_edge(parts[0], parts[1] if len(parts) > 1 else None))
    return sorted(out, key=lambda e: e.onset)


def parse_floats(text: str) -> dict:
    """'O K=1.2, Ti L=0.9' -> {'O K': 1.2, 'Ti L': 0.9}."""
    out = {}
    for tok in text.replace(";", ",").split(","):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        e = find_edge(*(k.split() + [None])[:2]) if k.split() else None
        if e is not None:
            out[e.label] = float(v.replace(",", "."))
    return out


# ------------------------------------------------------------------ settings and results
@dataclass
class Settings:
    E0_kV: float = 200.0
    beta_mrad: float = 20.0           # collection semi-angle
    shift_ev: float = 0.0             # added to the energy axis (calibration)
    pre_ev: float = 0.0               # width of the pre-edge fit window (0: automatic)
    gap_ev: float = 5.0               # distance between the fit window and the onset
    delta_ev: float = 60.0            # integration window after the onset
    stop_at_next: bool = True         # integration window ends before the next selected edge
    min_sig: float = 3.0              # detection threshold of :func:`detect_edges`
    kappa: dict = field(default_factory=dict)        # edge label -> sensitivity factor (default 1)
    sigma_barn: dict = field(default_factory=dict)   # edge label -> cross section override (barn)
    lam_nm: float = 0.0               # inelastic mean free path (0: Malis estimate)
    cutoff_ev: float = 200.0          # upper limit of the total intensity for t/λ


@dataclass
class ZeroLoss:
    position: float                   # eV
    fwhm: float
    height: float
    integral: float                   # mirror method
    ok: bool                          # a real zero-loss peak (not a core-loss only spectrum)


@dataclass
class EdgeResult:
    edge: Edge
    pre: tuple                        # fit window (eV)
    post: tuple                       # integration window (eV)
    lnA: float
    r: float
    cov: np.ndarray = field(repr=False)
    intensity: float = 0.0
    err: float = 0.0
    bg_integral: float = 0.0
    onset_meas: float = float("nan")
    sigma_barn: float = float("nan")
    sigma_is_model: bool = True
    notes: list = field(default_factory=list)

    @property
    def sig(self) -> float:
        return self.intensity / self.err if self.err > 0 else 0.0

    @property
    def snr_jump(self) -> float:
        return self.intensity / self.bg_integral if self.bg_integral > 0 else float("nan")


@dataclass
class WhiteLines:
    ratio: float                      # I(L3) / I(L2)
    l3: float                         # peak positions (eV)
    l2: float
    i3: float
    i2: float

    @property
    def splitting(self) -> float:
        return self.l2 - self.l3


@dataclass
class Composition:
    label: str
    at: float
    at_err: float


@dataclass
class EelsResult:
    spectrum: Spectrum
    settings: Settings
    zlp: ZeroLoss | None
    t_over_lambda: float
    thickness_nm: float
    lam_nm: float
    plasmon_ev: float
    edges: list                       # EdgeResult
    composition: list                 # Composition
    white_lines: dict                 # edge label -> WhiteLines
    notes: list = field(default_factory=list)
    low_shift: float = float("nan")   # dual EELS: eV added to the axis, from the low-loss zero-loss peak

    def background_curve(self, r: EdgeResult, e_ev: np.ndarray) -> np.ndarray:
        return power_law(e_ev, r.lnA, r.r)

    def rows(self) -> list:
        R = []
        if self.zlp is not None and self.zlp.ok:
            R.append(("Zero-loss peak position", self.zlp.position, "", "eV", "before the shift to 0"))
            R.append(("Energy resolution (FWHM)", self.zlp.fwhm, "", "eV", ""))
        if np.isfinite(self.low_shift):
            R.append(("Energy shift from the low loss", self.low_shift, "", "eV", "dual EELS, zero loss at 0"))
        if np.isfinite(self.t_over_lambda):
            note = "log-ratio method, total up to %.0f eV" % self.settings.cutoff_ev
            if self.t_over_lambda > 0.8:
                note += "; > 0.8: strong plural scattering, core-loss quantification unreliable"
            R.append(("t / λ", self.t_over_lambda, "", "", note))
        if np.isfinite(self.lam_nm):
            R.append(("λ (mean free path)", self.lam_nm, "", "nm",
                      "entered" if self.settings.lam_nm > 0 else "Malis estimate"))
        if np.isfinite(self.thickness_nm):
            R.append(("Thickness t", self.thickness_nm, "", "nm", ""))
        if np.isfinite(self.plasmon_ev):
            R.append(("Plasmon peak", self.plasmon_ev, "", "eV", ""))
        for r in self.edges:
            note = f"window {r.post[0]:.0f}–{r.post[1]:.0f} eV, {r.sig:.1f} σ"
            note += "; ".join([""] + r.notes) if r.notes else ""
            R.append((f"{r.edge.name}: intensity", r.intensity, r.err, "counts", note))
            if np.isfinite(r.onset_meas):
                R.append((f"{r.edge.name}: onset (measured)", r.onset_meas, "", "eV",
                          f"table value {r.edge.onset:.0f} eV"))
            R.append((f"{r.edge.name}: background exponent r", r.r, float(np.sqrt(max(r.cov[1, 1], 0))), "",
                      f"fit {r.pre[0]:.0f}–{r.pre[1]:.0f} eV"))
        for c in self.composition:
            R.append((f"{c.label}: atomic", c.at, c.at_err, "%",
                      "rough model cross sections" if self._model_sigma else "entered cross sections"))
        for lab, w in self.white_lines.items():
            R.append((f"{lab}: white-line ratio L3/L2", w.ratio, "", "",
                      f"L3 {w.l3:.1f} eV, L2 {w.l2:.1f} eV, splitting {w.splitting:.1f} eV"))
        return R

    @property
    def _model_sigma(self) -> bool:
        return any(r.sigma_is_model for r in self.edges)

    def main_results(self) -> dict:
        out = {}
        if np.isfinite(self.t_over_lambda):
            out["t/lambda"] = (self.t_over_lambda, float("nan"), "")
        if np.isfinite(self.thickness_nm):
            out["EELS thickness"] = (self.thickness_nm, float("nan"), "nm")
        for c in self.composition:
            out[f"EELS at% {c.label}"] = (c.at, c.at_err, "%")
        return out


# ------------------------------------------------------------------ physics
def gamma(E0_kV: float) -> float:
    return 1.0 + E0_kV * 1e3 / M0C2


def kinetic_t_ev(E0_kV: float) -> float:
    """T = m0 v² / 2 (eV) of the incident electron (relativistic velocity)."""
    g = gamma(E0_kV)
    return 0.5 * M0C2 * (1.0 - 1.0 / g ** 2)


def sigma_model(edge: Edge, E0_kV: float, beta_mrad: float, delta_ev: float) -> float:
    """Rough partial cross section (barn) of the edge for the collection angle ``beta_mrad`` and
    the integration window ``delta_ev``: Bethe dipole approximation
    σ = 4π a0² R² f / (⟨E⟩ T) · ln(1 + (β/θ_E)²) with the oscillator strength f = η·N·(share of
    the window) of a power-law decay and θ_E = E / (2 γ T). Good to ±30–50 % only."""
    E = edge.onset
    T = kinetic_t_ev(E0_kV)
    g = gamma(E0_kV)
    frac = 1.0 - (1.0 + delta_ev / E) ** -2.5
    f_eff = ETA[edge.shell] * N_ELECTRONS[edge.shell] * frac
    e_eff = 1.4 * E
    theta = e_eff / (2.0 * g * T)
    s = 4 * np.pi * A0 ** 2 * RYD ** 2 * f_eff / (e_eff * T) * np.log(1.0 + (beta_mrad * 1e-3 / theta) ** 2)
    return float(s / BARN)


def malis_lambda(E0_kV: float, beta_mrad: float, composition: dict) -> float:
    """Inelastic mean free path (nm) after Malis et al. (1988):
    λ = 106 F E0 / (Em ln(2 β E0 / Em)) with Em = 7.6 Z_eff^0.36 eV and
    Z_eff = Σ f_i Z_i^1.3 / Σ f_i Z_i^0.3 (composition: symbol -> atomic fraction)."""
    num = den = 0.0
    for s, f in composition.items():
        z = Z_OF.get(s)
        if z is None or f <= 0:
            continue
        num += f * z ** 1.3
        den += f * z ** 0.3
    if den == 0:
        return float("nan")
    zeff = num / den
    em = 7.6 * zeff ** 0.36
    F = (1 + E0_kV / 1022.0) / (1 + E0_kV / 511.0) ** 2
    arg = 2.0 * beta_mrad * E0_kV / em
    if arg <= 1:
        return float("nan")
    return float(106.0 * F * E0_kV / (em * np.log(arg)))


# ------------------------------------------------------------------ low loss
def _parab(y, i):
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        d = a - 2 * b + c
        if d != 0:
            return float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    return 0.0


def zero_loss(spec: Spectrum) -> ZeroLoss | None:
    """Zero-loss peak: maximum within the first 150 eV of the axis (parabola refined), FWHM at
    half height, integral by the mirror method (twice the left half plus the maximum)."""
    e, y = spec.e_ev, spec.y
    m = e <= e[0] + 150.0
    if m.sum() < 5:
        return None
    ys = ndimage.uniform_filter1d(y, 3, mode="nearest")
    i = int(np.argmax(np.where(m, ys, -np.inf)))       # smoothed: robust against a noise spike
    # position, height and width from the raw counts: the 3-channel smoothing would broaden a
    # zero-loss peak that is only a few channels wide (1 eV at 0.5 eV/channel came out as 1.56 eV)
    lo = max(i - 2, 0)
    i = lo + int(np.argmax(y[lo:i + 3]))
    ys = y
    ds = spec.dispersion
    pos = float(e[i] + _parab(ys, i) * ds)
    h = float(ys[i])
    half = 0.5 * h
    j = i
    while j > 0 and ys[j] >= half:
        j -= 1
    k = i
    while k < len(y) - 1 and ys[k] >= half:
        k += 1
    xl = e[j] + (half - ys[j]) / max(ys[j + 1] - ys[j], 1e-12) * ds if j < i else e[i]
    xr = e[k - 1] + (ys[k - 1] - half) / max(ys[k - 1] - ys[k], 1e-12) * ds if k > i else e[i]
    fwhm = float(xr - xl)
    far = y[e > pos + 60.0]
    ok = i > 2 and (far.size <= 5 or h > 20.0 * max(float(np.median(far)), 1e-12))
    ok = bool(ok)
    integral = float(2.0 * y[:i].sum() + y[i])
    return ZeroLoss(pos, fwhm, h, integral, ok)


def align_zero_loss(spec: Spectrum) -> tuple[Spectrum, ZeroLoss | None]:
    z = zero_loss(spec)
    if z is None or not z.ok:
        return spec, z
    return spec.shifted(-z.position), z


def thickness_ratio(spec: Spectrum, zlp: ZeroLoss | None, cutoff_ev: float = 200.0) -> float:
    """t/λ = ln(I_total / I_0) with the total up to ``cutoff_ev`` above the zero-loss peak."""
    if zlp is None or not zlp.ok or zlp.integral <= 0:
        return float("nan")
    tot = float(spec.y[spec.e_ev <= zlp.position + cutoff_ev].sum())
    return float(np.log(tot / zlp.integral)) if tot > zlp.integral else 0.0


def plasmon_peak(spec: Spectrum, zlp: ZeroLoss | None, emax: float = 60.0) -> float:
    """Position (eV) of the strongest loss peak between 2 FWHM and ``emax``: the zero-loss tail is
    removed by subtracting the mirrored left side. nan if the axis has no negative energies."""
    if zlp is None or not zlp.ok:
        return float("nan")
    e = spec.e_ev - zlp.position
    if e[0] > -3 * max(zlp.fwhm, 0.2):
        return float("nan")
    y = ndimage.uniform_filter1d(spec.y, 3, mode="nearest")
    mirror = np.interp(-e, e, y, left=0.0, right=0.0)
    net = y - mirror
    lo = max(2.0 * zlp.fwhm, 2.0)
    m = (e >= lo) & (e <= emax)
    if m.sum() < 5:
        return float("nan")
    i = int(np.argmax(np.where(m, net, -np.inf)))
    return float(e[i] + _parab(net, i) * spec.dispersion)


# ------------------------------------------------------------------ core loss
def _default_pre(edge: Edge, st: Settings) -> float:
    return st.pre_ev if st.pre_ev > 0 else float(np.clip(0.12 * edge.onset, 20.0, 80.0))


def integrate_edge(spec: Spectrum, edge: Edge, st: Settings, prev_onset: float | None = None,
                   next_onset: float | None = None) -> EdgeResult:
    """Background (power law) and integrated intensity of one edge."""
    e = spec.e_ev + st.shift_ev
    y = spec.y
    on = edge.onset
    hi = on - st.gap_ev
    lo = on - _default_pre(edge, st)
    notes = []
    if prev_onset is not None and lo < prev_onset + 20.0:
        lo = prev_onset + 20.0
        notes.append("fit window starts behind the previous edge")
    lo = max(lo, e[0])
    if hi - lo < 8 * spec.dispersion or hi - lo < 8.0:
        raise ValueError(f"{edge.name}: the pre-edge window {lo:.0f}–{hi:.0f} eV is too short "
                         f"(spectrum starts at {e[0]:.0f} eV)")
    lnA, r, cov = fit_power_law(e, y, lo, hi)
    top = on + st.delta_ev
    if st.stop_at_next and next_onset is not None and next_onset - 3.0 < top:
        top = max(next_onset - 3.0, on + 10.0)
        notes.append("window shortened: next edge")
    top = min(top, e[-1])
    pm = (e >= on - 1.0) & (e <= top)
    if pm.sum() < 3:
        raise ValueError(f"{edge.name}: the integration window {on:.0f}–{top:.0f} eV is outside the spectrum")
    bg = power_law(e[pm], lnA, r)
    I_bg = float(bg.sum())
    raw = float(y[pm].sum())
    I = raw - I_bg
    lnE = np.log(e[pm])
    g = np.array([I_bg, -float((bg * lnE).sum())])
    var = max(raw, 0.0) + float(g @ cov @ g)
    # onset: maximum of the derivative of the lightly smoothed net signal near the table value
    net = ndimage.gaussian_filter1d(y - power_law(e, lnA, r), 1.0 / max(spec.dispersion, 1e-9) * 0.5)
    w = (e >= on - 6) & (e <= on + 12)
    onset = float("nan")
    if w.sum() >= 5:
        d = np.gradient(net)
        j = int(np.argmax(np.where(w, d, -np.inf)))
        onset = float(e[j] + _parab(d, j) * spec.dispersion)
    res = EdgeResult(edge, (float(lo), float(hi)), (float(on - 1.0), float(top)), lnA, r, cov, float(I),
                     float(np.sqrt(var)), I_bg, onset, notes=notes)
    return res


def detect_edges(spec: Spectrum, st: Settings | None = None, shells: str = "KLM",
                 min_onset: float = 120.0) -> list:
    """Edges of the table that stand out of the power-law background by at least ``min_sig``
    standard errors (window of 30 eV after the onset). Returns [(Edge, significance)] sorted by
    energy. Edges below ``min_onset`` (plasmon region), in the first 30 eV of the axis or without
    a usable pre-edge window are skipped."""
    st = st or Settings()
    e = spec.e_ev + st.shift_ev
    zl = zero_loss(spec)
    low_loss = zl is not None and zl.ok
    out = []
    for ed in EDGES:
        if ed.shell not in shells or ed.onset < max(e[0] + 30, min_onset) or ed.onset + 10 > e[-1]:
            continue
        try:
            r = integrate_edge(spec, ed, Settings(**{**st.__dict__, "delta_ev": 30.0, "stop_at_next": False}))
        except ValueError:
            continue
        if r.sig >= st.min_sig and r.intensity > 0 and (not low_loss or _clear_jump(spec, r, e)):
            out.append((ed, r.sig))
    # a strong edge leaves a tail that makes the next table entries 'significant': keep the
    # strongest entry of every group of edges closer than 25 eV
    out.sort(key=lambda t: -t[1])
    kept = []
    for ed, sig in out:
        if all(abs(ed.onset - k.onset) > 25.0 for k, _ in kept):
            kept.append((ed, sig))
    return sorted(kept, key=lambda t: t[0].onset)


def _clear_jump(spec: Spectrum, r: EdgeResult, e: np.ndarray) -> bool:
    """In a low-loss spectrum the background after the plasmons is often not a power law, and the
    misfit looks like a weak edge. Require a step that is large compared with the (smoothed)
    misfit in the pre-edge window."""
    m = (e >= r.pre[0]) & (e <= r.pre[1])
    n = max(int(round(3.0 / spec.dispersion)), 1)
    res = ndimage.uniform_filter1d(spec.y[m] / np.maximum(power_law(e[m], r.lnA, r.r), 1e-12) - 1.0, n)
    return bool(r.snr_jump >= max(0.15, 10.0 * float(np.std(res))))


def white_lines(spec: Spectrum, res: EdgeResult, st: Settings) -> WhiteLines | None:
    """Intensity ratio L3/L2 (M5/M4): background-subtracted spectrum minus a continuum of two
    steps (2/3 and 1/3 of the post-edge level, as in Pearson et al.), windows set from the
    position of the first peak and the table splitting."""
    ed = res.edge
    if ed.split <= 0 or ed.shell not in ("L", "M"):
        return None
    e = spec.e_ev + st.shift_ev
    ds = spec.dispersion
    net = spec.y - power_law(e, res.lnA, res.r)
    sm = ndimage.gaussian_filter1d(net, max(0.4 / ds, 0.7))
    on = ed.onset
    m3 = (e >= on - 3.0) & (e <= on + 0.4 * ed.split + 3.0)
    if m3.sum() < 3:
        return None
    i3 = int(np.argmax(np.where(m3, sm, -np.inf)))
    p3 = float(e[i3] + _parab(sm, i3) * ds)
    sp = ed.split
    w3 = (e >= p3 - 0.35 * sp - 1.0) & (e < p3 + 0.45 * sp)
    w2 = (e >= p3 + 0.45 * sp) & (e <= p3 + 1.55 * sp)
    pm = (e >= p3 + 1.55 * sp + 3.0) & (e <= p3 + 1.55 * sp + 23.0)
    if w3.sum() < 2 or w2.sum() < 2 or pm.sum() < 3:
        return None
    post = float(net[pm].mean())
    step = post * (2.0 / 3.0 * (e >= p3) + 1.0 / 3.0 * (e >= p3 + sp))
    step = ndimage.gaussian_filter1d(step, max(1.0 / ds, 0.7))
    I3 = float((net - step)[w3].sum())
    I2 = float((net - step)[w2].sum())
    i2 = int(np.argmax(np.where(w2, sm, -np.inf)))
    p2 = float(e[i2] + _parab(sm, i2) * ds)
    if I2 <= 0 or I3 <= 0:
        return None
    return WhiteLines(I3 / I2, p3, p2, I3, I2)


# ------------------------------------------------------------------ quantification
def _fractions(x: np.ndarray, sx: np.ndarray):
    S = x.sum()
    f = x / S
    err = np.array([np.sqrt(sum(((S - x[i] if i == j else -x[i]) / S ** 2 * sx[j]) ** 2
                                for j in range(len(x)))) for i in range(len(x))])
    return f, err


def sigma_of(edge: Edge, st: Settings, delta: float) -> tuple[float, bool]:
    """(cross section in barn, from the model?) for the window actually used."""
    if edge.label in st.sigma_barn:
        return float(st.sigma_barn[edge.label]), False
    return sigma_model(edge, st.E0_kV, st.beta_mrad, delta), True


def quantify(results: list, st: Settings) -> list:
    """Atomic % of the elements of the edge results: n_i ∝ κ_i I_i / σ_i (one edge per element,
    the strongest). Edges with a non-positive intensity are left out."""
    best = {}
    for r in results:
        if r.intensity > 0 and (r.edge.symbol not in best or r.sig > best[r.edge.symbol].sig):
            best[r.edge.symbol] = r
    use = list(best.values())
    if not use:
        return []
    x, sx = [], []
    for r in use:
        sg, model = sigma_of(r.edge, st, r.post[1] - r.edge.onset)
        r.sigma_barn, r.sigma_is_model = sg, model
        k = st.kappa.get(r.edge.label, 1.0)
        x.append(k * r.intensity / sg)
        sx.append(k * r.err / sg)
    f, ef = _fractions(np.array(x), np.array(sx))
    out = [Composition(r.edge.symbol, 100 * a, 100 * b) for r, a, b in zip(use, f, ef)]
    return sorted(out, key=lambda c: -c.at)


def calibrate_kappa(results: list, st: Settings, at_known: dict) -> dict:
    """Sensitivity factors κ from a reference spectrum of known composition (e.g. the substrate):
    κ_i ∝ n_i σ_i / I_i, scaled so that the element with the largest I/σ has κ = 1. ``at_known``:
    symbol -> atomic fraction (any scale)."""
    vals = {}
    for r in results:
        if r.edge.symbol in at_known and at_known[r.edge.symbol] > 0 and r.intensity > 0:
            sg, _ = sigma_of(r.edge, st, r.post[1] - r.edge.onset)
            vals[r.edge.label] = (at_known[r.edge.symbol] * sg / r.intensity, r.intensity / sg)
    if len(vals) < 2:
        raise ValueError("the reference needs at least two elements with a known composition and a "
                         "positive edge intensity")
    ref = max(vals, key=lambda k: vals[k][1])
    return {k: v[0] / vals[ref][0] for k, v in vals.items()}


# ------------------------------------------------------------------ spectrum
def evaluate(spec: Spectrum, edges: list | None = None, st: Settings | None = None,
             align: bool = True, low: Spectrum | None = None) -> EelsResult:
    """Low-loss and core-loss analysis of one spectrum. ``edges``: [Edge] to evaluate, None: found
    automatically. With ``align`` the energy axis is shifted so that the zero-loss peak is at 0.
    ``low``: the low-loss spectrum of a dual-EELS acquisition; for a core-loss ``spec`` its zero-loss
    peak gives the energy shift, t/λ and the plasmon peak."""
    st = st or Settings()
    notes = []
    zlp = zero_loss(spec)
    work, work_zlp = spec, zlp
    if zlp is not None and zlp.ok:
        if align:
            work = spec.shifted(-zlp.position)
            work_zlp = ZeroLoss(0.0, zlp.fwhm, zlp.height, zlp.integral, True)
    lz = zero_loss(low) if low is not None and (zlp is None or not zlp.ok) else None
    low_shift = float("nan")
    if lz is not None and lz.ok:
        if align:
            low_shift = -lz.position
            work = spec.shifted(low_shift)
            low = low.shifted(low_shift)
            lz = ZeroLoss(0.0, lz.fwhm, lz.height, lz.integral, True)
        notes.append("dual EELS: zero-loss peak, t/λ and plasmon taken from the low-loss spectrum")
    elif zlp is not None and not zlp.ok:
        notes.append("no zero-loss peak in the spectrum: no t/λ; energy axis taken as calibrated")
    tl = thickness_ratio(work, work_zlp, st.cutoff_ev) if work_zlp is not None else float("nan")
    pl = plasmon_peak(work, work_zlp)
    if lz is not None and lz.ok:
        tl = thickness_ratio(low, lz, st.cutoff_ev)
        pl = plasmon_peak(low, lz)
    if edges is None:
        edges = [e for e, _ in detect_edges(work, st)]
        notes.append("edges found automatically")
    edges = sorted(edges, key=lambda x: x.onset)
    results, shells = [], {}
    for k, ed in enumerate(edges):
        prev = edges[k - 1].onset if k > 0 else None
        nxt = edges[k + 1].onset if k + 1 < len(edges) else None
        try:
            r = integrate_edge(work, ed, st, prev, nxt)
        except ValueError as exc:
            notes.append(str(exc))
            continue
        results.append(r)
        wl = white_lines(work, r, st) if r.sig >= st.min_sig else None
        if wl is not None:
            shells[ed.name] = wl
    comp = quantify(results, st)
    lam = st.lam_nm if st.lam_nm > 0 else (malis_lambda(st.E0_kV, st.beta_mrad,
                                                           {c.label: c.at / 100 for c in comp}) if comp else float("nan"))
    thick = tl * lam if np.isfinite(tl) and np.isfinite(lam) else float("nan")
    if np.isfinite(tl) and tl > 0.8:
        notes.append(f"t/λ = {tl:.2f}: thick region, multiple scattering distorts the edges")
    if comp and any(r.sigma_is_model for r in results):
        notes.append("cross sections are a rough model (±30–50 %): calibrate κ on a reference or enter "
                     "cross sections for quotable numbers")
    out = EelsResult(work, st, zlp, tl, thick, lam, pl, results, comp, shells, notes, low_shift)
    return out


# ------------------------------------------------------------------ spectrum images
def edge_map(cube: Cube, edge: Edge, st: Settings, bin_px: int = 1, prev_onset=None, next_onset=None) -> np.ndarray:
    """Edge intensity (counts) per pixel: power law fitted in log-log space (ordinary least
    squares, vectorised) in the pre-edge window of every pixel, extrapolated and integrated like
    in the single spectrum. Pixels with few counts are biased (log of small numbers): bin them
    (``bin_px``) so that the pre-edge window holds more than ~20 counts per channel."""
    e = cube.e_ev + st.shift_ev
    on = edge.onset
    hi = on - st.gap_ev
    lo = max(on - _default_pre(edge, st), e[0])
    if prev_onset is not None:
        lo = max(lo, prev_onset + 20.0)
    top = on + st.delta_ev
    if st.stop_at_next and next_onset is not None:
        top = min(top, max(next_onset - 3.0, on + 10.0))
    top = min(top, e[-1])
    pre = (e >= lo) & (e <= hi)
    post = (e >= on - 1.0) & (e <= top)
    if pre.sum() < 4 or post.sum() < 2:
        raise ValueError(f"{edge.name}: pre-edge window {lo:.0f}–{hi:.0f} eV / integration window "
                         f"{on:.0f}–{top:.0f} eV do not fit into the energy axis")
    data = cube.data
    if bin_px and bin_px > 1:
        data = ndimage.uniform_filter(data, size=(1, int(bin_px), int(bin_px)), mode="nearest")
    lnE = np.log(e[pre])
    X = np.column_stack([np.ones_like(lnE), -lnE])
    P = np.linalg.pinv(X)                                         # (2, n)
    lny = np.log(np.maximum(data[pre], 0.5))
    coef = np.tensordot(P, lny, axes=(1, 0))                      # (2, ny, nx)
    lnA, r = coef[0], coef[1]
    lnE_post = np.log(e[post])
    bg = np.exp(lnA[None] - r[None] * lnE_post[:, None, None]).sum(axis=0)
    return data[post].sum(axis=0) - bg


def thickness_map(cube: Cube, cutoff_ev: float = 200.0) -> np.ndarray:
    """t/λ per pixel of a low-loss spectrum image: ln(I_total / I_0) with the zero-loss peak at the
    maximum of every pixel spectrum (mirror method)."""
    e, d = cube.e_ev, cube.data
    n = int(np.searchsorted(e, e[0] + 150.0))
    i0 = np.argmax(d[:max(n, 3)], axis=0)                        # (ny, nx)
    cs = np.cumsum(d, axis=0)
    left = np.take_along_axis(cs, i0[None], axis=0)[0] - np.take_along_axis(d, i0[None], axis=0)[0]
    peak = np.take_along_axis(d, i0[None], axis=0)[0]
    zl = 2.0 * left + peak
    epos = e[i0]
    tot = np.where(e[:, None, None] <= (epos + cutoff_ev)[None], d, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((zl > 0) & (tot > zl), np.log(tot / np.where(zl > 0, zl, 1.0)), 0.0)


@dataclass
class LineScan:
    s: np.ndarray
    intensity: dict                    # edge label -> counts per pixel (mean per bin)
    at: dict                           # symbol -> atomic %
    angle: float


def composition_profile(maps: dict, edges: dict, pixel_nm: float, st: Settings, angle_deg: float = 0.0,
                        roi=None, bin_nm: float | None = None) -> LineScan:
    """Profiles of the edge maps (``maps``: label -> 2D array, ``edges``: label -> Edge) along
    ``angle_deg`` (as in the image analysis, averaged perpendicular to it) and the atomic %
    along them (one edge per element: the one with the largest mean intensity / σ)."""
    prof, s = {}, None
    for lab, m in maps.items():
        p = A.projected_profile(np.asarray(m, float), pixel_nm, angle_deg, roi, bin_nm)
        s = p.s if s is None else s
        n = min(len(s), len(p.y))
        s = s[:n]
        prof = {k: v[:n] for k, v in prof.items()}
        prof[lab] = p.y[:n]
    best = {}
    for lab, y in prof.items():
        ed = edges[lab]
        sg, _ = sigma_of(ed, st, st.delta_ev)
        score = float(np.nanmean(y) / sg)
        if ed.symbol not in best or score > best[ed.symbol][0]:
            best[ed.symbol] = (score, lab, sg)
    x = {}
    for sym, (_, lab, sg) in best.items():
        x[sym] = np.maximum(prof[lab], 0.0) * st.kappa.get(lab, 1.0) / sg
    tot = sum(x.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        at = {k: np.where(tot > 0, 100 * v / np.where(tot > 0, tot, 1.0), np.nan) for k, v in x.items()}
    return LineScan(s, prof, at, float(angle_deg))
