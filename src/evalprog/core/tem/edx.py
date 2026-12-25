"""EDX (energy dispersive X-ray) analysis of TEM spectra, spectrum images and line scans.

Single spectrum
    * background: SNIP (peak clipping) – no peak model needed,
    * peaks: element lines (K, L, M families) as Gaussians with the detector resolution
      (``fwhm_ev``), fitted together by non-negative least squares on the background-subtracted
      spectrum, so overlapping lines (Ti K / Ba L, Mo L / S K, ...) share the counts correctly,
    * element identification: all elements are offered, weak or redundant ones are dropped one
      by one until every remaining element has a net intensity of at least ``min_sig`` standard
      errors,
    * quantification: Cliff–Lorimer, ``w_i ∝ k_i · I_i`` (k-factors relative to a common
      reference element; default 1 = uncalibrated, see :func:`calibrate_k`), atomic % from the
      weight fractions and the atomic masses.

Spectrum image / line scan
    * element maps (window on the main line minus the mean of two side bands), :func:`element_map`,
    * profile across a film (reusing the profile projection of the image analysis) and the
      composition along it, :func:`composition_profile`.

Energies are given in eV internally (the line table is in keV, as in the literature).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize

from . import analysis as A
from .spectra import Cube, Spectrum, band_sum, cumsum0, snip

SIGMA_FWHM = 2.3548200450309493

# symbol, Z, atomic mass | Ka Kb La Lb Ma (keV, '-' = not available / not useful)
_TABLE = """
B 5 10.81 0.183 - - - -
C 6 12.011 0.277 - - - -
N 7 14.007 0.392 - - - -
O 8 15.999 0.525 - - - -
F 9 18.998 0.677 - - - -
Na 11 22.990 1.041 1.067 - - -
Mg 12 24.305 1.254 1.302 - - -
Al 13 26.982 1.487 1.557 - - -
Si 14 28.086 1.740 1.836 - - -
P 15 30.974 2.014 2.139 - - -
S 16 32.06 2.308 2.464 - - -
Cl 17 35.45 2.622 2.816 - - -
K 19 39.098 3.314 3.590 - - -
Ca 20 40.078 3.692 4.013 0.341 0.345 -
Sc 21 44.956 4.091 4.461 0.395 0.400 -
Ti 22 47.867 4.511 4.932 0.452 0.458 -
V 23 50.942 4.952 5.427 0.511 0.519 -
Cr 24 51.996 5.415 5.947 0.573 0.583 -
Mn 25 54.938 5.899 6.490 0.637 0.649 -
Fe 26 55.845 6.404 7.058 0.705 0.718 -
Co 27 58.933 6.930 7.649 0.776 0.791 -
Ni 28 58.693 7.478 8.265 0.852 0.866 -
Cu 29 63.546 8.048 8.905 0.930 0.948 -
Zn 30 65.38 8.639 9.572 1.012 1.035 -
Ga 31 69.723 9.249 10.264 1.098 1.125 -
Ge 32 72.630 9.886 10.982 1.188 1.218 -
As 33 74.922 10.544 11.726 1.282 1.317 -
Se 34 78.971 11.222 12.496 1.379 1.419 -
Br 35 79.904 11.924 13.291 1.480 1.526 -
Rb 37 85.468 13.395 14.961 1.694 1.752 -
Sr 38 87.62 14.165 15.836 1.806 1.872 -
Y 39 88.906 14.958 16.738 1.922 1.996 -
Zr 40 91.224 15.775 17.668 2.042 2.124 -
Nb 41 92.906 16.615 18.623 2.166 2.257 -
Mo 42 95.95 17.479 19.608 2.293 2.395 -
Ru 44 101.07 19.279 21.657 2.558 2.683 -
Rh 45 102.91 20.216 22.724 2.697 2.834 -
Pd 46 106.42 21.177 23.819 2.838 2.990 -
Ag 47 107.87 22.163 24.942 2.984 3.151 -
Cd 48 112.41 23.174 26.095 3.133 3.317 -
In 49 114.82 24.210 27.276 3.287 3.487 -
Sn 50 118.71 25.271 28.486 3.444 3.662 -
Sb 51 121.76 - - 3.605 3.843 -
Te 52 127.60 - - 3.769 4.030 -
Ba 56 137.33 - - 4.466 4.828 -
La 57 138.91 - - 4.651 5.042 0.833
Ce 58 140.12 - - 4.840 5.262 0.883
Pr 59 140.91 - - 5.034 5.489 0.929
Nd 60 144.24 - - 5.230 5.722 0.978
Sm 62 150.36 - - 5.636 6.206 1.081
Eu 63 151.96 - - 5.846 6.456 1.131
Gd 64 157.25 - - 6.057 6.714 1.185
Tb 65 158.93 - - 6.273 6.978 1.240
Dy 66 162.50 - - 6.495 7.248 1.293
Ho 67 164.93 - - 6.720 7.526 1.348
Er 68 167.26 - - 6.949 7.810 1.405
Yb 70 173.05 - - 7.416 8.402 1.521
Lu 71 174.97 - - 7.656 8.709 1.581
Hf 72 178.49 - - 7.899 9.023 1.645
Ta 73 180.95 - - 8.146 9.343 1.710
W 74 183.84 - - 8.398 9.672 1.775
Re 75 186.21 - - 8.653 10.010 1.842
Ir 77 192.22 - - 9.175 10.708 1.980
Pt 78 195.08 - - 9.442 11.071 2.048
Au 79 196.97 - - 9.713 11.443 2.123
Pb 82 207.20 - - 10.552 12.614 2.346
Bi 83 208.98 - - 10.839 13.024 2.423
"""

FAMILY_LINES = {"K": ("Ka", "Kb"), "L": ("La", "Lb"), "M": ("Ma",)}
LINE_SYMBOL = {"Ka": "Kα", "Kb": "Kβ", "La": "Lα", "Lb": "Lβ", "Ma": "Mα"}


@dataclass(frozen=True)
class Element:
    symbol: str
    Z: int
    mass: float
    lines: dict            # 'Ka' -> energy (eV)


def _parse() -> dict:
    out = {}
    for row in _TABLE.strip().splitlines():
        t = row.split()
        lines = {k: float(v) * 1e3 for k, v in zip(("Ka", "Kb", "La", "Lb", "Ma"), t[3:8]) if v != "-"}
        out[t[0]] = Element(t[0], int(t[1]), float(t[2]), lines)
    return out


ELEMENTS: dict = _parse()

# lines that are usually in the spectrum because of the instrument, not the sample
ARTEFACTS = {"C": "support film / contamination", "Si": "detector (Si peak) or substrate",
             "Cu": "grid, holder, pole piece", "Ni": "holder, grid", "Co": "pole piece",
             "Fe": "pole piece, holder", "Cr": "holder, pole piece", "Mo": "holder, aperture",
             "Ga": "FIB preparation (Ga implantation)", "Pt": "FIB protection layer",
             "Au": "FIB protection / grid", "O": "oxide layers on the surface, support"}


def kb_ratio(Z: int) -> float:
    """Approximate intensity ratio Kβ / Kα."""
    if Z < 11:
        return 0.0
    if Z <= 14:
        return 0.02
    if Z <= 17:
        return 0.05
    if Z <= 19:
        return 0.10
    return 0.13 if Z <= 30 else 0.16


def lb_ratio(Z: int) -> float:
    """Approximate intensity ratio of the Lβ group / Lα."""
    return 0.25 if Z < 30 else (0.5 if Z < 50 else 0.7)


def family_lines(sym: str, fam: str) -> list:
    """[(label, energy eV, relative weight)] of one line family of an element."""
    el = ELEMENTS[sym]
    names = FAMILY_LINES[fam]
    out = []
    for n in names:
        if n not in el.lines:
            continue
        w = 1.0 if n.endswith("a") else (kb_ratio(el.Z) if fam == "K" else lb_ratio(el.Z))
        if w > 0:
            out.append((f"{sym} {LINE_SYMBOL[n]}", el.lines[n], w))
    return out


def default_family(sym: str) -> str | None:
    """K for Z <= 32, else L (M only if nothing else exists)."""
    el = ELEMENTS[sym]
    if el.Z <= 32 and "Ka" in el.lines:
        return "K"
    if "La" in el.lines:
        return "L"
    if "Ma" in el.lines:
        return "M"
    return "K" if "Ka" in el.lines else None


def parse_elements(text: str) -> list:
    """'Sr, Ti, O' or 'Sr L, Ti K, O:K' -> [(symbol, family)]; unknown symbols raise."""
    out = []
    for tok in text.replace(";", ",").split(","):
        tok = tok.strip().replace(":", " ").replace("-", " ")
        if not tok:
            continue
        parts = tok.split()
        sym = parts[0][:1].upper() + parts[0][1:].lower()
        if sym not in ELEMENTS:
            raise ValueError(f"unknown element {parts[0]!r}")
        fam = parts[1].upper() if len(parts) > 1 else default_family(sym)
        if fam not in FAMILY_LINES or not family_lines(sym, fam):
            raise ValueError(f"{sym} has no {fam} lines in the table")
        out.append((sym, fam))
    return out


def parse_k_factors(text: str) -> dict:
    """'Sr=1.8, Ti=1.0' -> {'Sr': 1.8, 'Ti': 1.0}."""
    out = {}
    for tok in text.replace(";", ",").split(","):
        if "=" not in tok:
            continue
        s, v = tok.split("=", 1)
        s = s.strip()
        sym = s[:1].upper() + s[1:].lower()
        if sym not in ELEMENTS:
            raise ValueError(f"unknown element {s!r} in the k-factors")
        out[sym] = float(v.replace(",", "."))
    return out


def fwhm_ev(e_ev, mn_ka_fwhm: float = 130.0):
    """Detector resolution (FWHM, eV) at energy ``e_ev``: FWHM² = noise² + 2.355²·F·ε·E with
    Fano factor 0.12 and ε = 3.85 eV, normalised to ``mn_ka_fwhm`` at Mn Kα (5899 eV)."""
    e = np.asarray(e_ev, float)
    f2 = mn_ka_fwhm ** 2 + 2.3548 ** 2 * 0.12 * 3.85 * (e - 5898.7)
    return np.sqrt(np.maximum(f2, (0.45 * mn_ka_fwhm) ** 2))


# ------------------------------------------------------------------ settings and results
@dataclass
class Settings:
    fwhm_mn: float = 130.0           # resolution at Mn Kα (eV)
    bg_width_ev: float = 200.0       # SNIP clipping window
    e_min_ev: float = 250.0          # fit range (the zero-energy peak / noise is excluded)
    e_max_ev: float = 15000.0
    min_sig: float = 3.0             # net intensity / error of an accepted element
    shift_ev: float = 0.0            # energy calibration offset added to the table energies
    exclude: tuple = ()              # elements left out of the quantification (e.g. C, Cu, O)
    k: dict = field(default_factory=dict)      # Cliff–Lorimer factors (default 1)


@dataclass
class ElementFit:
    symbol: str
    family: str
    net: float               # net counts of the whole line family
    err: float
    lines: list              # [(label, energy eV, weight)]

    @property
    def sig(self) -> float:
        return self.net / self.err if self.err > 0 else 0.0

    @property
    def label(self) -> str:
        return f"{self.symbol} {self.family}"


@dataclass
class Composition:
    symbol: str
    at: float                # atomic %
    at_err: float
    wt: float                # weight %
    wt_err: float


@dataclass
class EdxResult:
    spectrum: Spectrum
    settings: Settings
    background: np.ndarray
    model: np.ndarray                # background + fitted lines
    fit_range: tuple                 # eV
    elements: list                   # ElementFit
    composition: list                # Composition (elements not excluded)
    notes: list = field(default_factory=list)

    def rows(self) -> list:
        """(quantity, value, error, unit, note) for the results table."""
        R = []
        for f in self.elements:
            note = f"{f.sig:.1f} σ"
            if f.symbol in ARTEFACTS:
                note += f"; may come from the instrument: {ARTEFACTS[f.symbol]}"
            if f.symbol in self.settings.exclude:
                note += "; excluded from the quantification"
            R.append((f"{f.label}: net counts", f.net, f.err, "counts", note))
        for c in self.composition:
            R.append((f"{c.symbol}: atomic", c.at, c.at_err, "%", ""))
        for c in self.composition:
            R.append((f"{c.symbol}: weight", c.wt, c.wt_err, "%", ""))
        if len(self.composition) >= 2:
            a, b = self.composition[0], self.composition[1]
            if b.at > 0:
                R.append((f"ratio {a.symbol} : {b.symbol}", a.at / b.at, "", "", "atomic"))
        return R

    def main_results(self) -> dict:
        return {f"EDX at% {c.symbol}": (c.at, c.at_err, "%") for c in self.composition}


# ------------------------------------------------------------------ fitting
def background(spec: Spectrum, st: Settings) -> np.ndarray:
    # smooth over about one detector FWHM before clipping: with few counts per channel SNIP on the
    # raw (3-channel) data follows the Poisson minima and lies far below the true background, and
    # every element line then looks significant
    sm = max(3, int(round(st.fwhm_mn / spec.dispersion)) | 1)
    return snip(spec.y, st.bg_width_ev / spec.dispersion, smooth=sm)


# weak lines that are not part of the quantified family (eV). The intensity relative to the main
# line depends on excitation and detector, so each group is fitted with its own amplitude
_L_SATELLITES = {   # element: (Ll, Lβ2, Lγ1)
    "Ba": (3954, 5157, 5531), "La": (4124, 5384, 5789), "Ce": (4288, 5613, 6052), "Pr": (4453, 5850, 6322),
    "Nd": (4633, 6089, 6602), "Sm": (4994, 6587, 7178), "Gd": (5362, 7103, 7786), "Hf": (6960, 9347, 10516),
    "Ta": (7173, 9652, 10895), "W": (7388, 9964, 11286), "Re": (7604, 10275, 11685), "Ir": (8041, 10920, 12513),
    "Pt": (8268, 11251, 12942), "Au": (8494, 11585, 13382), "Pb": (9185, 12623, 14764),
    "Bi": (9420, 12980, 15248)}
_L_GAMMA3 = {"Ba": 5797, "La": 6075, "Ce": 6342, "Pr": 6616, "Nd": 6901}
_M_BETA = {"Hf": 1700, "Ta": 1765, "W": 1835, "Re": 1906, "Ir": 2053, "Pt": 2127, "Au": 2205, "Pb": 2443,
           "Bi": 2526}
MASK_EV = 100.0      # a satellite this close to another element's main line
TRACE = 0.01         # automatic search: smallest atomic fraction reported


def satellites(sym: str, fam: str) -> list:
    """[(lines [(eV, weight)], limit)] of the weak line groups that come with a fitted family.
    ``limit``: a group explains a peak of up to this fraction of the main line's intensity."""
    el = ELEMENTS[sym]
    out = []
    if fam == "K" and el.lines.get("La", 0) > 600:                 # L lines of the K elements
        out.append(([(el.lines["La"], 1.0), (el.lines.get("Lb", el.lines["La"]), 0.3)], 0.6))
    if fam == "L":
        if sym in _L_SATELLITES:
            ll, lb2, lg = _L_SATELLITES[sym]
            out.append(([(ll, 1.0)], 0.1))
            out.append(([(lb2, 1.0)], 0.3))
            out.append(([(lg, 1.0)] + ([(_L_GAMMA3[sym], 0.4)] if sym in _L_GAMMA3 else []), 0.2))
        if "Ma" in el.lines:
            out.append(([(el.lines["Ma"], 1.0)] + ([(_M_BETA[sym], 0.6)] if sym in _M_BETA else []), 6.0))      # M yields are large
    return out


def _satellite_templates(e_ev: np.ndarray, items: list, st: Settings) -> np.ndarray:
    """Unit-area templates of the satellite groups of the fitted elements. A group that sits on
    the main line of another fitted element is left out (that element takes the counts)."""
    ds = float(np.median(np.diff(e_ev)))
    main = [(it, family_lines(*it)[0][1]) for it in items]
    cols = []
    for sym, fam in items:
        for lines, _ in satellites(sym, fam):
            if (sym, "M") in items and lines[0][0] == ELEMENTS[sym].lines.get("Ma"):
                continue
            if any(it[0] != sym and abs(e1 - lines[0][0]) <= MASK_EV for it, e1 in main):
                continue
            t = np.zeros_like(e_ev, dtype=float)
            for e0, w in lines:
                e0 = e0 + st.shift_ev
                sg = float(fwhm_ev(e0, st.fwhm_mn)) / SIGMA_FWHM
                t += w * ds / (sg * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((e_ev - e0) / sg) ** 2)
            cols.append(t / sum(w for _, w in lines))
    return np.column_stack(cols) if cols else np.zeros((len(e_ev), 0))


def templates(e_ev: np.ndarray, items: list, st: Settings) -> np.ndarray:
    """(nchan, n) unit-area templates (Gaussians of the detector resolution at the lines of the
    family, weighted by the relative line intensities)."""
    ds = float(np.median(np.diff(e_ev)))
    cols = []
    for sym, fam in items:
        lines = family_lines(sym, fam)
        wsum = sum(w for *_, w in lines)
        t = np.zeros_like(e_ev, dtype=float)
        for _, e0, w in lines:
            e0 = e0 + st.shift_ev
            sg = float(fwhm_ev(e0, st.fwhm_mn)) / SIGMA_FWHM
            t += (w / wsum) * ds / (sg * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((e_ev - e0) / sg) ** 2)
        cols.append(t)
    return np.column_stack(cols) if cols else np.zeros((len(e_ev), 0))


def _in_range(sym, fam, lo, hi, st) -> bool:
    lines = family_lines(sym, fam)
    return bool(lines) and lo <= lines[0][1] + st.shift_ev <= hi


def _nnls_fit(spec: Spectrum, bg, items, st, lo, hi):
    e, y = spec.e_ev, spec.y
    T = np.column_stack([templates(e, items, st), _satellite_templates(e, items, st)])
    m = (e >= lo) & (e <= hi)
    w = 1.0 / np.sqrt(np.maximum(ndimage.uniform_filter1d(y, 5, mode="nearest")[m], 1.0))
    Aw = T[m] * w[:, None]
    bw = (y - bg)[m] * w
    x, _ = optimize.nnls(Aw, bw)
    lone = 1.0 / np.sqrt(np.maximum((Aw ** 2).sum(axis=0), 1e-30))        # error if alone
    err = lone.copy()
    act = x > 0
    if act.any():
        cov = np.linalg.pinv(Aw[:, act].T @ Aw[:, act])
        err[act] = np.maximum(np.sqrt(np.clip(np.diag(cov), 0, None)), lone[act])
    return x, err, T


def _screen(spec, bg, lo, hi, st) -> list:
    """Elements whose main line shows at least 2 σ in a window of ±0.7 FWHM."""
    e, y = spec.e_ev, spec.y
    net = y - bg
    out = []
    for sym in ELEMENTS:
        fam = default_family(sym)
        if fam is None or not _in_range(sym, fam, lo, hi, st):
            continue
        e1 = family_lines(sym, fam)[0][1] + st.shift_ev
        h = 0.7 * float(fwhm_ev(e1, st.fwhm_mn))
        m = (e >= e1 - h) & (e <= e1 + h)
        if m.sum() < 2:
            continue
        n = float(np.sqrt(max(y[m].sum(), 1.0)))
        if net[m].sum() / n >= 2.0:
            out.append((sym, fam))
    return out


def _without_satellite_peaks(spec: Spectrum, bg, items: list, st: Settings) -> list:
    """Candidates of the automatic search without those that are only a weak line of a stronger
    element (e.g. the La Lβ2 peak taken for Cr, the Ir M lines taken for P or Zr)."""
    e, net = spec.e_ev, spec.y - bg

    def window(e0):                            # (net counts, significance) around a line
        e1 = e0 + st.shift_ev
        h = 0.7 * float(fwhm_ev(e1, st.fwhm_mn))
        m = (e >= e1 - h) & (e <= e1 + h)
        n = float(net[m].sum())
        return n, n / float(np.sqrt(max(spec.y[m].sum(), 1.0)))

    def counts(it):
        return window(family_lines(*it)[0][1])[0]

    def heavy(it):
        """A heavy element that shows both Lα and Lβ (or a strong Lα, if Lβ is beyond the end of
        the spectrum): its M lines and weak L lines are there too."""
        el = ELEMENTS[it[0]]
        if it[1] != "L" or el.Z < 56 or "Lb" not in el.lines:
            return False
        a, sa = window(el.lines["La"])
        fw = float(fwhm_ev(el.lines["La"], st.fwhm_mn))
        if a <= max(window(el.lines["La"] - 1.2 * fw)[0], window(el.lines["La"] + 1.2 * fw)[0]):
            return False                       # not a peak of its own, only the flank of another
        if el.lines["Lb"] + st.shift_ev > e[-1]:
            return sa >= 5 * st.min_sig
        b, sb = window(el.lines["Lb"])
        return min(sa, sb) >= st.min_sig and 0.25 <= b / a <= 2.0

    kept, lines = [], []                       # lines: (energy, largest counts it can explain)
    # the heavy elements first: their M lines can be stronger than the L lines themselves
    for first, c, it in sorted(((heavy(it), counts(it), it) for it in items), reverse=True):
        e1 = family_lines(*it)[0][1]
        if not first and any(abs(e1 - x) <= MASK_EV and c <= lim for x, lim in lines):
            continue
        kept.append(it)
        lines += [(grp[0][0], limit * c) for grp, limit in satellites(*it)
                  if first or it[1] == "K"]
    return [it for it in items if it in kept]


def fit(spec: Spectrum, items: list, st: Settings | None = None, bg: np.ndarray | None = None):
    """Fit the given (symbol, family) list. Returns (fits, model, bg, (lo, hi))."""
    st = st or Settings()
    e = spec.e_ev
    lo, hi = max(st.e_min_ev, e[0]), min(st.e_max_ev, e[-1])
    if bg is None:
        bg = background(spec, st)
    items = [it for it in items if _in_range(*it, lo - 300, hi + 300, st)]
    if not items:
        return [], bg.copy(), bg, (lo, hi)
    x, err, T = _nnls_fit(spec, bg, items, st, lo, hi)
    fits = [ElementFit(s, f, float(x[i]), float(err[i]), family_lines(s, f)) for i, (s, f) in enumerate(items)]
    return fits, bg + T @ x, bg, (lo, hi)


def detect(spec: Spectrum, st: Settings | None = None, bg=None) -> list:
    """(symbol, family) of the elements that survive the significance test."""
    st = st or Settings()
    e = spec.e_ev
    lo, hi = max(st.e_min_ev, e[0]), min(st.e_max_ev, e[-1])
    if bg is None:
        bg = background(spec, st)
    items = _screen(spec, bg, lo, hi, st)
    items = _without_satellite_peaks(spec, bg, items, st)
    while items:
        x, err, _ = _nnls_fit(spec, bg, items, st, lo, hi)
        sig = x[:len(items)] / np.maximum(err[:len(items)], 1e-30)
        k = int(np.argmin(sig))
        if sig[k] >= st.min_sig:
            break
        items.pop(k)
    # the automatic search does not report traces: on real spectra they are mostly misfits of the
    # background and of peak shapes (type the element to fit it anyway)
    while len(items) > 2:
        x, _, _ = _nnls_fit(spec, bg, items, st, lo, hi)
        at = atomic_fractions({s: x[i] for i, (s, _) in enumerate(items)})      # without k: not a calibration matter
        sym = min(at, key=lambda k: float(at[k]))
        if not float(at[sym]) < TRACE:
            break
        items = [it for it in items if it[0] != sym]
    return items


# ------------------------------------------------------------------ quantification
def atomic_fractions(nets: dict, k: dict | None = None) -> dict:
    """Atomic fractions (0–1) from net intensities (scalars or arrays) with the Cliff–Lorimer
    factors ``k`` (default 1): w_i ∝ k_i I_i, n_i ∝ w_i / A_i."""
    k = k or {}
    n = {s: np.maximum(np.asarray(v, float), 0.0) * k.get(s, 1.0) / ELEMENTS[s].mass for s, v in nets.items()}
    tot = sum(n.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        return {s: np.where(tot > 0, v / np.where(tot > 0, tot, 1.0), np.nan) for s, v in n.items()}


def weight_fractions(at: dict) -> dict:
    w = {s: v * ELEMENTS[s].mass for s, v in at.items()}
    tot = sum(w.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        return {s: np.where(tot > 0, v / np.where(tot > 0, tot, 1.0), np.nan) for s, v in w.items()}


def quantify(fits: list, st: Settings) -> list:
    """Composition (atomic and weight %, with errors) of the fitted elements that are not
    excluded."""
    use = [f for f in fits if f.symbol not in st.exclude and f.net > 0]
    if not use:
        return []
    x = np.array([f.net * st.k.get(f.symbol, 1.0) / ELEMENTS[f.symbol].mass for f in use])
    sx = np.array([f.err * st.k.get(f.symbol, 1.0) / ELEMENTS[f.symbol].mass for f in use])
    S = x.sum()
    at = x / S
    at_err = np.array([np.sqrt(sum(((S - x[i] if i == j else -x[i]) / S ** 2 * sx[j]) ** 2
                                   for j in range(len(use)))) for i in range(len(use))])
    m = np.array([ELEMENTS[f.symbol].mass for f in use])
    y = x * m
    Sy = y.sum()
    wt = y / Sy
    wt_err = np.array([np.sqrt(sum(((Sy - y[i] if i == j else -y[i]) / Sy ** 2 * sx[j] * m[j]) ** 2
                                   for j in range(len(use)))) for i in range(len(use))])
    out = [Composition(f.symbol, 100 * a, 100 * ea, 100 * w, 100 * ew)
           for f, a, ea, w, ew in zip(use, at, at_err, wt, wt_err)]
    return sorted(out, key=lambda c: -c.at)


def calibrate_k(nets: dict, at_known: dict) -> dict:
    """Cliff–Lorimer factors from a reference spectrum of known composition: ``nets`` = fitted
    net counts, ``at_known`` = atomic fractions (any scale). k_i ∝ w_i / I_i, scaled so that the
    element with the largest net intensity has k = 1."""
    common = [s for s in nets if s in at_known and nets[s] > 0 and at_known[s] > 0]
    if len(common) < 2:
        raise ValueError("the reference needs at least two elements with a known composition "
                         "and a positive net intensity")
    k = {s: at_known[s] * ELEMENTS[s].mass / nets[s] for s in common}
    ref = max(common, key=lambda s: nets[s])
    return {s: v / k[ref] for s, v in k.items()}


def evaluate(spec: Spectrum, elements: list | None = None, st: Settings | None = None) -> EdxResult:
    """EDX analysis of one spectrum. ``elements``: [(symbol, family)] to fit, None: automatic."""
    st = st or Settings()
    notes = []
    bg = background(spec, st)
    if elements is None:
        elements = detect(spec, st, bg)
        notes.append("elements found automatically (traces below 1 at% are left out: type them to fit them)")
    fits, model, bg, rng = fit(spec, elements, st, bg)
    if not any(k != 1.0 for k in st.k.values()):
        notes.append("k-factors are all 1: the composition is only a first guess (uncalibrated); enter "
                     "k-factors of your detector or calibrate on a reference")
    if spec.kind == "EELS":
        notes.append("this looks like an EELS spectrum")
    comp = quantify(fits, st)
    return EdxResult(spec, st, bg, model, rng, fits, comp, notes)


def peak_table(spec: Spectrum, st: Settings | None = None, n_sig: float = 3.0) -> list:
    """Peaks of the background-subtracted spectrum: (energy eV, net counts, significance,
    [candidate line labels within the resolution])."""
    from scipy import signal
    st = st or Settings()
    bg = background(spec, st)
    net = spec.y - bg
    ds = spec.dispersion
    sm = ndimage.gaussian_filter1d(net, max(float(fwhm_ev(3000.0, st.fwhm_mn)) / SIGMA_FWHM / ds, 1.0))
    pk, _ = signal.find_peaks(sm, distance=max(int(0.5 * float(fwhm_ev(3000.0, st.fwhm_mn)) / ds), 1))
    out = []
    for i in pk:
        e0 = spec.e_ev[i]
        if e0 < st.e_min_ev or e0 > st.e_max_ev:
            continue
        h = float(fwhm_ev(e0, st.fwhm_mn))
        m = (spec.e_ev >= e0 - h) & (spec.e_ev <= e0 + h)
        s = float(net[m].sum())
        sig = s / np.sqrt(max(spec.y[m].sum(), 1.0))
        if sig < n_sig:
            continue
        cands = []
        for sym, el in ELEMENTS.items():
            for n, e1 in el.lines.items():
                if abs(e1 + st.shift_ev - e0) <= 0.5 * h:
                    cands.append((abs(e1 + st.shift_ev - e0), f"{sym} {LINE_SYMBOL[n]}"))
        out.append((float(e0), s, float(sig), [c for _, c in sorted(cands)]))
    return out


# ------------------------------------------------------------------ maps and line scans
def element_map(cube: Cube, sym: str, fam: str | None = None, st: Settings | None = None) -> np.ndarray:
    """Net counts per pixel of the main line of ``sym`` (window ±0.85 FWHM minus the mean of
    two side bands), scaled to the whole line family so that the k-factors of the single
    spectrum analysis apply."""
    st = st or Settings()
    fam = fam or default_family(sym)
    lines = family_lines(sym, fam)
    if not lines:
        raise ValueError(f"{sym} has no {fam} lines")
    e = cube.e_ev
    e1 = lines[0][1] + st.shift_ev
    fw = float(fwhm_ev(e1, st.fwhm_mn))
    w, gap, wb = 0.85 * fw, 0.35 * fw, 0.9 * fw
    cs = cumsum0(cube.data)
    s_sum, n_s = band_sum(cs, e, e1 - w, e1 + w)
    l_sum, n_l = band_sum(cs, e, e1 - w - gap - wb, e1 - w - gap)
    h_sum, n_h = band_sum(cs, e, e1 + w + gap, e1 + w + gap + wb)
    if n_s == 0:
        raise ValueError(f"{sym} {fam}: the line at {e1 / 1e3:.3f} keV is outside the energy range")
    # a side band that contains another line of the same family (e.g. the Lβ next to Lα) is not used
    others = [x + st.shift_ev for _, x, _ in lines[1:]]
    if n_l and n_h and others:
        low_ok = not any(e1 - w - gap - wb <= x <= e1 - w for x in others)
        high_ok = not any(e1 + w <= x <= e1 + w + gap + wb for x in others)
        if low_ok != high_ok:
            n_l, n_h = (n_l, 0) if low_ok else (0, n_h)
    if n_l and n_h:
        bgm = 0.5 * (l_sum / n_l + h_sum / n_h)
    elif n_l:
        bgm = l_sum / n_l
    elif n_h:
        bgm = h_sum / n_h
    else:
        bgm = np.zeros_like(s_sum)
    net = s_sum - bgm * n_s
    wsum = sum(x for *_, x in lines)
    frac = (lines[0][2] / wsum) * 0.9545                  # ±2σ of a Gaussian
    return net / frac


def smooth_map(img: np.ndarray, n: int) -> np.ndarray:
    """Box average over n × n pixels (counts per pixel stay comparable)."""
    return ndimage.uniform_filter(img, size=int(n), mode="nearest") if n and n > 1 else img


def composition_maps(maps: dict, st: Settings | None = None) -> dict:
    """Atomic % maps of the elements that are not excluded (nan where nothing is left)."""
    st = st or Settings()
    use = {s: m for s, m in maps.items() if s not in st.exclude}
    if len(use) < 1:
        return {}
    at = atomic_fractions(use, st.k)
    return {s: 100 * v for s, v in at.items()}


@dataclass
class LineScan:
    s: np.ndarray                    # position (nm) along the profile direction
    nets: dict                       # symbol -> net counts per pixel (mean per bin)
    at: dict                         # symbol -> atomic % (elements not excluded)
    angle: float


def composition_profile(maps: dict, pixel_nm: float, angle_deg: float = 0.0, roi=None,
                        bin_nm: float | None = None, st: Settings | None = None) -> LineScan:
    """Profiles of the element maps along the direction ``angle_deg`` (as in the TEM image
    analysis: 0° = along x, 90° = along y, averaged over the perpendicular direction), and the
    atomic % along it."""
    st = st or Settings()
    nets, s = {}, None
    for sym, m in maps.items():
        p = A.projected_profile(np.asarray(m, float), pixel_nm, angle_deg, roi, bin_nm)
        s = p.s if s is None else s
        n = min(len(s), len(p.y))
        s, nets[sym] = s[:n], p.y[:n]
        nets = {k: v[:n] for k, v in nets.items()}
    at = {k: 100 * v for k, v in atomic_fractions({k: v for k, v in nets.items() if k not in st.exclude},
                                                  st.k).items()}
    return LineScan(s, nets, at, float(angle_deg))
