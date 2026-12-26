"""X-ray reflectivity (XRR): Parratt recursion with Névot–Croce roughness, layer model from
chemical formula + mass density, fit in a chosen 2θ range (GUI-independent).

Model (layer 0 = ambient, layers 1 … N-1 = films from the top, N = substrate)::

    kz_j = sqrt(kz0² − 4π SLD_j)        SLD_j = r_e Σ n_a (f1 − i f2)      kz0 = q/2 = 2π/λ · sin θ
    r_j  = (kz_j − kz_j+1)/(kz_j + kz_j+1) · exp(−2 kz_j kz_j+1 σ_j²)
    X_j  = (r_j + X_j+1 e^{2i kz_j+1 d_j+1}) / (1 + r_j X_j+1 e^{2i kz_j+1 d_j+1}),  X_N = 0
    I(2θ) = I0 · footprint(θ) · [|X_0|²(Kα1) + r·|X_0|²(Kα2)]/(1 + r) ⊗ resolution + background

Optional thickness fluctuation (``Model.use_sigma_d``): the reflectivity is averaged *incoherently*
over a Gaussian distribution of the film thickness (std ``sigma_d``, Å), i.e. lateral variation inside
the beam footprint, no depth gradient. With several films all thicknesses are scaled by a common
factor (1 + δ/D), D = Σd, so ``sigma_d`` is the standard deviation of the total film thickness.

f1, f2 at Cu Kα1 / Kα2 from the Henke tables (CXRO, henke.lbl.gov/optical_constants/sf),
so anomalous dispersion (e.g. Ho just below its L3 edge) and absorption are included.
A parallel-beam W/Si mirror (not hybrid) passes Kα1 and Kα2: both lines are summed.
Lengths in Å, densities in g/cm³, angles in degrees.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .lsq import inv_normal

R_E = 2.8179403262e-5          # classical electron radius in Å
N_A = 6.02214076e23

# Z and standard atomic weight
ELEMENTS = {
    "H": (1, 1.008), "He": (2, 4.0026), "Li": (3, 6.94), "Be": (4, 9.0122), "B": (5, 10.81), "C": (6, 12.011),
    "N": (7, 14.007), "O": (8, 15.999), "F": (9, 18.998), "Ne": (10, 20.180), "Na": (11, 22.990),
    "Mg": (12, 24.305), "Al": (13, 26.982), "Si": (14, 28.085), "P": (15, 30.974), "S": (16, 32.06),
    "Cl": (17, 35.45), "Ar": (18, 39.948), "K": (19, 39.098), "Ca": (20, 40.078), "Sc": (21, 44.956),
    "Ti": (22, 47.867), "V": (23, 50.942), "Cr": (24, 51.996), "Mn": (25, 54.938), "Fe": (26, 55.845),
    "Co": (27, 58.933), "Ni": (28, 58.693), "Cu": (29, 63.546), "Zn": (30, 65.38), "Ga": (31, 69.723),
    "Ge": (32, 72.630), "As": (33, 74.922), "Se": (34, 78.971), "Br": (35, 79.904), "Kr": (36, 83.798),
    "Rb": (37, 85.468), "Sr": (38, 87.62), "Y": (39, 88.906), "Zr": (40, 91.224), "Nb": (41, 92.906),
    "Mo": (42, 95.95), "Tc": (43, 98.0), "Ru": (44, 101.07), "Rh": (45, 102.91), "Pd": (46, 106.42),
    "Ag": (47, 107.87), "Cd": (48, 112.41), "In": (49, 114.82), "Sn": (50, 118.71), "Sb": (51, 121.76),
    "Te": (52, 127.60), "I": (53, 126.90), "Xe": (54, 131.29), "Cs": (55, 132.91), "Ba": (56, 137.33),
    "La": (57, 138.91), "Ce": (58, 140.12), "Pr": (59, 140.91), "Nd": (60, 144.24), "Pm": (61, 145.0),
    "Sm": (62, 150.36), "Eu": (63, 151.96), "Gd": (64, 157.25), "Tb": (65, 158.93), "Dy": (66, 162.50),
    "Ho": (67, 164.93), "Er": (68, 167.26), "Tm": (69, 168.93), "Yb": (70, 173.05), "Lu": (71, 174.97),
    "Hf": (72, 178.49), "Ta": (73, 180.95), "W": (74, 183.84), "Re": (75, 186.21), "Os": (76, 190.23),
    "Ir": (77, 192.22), "Pt": (78, 195.08), "Au": (79, 196.97), "Hg": (80, 200.59), "Tl": (81, 204.38),
    "Pb": (82, 207.2), "Bi": (83, 208.98),
}

USER_MATERIALS = "xrr_materials.json"     # in ~/.evaluation_program: {"name": ["formula", density]}


def user_materials_path():
    from pathlib import Path
    return Path.home() / ".evaluation_program" / USER_MATERIALS


def load_user_materials() -> dict:
    """Own materials (override the built-in ones with the same name)."""
    import json
    p = user_materials_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        try:
            formula, rho = (v["formula"], float(v["density"])) if isinstance(v, dict) else (v[0], float(v[1]))
            parse_formula(formula)
            out[k] = (formula, rho)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return out


def save_user_material(name: str, formula: str, density: float):
    import json
    parse_formula(formula)
    p = user_materials_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data.setdefault("_comment", "Own XRR materials: name -> [formula, density in g/cm3]. Edit freely.")
    data[name] = [formula, round(float(density), 4)]
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def all_materials() -> dict:
    return {**PRESETS, **load_user_materials()}


# f1, f2 (electrons) at Cu Kα1 (8047.8 eV) and Cu Kα2 (8027.8 eV), Henke tables (CXRO),
# linearly interpolated: (f1 Kα1, f2 Kα1, f1 Kα2, f2 Kα2)
HENKE_CU = {
    "H": (1.0000, 0.0000, 1.0000, 0.0000),
    "He": (2.0001, 0.0000, 2.0001, 0.0000),
    "Li": (3.0012, 0.0003, 3.0012, 0.0003),
    "Be": (4.0041, 0.0015, 4.0041, 0.0015),
    "B": (5.0096, 0.0041, 5.0097, 0.0041),
    "C": (6.0192, 0.0096, 6.0193, 0.0097),
    "N": (7.0325, 0.0184, 7.0327, 0.0185),
    "O": (8.0523, 0.0337, 8.0525, 0.0339),
    "F": (9.0753, 0.0550, 9.0756, 0.0553),
    "Ne": (10.1046, 0.0850, 10.1050, 0.0855),
    "Na": (11.1378, 0.1222, 11.1383, 0.1229),
    "Mg": (12.1793, 0.1812, 12.1799, 0.1821),
    "Al": (13.2124, 0.2416, 13.2131, 0.2428),
    "Si": (14.2560, 0.3249, 14.2567, 0.3265),
    "P": (15.3033, 0.4363, 15.3041, 0.4384),
    "S": (16.3351, 0.5505, 16.3359, 0.5531),
    "Cl": (17.3682, 0.6984, 17.3688, 0.7016),
    "Ar": (18.4065, 0.9014, 18.4069, 0.9056),
    "K": (19.4158, 1.1040, 19.4158, 1.1093),
    "Ca": (20.3818, 1.3126, 20.3810, 1.3185),
    "Sc": (21.3629, 1.6058, 21.3613, 1.6129),
    "Ti": (22.2429, 1.8681, 22.2398, 1.8760),
    "V": (23.0781, 2.1935, 23.0725, 2.2028),
    "Cr": (23.8446, 2.4314, 23.8363, 2.4416),
    "Mn": (24.4610, 2.8326, 24.4465, 2.8440),
    "Fe": (24.8562, 3.2091, 24.8296, 3.2215),
    "Co": (24.6171, 3.5626, 24.5323, 3.5759),
    "Ni": (25.0057, 0.5241, 25.0606, 0.5266),
    "Cu": (27.0255, 0.6077, 27.0432, 0.6105),
    "Zn": (28.4403, 0.7036, 28.4508, 0.7068),
    "Ga": (29.7128, 0.8020, 29.7203, 0.8057),
    "Ge": (30.9012, 0.9196, 30.9074, 0.9238),
    "As": (32.0542, 1.0462, 32.0595, 1.0509),
    "Se": (33.2063, 1.1812, 33.2112, 1.1865),
    "Br": (34.3245, 1.3282, 34.3290, 1.3341),
    "Kr": (35.4648, 1.4273, 35.4690, 1.4337),
    "Rb": (36.5631, 1.5996, 36.5671, 1.6068),
    "Sr": (37.6413, 1.8453, 37.6451, 1.8534),
    "Y": (38.7333, 2.1090, 38.7357, 2.1178),
    "Zr": (39.8199, 2.2797, 39.8234, 2.2895),
    "Nb": (40.9165, 2.4907, 40.9199, 2.5017),
    "Mo": (41.9750, 2.7451, 41.9781, 2.7568),
    "Tc": (43.0202, 2.9909, 43.0229, 3.0040),
    "Ru": (44.0731, 3.2635, 44.0753, 3.2774),
    "Rh": (45.1199, 3.6389, 45.1217, 3.6548),
    "Pd": (46.1741, 3.9849, 46.1751, 4.0024),
    "Ag": (47.1755, 4.2652, 47.1759, 4.2838),
    "Cd": (48.1573, 4.7284, 48.1567, 4.7489),
    "In": (49.1373, 4.9571, 49.1358, 4.9784),
    "Sn": (50.0877, 5.5199, 50.0843, 5.5435),
    "Sb": (50.9847, 5.6649, 50.9805, 5.6890),
    "Te": (51.9419, 6.7630, 51.9344, 6.7915),
    "I": (52.8108, 6.9348, 52.8020, 6.9641),
    "Xe": (53.6432, 7.7185, 53.6311, 7.7508),
    "Cs": (54.3305, 8.2406, 54.3144, 8.2743),
    "Ba": (55.0346, 9.0268, 55.0135, 9.0632),
    "La": (55.6823, 9.7694, 55.6575, 9.8081),
    "Ce": (56.1800, 10.0820, 56.1478, 10.1212),
    "Pr": (56.5213, 10.5650, 56.4808, 10.6052),
    "Nd": (56.8171, 11.3486, 56.7640, 11.3916),
    "Pm": (57.0870, 11.9383, 57.0157, 11.9870),
    "Sm": (56.4784, 13.1602, 56.3586, 13.2081),
    "Eu": (54.0690, 11.5880, 54.2684, 11.6435),
    "Gd": (54.6288, 13.2458, 54.4121, 13.3090),
    "Tb": (55.8344, 9.2041, 55.8237, 9.2390),
    "Dy": (56.2282, 9.9250, 56.0176, 9.9715),
    "Ho": (51.2268, 4.0084, 51.9008, 4.0244),
    "Er": (58.4628, 4.0963, 58.5869, 4.1126),
    "Tm": (60.8514, 4.4359, 60.9198, 4.4541),
    "Yb": (62.6869, 4.7174, 62.7341, 4.7363),
    "Lu": (64.2330, 5.0271, 64.2691, 5.0472),
    "Hf": (65.8621, 5.2787, 65.8906, 5.3003),
    "Ta": (67.5106, 5.4761, 67.5341, 5.4977),
    "W": (68.9764, 5.7697, 68.9968, 5.7923),
    "Re": (70.2581, 6.0830, 70.2751, 6.1073),
    "Os": (71.3608, 6.4291, 71.3759, 6.4548),
    "Ir": (72.5993, 6.8073, 72.6130, 6.8346),
    "Pt": (73.8095, 7.2403, 73.8215, 7.2688),
    "Au": (74.9856, 7.7185, 74.9963, 7.7503),
    "Hg": (76.1046, 8.0637, 76.1143, 8.0959),
    "Tl": (77.1956, 8.4463, 77.2040, 8.4800),
    "Pb": (78.2724, 8.9353, 78.2792, 8.9704),
    "Bi": (79.3156, 9.2999, 79.3214, 9.3367),
}
CU_KA1, CU_KA2 = 1.5405980, 1.5444260

# a few common materials: (formula, density g/cm³)
PRESETS = {      # densities: X-ray density from the lattice parameters in materials/data
    "SrTiO3": ("SrTiO3", 5.117), "LaAlO3": ("LaAlO3", 6.524), "LSAT": ("La0.3Sr0.7Al0.65Ta0.35O3", 6.653),
    "MgO": ("MgO", 3.583), "NdGaO3": ("NdGaO3", 7.565), "DyScO3": ("DyScO3", 6.922), "GdScO3": ("GdScO3", 6.640),
    "SrLaAlO4": ("SrLaAlO4", 5.914),
    "SrIrO3": ("SrIrO3", 8.773), "SrRuO3": ("SrRuO3", 6.475), "CaIrO3": ("CaIrO3", 8.118),
    "NdNiO3": ("NdNiO3", 7.552), "La2CuO4": ("La2CuO4", 7.079), "La1.85Sr0.15CuO4": ("La1.85Sr0.15CuO4", 6.991),
    "Al2O3": ("Al2O3", 3.99), "Si": ("Si", 2.33), "SiO2": ("SiO2", 2.20), "TiO2": ("TiO2", 4.23),
    "Pt": ("Pt", 21.45), "Au": ("Au", 19.3),
}

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)|(\()|(\))(\d*\.?\d*)")


def parse_formula(formula: str) -> dict:
    """'La0.7Sr0.3MnO3', 'Ca(OH)2' -> {element: count}."""
    stack: list[dict] = [{}]
    pos = 0
    f = formula.replace(" ", "")
    if not f:
        raise ValueError("empty formula")
    while pos < len(f):
        m = _TOKEN.match(f, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read formula '{formula}' at '{f[pos:]}'")
        el, n, op, cl, cn = m.groups()
        if el:
            if el not in ELEMENTS:
                raise ValueError(f"unknown element '{el}' in '{formula}'")
            stack[-1][el] = stack[-1].get(el, 0.0) + (float(n) if n else 1.0)
        elif op:
            stack.append({})
        else:
            if len(stack) < 2:
                raise ValueError(f"unbalanced ')' in '{formula}'")
            grp = stack.pop()
            k = float(cn) if cn else 1.0
            for e, c in grp.items():
                stack[-1][e] = stack[-1].get(e, 0.0) + c * k
        pos = m.end()
    if len(stack) != 1:
        raise ValueError(f"unbalanced '(' in '{formula}'")
    return stack[0]


@lru_cache(maxsize=256)
def _f_per_mass(formula: str, wavelength: float):
    """(Σ n f per formula unit, molar mass): the formula part of the SLD, cached for fitting."""
    comp = parse_formula(formula)
    mass = sum(ELEMENTS[e][1] * n for e, n in comp.items())
    if abs(wavelength - CU_KA1) < 2e-3 or abs(wavelength - CU_KA2) < 2e-3:
        k = 0 if abs(wavelength - CU_KA1) <= abs(wavelength - CU_KA2) else 2
        f = sum(n * (HENKE_CU[e][k] - 1j * HENKE_CU[e][k + 1]) for e, n in comp.items())
    else:
        f = complex(sum(n * ELEMENTS[e][0] for e, n in comp.items()))
    return f, mass


def sld_complex(formula: str, density: float, wavelength: float = CU_KA1) -> complex:
    f, mass = _f_per_mass(formula.strip(), round(float(wavelength), 6))
    return R_E * density / mass * N_A * 1e-24 * f


def sld(formula: str, density: float, wavelength: float = CU_KA1) -> float:
    """Real part of the X-ray SLD in Å⁻²."""
    return float(np.real(sld_complex(formula, density, wavelength)))


def q_of(two_theta, wavelength):
    return 4 * np.pi / wavelength * np.sin(np.radians(np.asarray(two_theta, float) / 2))


def critical_angle(sld_value, wavelength):
    """2θ_c in degrees for a real SLD (Å⁻²)."""
    qc = 4 * np.sqrt(np.pi * sld_value)
    return 2 * np.degrees(np.arcsin(min(qc * wavelength / (4 * np.pi), 1.0)))


def parratt(q, slds, d, sigma):
    """|r|² for q (Å⁻¹). ``slds`` (complex, Å⁻², Im < 0 = absorption): ambient, films top→bottom, substrate;
    ``d``: thicknesses of the films (Å); ``sigma``: roughness of each interface from the top
    (len = number of layers − 1)."""
    q = np.asarray(q, float)
    s = np.asarray(slds, complex)
    kz0 = q / 2
    kz = np.sqrt(kz0[None, :] ** 2 - 4 * np.pi * (s[:, None] - s[0]) + 0j)
    kz = np.where(kz.imag < 0, -kz, kz)
    n = len(s)
    X = np.zeros_like(q, dtype=complex)
    for j in range(n - 2, -1, -1):
        r = (kz[j] - kz[j + 1]) / (kz[j] + kz[j + 1]) * np.exp(-2 * kz[j] * kz[j + 1] * sigma[j] ** 2)
        if j + 1 < n - 1:
            ph = np.exp(2j * kz[j + 1] * d[j])
            X = (r + X * ph) / (1 + r * X * ph)
        else:
            X = r
    return np.abs(X) ** 2


def parratt_batch(q, slds, d, sigma):
    """|r|² for many parameter sets at once (fast global fits).
    q (M, P); slds (M, L) complex incl. ambient; d (M, L − 2); sigma (M, L − 1)."""
    kz0 = q / 2
    s = slds - slds[:, :1]
    kz = np.sqrt(kz0[:, None, :] ** 2 - 4 * np.pi * s[:, :, None] + 0j)     # (M, L, P)
    kz = np.where(kz.imag < 0, -kz, kz)
    L = slds.shape[1]
    X = None
    for j in range(L - 2, -1, -1):
        r = (kz[:, j] - kz[:, j + 1]) / (kz[:, j] + kz[:, j + 1]) * \
            np.exp(-2 * kz[:, j] * kz[:, j + 1] * sigma[:, j, None] ** 2)
        if X is None:
            X = r
        else:
            ph = np.exp(2j * kz[:, j + 1] * d[:, j, None])
            X = (r + X * ph) / (1 + r * X * ph)
    return np.abs(X) ** 2


def footprint(two_theta, sample_mm, beam_mm):
    """Fraction of a rectangular beam of height ``beam_mm`` that hits a sample of length ``sample_mm``."""
    if not sample_mm or not beam_mm:
        return np.ones_like(np.asarray(two_theta, float))
    th = np.radians(np.asarray(two_theta, float) / 2)
    return np.clip(sample_mm * np.sin(th) / beam_mm, 0, 1)


# ------------------------------------------------------------------ instrument (from .xrdml)
def read_setup(path) -> dict:
    """Beam path of a PANalytical .xrdml: mirror (hybrid or not), divergence slit, receiving
    slit / detector channels, goniometer radius. Missing entries are left out."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    for el in root.iter():
        el.tag = el.tag.split("}", 1)[-1]
    out = {}

    def num(el, tag):
        x = el.find(tag) if el is not None else None
        try:
            return float(x.text)
        except (AttributeError, TypeError, ValueError):
            return None

    inc = root.find(".//incidentBeamPath")
    dif = root.find(".//diffractedBeamPath")
    if inc is not None:
        out["radius_mm"] = num(inc, "radius")
        m = inc.find("xRayMirror")
        if m is not None:
            out["mirror"] = m.get("name", "mirror")
            out["hybrid"] = m.get("hybrid", "false").lower() == "true"
        for tag in ("monochromator", "hybridMonochromator"):
            if inc.find(tag) is not None:
                out["hybrid"] = True
        ds = inc.find("divergenceSlit")
        if ds is not None:
            out["slit"] = ds.get("name", "")
            out["slit_height_mm"] = num(ds, "height")
            out["slit_distance_mm"] = num(ds, "distanceToSample")
    if dif is not None:
        out.setdefault("radius_mm", num(dif, "radius"))
        det = dif.find("detector")
        if det is not None:
            out["detector"] = det.get("name", "")
            ch, pitch = num(det, "activeChannelsEquatorial"), num(det, "pitchEquatorial")
            if ch and pitch:
                out["receiving_mm"] = ch * pitch
        rs = dif.find("receivingSlit")
        if rs is not None and num(rs, "height"):
            out["receiving_mm"] = num(rs, "height")
    return {k: v for k, v in out.items() if v is not None}


# Parallel-beam W/Si mirror: residual divergence of the beam (deg). Not in the file; a
# typical value for parabolic graded multilayer mirrors – fit 'resolution' if it matters.
MIRROR_DIVERGENCE = 0.03


def setup_defaults(setup: dict) -> dict:
    """Beam height (mm), 2θ resolution FWHM (deg) and whether Kα2 is in the beam."""
    out = {"ka2": not setup.get("hybrid", False)}
    if setup.get("slit_height_mm"):
        out["beam_mm"] = setup["slit_height_mm"] + (setup.get("slit_distance_mm") or 0) * np.radians(
            MIRROR_DIVERGENCE if "mirror" in setup else 0.0)
    acc = 0.0
    if setup.get("receiving_mm") and setup.get("radius_mm"):
        acc = np.degrees(setup["receiving_mm"] / setup["radius_mm"])
    div = MIRROR_DIVERGENCE if "mirror" in setup else 0.0
    if acc or div:
        out["res"] = float(np.hypot(acc, div))
    return out


# ------------------------------------------------------------------ model
THICKNESS_NODES = 21          # Gauss–Hermite points of the thickness distribution
PARAMS = ("rho", "d", "sigma")
PARAM_WORD = {"rho": "density", "d": "thickness", "sigma": "roughness"}
PARAM_INFO = {"rho": ("ρ", "g/cm³"), "d": ("d", "Å"), "sigma": ("σ", "Å")}
GLOBAL = ("I0", "bkg", "offset", "res")
SIGMA_D = "sigma_d"          # optional, only when Model.use_sigma_d is set
GLOBAL_INFO = {SIGMA_D: ("σ_d (thickness spread)", "Å"), "I0": ("I₀ (scale)", "counts"), "bkg": ("background", "counts"), "offset": ("2θ offset", "°"),
               "res": ("resolution 2θ FWHM", "°")}


@dataclass
class Layer:
    name: str
    formula: str
    rho: float
    d: float = 0.0           # Å (ignored for the substrate)
    sigma: float = 3.0       # roughness of the top interface of this layer (Å)

    @property
    def sld(self):
        return sld(self.formula, self.rho)

    def sld_c(self, wavelength):
        return sld_complex(self.formula, self.rho, wavelength)


@dataclass
class Model:
    layers: list            # films from the top, then the substrate (last)
    I0: float = 1e6
    bkg: float = 1.0
    offset: float = 0.0
    res: float = 0.01
    wavelength: float = CU_KA1
    wavelength2: float | None = CU_KA2     # None: Kα1 only (hybrid monochromator)
    ka2_ratio: float = 0.5
    sample_mm: float = 0.0
    beam_mm: float = 0.0
    use_sigma_d: bool = False     # incoherent average over a Gaussian thickness distribution
    sigma_d: float = 0.0          # std of the total film thickness (Å)

    def names(self):
        """Parameter names 'layer.param' and global names."""
        out = list(GLOBAL) + ([SIGMA_D] if self.use_sigma_d else [])
        for i, L in enumerate(self.layers):
            sub = i == len(self.layers) - 1
            out += [f"{L.name}.{p}" for p in PARAMS if not (sub and p == "d")]
        return out

    def get(self, name):
        if "." not in name:
            return getattr(self, name)
        ln, p = name.rsplit(".", 1)
        return getattr(self._layer(ln), p)

    def set(self, name, value):
        if "." not in name:
            setattr(self, name, float(value))
        else:
            ln, p = name.rsplit(".", 1)
            setattr(self._layer(ln), p, float(value))

    def _layer(self, name):
        for L in self.layers:
            if L.name == name:
                return L
        raise KeyError(name)

    def thickness_nodes(self, n=THICKNESS_NODES):
        """[(scale of all film thicknesses, weight)]: Gauss–Hermite points of the thickness
        distribution; a single node (1, 1) when the fluctuation is off."""
        D = sum(L.d for L in self.layers[:-1])
        if not self.use_sigma_d or self.sigma_d <= 0 or D <= 0:
            return [(1.0, 1.0)]
        g, w = np.polynomial.hermite.hermgauss(n)
        eps = self.sigma_d / D
        return [(max(1.0 + gi * np.sqrt(2) * eps, 0.0), wi / np.sqrt(np.pi)) for gi, wi in zip(g, w)]

    def reflectivity(self, q, wavelength=None, dscale=1.0):
        wl = wavelength or self.wavelength
        slds = [0.0] + [L.sld_c(wl) for L in self.layers]
        d = [L.d * dscale for L in self.layers[:-1]]
        sig = [L.sigma for L in self.layers]
        return parratt(q, slds, d, sig)

    def lines(self):
        """(wavelength, weight) of the lines in the beam."""
        if self.wavelength2 and self.ka2_ratio > 0:
            w = 1 / (1 + self.ka2_ratio)
            return [(self.wavelength, w), (self.wavelength2, self.ka2_ratio * w)]
        return [(self.wavelength, 1.0)]

    def intensity(self, two_theta):
        tt = np.asarray(two_theta, float) - self.offset
        if self.res > 0:
            # Gaussian resolution in 2θ: 5-point Gauss–Hermite quadrature (exact up to 9th order)
            s = self.res / 2.3548
            pts = [(gi * s * np.sqrt(2), wi / np.sqrt(np.pi)) for gi, wi in zip(*np.polynomial.hermite.hermgauss(5))]
        else:
            pts = [(0.0, 1.0)]
        # one Parratt call per line on all resolution points at once (stacked q)
        R = 0.0
        n = tt.size
        nodes = self.thickness_nodes()
        for wl, wl_w in self.lines():
            q = np.concatenate([q_of(np.abs(tt + dg), wl) for dg, _wi in pts])
            for sc, sw in nodes:
                r = self.reflectivity(q, wl, sc).reshape(len(pts), n)
                R = R + wl_w * sw * np.tensordot([wi for _dg, wi in pts], r, axes=1)
        return self.I0 * footprint(tt, self.sample_mm, self.beam_mm) * R + self.bkg

    def intensity_batch(self, two_theta, names, P):
        """Intensities (M, N) for M parameter sets: row m of ``P`` holds the values of ``names``
        (linear, not log), everything else from this model."""
        tt0 = np.asarray(two_theta, float)
        P = np.atleast_2d(P)
        M = P.shape[0]
        col = {n: i for i, n in enumerate(names)}

        def val(name):
            return P[:, col[name]] if name in col else np.full(M, float(self.get(name)))

        nl = len(self.layers)
        rho = np.stack([val(f"{L.name}.rho") for L in self.layers], 1)                       # (M, nl)
        sig = np.stack([val(f"{L.name}.sigma") for L in self.layers], 1)
        d = (np.stack([val(f"{L.name}.d") for L in self.layers[:-1]], 1) if nl > 1 else np.zeros((M, 0)))
        off, res = val("offset"), val("res")
        tt = tt0[None, :] - off[:, None]                                                    # (M, N)
        g, w = np.polynomial.hermite.hermgauss(5)
        g, w = g * np.sqrt(2), w / np.sqrt(np.pi)
        sres = res / 2.3548
        R = np.zeros_like(tt)
        if self.use_sigma_d and nl > 1:
            gt, wt = np.polynomial.hermite.hermgauss(THICKNESS_NODES)
            Dtot = np.maximum(d.sum(1), 1e-9)
            eps = np.maximum(val(SIGMA_D), 0.0) / Dtot                                      # (M,)
            tscale = [(np.maximum(1.0 + gi * np.sqrt(2) * eps, 0.0), wi / np.sqrt(np.pi)) for gi, wi in zip(gt, wt)]
        else:
            tscale = [(np.ones(M), 1.0)]
        for wl, wl_w in self.lines():
            unit = np.array([sld_complex(L.formula, 1.0, wl) for L in self.layers])          # SLD per g/cm³
            slds = np.concatenate([np.zeros((M, 1), complex), rho * unit[None, :]], 1)
            q = np.concatenate([q_of(np.abs(tt + gi * sres[:, None]), wl) for gi in g], 1)  # (M, 5N)
            for sc, sw in tscale:
                r = parratt_batch(q, slds, d * sc[:, None], sig).reshape(M, len(g), -1)
                R += wl_w * sw * np.einsum("k,mkn->mn", w, r)
        fp = footprint(tt, self.sample_mm, self.beam_mm)
        return val("I0")[:, None] * fp * R + val("bkg")[:, None]

    def profile(self, n=600):
        """(depth z in Å from the surface, real SLD in 1e-6 Å⁻²) with error-function interfaces."""
        from scipy.special import erf
        slds = [0.0] + [L.sld for L in self.layers]
        z_if = np.cumsum([0.0] + [L.d for L in self.layers[:-1]])     # interface depths
        sig = [max(L.sigma, 1e-3) for L in self.layers]
        top, bottom = -max(30.0, 4 * sig[0]), z_if[-1] + max(30.0, 4 * sig[-1])
        z = np.linspace(top, bottom, n)
        y = np.full_like(z, slds[0])
        for j, zj in enumerate(z_if):
            y += (slds[j + 1] - slds[j]) * 0.5 * (1 + erf((z - zj) / (np.sqrt(2) * sig[j])))
        return z, y * 1e6


# ------------------------------------------------------------------ fitting
@dataclass
class FitResult:
    names: list
    values: np.ndarray
    errors: np.ndarray
    chi2: float              # mean squared residual of log10(I)
    n: int
    method: str
    log: list = field(default_factory=list)
    at_bound: list = field(default_factory=list)      # parameters that ended at their min or max


def default_bounds(name, value):
    p = name.rsplit(".", 1)[-1]
    if p == "rho":
        return 0.5 * value, 1.5 * value
    if p == "d":
        return 0.5 * value, 1.5 * value + 5
    if p == "sigma":
        return 0.0, max(3 * value, 20.0)
    if p == SIGMA_D:
        return 0.0, max(3 * value, 30.0)
    if p == "I0":
        return value / 10, value * 10
    if p == "bkg":
        return max(value / 100, 1e-6), max(value * 100, 1e-3)
    if p == "offset":
        return value - 0.05, value + 0.05
    if p == "res":
        return 0.0, max(0.1, 3 * value)
    return -np.inf, np.inf


def _log_param(name):
    return name.rsplit(".", 1)[-1] in ("I0", "bkg")


WEIGHTS = {
    "equal": "Equal on log scale",
    "counts": "Counting statistics (√N)",
    "low": "Emphasise a 2θ range",
}


def weights(two_theta, intensity, mode="equal", edge=1.5, factor=5.0, width=0.05, start=0.0):
    """Relative weight of every point in the log₁₀ residual (mean 1 over the given points).

    equal  – every point counts the same on the log scale (default, like genX 'log').
    counts – Poisson: σ(log₁₀ I) = 1/(ln10 √N), weight ∝ √N; physically correct for raw
             counts, strongly favours the critical edge and the first fringes.
    low    – ``factor`` × weight for ``start`` ≤ 2θ ≤ ``edge`` (smooth steps of ``width`` degrees)."""
    tt = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    if mode == "counts":
        w = np.sqrt(np.clip(y, 1.0, None))
    elif mode == "low":
        wd = max(width, 1e-3)
        inside = 1 / (1 + np.exp(np.clip((tt - edge) / wd, -50, 50)))
        if start > 0:
            inside = inside / (1 + np.exp(np.clip((start - tt) / wd, -50, 50)))
        w = 1 + (factor - 1) * inside
    else:
        w = np.ones_like(tt)
    return w / np.mean(w) if w.size else w


def fit(model: Model, two_theta, intensity, free: dict, lo=None, hi=None, method="local", seed=1,
        maxiter=200, callback=None, weight="equal", edge=1.5, factor=5.0, start=0.0) -> FitResult:
    """Fit the free parameters ``free`` = {name: (min, max)} to log10(intensity) in the given
    points (already restricted to the fit range). ``method``: 'local' (trust-region least
    squares from the current values) or 'global' (differential evolution inside the bounds,
    then local polishing). The model is updated in place."""
    tt = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    ok = np.isfinite(tt) & np.isfinite(y) & (y > 0)
    if lo is not None:
        ok &= tt >= lo
    if hi is not None:
        ok &= tt <= hi
    tt, ly = tt[ok], np.log10(y[ok])
    w = weights(tt, y[ok], weight, edge, factor, start=start)
    if tt.size < 5:
        raise ValueError("Too few points in the fit range.")
    names = list(free)
    if not names:
        raise ValueError("No free parameter: tick 'fit' for at least one parameter.")
    tr = [_log_param(n) for n in names]
    blo = np.array([np.log10(max(free[n][0], 1e-12)) if t else free[n][0] for n, t in zip(names, tr)])
    bhi = np.array([np.log10(max(free[n][1], 1e-12)) if t else free[n][1] for n, t in zip(names, tr)])
    if np.any(bhi <= blo):
        bad = [n for n, a, b in zip(names, blo, bhi) if b <= a]
        raise ValueError(f"min must be below max: {', '.join(bad)}")

    def apply(p):
        for n, t, v in zip(names, tr, p):
            model.set(n, 10 ** v if t else v)

    def resid(p):
        apply(p)
        m = model.intensity(tt)
        return (np.log10(np.clip(m, 1e-30, None)) - ly) * w

    x0 = np.array([np.log10(max(model.get(n), 1e-12)) if t else model.get(n) for n, t in zip(names, tr)])
    x0 = np.clip(x0, blo + 1e-12 * (bhi - blo), bhi - 1e-12 * (bhi - blo))
    log = []
    if method == "global":
        import time
        evals = [0]
        t0 = time.perf_counter()

        def cost(P):            # vectorised: P is (n_params, S) – a whole generation in one call
            P = np.asarray(P).T
            lin = np.where(np.array(tr)[None, :], 10.0 ** P, P)
            chunks = np.array_split(lin, min(n_threads, len(lin)))
            m_ = np.concatenate(list(pool.map(lambda c: model.intensity_batch(tt, names, c), chunks)))
            evals[0] += P.shape[0]
            r_ = (np.log10(np.clip(m_, 1e-30, None)) - ly[None, :]) * w[None, :]
            return np.mean(r_ ** 2, axis=1)

        def cb(*a, **k):
            if callback is not None:
                callback(*a, speed=evals[0] / max(time.perf_counter() - t0, 1e-9), **k)

        import os
        from concurrent.futures import ThreadPoolExecutor
        n_threads = max(1, min(16, os.cpu_count() or 2))
        with ThreadPoolExecutor(n_threads) as pool:      # numpy releases the GIL on the large arrays
            de = differential_evolution(cost, list(zip(blo, bhi)), seed=seed, maxiter=maxiter, popsize=15,
                                        tol=1e-7, polish=False, x0=x0, updating="deferred", vectorized=True,
                                        callback=cb)
        dt = time.perf_counter() - t0
        log.append(f"differential evolution: {de.nit} generations, {evals[0]} evaluations in {dt:.1f} s "
                   f"({evals[0] / max(dt, 1e-9):.0f} evaluations/s, {n_threads} threads), χ² = {de.fun:.4g}")
        x0 = np.clip(de.x, blo, bhi)
    r = least_squares(resid, x0, bounds=(blo, bhi), x_scale="jac", max_nfev=3000)
    apply(r.x)
    dof = max(r.fun.size - r.x.size, 1)
    s2 = float(np.sum(r.fun ** 2)) / dof
    try:
        cov = inv_normal(r.jac) * s2
        e = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        e = np.full(r.x.size, np.nan)
    vals = np.array([10 ** v if t else v for v, t in zip(r.x, tr)])
    errs = np.array([vv * np.log(10) * ee if t else ee for vv, ee, t in zip(vals, e, tr)])
    at_bound = [n for n, v, a, b in zip(names, r.x, blo, bhi) if min(v - a, b - v) < 1e-6 * (b - a)]
    if at_bound:
        log.append("at a bound (widen min/max): " + ", ".join(at_bound))
    if weight != "equal":
        log.append(f"weighting: {WEIGHTS.get(weight, weight)}"
                   + (f" (× {factor:g} for 2θ = {start:g} … {edge:g}°)" if weight == "low" else "")
                   + "; χ² is the weighted value")
    return FitResult(names, vals, errs, float(np.mean(r.fun ** 2)), int(r.fun.size), method, log, at_bound)


TOTAL_D = "total d"          # sum of the film thicknesses in the result of robust_errors


def robust_errors(model: Model, two_theta, intensity, free: dict, lo=None, hi=None, weight="equal", edge=1.5,
                  factor=5.0, start=0.0, n_fits=200, seed=1, max_seconds=90.0):
    """Errors of the free parameters (and of the total film thickness, :data:`TOTAL_D`) from repeated
    fits (:mod:`evalprog.core.boot`). ``model`` is the fitted model, the other arguments are those of
    :func:`fit`. The noise model is that of log₁₀ I and follows its size along 2θ. The fits
    start at the best fit: another fringe order is not found."""
    from . import boot as bt
    import os
    model = copy.deepcopy(model)
    tt, y = np.asarray(two_theta, float), np.asarray(intensity, float)
    ok = np.isfinite(tt) & np.isfinite(y) & (y > 0)
    if lo is not None:
        ok &= tt >= lo
    if hi is not None:
        ok &= tt <= hi
    tt, ly = tt[ok], np.log10(y[ok])
    w = weights(tt, y[ok], weight, edge, factor, start=start)
    names = list(free)
    tr = np.array([_log_param(n) for n in names])
    blo, bhi = (np.array([np.log10(max(free[n][i], 1e-12)) if t else free[n][i] for n, t in zip(names, tr)])
                for i in (0, 1))
    span = bhi - blo
    x0 = np.array([np.log10(max(model.get(n), 1e-12)) if t else model.get(n) for n, t in zip(names, tr)])
    x0 = np.clip(x0, blo + 1e-9 * span, bhi - 1e-9 * span)

    def curves(X):
        lin = X.copy()
        lin[:, tr] = 10.0 ** lin[:, tr]
        return np.log10(np.clip(model.intensity_batch(tt, names, lin), 1e-30, None))

    def jac(x):
        h = np.where(x + 1e-6 * span <= bhi, 1.0, -1.0) * 1e-6 * span
        c = curves(np.vstack([x[None, :], x[None, :] + np.diag(h)]))
        return ((c[1:] - c[0]) / h[:, None]).T * w[:, None]

    films = [L.name for L in model.layers[:-1]]
    col = {n: i for i, n in enumerate(names)}

    def total(v):
        return sum(v[col[f"{f}.d"]] if f"{f}.d" in col else model.get(f"{f}.d") for f in films)

    def values(x):
        v = np.where(tr, 10.0 ** np.where(tr, x, 0.0), x)
        return np.r_[v, [total(v)] if films else []]

    def refit(data, _rng):
        r = least_squares(lambda x: (curves(x[None, :])[0] - data[0]) * w, x0, jac=jac, bounds=(blo, bhi),
                          x_scale="jac", max_nfev=100)
        return values(r.x), [n for n, v, a, b in zip(names, r.x, blo, bhi) if min(v - a, b - v) < 1e-6 * (b - a)]

    best = curves(x0[None, :])[0]
    threads = max(1, min(8, (os.cpu_count() or 2) // 2))        # numpy releases the GIL on the large arrays
    return bt.run(names + ([TOTAL_D] if films else []), values(x0), [(best, ly - best, np.ones(len(tt), bool))],
                  len(names), refit, n_fits, seed, max_seconds, threads)


# ------------------------------------------------------------------ Kiessig fringes
def kiessig_thickness(two_theta, intensity, wavelength, lo=None, hi=None, qc=0.0, dmax=None):
    """Total film thickness from the Kiessig fringes by Fourier transform.

    The log intensity·q⁴ minus a smooth trend is put on a uniform grid of
    k = sqrt(q² − q_c²) (refraction-corrected) and Fourier transformed; the strongest
    component gives the thickness D. Returns (D in Å, half width of the peak in Å, (D, power) spectrum)."""
    tt = np.asarray(two_theta, float)
    y = np.asarray(intensity, float)
    ok = np.isfinite(y) & (y > 0)
    if lo is not None:
        ok &= tt >= lo
    if hi is not None:
        ok &= tt <= hi
    tt, y = tt[ok], y[ok]
    q = q_of(tt, wavelength)
    keep = q > qc * 1.02
    q, y = q[keep], y[keep]
    if q.size < 20:
        raise ValueError("Too few points above the critical angle.")
    k = np.sqrt(q ** 2 - qc ** 2)
    o = np.argsort(k)
    k, ly = k[o], np.log10(y[o] * q[o] ** 4)
    n = max(256, k.size)
    kg = np.linspace(k[0], k[-1], n)
    yg = np.interp(kg, k, ly)
    yg = yg - np.polyval(np.polyfit(kg, yg, 3), kg)            # slow trend
    yg *= np.hanning(n)
    pad = 16 * n
    spec = np.abs(np.fft.rfft(yg, pad)) ** 2
    dk = kg[1] - kg[0]
    D = 2 * np.pi * np.fft.rfftfreq(pad, dk)
    span = kg[-1] - kg[0]
    use = (D > max(4 * np.pi / span, 10.0)) & (D < (dmax or np.pi / dk))
    if not use.any():
        raise ValueError("Range too short for a thickness estimate.")
    Du, Su = D[use], spec[use]
    i = int(np.argmax(Su))
    half = Su[i] / 2
    l = i
    while l > 0 and Su[l] > half:
        l -= 1
    r = i
    while r < Su.size - 1 and Su[r] > half:
        r += 1
    return float(Du[i]), float((Du[r] - Du[l]) / 2), (Du, Su)
