"""Unit conversion for magnetometry (CGS-emu <-> SI).

* moment:  1 emu = 1e-3 A·m²
* field:   H [Oe] -> µ0H [T] = H · 1e-4 ;  H [A/m] = H [Oe] · 1000 / (4π)
* magnetisation per volume:  1 emu/cm³ = 1e3 A/m ;  µ0M [T] = 4π·1e-7 · M [A/m]
* per mass:  1 emu/g = 1 A·m²/kg
* Bohr magneton:  1 µB = 9.2740100783e-24 A·m² = 9.2740100783e-21 emu
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EMU_TO_AM2 = 1e-3
OE_TO_T = 1e-4
OE_TO_AM = 1e3 / (4 * np.pi)
MU0 = 4e-7 * np.pi
MU_B_AM2 = 9.2740100783e-24
N_A = 6.02214076e23

# x (field) units: label -> factor applied to H in Oe
FIELD_UNITS = {
    "H (Oe)": 1.0,
    "H (kOe)": 1e-3,
    "µ0H (T)": OE_TO_T,
    "µ0H (mT)": OE_TO_T * 1e3,
    "H (kA/m)": OE_TO_AM * 1e-3,
}

# y (moment / magnetisation) quantities: label -> (needs, unit text)
#   needs: None, 'volume', 'mass' or 'fu'
MOMENT_QUANTITIES = {
    "m (emu)": (None, "emu"),
    "m (A·m²)": (None, "A m^2"),
    "M (emu/cm³)": ("volume", "emu/cm^3"),
    "M (kA/m)": ("volume", "kA/m"),
    "M (A/m)": ("volume", "A/m"),
    "µ0M (T)": ("volume", "T"),
    "M (emu/g)": ("mass", "emu/g"),
    "M (A·m²/kg)": ("mass", "A m^2/kg"),
    "M (µB/f.u.)": ("fu", "muB/f.u."),
}


@dataclass
class SampleGeometry:
    """Sample size for normalisation. Thin film: thickness × area; bulk: volume or mass.

    ``volume_cm3`` overrides thickness × area when > 0. ``formula_units`` (number of
    formula units in the sample) is needed for µB/f.u.; see :func:`formula_units`.
    """

    thickness_nm: float = 0.0
    area_mm2: float = 0.0
    volume_cm3: float = 0.0
    mass_mg: float = 0.0
    formula_units: float = 0.0

    def volume_m3(self) -> float:
        if self.volume_cm3 > 0:
            return self.volume_cm3 * 1e-6
        return self.thickness_nm * 1e-9 * self.area_mm2 * 1e-6

    def volume_cm3_eff(self) -> float:
        return self.volume_m3() * 1e6

    def mass_kg(self) -> float:
        return self.mass_mg * 1e-6


def field_convert(h_oe, unit: str):
    return np.asarray(h_oe, float) * FIELD_UNITS[unit]


def emu_to_am2(m_emu):
    return np.asarray(m_emu, float) * EMU_TO_AM2


def am2_to_emu(m_am2):
    return np.asarray(m_am2, float) / EMU_TO_AM2


def oe_to_tesla(h_oe):
    return np.asarray(h_oe, float) * OE_TO_T


def tesla_to_oe(b_t):
    return np.asarray(b_t, float) / OE_TO_T


def formula_units(mass_mg: float = 0.0, molar_mass_g_mol: float = 0.0, volume_cm3: float = 0.0,
                  cell_volume_A3: float = 0.0, fu_per_cell: float = 1.0) -> float:
    """Number of formula units, from mass and molar mass (bulk) or from volume and unit-cell
    volume (film). Returns 0 if neither is given."""
    if mass_mg > 0 and molar_mass_g_mol > 0:
        return mass_mg * 1e-3 / molar_mass_g_mol * N_A
    if volume_cm3 > 0 and cell_volume_A3 > 0:
        return volume_cm3 * 1e24 / cell_volume_A3 * fu_per_cell
    return 0.0


def moment_convert(m_emu, quantity: str, geom: SampleGeometry | None = None):
    """Moment in emu -> selected quantity (see :data:`MOMENT_QUANTITIES`).

    Raises ``ValueError`` if the needed sample size is missing."""
    m = np.asarray(m_emu, float)
    needs, _ = MOMENT_QUANTITIES[quantity]
    g = geom or SampleGeometry()
    m_si = m * EMU_TO_AM2                       # A m^2
    if quantity == "m (emu)":
        return m
    if quantity == "m (A·m²)":
        return m_si
    if needs == "volume":
        v = g.volume_m3()
        if v <= 0:
            raise ValueError("Enter film thickness and area (or a volume) for magnetisation per volume.")
        M = m_si / v                            # A/m
        return {"M (emu/cm³)": M * 1e-3, "M (kA/m)": M * 1e-3, "M (A/m)": M,
                "µ0M (T)": MU0 * M}[quantity]
    if needs == "mass":
        kg = g.mass_kg()
        if kg <= 0:
            raise ValueError("Enter the sample mass for magnetisation per mass.")
        return m_si / kg                        # A m^2/kg == emu/g
    if needs == "fu":
        if g.formula_units <= 0:
            raise ValueError("Number of formula units unknown (molar mass or unit cell needed).")
        return m_si / MU_B_AM2 / g.formula_units
    raise KeyError(quantity)


def quantity_unit(quantity: str) -> str:
    return MOMENT_QUANTITIES[quantity][1]
