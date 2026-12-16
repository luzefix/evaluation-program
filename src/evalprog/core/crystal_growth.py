"""Crystal growth: data model, furnace registry and temperature program (no GUI, no network).

A growth (:class:`Growth`) is one furnace run: furnace type, starting materials with masses, crucible,
atmosphere, temperature program (ramp / dwell segments) and the furnace-specific parameters.
Furnaces are *data*: to add a furnace, append a :class:`Furnace` to :data:`FURNACES` (fields are shown in
the tab automatically, nothing else has to change).

Temperatures are in °C (what growers set at the controller); the lab book also gets K for T_max.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

ROOM_T = 25.0          # °C, start of every program
GASES = ["Luft", "Ar", "N2", "O2", "Ar/H2 95/5", "N2/H2 95/5", "Vakuum", "Sonstiges"]
CRUCIBLE_MATERIALS = ["Al2O3", "Pt", "Au", "Ag", "Nb", "Ta", "Mo", "W", "Quarz (SiO2)", "Graphit", "BN", "MgO",
                      "ZrO2", "Ni", "Fe", "Sonstiges"]
ROLES = ["Edukt", "Flux", "Dotierung", "Keim", "Sonstiges"]
OUTCOMES = ["", "Einkristall(e)", "Polykristall", "Pulver / Schmelze", "nichts / Fehlschlag"]


# ---------------------------------------------------------------- furnaces
@dataclass
class Field:
    key: str
    label: str
    kind: str = "text"          # text | float | choice | bool
    unit: str = ""
    choices: tuple = ()
    default: object = ""
    tip: str = ""


@dataclass
class Furnace:
    key: str
    label: str
    fields: tuple = ()          # furnace-specific Field entries
    crucible: bool = True       # crucible group shown
    atmosphere: str = "gas"     # 'air' (fixed) | 'gas' (gas, pressure) | 'flow' (gas, flow, pressure)
    program: bool = True        # temperature program editor shown
    flux: bool = False          # flux ratio shown
    hint: str = ""


FURNACES: dict[str, Furnace] = {f.key: f for f in (
    Furnace("muffle", "Muffelofen", atmosphere="air", hint="Luft, Tiegel, Temperaturprogramm",
            fields=(Field("lid", "Tiegel mit Deckel", "bool", default=True),
                    Field("cooling", "Abkühlen", "choice", choices=("Programm", "Ofen aus (frei)", "Abschrecken"),
                          default="Programm"),
                    Field("position", "Position im Ofen", "text"))),
    Furnace("mirror", "Spiegelofen (Floating Zone)", crucible=False, program=False,
            hint="Kein Tiegel, Lampenleistung statt Temperaturprogramm",
            fields=(Field("lamp", "Lampenleistung", "float", "%", default=0.0),
                    Field("speed", "Ziehgeschwindigkeit", "float", "mm/h", default=10.0),
                    Field("rot_feed", "Rotation Zufuhrstab (oben)", "float", "rpm", default=15.0),
                    Field("rot_seed", "Rotation Keim (unten)", "float", "rpm", default=15.0),
                    Field("counter", "Gegenläufige Rotation", "bool", default=True),
                    Field("feed_d", "Stabdurchmesser", "float", "mm", default=6.0),
                    Field("feed_l", "Stablänge", "float", "mm", default=60.0),
                    Field("zone", "Zonenlänge", "float", "mm", default=0.0),
                    Field("seed", "Keim", "text", tip="z. B. polykristalliner Stab, orientierter Keim"),
                    Field("lamps", "Lampen", "choice", choices=("Halogen 2 × 1 kW", "Halogen 4 × 1 kW", "Xenon", "Sonstige"),
                          default="Halogen 4 × 1 kW"),
                    Field("stages", "Stufen (Leistung/Zeit)", "text",
                          tip="z. B. 60 % → 68 % in 30 min, Zone schließen"))),
    Furnace("tube", "Rohrofen (horizontal)", atmosphere="flow",
            hint="Gas, Fluss und Druck sind einstellbar",
            fields=(Field("tube_mat", "Rohr", "choice", choices=("Al2O3", "Quarz", "Sonstiges"), default="Al2O3"),
                    Field("tube_d", "Rohrdurchmesser", "float", "mm", default=0.0),
                    Field("position", "Position (Heißzone / Abstand)", "text"),
                    Field("purge", "Spülen vor Start", "float", "min", default=30.0),
                    Field("gas_change", "Gaswechsel im Programm", "text", tip="z. B. 700 °C: Ar → O2"),
                    Field("pump", "Pumpe / Abgas", "text"))),
    Furnace("flux", "Flux growth", flux=True, atmosphere="gas",
            hint="Flux-Verhältnis, Dekantieren / Zentrifugieren",
            fields=(Field("lid", "Tiegel mit Deckel / Kappe", "bool", default=True),
                    Field("ampoule", "Eingeschweißt (Quarzampulle)", "bool", default=False),
                    Field("flux_name", "Flux", "text", tip="z. B. PbF2, Sn, Bi, NaCl/KCl"),
                    Field("t_sep", "Trenn-Temperatur (Dekantieren/Zentrifuge)", "float", "°C", default=0.0),
                    Field("separate", "Trennen", "choice", choices=("Zentrifuge", "Dekantieren", "Auflösen", "keins"),
                          default="Zentrifuge"),
                    Field("etch", "Flux entfernen mit", "text", tip="z. B. HCl, Ethanol"))),
    Furnace("other", "Sonstiges", atmosphere="flow", hint="Alles frei einstellbar",
            fields=(Field("furnace_name", "Ofen", "text"),)),
)}


# ----------------------------------------------------- temperature program
@dataclass
class Segment:
    kind: str = "ramp"          # 'ramp' | 'dwell'
    target: float = 0.0         # °C, end temperature of a ramp (a dwell keeps the temperature)
    rate: float = 0.0           # K/h (> 0), ramp only
    hours: float = 0.0          # dwell only
    note: str = ""

    def duration(self, start: float) -> float:
        """Duration in h (given the temperature at the start of the segment)."""
        if self.kind == "dwell":
            return max(self.hours, 0.0)
        return abs(self.target - start) / self.rate if self.rate > 0 else 0.0


def program_points(segments, start: float = ROOM_T):
    """Corner points of the program: ``(t [h], T [°C])`` lists, starting at ``start``."""
    t, T = [0.0], [float(start)]
    for s in segments:
        d = s.duration(T[-1])
        T.append(T[-1] if s.kind == "dwell" else float(s.target))
        t.append(t[-1] + d)
    return t, T


def program_rows(segments, start: float = ROOM_T) -> list[dict]:
    """One dict per segment: start/end temperature, duration, start time (for the table and the lab book)."""
    rows, T, t = [], float(start), 0.0
    for i, s in enumerate(segments, 1):
        d = s.duration(T)
        end = T if s.kind == "dwell" else float(s.target)
        rows.append({"n": i, "kind": s.kind, "T0": T, "T1": end, "rate": None if s.kind == "dwell" else s.rate,
                     "hours": d, "t0": t, "note": s.note})
        T, t = end, t + d
    return rows


def program_problems(segments) -> list[str]:
    out = []
    for i, s in enumerate(segments, 1):
        if s.kind == "ramp" and s.rate <= 0:
            out.append(f"Segment {i}: Rampe braucht eine Rate > 0")
        if s.kind == "dwell" and s.hours <= 0:
            out.append(f"Segment {i}: Haltezeit > 0 eintragen")
    return out


def total_hours(segments, start: float = ROOM_T) -> float:
    return program_points(segments, start)[0][-1]


def t_max(segments, start: float = ROOM_T) -> float | None:
    return max(program_points(segments, start)[1]) if segments else None


# ------------------------------------------------------------------ growth
@dataclass
class Material:
    role: str = "Edukt"
    name: str = ""
    item_id: int | None = None      # elabFTW resource (inventory) or None
    mass_mg: float = 0.0
    book: bool = True               # subtract from the inventory when pushed
    note: str = ""

    @property
    def mass_g(self) -> float:
        return self.mass_mg / 1000.0


@dataclass
class Growth:
    sample: str = ""
    furnace: str = "muffle"
    date: str = ""                  # YYYY-MM-DD
    grower: str = ""
    target: str = ""                # intended phase / composition
    materials: list = field(default_factory=list)       # Material
    crucible_material: str = ""
    crucible_size: str = ""         # free text: "30 mL", "Ø 20 × 40 mm"
    crucible_note: str = ""
    gas: str = ""
    flow: float = 0.0               # sccm
    pressure: float = 0.0
    pressure_unit: str = "mbar"
    segments: list = field(default_factory=list)        # Segment
    extra: dict = field(default_factory=dict)           # furnace-specific field values by key
    outcome: str = ""
    result: str = ""                # size / yield / phase
    notes: str = ""
    photos: list = field(default_factory=list)          # [{"path": ..., "caption": ...}]
    elab: dict = field(default_factory=dict)            # {"kind", "id"} once pushed

    # ------------------------------------------------------------ derived
    @property
    def spec(self) -> Furnace:
        return FURNACES.get(self.furnace) or FURNACES["other"]

    def flux_ratio(self) -> float | None:
        """Mass of the flux relative to the other starting materials (flux : rest = r : 1)."""
        flux = sum(m.mass_mg for m in self.materials if m.role == "Flux")
        rest = sum(m.mass_mg for m in self.materials if m.role not in ("Flux", "Keim"))
        return flux / rest if flux > 0 and rest > 0 else None

    def total_mass_mg(self) -> float:
        return sum(m.mass_mg for m in self.materials)

    def problems(self) -> list[str]:
        out = []
        if not self.sample.strip():
            out.append("Sample-ID fehlt")
        if not any(m.name.strip() for m in self.materials):
            out.append("keine Ausgangsstoffe")
        if self.spec.program:
            if not self.segments:
                out.append("Temperaturprogramm ist leer")
            out += program_problems(self.segments)
        return out

    # -------------------------------------------------------------- json
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Growth":
        d = dict(d or {})
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        g = cls(**known)
        g.materials = [Material(**{k: v for k, v in (m or {}).items() if k in Material.__dataclass_fields__})
                       for m in (d.get("materials") or [])]
        g.segments = [Segment(**{k: v for k, v in (s or {}).items() if k in Segment.__dataclass_fields__})
                      for s in (d.get("segments") or [])]
        g.extra = dict(d.get("extra") or {})
        g.photos = [dict(p) for p in (d.get("photos") or [])]
        g.elab = dict(d.get("elab") or {})
        return g

    @classmethod
    def from_json(cls, text: str) -> "Growth":
        return cls.from_dict(json.loads(text))
