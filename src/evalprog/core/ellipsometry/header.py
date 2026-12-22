"""Growth data in the header of a PyraMAD ellipsometry file (or of its ``*_precursors_*.txt`` table).

PyraMAD writes comment lines before the column line (format: ``PRECURSOR_SHEET_FORMAT.md`` of PyraMAD)::

    # pyramad_precursors: 1
    # sample: CIO38_STO(001)
    # layer: 1; syringe: 1; material: CaIrO3; solvent: Dimethylformamide; volume_ml: 3; conc_mol_l: 0.0205
    # precursor: Calcium acetylacetonate; mass_mg: 13.6; ...; layer: 1; molar_mass_g_mol: 238.3; lot: ABC
    # recipe_stack: 2; name: Group A; repeats: 10
    # recipe_step: 1; stack: 2; layer: 1; syringe: 1; material: CaIrO3; volume_ul: 10; speed_sps: 1000; ...

The block is written at every start of the ellipsometry, so a file can hold several; the last one
counts. The recipe is the plan at the start, not a record of what was deposited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

MARK = "pyramad_precursors"
LAYERS = ("1", "2", "3", "cap")


@dataclass
class Precursor:
    name: str
    mass_mg: float | None = None
    molar_mass: float | None = None
    lot: str = ""


@dataclass
class HeaderLayer:
    layer: str                          # '1', '2', '3', 'cap'
    syringe: int | None = None
    material: str = ""
    solvent: str = ""
    volume_ml: float | None = None
    conc_mol_l: float | None = None
    precursors: list[Precursor] = field(default_factory=list)


@dataclass
class Step:
    layer: str                          # '' if PyraMAD could not assign the syringe to a layer
    syringe: int | None
    material: str
    volume_ul: float | None
    speed_sps: float | None
    pause_ms: float | None
    count: int = 1


@dataclass
class RecipeStack:
    number: int
    name: str = ""
    repeats: int = 1
    steps: list[Step] = field(default_factory=list)


@dataclass
class GrowthHeader:
    sample: str = ""
    substrate: str = ""
    date: str = ""                      # yyyy-mm-dd
    layers: list[HeaderLayer] = field(default_factory=list)
    stacks: list[RecipeStack] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)       # lines that could not be read

    def layer(self, key: str) -> HeaderLayer | None:
        return next((x for x in self.layers if x.layer == key), None)

    def total_volume(self, key: str) -> float | None:
        """Planned volume (µl) of a layer over all steps and repeats; None if it is not in the recipe
        or a volume is missing."""
        vols = [None if s.volume_ul is None else s.volume_ul * s.count * st.repeats
                for st in self.stacks for s in st.steps if s.layer == key]
        return sum(vols) if vols and None not in vols else None

    def speed(self, key: str) -> float | None:
        """Speed (sps) of a layer if all its steps use the same one."""
        v = {s.speed_sps for st in self.stacks for s in st.steps if s.layer == key}
        return v.pop() if len(v) == 1 else None

    def is_contiguous(self, key: str) -> bool:
        """The layer is deposited in one go (not alternating with others, as in a superlattice)."""
        seq = []
        for st in self.stacks:
            if st.repeats > 0:          # two passes are enough to see an alternation
                seq += [s.layer for s in st.steps if s.count > 0] * min(st.repeats, 2)
        runs = [k for i, k in enumerate(seq) if i == 0 or seq[i - 1] != k]
        return runs.count(key) == 1


def read_text(path) -> str:
    """Text of the file: UTF-16 with BOM (ellipsometry log), else UTF-8 (table), else Latin-1."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")       # a file cut off in the middle of a character
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _num(text: str) -> float | None:
    try:
        return float((text or "").replace(",", "."))
    except ValueError:
        return None


def _int(text: str, default=None):
    v = _num(text)
    return int(v) if v is not None and v == v and abs(v) < 1e9 else default


def _fields(line: str) -> list[tuple[str, str]]:
    """'# a: x; b: y' -> [('a', 'x'), ('b', 'y')] (';' never occurs inside a value)."""
    out = []
    for part in line.lstrip("#").split(";"):
        k, sep, v = part.partition(":")
        if sep:
            out.append((k.strip().lower(), re.sub(r"\s+", " ", v).strip()))
    return out


def _parse_block(lines: list[str]) -> GrowthHeader:
    h = GrowthHeader()
    prec, syringe_layer = [], {}
    for line in lines:
        fs = _fields(line)
        if not fs:
            continue
        key, first = fs[0]
        d = dict(fs)
        if key in ("sample", "substrate", "date"):
            # free text without further fields: keep it whole
            setattr(h, key, re.sub(r"\s+", " ", line.partition(":")[2]).strip())
        elif key == "layer":
            if first not in LAYERS or h.layer(first):
                h.warnings.append(f"layer line not understood: {line.strip()}")
                continue
            h.layers.append(HeaderLayer(first, _int(d.get("syringe")), d.get("material", ""), d.get("solvent", ""),
                                        _num(d.get("volume_ml")), _num(d.get("conc_mol_l"))))
        elif key == "precursor":
            prec.append((d.get("layer", ""), Precursor(first, _num(d.get("mass_mg")) or None,
                                                       _num(d.get("molar_mass_g_mol")) or None, d.get("lot", ""))))
        elif key == "syringe":
            syringe_layer.setdefault(_int(first), []).append(d.get("layer", ""))
        elif key == "recipe_stack":
            h.stacks.append(RecipeStack(_int(first, len(h.stacks) + 1), d.get("name", ""), _int(d.get("repeats"), 1)))
        elif key == "recipe_step":
            st = next((s for s in h.stacks if s.number == _int(d.get("stack"))), None)
            if st is None:
                h.warnings.append(f"recipe step without its stack: {line.strip()}")
                continue
            st.steps.append(Step(d.get("layer", ""), _int(d.get("syringe")), d.get("material", ""),
                                 _num(d.get("volume_ul")), _num(d.get("speed_sps")), _num(d.get("pause_ms")),
                                 _int(d.get("count"), 1)))
    for key, p in prec:
        lay = h.layer(key)
        if lay is None:
            h.warnings.append(f"precursor '{p.name}' belongs to no layer")
        else:
            lay.precursors.append(p)
    for st in h.stacks:                 # steps without a layer: the layer of the syringe, if there is just one
        for s in st.steps:
            if not s.layer and len(syringe_layer.get(s.syringe, [])) == 1:
                s.layer = syringe_layer[s.syringe][0]
            if not s.layer:
                h.warnings.append(f"recipe: syringe {s.syringe} is assigned to no layer")
    h.warnings = list(dict.fromkeys(h.warnings))
    return h


def parse_headers(text: str) -> list[GrowthHeader]:
    """All header blocks of the text, in file order."""
    blocks, cur = [], None
    for line in text.replace("\ufeff", "").splitlines():
        if not line.startswith("#"):
            cur = None
            continue
        if line.lstrip("# ").lower().startswith(MARK):
            cur = []
            blocks.append(cur)
        elif cur is not None:
            cur.append(line)
    return [_parse_block(b) for b in blocks]


def load_headers(path) -> list[GrowthHeader]:
    """Header blocks of a file; ValueError if it has none."""
    hs = parse_headers(read_text(path))
    if not hs:
        raise ValueError(f"{Path(path).name}: no PyraMAD growth header ('# {MARK}: ...'). It is only written when "
                         "the precursor sheet was filled in and its ellipsometry header is switched on before "
                         "the ellipsometry was started.")
    return hs
