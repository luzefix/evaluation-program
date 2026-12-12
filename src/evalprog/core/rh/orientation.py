"""Crystal orientation of a measurement: current direction, field direction, contacts.

Part of :mod:`evalprog.core.harmonics`; import it through that module."""

from __future__ import annotations

from evalprog.core.harmonics import *  # noqa: F401,F403  (shared constants, helpers, numpy …)
from evalprog.core.harmonics import _clean  # noqa: F401


# ============================================================
# Crystal orientation: current direction, field direction, contacts
# ============================================================
AXES = ["", "a", "b", "c", "[100]", "[010]", "[001]", "[110]", "[111]", "⊥a", "⊥b", "⊥c"]
_ORIENT_NAME = re.compile(r"H(para|perp)([abc])_j(para|perp)([abc])", re.I)


def _axis_token(t: str):
    """'b' -> (False, 'b'); '⊥b' / 'perp b' -> (True, 'b'); other directions -> (False, '[110]')."""
    t = (t or "").strip().lower().replace("perp", "⊥").replace(" ", "")
    if not t:
        return None
    perp = t.startswith("⊥")
    return perp, t.lstrip("⊥")


@dataclass
class Orientation:
    """How the crystal is oriented with respect to the current and the field."""
    j_axis: str = ""       # crystal direction of the current j, e.g. "b" or "[110]"
    H_axis: str = ""       # crystal direction of the field H ("⊥b": perpendicular to b)
    normal: str = ""       # crystal direction of the sample surface normal (film / lamella)
    contacts: str = ""     # free text: contact layout, which contacts are used
    angle_jH: float | None = None      # angle between j and H in degrees (from the library)
    out_of_plane: bool | None = None   # H perpendicular to the sample plane (from the library)
    source: str = ""                   # e.g. "Probenbibliothek: HoAgGe_Lamella13_run5 | 2026-11-20"

    def relation(self) -> str:
        """H relative to j (and to the sample plane) where this follows from the entries."""
        if self.angle_jH is not None:       # exact angle known (library, crystal coordinates)
            a = self.angle_jH
            out = ["H ∥ j (longitudinal)" if a < 1.0 or a > 179.0 else
                   ("H ⊥ j (transverse)" if abs(a - 90.0) < 1.0 else f"angle(H, j) = {a:.0f}°")]
            if self.out_of_plane is not None:
                out.append("H ⊥ sample plane (out of plane)" if self.out_of_plane else "H in the sample plane")
            return "; ".join(out)
        j, H, n = (_axis_token(x) for x in (self.j_axis, self.H_axis, self.normal))
        out = []
        if j and H and not j[0]:
            if not H[0]:
                out.append("H ∥ j (longitudinal)" if H[1] == j[1] else
                           ("H ⊥ j (transverse)" if H[1] in "abc" and j[1] in "abc" else ""))
            elif H[1] == j[1]:
                out.append("H ⊥ j (transverse)")
        if n and H and not n[0] and not H[0] and H[1] in "abc" and n[1] in "abc":
            out.append("H ⊥ sample plane (out of plane)" if H[1] == n[1] else "H in the sample plane")
        return "; ".join(x for x in out if x)

    def label(self) -> str:
        """Short text for titles, e.g. 'H ∥ b, j ∥ a'."""
        def part(name, tok):
            if not tok:
                return ""
            return f"{name} ⊥ {tok.lstrip('⊥')}" if tok.startswith("⊥") else f"{name} ∥ {tok}"
        return ", ".join(x for x in (part("H", self.H_axis), part("j", self.j_axis)) if x)

    def is_empty(self) -> bool:
        return not (self.j_axis or self.H_axis or self.normal or self.contacts or self.source)

    def meta(self) -> dict:
        return {k: v for k, v in {
            "Current direction j along crystal axis": self.j_axis, "Field direction H along crystal axis": self.H_axis,
            "Sample surface normal": self.normal, "Orientation H vs j": self.relation(),
            "Contacts": self.contacts, "Orientation source": self.source}.items() if v}


def orientation_from_name(name: str) -> Orientation:
    """Orientation from names like 'HoAgGeL12_Hparab_jparab_MR_...' (H ∥ b, j ∥ b);
    'perp' gives '⊥b'. Unknown names give an empty orientation."""
    m = _ORIENT_NAME.search(name)
    if not m:
        return Orientation()
    f = lambda kind, ax: ("⊥" if kind.lower() == "perp" else "") + ax.lower()
    return Orientation(j_axis=f(m.group(3), m.group(4)), H_axis=f(m.group(1), m.group(2)))


_ORIENT_KEYS = ("Current direction j along crystal axis", "Field direction H along crystal axis",
                "Sample surface normal", "Orientation H vs j", "Contacts", "Orientation source")


def orientation_from_library(row: dict) -> Orientation:
    """Orientation from a row of the lab-book sample library (see ``db.library``): current direction x,
    field direction (bdir) and sample normal in crystal coordinates, wiring text as contacts."""
    from evalprog.core import crystal as cr
    c = row.get("crystal") or {}
    src = f"Probenbibliothek: {row.get('name', '')} | {row.get('contacted', '')}".strip(" |")
    o = Orientation(contacts=row.get("wiring_txt", "") or "", source=src)
    fr = cr.frame(c) if c else None
    if fr is None:       # no (usable) crystal data: keep the text of the library column as a note
        if row.get("crystal_txt"):
            o.normal = ""
            o.source += f" - {row['crystal_txt']}"
        return o
    x, y, z, _ = fr
    H = cr.field0(c, row.get("bdir") or "+z", fr)
    o.j_axis = cr.cart_to_dir(c, x)
    o.H_axis = cr.cart_to_dir(c, H)
    nd = cr.parse_idx(c.get("normal"))
    o.normal = f"({cr._fmt(nd)})" if nd else ""
    o.angle_jH = float(cr._ang(x, H))
    o.out_of_plane = bool(abs(float(H @ z)) > 0.99)
    return o


def apply_orientation(res, o: Orientation):
    """Set (or replace) the orientation of an evaluated result and its metadata."""
    res.orientation = o
    for k in _ORIENT_KEYS:
        res.meta.pop(k, None)
    res.meta.update(o.meta())


def matches_file(res, path: Path) -> bool:
    """Result belongs to the measurement file ``path`` (same stem, or stem + '_<device/section>');
    'CIO1' does not match 'CIO13'."""
    stem, fs = Path(res.path).stem, Path(path).stem
    return stem == fs or stem.startswith(fs + "_")


def update_orientation_csv(csv_path: Path, o: Orientation) -> bool:
    """Replace the orientation lines in the metadata block of an already written CSV
    (orientation entered after the evaluation). Data columns stay untouched. False: no file."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return False
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        lines = f.read().split("\r\n")
    keys = {f"# {_clean(k)}:" for k in _ORIENT_KEYS}
    note = f"# {ORIGIN_NOTE}"
    end = lines.index(note) if note in lines else 0      # end of the metadata block
    pos, kept = None, []
    for i, ln in enumerate(lines):
        if i < end and any(ln.startswith(k) for k in keys):
            pos = len(kept) if pos is None else pos
            continue
        kept.append(ln)
    if pos is None:
        pos = kept.index(note) if note in kept else 0
    new = [f"# {_clean(k)}: {_clean(v)}" for k, v in o.meta().items() if v not in (None, "")]
    kept[pos:pos] = new
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("\r\n".join(kept))
    return True


_AX_VEC = {"a": np.array([1.0, 0.0]), "b": np.array([0.55, 0.40]), "c": np.array([0.0, 1.0])}


def _direction_vec(t: str):
    """2D vector of a crystal direction in the sketch: 'a'/'b'/'c' or '[hkl]' (single digits)."""
    tok = _axis_token(t)
    if not tok or tok[0]:
        return None
    d = tok[1]
    if d in _AX_VEC:
        return _AX_VEC[d]
    m = re.fullmatch(r"\[(-?\d)(-?\d)(-?\d)\]", d)
    if m:
        v = sum(int(x) * _AX_VEC[k] for x, k in zip(m.groups(), "abc"))
        return v if np.hypot(*v) > 0 else None
    return None


def plot_orientation(fig: Figure, o: Orientation, title: str = ""):
    """Sketch: crystal axes a, b, c, the sample plane (if the surface normal is a, b or c),
    the current direction j (red) and the field direction H (blue)."""
    from matplotlib.patches import Polygon
    fig.clear()
    ax = fig.add_subplot()
    ax.set_aspect("equal")
    ax.axis("off")
    n = _axis_token(o.normal)
    if n and not n[0] and n[1] in _AX_VEC:
        u, v = (_AX_VEC[k] for k in "abc" if k != n[1])
        c0 = np.array([-0.5, -0.5]) * 0 + np.array([0.15, 0.15])
        ax.add_patch(Polygon([c0, c0 + 1.25 * u, c0 + 1.25 * (u + v), c0 + 1.25 * v], closed=True,
                             fc="#9ec9e8", ec="#4a86b5", alpha=0.35, zorder=0))
        ax.text(*(c0 + 1.25 * (u + v) * 0.5), "sample plane", ha="center", va="center", color="#4a86b5", fontsize=9)
    for k, vec in _AX_VEC.items():
        ax.annotate("", xy=vec * 1.9, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="0.55", lw=1.2))
        ax.text(*(vec * 2.0), k, color="0.4", ha="center", va="center", fontsize=12, style="italic")
    notes = []
    for tok, color, name, shift in ((o.j_axis, "#d62728", "j", np.array([0.0, -0.07])),
                                    (o.H_axis, "#1f77b4", "H", np.array([0.0, 0.07]))):
        vec = _direction_vec(tok)
        if vec is not None:
            vec = vec / np.hypot(*vec)
            ax.annotate("", xy=vec * 1.6 + shift, xytext=shift,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=3.5, mutation_scale=20))
            ax.text(*(vec * 1.75 + shift), name, color=color, fontsize=14, weight="bold", ha="center", va="center")
        elif tok:
            notes.append(f"{name} {'' if tok.startswith('⊥') else '∥ '}{tok}")
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.4, 2.3)
    lines = [x for x in [o.relation()] + notes + ([f"Contacts: {o.contacts}"] if o.contacts else []) if x]
    ax.text(0.0, -0.3, "\n".join(lines), fontsize=10, va="top", ha="left")
    if title:
        ax.set_title(title, fontsize=10)


_SERIES_NAMES = {"T": "Temperature series", "I": "Current series", "angle": "Angle series",
                 "f": "Frequency series"}
_SERIES_TOL = {"T": lambda x, y: abs(x - y) > max(0.15, 0.01 * abs(y)),
               "I": lambda x, y: abs(x - y) > 0.02 * abs(y),
               "f": lambda x, y: abs(x - y) > max(0.5, 0.01 * abs(y)),
               "angle": lambda x, y: abs(x - y) > 1.0}


def varying_parameters(results: list) -> list:
    """Which of T, I, angle, f differ between the field sweeps (same tolerances as the series selection)."""
    out = []
    for k, differs in _SERIES_TOL.items():
        vals = [param_value(r, k) for r in results]
        vals = [v for v in vals if v is not None]
        if len(vals) > 1 and any(differs(v, vals[0]) for v in vals[1:]):
            out.append(k)
    return out


def series_title(sweeps: list, rts: list | None = None) -> str:
    """Heading for a lab-book entry / figure: 'Single R(H)', 'Temperature series R(H)',
    'Current series R(H)' ... plus the crystal orientation, e.g.
    'Temperature series R(H) - H ∥ b, j ∥ a'. Says so if no orientation was given."""
    rts = rts or []
    parts = []
    if sweeps:
        var = varying_parameters(sweeps) if len(sweeps) > 1 else []
        if len(sweeps) == 1:
            parts.append("Single R(H)")
        elif len(var) == 1:
            parts.append(f"{_SERIES_NAMES[var[0]]} R(H)")
        elif var:
            parts.append("R(H) series (varying: " + ", ".join(var) + ")")
        else:
            parts.append(f"R(H) repeated measurements ({len(sweeps)})")
    if rts:
        Bs = [(rt.B_oe or 0.0) for rt in rts]
        if len(rts) == 1:
            parts.append("Single R(T)")
        elif max(Bs) - min(Bs) > 50:
            parts.append("Field series R(T)")
        else:
            parts.append("R(T) series")
    title = " + ".join(parts) or "R(H)"
    labels, missing = [], 0
    for r in sweeps:
        o = getattr(r, "orientation", None)
        if o is None or not o.label():
            missing += 1
        elif o.label() not in labels:
            labels.append(o.label())
    if sweeps:
        if not labels:
            title += " - orientation not specified"
        elif len(labels) == 1 and not missing:
            title += f" - {labels[0]}"
        else:
            title += " - orientations: " + " | ".join(labels) + (f" | {missing} unspecified" if missing else "")
    return title


def orientation_results(o: Orientation | None) -> list:
    """Database results (text values) of an orientation."""
    if o is None:
        return []
    return [(k, v) for k, v in (("j axis", o.j_axis), ("H axis", o.H_axis), ("normal", o.normal),
                                ("H vs j", o.relation()), ("contacts", o.contacts)) if v]


def base_meta(path: Path, kind: str, header: dict, s, I, j, j_src, f_Hz, angle) -> dict:
    geo = "longitudinal (rho_xx = R·w·t / L)" if s.geometry == "xx" else "Hall (rho_xy = R·t)"
    dims = " / ".join(fmt(v if v > 0 else None, "g") for v in (s.L_um, s.w_um, s.t_um))
    return {
        "Measurement": path.name,
        "Type": kind,
        "Evaluated": now(),
        "Temperature [K]": None,
        "Magnetic field [T]": None,
        "Current I [A]": f"{I:.5e} ({'header' if s.current_source == 'header' else 'measured'})" if I else None,
        "Current density j [A/m^2]": f"{j:.4e} ({j_src})" if j else None,
        "Frequency [Hz]": fmt(f_Hz, "g"),
        "Angle [deg]": fmt(angle, ".2f"),
        "Excitation U [V]": fmt(header.get("U_V"), "g"),
        "Series resistor R [Ohm] (I = U/R)": fmt(header.get("R"), "g"),
        "Contact geometry": geo,
        "Sample L / w / t [um]": dims,
        "Instrument header": header.get("raw"),
        **(s.orientation.meta() if getattr(s, "orientation", None) else {}),
    }


def tag_of(T_K, I, f_Hz, angle) -> str:
    """Short comment for the Origin legend, e.g. '10.00 K; 40 µA; 317 Hz; 0°'."""
    parts = []
    if T_K is not None:
        parts.append(f"{T_K:.2f} K")
    if I:
        parts.append(f"{I * 1e6:.3g} µA")
    if f_Hz is not None:
        parts.append(f"{f_Hz:g} Hz")
    if angle is not None:
        parts.append(f"{angle:.1f}°")
    return "; ".join(parts)
