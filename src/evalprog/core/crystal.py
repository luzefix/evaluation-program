"""(Kopie aus dem Lock-in-Messprogramm, lockin/crystal.py - beide Programme rechnen gleich.)

Kristallorientierung einer Probe relativ zur Skizze der Kontaktierung.

Probenkoordinaten wie in der Skizze: x nach rechts (Hallbar: I1 → I2), y nach oben (Seite A), z aus der
Zeichenebene (Probennormale). Angegeben wird die Probennormale als Ebene (hkl) und die Richtung von x als [uvw];
bei hexagonal in Miller-Bravais (hkil) / [uvtw] (3 Indizes werden auch akzeptiert). Daraus folgen y = z × x und
die Lage von Strom und Feld (auch für den Rotator) in Kristallkoordinaten.
"""
from __future__ import annotations

import math
import re

import numpy as np

SYSTEMS = {"": "keine Angabe", "cubic": "kubisch", "tetragonal": "tetragonal", "ortho": "orthorhombisch",
           "hex": "hexagonal (z. B. Kagome)"}
BPLANE = {"x": "∥ x (Strom-Achse)", "y": "∥ y (in der Ebene ⊥ Strom)"}
ROTAX = {"y": "Drehachse ∥ y (⊥ Strom, in der Ebene)", "x": "Drehachse ∥ x (∥ Strom)"}


def default_crystal():
    return {"system": "", "a": 0.0, "b": 0.0, "c": 0.0, "normal": "", "xdir": "", "bplane": "x", "rotaxis": "y",
            "note": ""}


def parse_idx(s: str):
    """'001', '1-10', '1 1 -2 0', '[11-20]', '(0,0,1)' → Liste ganzer Zahlen (bei mehrstelligen Indizes Leerzeichen)."""
    s = re.sub(r"[\[\]()<>{}]", " ", str(s or "")).replace(",", " ").replace("−", "-").replace("¯", "-").strip()
    if not s:
        return None
    toks = s.split() if " " in s else re.findall(r"-?\d", s)
    try:
        v = [int(t) for t in toks]
    except ValueError:
        return None
    return v if len(v) in (3, 4) else None


def _lat(c: dict):
    sysk = c.get("system", "")
    a = float(c.get("a") or 0) or 1.0
    b = float(c.get("b") or 0) or a
    cc = float(c.get("c") or 0) or (a if sysk == "cubic" else (1.0 if sysk != "hex" else 1.6 * a))
    if sysk == "cubic":
        b = cc = a
    elif sysk == "tetragonal":
        b = a
    if sysk == "hex":
        M = np.array([[a, -a / 2, 0], [0, a * math.sqrt(3) / 2, 0], [0, 0, cc]])
    else:
        M = np.diag([a, b, cc])
    return M                      # Spalten = a1, a2, a3 (kartesisch)


def _three(v, hexa, plane):
    if v is None:
        return None
    if len(v) == 4:
        if not hexa:
            return None
        if plane:                 # (hkil): i = −(h+k)
            return None if v[2] != -(v[0] + v[1]) else [v[0], v[1], v[3]]
        U, V, T, W = v            # [uvtw] → [UVW]
        return None if T != -(U + V) else [2 * U + V, 2 * V + U, W]
    return v


def dir_cart(c, v):
    v = _three(v, c.get("system") == "hex", False)
    return None if v is None else _lat(c) @ np.array(v, float)


def plane_cart(c, v):
    v = _three(v, c.get("system") == "hex", True)
    return None if v is None else np.linalg.inv(_lat(c)).T @ np.array(v, float)


def _rational(x, maxn=8, tol=0.004):
    x = np.asarray(x, float)
    m = np.max(np.abs(x))
    if m < 1e-9:
        return None
    x = x / m
    for n in range(1, maxn + 1):
        y = x * n
        if np.all(np.abs(y - np.round(y)) < tol * n):
            r = np.round(y).astype(int)
            g = math.gcd(*[abs(int(t)) for t in r]) or 1
            return [int(t) // g for t in r]
    return None


def _fmt(v):
    v = [int(t) for t in v]
    return "".join(str(t) for t in v) if all(abs(t) < 10 for t in v) else " ".join(str(t) for t in v)


def cart_to_dir(c, v) -> str:
    """Kartesischer Vektor → Richtungsangabe [uvw] bzw. [uvtw]."""
    hexa = c.get("system") == "hex"
    u = np.linalg.solve(_lat(c), np.asarray(v, float))
    if hexa:
        U, V = (2 * u[0] - u[1]) / 3, (2 * u[1] - u[0]) / 3
        u = np.array([U, V, -(U + V), u[2]])
    r = _rational(u)
    if r is not None:
        return "[" + _fmt(r) + "]"
    u = u / np.max(np.abs(u))
    return "≈[" + " ".join(f"{t:.2f}" for t in u) + "]"


def _ang(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))))


def frame(c: dict):
    """(x, y, z, Warnungen) als kartesische Einheitsvektoren im Kristallsystem oder None."""
    if not c or not c.get("system"):
        return None
    warn = []
    hexa = c["system"] == "hex"
    n_raw, x_raw = parse_idx(c.get("normal")), parse_idx(c.get("xdir"))
    z = plane_cart(c, n_raw)
    x = dir_cart(c, x_raw)
    if z is None or x is None:
        if c.get("normal") or c.get("xdir"):
            warn.append("Indizes unvollständig oder ungültig" + (" (bei 4 Indizes muss i = −(h+k) bzw. t = −(u+v) sein)"
                                                                 if hexa else ""))
        return None
    z = z / np.linalg.norm(z)
    a = _ang(x, z)
    if abs(a - 90) > 1.0:
        warn.append(f"Strom-Richtung liegt nicht in der Probenebene (∠ zur Normalen {a:.1f}°); auf die Ebene projiziert")
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-9:
        warn.append("Strom-Richtung ∥ Normale")
        return None
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y, z, warn


def _main_axes(c):
    """Kristallachsen für Winkelangaben (kartesisch)."""
    M = _lat(c)
    if c.get("system") == "hex":
        return {"a": M[:, 0], "c": M[:, 2]}
    return {"a": M[:, 0], "b": M[:, 1], "c": M[:, 2]}


def field0(c: dict, bdir: str, fr):
    x, y, z, _ = fr
    if bdir == "+z":
        return z
    if bdir == "-z":
        return -z
    return x if c.get("bplane", "x") == "x" else y


def summary(c: dict, bdir: str = "+z", rotator: bool = False) -> list[str]:
    """Textzeilen: System, Gitter, Normale, Strom, Feld, Winkel; für Messdatei, Protokoll und Laborbuch."""
    if not c or not c.get("system"):
        return []
    hexa = c["system"] == "hex"
    lat = ", ".join(f"{k} = {float(c[k]):g} Å" for k in ("a", "b", "c") if c.get(k))
    head = f"Kristall {SYSTEMS.get(c['system'], c['system'])}" + (f" ({lat})" if lat else "")
    out = [head]
    fr = frame(c)
    nb, db = ("(hkil)", "[uvtw]") if hexa else ("(hkl)", "[uvw]")
    if fr is None:
        if c.get("normal") or c.get("xdir"):
            out.append(f"Normale {c.get('normal') or '?'}, Strom-Achse {c.get('xdir') or '?'} – nicht auswertbar ({nb}/{db})")
        if c.get("note"):
            out.append("Orientierung: " + c["note"])
        return out
    x, y, z, warn = fr
    nd = parse_idx(c["normal"]); xd = parse_idx(c["xdir"])
    out.append(f"Probennormale z ∥ ({_fmt(nd)}) = {cart_to_dir(c, z)}; Strom-Achse x (I1→I2 bzw. I+→I−) ∥ [{_fmt(xd)}]; "
               f"y = z × x ∥ {cart_to_dir(c, y)}")
    H = field0(c, bdir, fr)
    lab = "H" + (" bei 0°" if rotator else "")
    out.append(f"{lab} ∥ {cart_to_dir(c, H)}; ∠(I, H) = {_ang(x, H):.1f}°")
    ax = _main_axes(c)
    out.append("Winkel zu den Kristallachsen: " + "; ".join(
        f"I∠{k} = {_ang(x, v):.1f}°, H∠{k} = {_ang(H, v):.1f}°" for k, v in ax.items()))
    if rotator:
        r = x if c.get("rotaxis", "y") == "x" else y
        H90 = np.cross(r, H)
        if np.linalg.norm(H90) < 1e-9:
            out.append(f"Rotator: Drehachse ∥ {cart_to_dir(c, r)} ∥ H – Feld dreht nicht relativ zur Probe")
        else:
            out.append(f"Rotator: Drehachse ∥ {cart_to_dir(c, r)}; H dreht in der Ebene ⊥ dazu, "
                       f"von {cart_to_dir(c, H)} (0°) nach ±{cart_to_dir(c, H90)} (90°, Vorzeichen je Drehsinn)")
    out += ["Orientierung prüfen: " + w for w in warn]
    if c.get("note"):
        out.append("Orientierung: " + c["note"])
    return out


def axis_labels(c: dict):
    """Für die Skizze: (Label x, Label y, Label Normale) oder None."""
    fr = frame(c) if c else None
    if fr is None:
        return None
    x, y, z, _ = fr
    nd = parse_idx(c["normal"])
    return cart_to_dir(c, x), cart_to_dir(c, y), f"({_fmt(nd)})"
