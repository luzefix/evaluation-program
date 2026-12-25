"""Everything without a GUI: image + metadata, region growing, thickness, contact geometry, 3D rendering, export.

Image coordinates are (row, column) with row pointing down. Sample coordinates follow the lock-in program's
sketch: x along the current I1 -> I2, y to the left of the current (side A), z out of the image. This only holds
if the SEM image shows the lamella from the side that faces up on the puck (not mirrored)."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import spsolve

LAMELLA = 1                       # label of the lamella; contacts use 2, 3, ...
MAX_NODES = 40000                 # grid points for the current flow
SMALL_HOLE = 40                   # px; larger holes are real (FIB cuts) and stay open
MAX_WIDTH = 2048                  # larger images are averaged down (pixel size is adapted)
KINDS = ("I1", "I2", "V", "unused")


# --- image ----------------------------------------------------------------------------------------
@dataclass
class SemImage:
    data: np.ndarray              # float32, 0..1
    px_nm: float = 0.0            # 0 = unknown
    tilt_deg: float | None = None
    tilt_corrected: bool | None = None
    path: str = ""


def parse_metadata(text: str) -> dict:
    """Pixel size (nm), stage tilt (deg), tilt correction and scan height from Thermo/FEI or Zeiss TIFF text."""
    out = {}

    def num(pat):
        m = re.search(pat, text, re.I | re.M)
        return float(m[1]) if m else None
    n = r"\s*=\s*([-+\d.]+(?:e[-+]?\d+)?)"
    v = num(r"^PixelWidth" + n)                                   # FEI: metres, radians
    if v:
        out["px_nm"] = v * 1e9
        t = num(r"^StageT(?:a)?" + n)
        if t is not None:
            out["tilt_deg"] = math.degrees(t)
        m = re.search(r"^TiltCorrectionIsOn\s*=\s*(\w+)", text, re.I | re.M)
        if m:
            out["tilt_corrected"] = m[1].lower() in ("yes", "true", "on", "1")
        m = re.search(r"^\[(?:Image|Scan)\][^\[]*?^ResolutionY\s*=\s*(\d+)", text, re.I | re.M | re.S)
        if m:
            out["rows"] = int(m[1])                              # without the data bar
        return out
    m = re.search(r"^(?:Image )?Pixel Size\s*=\s*([\d.]+)\s*(pm|nm|µm|um|mm)", text, re.I | re.M)      # Zeiss
    if m:
        out["px_nm"] = float(m[1]) * {"pm": 1e-3, "nm": 1.0, "µm": 1e3, "um": 1e3, "mm": 1e6}[m[2].lower()]
    t = num(r"^Stage at T" + n)
    if t is not None:
        out["tilt_deg"] = t
    m = re.search(r"^Tilt Corr\w*\.?\s*=\s*(\w+)", text, re.I | re.M)
    if m:
        out["tilt_corrected"] = m[1].lower() in ("on", "yes")
    return out


def load_image(path: str) -> SemImage:
    im = Image.open(path)
    meta = {}
    for tag in (34682, 34680, 34118):
        raw = getattr(im, "tag_v2", {}).get(tag)
        if raw:
            raw = raw[0] if isinstance(raw, tuple) else raw
            meta = parse_metadata(raw.decode("cp1252", "replace") if isinstance(raw, bytes) else str(raw))
            if meta:
                break
    a = np.asarray(im if im.mode in ("L", "I", "F", "I;16", "I;16B", "I;16L") else im.convert("L"), dtype=np.float32)
    if 0 < meta.get("rows", 0) < a.shape[0]:
        a = a[:meta["rows"]]
    lo, hi = np.percentile(a, (0.2, 99.8))
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    f = math.ceil(a.shape[1] / MAX_WIDTH)
    if f > 1:
        h, w = (s // f * f for s in a.shape)
        a = a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return SemImage(a, meta.get("px_nm", 0.0) * f, meta.get("tilt_deg"), meta.get("tilt_corrected"), path)


# --- thickness --------------------------------------------------------------------------------------
def thickness_nm(line_px: float, px_nm: float, mode: str, tilt_deg: float = 0.0, corrected: bool = False) -> float:
    """Thickness from a line drawn across the side face.

    mode "edge":   lamella seen exactly edge-on (e.g. from above before it is laid down): t = line.
    mode "tilted": lamella lies flat, sample tilted by tilt_deg. A vertical side face of height t appears as
                   t*sin(tilt). With the microscope's tilt correction on, the image is stretched by 1/cos(tilt)
                   along the tilt direction, so it appears as t*tan(tilt)."""
    d = line_px * px_nm
    if mode == "edge":
        return d
    if not 5 <= abs(tilt_deg) <= 85:
        raise ValueError("Tilt must be between 5° and 85°")
    a = math.radians(abs(tilt_deg))
    return d / (math.tan(a) if corrected else math.sin(a))


# --- regions ----------------------------------------------------------------------------------------
def smooth(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    return ndi.gaussian_filter(ndi.median_filter(img, 3), sigma)


def remove_line(img: np.ndarray, p0, p1, width: float = 9.0) -> np.ndarray:
    """Replaces a straight line drawn into the image (measurement line) by the grey values on both sides of it.
    p0, p1: (column, row)."""
    d = np.subtract(p1, p0).astype(float)
    n = float(np.hypot(*d))
    d /= n
    r, c = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    along = (c - p0[0]) * d[0] + (r - p0[1]) * d[1]
    off = -(c - p0[0]) * d[1] + (r - p0[1]) * d[0]
    m = (abs(off) <= width / 2) & (along >= 0) & (along <= n)
    o, rr, cc = off[m], r[m], c[m]
    e = width / 2 + 1.5
    side = [ndi.map_coordinates(img, [rr + (s * e - o) * d[0], cc - (s * e - o) * d[1]], order=1, mode="nearest")
            for s in (-1, 1)]
    t = (o + e) / (2 * e)
    out = img.copy()
    out[m] = side[0] * (1 - t) + side[1] * t
    return out


def grey_at(sm: np.ndarray, seed: tuple[int, int]) -> float:
    r, c = seed
    return float(np.median(sm[max(0, r - 2):r + 3, max(0, c - 2):c + 3]))


def grow(sm: np.ndarray, seed: tuple[int, int], lo: float, hi: float, blocked: np.ndarray | None = None) -> np.ndarray:
    """Connected area around seed with grey values from lo to hi (0 = black, 1 = white)."""
    r, c = seed
    ok = (sm >= lo) & (sm <= hi)
    if blocked is not None:
        ok &= ~blocked
    if not ok[r, c]:
        return np.zeros_like(ok)
    lab, _ = ndi.label(ok)
    m = lab == lab[r, c]
    holes, n = ndi.label(~m)
    if n:                                               # close noise, never a FIB cut (would be a false short)
        size = np.bincount(holes.ravel())
        size[0] = SMALL_HOLE + 1
        m = m | (size[holes] <= SMALL_HOLE)
    return m if blocked is None else m & ~blocked


# --- geometry ---------------------------------------------------------------------------------------
@dataclass
class Contact:
    label: int
    kind: str = "V"               # I1, I2, V, unused
    pad: int | None = None


@dataclass
class Geometry:
    names: dict = field(default_factory=dict)        # contact label -> I1, I2, A1, B1, ...
    template: str = "hb2"
    width_um: float = 0.0
    width_spread_um: float = 0.0
    spacings_um: list = field(default_factory=list)  # A1-A2, A2-A3, ...
    total_um: float = 0.0                            # between the inner edges of I1 and I2
    axis_deg: float = 0.0                            # current direction in the image, counter-clockwise from right
    touch: dict = field(default_factory=dict)        # contact label -> (row, col) where it meets the lamella
    warnings: list = field(default_factory=list)


def touch_zone(labels: np.ndarray, label: int, max_gap: int = 25):
    """Lamella pixels next to the contact. Bright SEM edges leave a small gap between regions, so the closest
    lamella pixels count (up to max_gap px away). Returns (rows, cols), or None if the contact does not reach."""
    con = labels == label
    if not con.any():
        return None
    r, c = np.nonzero(con)
    p = max_gap + 2
    sl = (slice(max(0, r.min() - p), r.max() + p + 1), slice(max(0, c.min() - p), c.max() + p + 1))
    d = ndi.distance_transform_edt(~con[sl])
    lam = labels[sl] == LAMELLA
    if not lam.any() or d[lam].min() > max_gap:
        return None
    rr, cc = np.nonzero(lam & (d <= d[lam].min() + 1.5))
    return rr + sl[0].start, cc + sl[1].start


def current_flow(labels: np.ndarray, zones: dict, i1: int, i2: int):
    """Potential in the lamella (uniform thickness, isotropic) with I1 at 1 and I2 at 0.
    Returns (potential per contact, reduced potential map, |J| map, total current) or None if I1 and I2 are not
    connected. J is per pixel of the reduced map with conductivity*thickness = 1."""
    lam = labels == LAMELLA
    f = max(1, math.ceil(math.sqrt(lam.sum() / MAX_NODES)))
    h, w = lam.shape[0] // f, lam.shape[1] // f
    small = lam[:h * f, :w * f].reshape(h, f, w, f).mean(axis=(1, 3)) >= 0.5
    comp, _ = ndi.label(small)

    def nodes(z):
        m = np.zeros((h, w), bool)
        r, c = z[0] // f, z[1] // f
        ok = (r < h) & (c < w)
        m[r[ok], c[ok]] = True
        n = m & small
        return n if n.any() else ndi.binary_dilation(m, iterations=2) & small
    zn = {k: nodes(z) for k, z in zones.items()}
    common = set(comp[zn[i1]]) & set(comp[zn[i2]])
    if not common:
        return None
    on = np.isin(comp, list(common))
    fixed = (zn[i1] | zn[i2]) & on
    num = np.full((h, w), -1)
    num[on] = np.arange(on.sum())
    i, j = [], []
    for a, b in ((num[:, :-1], num[:, 1:]), (num[:-1], num[1:])):
        ok = (a >= 0) & (b >= 0)
        i.append(a[ok]); j.append(b[ok])
    i, j = np.concatenate(i), np.concatenate(j)
    n = int(on.sum())
    adj = sparse.coo_matrix((np.ones(len(i)), (i, j)), (n, n))
    adj = (adj + adj.T).tocsr()
    lap = sparse.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
    phi = zn[i1][on].astype(float)
    free = ~fixed[on]
    lap = lap.tocsr()
    phi[free] = spsolve(lap[free][:, free].tocsc(), -lap[free][:, ~free] @ phi[~free])
    total = float((lap @ phi)[zn[i1][on]].sum())
    P = np.full((h, w), np.nan)
    P[on] = phi
    gx, gy = np.zeros((h, w)), np.zeros((h, w))          # mean of the currents through both sides of a pixel
    dx, dy = np.nan_to_num(P[:, :-1] - P[:, 1:]), np.nan_to_num(P[:-1] - P[1:])
    gx[:, :-1] += dx / 2; gx[:, 1:] += dx / 2
    gy[:-1] += dy / 2; gy[1:] += dy / 2
    pot = {k: float(np.nanmean(P[z])) if (z & on).any() else None for k, z in zn.items()}
    return pot, P, np.hypot(gx, gy), total, f


def analyse(labels: np.ndarray, contacts: list[Contact], px_nm: float) -> Geometry:
    """Names, channel width and contact distances from the current flow I1 -> I2.

    Voltage contacts may sit at the end of long arms or meanders: no current flows there, so they read the
    potential at the place where their arm leaves the channel. Width w = current / current density in the channel;
    distance L = the length for which R = rho*L/(w*t) holds between two contacts."""
    g = Geometry()
    um = px_nm * 1e-3
    if not (labels == LAMELLA).any():
        g.warnings.append("Mark the lamella first.")
        return g
    by = {k: [c for c in contacts if c.kind == k] for k in KINDS}
    zones = {}
    for c in contacts:
        if c.kind == "unused":
            continue
        z = touch_zone(labels, c.label)
        if z is None:
            g.warnings.append(f"Contact {c.label - 1} does not touch the lamella.")
        else:
            zones[c.label] = z
            g.touch[c.label] = (float(z[0].mean()), float(z[1].mean()))
    if len(by["I1"]) != 1 or len(by["I2"]) != 1:
        g.warnings.append("Choose exactly one contact as I1 and one as I2.")
        return g
    i1, i2 = by["I1"][0].label, by["I2"][0].label
    g.names = {i1: "I1", i2: "I2"}
    if i1 not in zones or i2 not in zones:
        return g
    p1, p2 = np.array(g.touch[i1]), np.array(g.touch[i2])
    dist = float(np.hypot(*(p2 - p1)))
    if dist < 5:
        g.warnings.append("I1 and I2 are at the same place.")
        return g
    u = (p2 - p1) / dist                               # (row, col)
    g.axis_deg = math.degrees(math.atan2(-u[0], u[1]))
    flow = current_flow(labels, zones, i1, i2)
    if flow is None:
        g.warnings.append("I1 and I2 are not connected through the marked lamella. Is a part missing, or does a "
                          "measurement line in the image cut it?")
        return g
    g.total_um = dist * um
    pot, P, J, total, f = flow
    drop, side = {}, {}
    for c in by["V"]:
        if c.label not in zones:
            continue
        if pot[c.label] is None:
            g.warnings.append(f"Contact {c.label - 1} is not connected to the current path in the marked lamella.")
            continue
        drop[c.label] = 1 - pot[c.label]
        r, cc = np.nonzero(labels == c.label)          # > 0: left of the current, seen from above = side A
        side[c.label] = "A" if -(r.mean() - p1[0]) * u[1] + (cc.mean() - p1[1]) * u[0] > 0 else "B"
    order = {s: sorted((l for l in drop if side[l] == s), key=drop.get) for s in "AB"}

    # channel: current-weighted median of the current density between the outer voltage contacts
    ds = list(drop.values())
    lo, hi = (min(ds), max(ds)) if ds and max(ds) - min(ds) > 0.05 else (0.2, 0.8)
    win = (1 - P >= lo) & (1 - P <= hi)
    j = np.sort(J[win])
    if not len(j) or total <= 0:
        return g
    cum = np.cumsum(j) / j.sum()
    q16, jm, q84 = (j[min(np.searchsorted(cum, q), len(j) - 1)] for q in (0.16, 0.5, 0.84))
    w_px = total / jm * f
    g.width_um = w_px * um
    g.width_spread_um = (total / q16 - total / q84) / 2 * f * um
    if g.width_spread_um > 0.15 * g.width_um:
        g.warnings.append("The current density varies strongly between the voltage contacts, so one width does not "
                          "describe the channel. w/L is still right for these contacts.")
    pos = {l: d / total * w_px for l, d in drop.items()}      # length in image pixels

    n = max(2, len(order["A"]), len(order["B"]))
    if n > 5:
        g.warnings.append("More than 5 voltage contacts on one side: the lock-in program supports at most 5.")
        return g
    g.template = f"hb{n}"
    big, small = sorted("AB", key=lambda s: -len(order[s]))
    for i, l in enumerate(order[big]):
        g.names[l] = f"{big}{i + 1}"
    if order[small]:                                   # opposite contacts get the same number
        cost = np.abs(np.subtract.outer([pos[l] for l in order[small]], [pos[l] for l in order[big]]))
        for i, k in zip(*linear_sum_assignment(cost)):
            g.names[order[small][i]] = f"{small}{k + 1}"
    g.spacings_um = [(pos[b] - pos[a]) * um for a, b in zip(order[big], order[big][1:])]
    g.spacings_um += [0.0] * (n - 1 - len(g.spacings_um))
    rev = {v: k for k, v in g.names.items()}
    for i in range(1, n):                              # the lock-in program has one distance for both sides
        a, b = rev.get(f"{small}{i}"), rev.get(f"{small}{i + 1}")
        if a and b and g.spacings_um[i - 1] > 0:
            d = (pos[b] - pos[a]) * um
            if abs(d / g.spacings_um[i - 1] - 1) > 0.05:
                g.warnings.append(f"{small}{i}–{small}{i + 1} is {d:.2f} µm, but {big}{i}–{big}{i + 1} is "
                                  f"{g.spacings_um[i - 1]:.2f} µm. The lock-in program uses only the {big} value.")
    if px_nm <= 0:
        g.warnings.append("Pixel size is missing, so there are no dimensions yet.")
    return g


# --- export -----------------------------------------------------------------------------------------
def wiring_dict(name: str, g: Geometry, contacts: list[Contact], t_nm: float, holder: str, rot_deg: float = 0.0) -> dict:
    """Same structure as wiring.yaml / wirings/*.yaml of the lock-in program ("Laden …" in "Kontaktierung").
    measurements stays empty: the lock-in program then proposes its usual assignment."""
    n = int(g.template[2:])
    keys = ["I1", "I2"] + [f"{s}{i}" for s in "AB" for i in range(1, n + 1)]
    pad = {g.names[c.label]: c.pad for c in contacts if c.label in g.names}
    ang = (g.axis_deg + rot_deg + 180) % 360 - 180
    smp = {"name": name, "template": g.template, "width_um": round(float(g.width_um), 3), "length_um": 0.0,
           "thickness_nm": round(float(t_nm), 1), "pins": {k: pad.get(k) for k in keys},
           "breakout": {k: "" for k in keys}, "bdir": "+z",
           "place": {"x": 0.0, "y": 0.0, "ang": round(ang, 1)},
           "spacings_um": [round(float(x), 3) for x in g.spacings_um], "total_um": round(float(g.total_um), 3)}
    return {"samples": [smp], "holder": holder, "field": "+z", "measurements": []}


def write_wiring(path: str, d: dict, source: str = ""):
    """JSON is valid YAML, so the lock-in program reads the file and no yaml package is needed here."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# From SEM image {source}\n" + json.dumps(d, ensure_ascii=False, indent=1) + "\n")


def pad_problems(g: Geometry, contacts: list[Contact], holder: dict) -> list[str]:
    out, seen = [], {}
    for c in contacts:
        nm = g.names.get(c.label)
        if not nm:
            continue
        if c.pad is None:
            out.append(f"{nm} has no pad yet.")
        else:
            seen.setdefault(c.pad, []).append(nm)
            if c.pad in holder.get("therm", []):
                out.append(f"{nm} is on pad {c.pad}, which belongs to the thermometer.")
    return out + [f"Pad {p} is used by {', '.join(v)}." for p, v in seen.items() if len(v) > 1]


def save_project(path, img: SemImage, labels, cuts, contacts, params: dict, with_image: bool = True):
    """Without the image only the marked regions, thickness, contacts and pads are stored (a few kB)."""
    meta = {**params, "px_nm": img.px_nm, "tilt_deg": img.tilt_deg, "tilt_corrected": img.tilt_corrected,
            "path": img.path if with_image else os.path.basename(img.path), "contacts": [vars(c) for c in contacts]}
    d = {"image": (img.data * 255).astype(np.uint8), "cuts": cuts} if with_image else {}
    with open(path, "wb") as fh:
        np.savez_compressed(fh, labels=labels, meta=np.array(json.dumps(meta)), **d)


def load_project(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        labels = z["labels"].copy()
        if "image" in z.files:
            data, cuts = z["image"].astype(np.float32) / 255, z["cuts"].copy()
        else:                                       # model without image: plain grey instead
            data, cuts = np.where(labels > 0, 0.7, 0.15).astype(np.float32), np.zeros(labels.shape, bool)
        img = SemImage(data, meta.pop("px_nm"), meta.pop("tilt_deg"), meta.pop("tilt_corrected"), meta.pop("path"))
        contacts = [Contact(**c) for c in meta.pop("contacts")]
        return img, labels, cuts, contacts, meta


# --- 3D view ----------------------------------------------------------------------------------------
def render(height: np.ndarray, rgb: np.ndarray, az_deg: float, el_deg: float, size: tuple[int, int], zoom: float = 1.0):
    """Orthographic view of a height map (heights in pixels), drawn front to back with a floating horizon, so
    hidden parts are exact. Returns (image uint8 [h, w, 3], source index [h, w], -1 = background)."""
    W, H = size
    h0, w0 = height.shape
    sc = zoom * 0.92 * min(W, H * 1.25) / math.hypot(h0, w0)       # screen pixels per image pixel
    a, e = math.radians(az_deg), math.radians(el_deg)
    se, ce = math.sin(e), math.cos(e)
    n = int(math.hypot(h0, w0) * sc) + 2                          # depth rows
    v, x = np.mgrid[0:n, 0:W].astype(np.float32)
    v = (v - n / 2) / sc
    x = (x - W / 2) / sc
    c = np.rint(x * math.cos(a) + v * math.sin(a) + w0 / 2).astype(int)
    r = np.rint(-x * math.sin(a) + v * math.cos(a) + h0 / 2).astype(int)
    inside = (r >= 0) & (r < h0) & (c >= 0) & (c < w0)
    idx = np.where(inside, r * w0 + c, -1)
    z = np.where(inside, height.ravel()[idx], 0.0) * sc
    out = np.full((H, W, 3), 244, np.uint8)
    pick = np.full((H, W), -1, np.int64)
    flat = rgb.reshape(-1, 3)
    horizon = np.full(W, H, int)                                  # everything from here downwards is drawn
    top = np.rint(H / 2 + (np.arange(n)[:, None] - n / 2) * se - z * ce).astype(int)
    foot = np.rint(H / 2 + (np.arange(n)[:, None] - n / 2) * se).astype(int) + 1
    for k in range(n - 1, -1, -1):
        lo = np.maximum(top[k], 0)
        hi = np.minimum(horizon, foot[k])
        cols = np.nonzero((idx[k] >= 0) & (lo < hi))[0]
        if not len(cols):
            continue
        y0, y1 = lo[cols].min(), hi[cols].max()
        yy = np.arange(y0, y1)[:, None]
        m = (yy >= lo[cols]) & (yy < hi[cols])
        ry, rx = np.nonzero(m)
        src = idx[k][cols[rx]]
        col = flat[src].astype(np.float32)
        wall = (ry + y0) > top[k][cols[rx]] + 1
        col[wall] *= 0.6
        out[ry + y0, cols[rx]] = col.astype(np.uint8)
        pick[ry + y0, cols[rx]] = src
        horizon[cols] = np.minimum(horizon[cols], lo[cols])
    return out, pick


def find_lockin(start: str) -> str | None:
    """Folder of the lock-in program: next to this program or one level up."""
    d = os.path.abspath(start)
    for _ in range(5):
        p = os.path.join(d, "lockinprogram")
        if os.path.isfile(os.path.join(p, "lockin", "gui_wiring.py")):
            return p
        d = os.path.dirname(d)
    return None
