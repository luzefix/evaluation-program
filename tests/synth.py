"""Synthetic data files for tests and demos."""

from pathlib import Path

import numpy as np

from evalprog.core.rsm.analysis import angles_to_q, expected_q, pv2d, q_to_angles
from evalprog.core.xrd.peaks import bragg_two_theta, ka2_position, pseudo_voigt
from evalprog.materials import get_film, get_substrate


def xrd_scan(substrate, z=0.05, height_um=50.0, film_c=3.95, seed=1):
    rng = np.random.default_rng(seed)
    x = np.arange(15, 110, 0.005)
    y = np.full_like(x, 20.0)
    D = np.degrees(-2 * height_um * 1e-3 / 240.0)
    shift = lambda tt: z + D * np.cos(np.radians(tt) / 2)
    for n, d, _ in substrate.reflections():
        tt = bragg_two_theta(d)
        if np.isfinite(tt) and tt < 108:
            c1 = tt + shift(tt)
            y += pseudo_voigt(x, c1, 2e5 / n, 0.02, 0.6) + pseudo_voigt(x, ka2_position(c1), 1e5 / n, 0.02, 0.6)
    if film_c:
        for l in (1, 2, 3, 4):
            tt = bragg_two_theta(film_c / l)
            if tt < 108:
                c1 = tt + shift(tt)
                y += pseudo_voigt(x, c1, 3000 / l, 0.15, 0.3) + pseudo_voigt(x, ka2_position(c1), 1500 / l, 0.15, 0.3)
    return x, rng.poisson(y).astype(float)


def write_xy(path, x, y):
    np.savetxt(path, np.column_stack([x, y]), fmt="%.4f")


def rsm_grid(d_tt=0.03, d_om=0.12, seed=2):
    sub = get_substrate("SrTiO3", "(001)")
    film = get_film("SrRuO3")
    hkl = (1, 0, 3)
    a_s = sub.inplane_spacing()
    nu = film.poisson
    c_f = film.c - 2 * nu / (1 - nu) * (a_s - film.a)
    qs = expected_q(hkl, a_s, sub.d_oop, sign=-1)
    qf = expected_q(hkl, a_s, c_f, sign=-1)
    tt0, om0 = q_to_angles(*qs)
    tt = np.arange(tt0 - 2.5, tt0 + 1.0, 0.01)
    offs = np.arange(-0.8, 0.8, 0.01)
    TT, OF = np.meshgrid(tt, offs)
    OM = TT / 2 + (om0 - tt0 / 2) + OF
    qx, qz = angles_to_q(TT, OM)
    I = pv2d(qx, qz, 1e5, *qs, 0.0015, 0.0015, 0.0, 0.5) + pv2d(qx, qz, 3e3, *qf, 0.004, 0.012, 0.0, 0.4) + 5
    I = np.random.default_rng(seed).poisson(I).astype(float)
    return TT + d_tt, OM + d_om, I, qf


def write_xrdml_map(path, TT, OM, I):
    scans = []
    for i in range(TT.shape[0]):
        scans.append(
            '<scan scanAxis="2Theta-Omega"><dataPoints>'
            f'<positions axis="2Theta" unit="deg"><startPosition>{TT[i, 0]:.5f}</startPosition>'
            f'<endPosition>{TT[i, -1]:.5f}</endPosition></positions>'
            f'<positions axis="Omega" unit="deg"><startPosition>{OM[i, 0]:.5f}</startPosition>'
            f'<endPosition>{OM[i, -1]:.5f}</endPosition></positions>'
            '<commonCountingTime unit="seconds">1</commonCountingTime>'
            f'<intensities unit="counts">{" ".join(str(int(v)) for v in I[i])}</intensities>'
            '</dataPoints></scan>')
    path.write_text('<?xml version="1.0"?><xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.5">'
                    '<xrdMeasurement><usedWavelength><kAlpha1 unit="Angstrom">1.5405980</kAlpha1>'
                    '<kAlpha2 unit="Angstrom">1.5444260</kAlpha2><ratioKAlpha2KAlpha1>0.5</ratioKAlpha2KAlpha1>'
                    '</usedWavelength>' + "".join(scans) + '</xrdMeasurement></xrdMeasurements>')


def write_qd_sc(path, tc=30.0):
    T = np.r_[np.linspace(60, 2, 600), np.linspace(2, 60, 600) + 0.2]
    t = np.arange(T.size) * 2.0
    R1 = (100 + 0.5 * T) / (1 + np.exp(-(T - tc) / 0.25))
    R2 = 2 * R1
    lines = ["[Header]", "; ETO", "[Data]",
             "Comment,Time Stamp (sec),Temperature (K),Magnetic Field (Oe),Resistance Ch1 (Ohms),Resistance Ch2 (Ohms)"]
    lines += [f",{a},{b},0,{c},{d}" for a, b, c, d in zip(t, T, R1, R2)]
    path.write_text("\n".join(lines))


LOCKIN_HEADER = ("1.000,_Harm_,317.000,_Hz_,0.30000000,_V_,j= ,4102844.639,_Orders=_,,0.000,°,A=,8.0,"
                 "I=,{I},R=,9140.000")


def write_lockin_sweep(path, T=10.0, I=1e-5, bmax=90000.0, step=50.0, r0=100.0, hall=2e-6, mr=1e-9,
                       v2=3e-11, v3=1e-12, seed=0):
    """Field loop +Bmax -> -Bmax -> +Bmax (Oe) as written by the LabVIEW program."""
    rng = np.random.default_rng(seed)
    down = np.arange(bmax, -bmax - step / 2, -step)
    B = np.r_[down, down[::-1][1:]]
    # anomalous-Hall-like loop with coercive field 1000 Oe (down: switches at -Bc, up: at +Bc)
    bc = np.r_[np.full(down.size, -1000.0), np.full(down.size - 1, 1000.0)]
    n = B.size
    t = np.arange(n) * 0.5
    V1 = I * (r0 + mr * B ** 2 + hall * B + 0.05 * np.tanh((B - bc) / 500))
    V2 = v2 * B
    V3 = v3 * (1 + 1e-10 * B ** 2)
    cols = [t, np.full(n, T) + rng.normal(0, 0.005, n), B, np.zeros(n), np.full(n, 317.0),
            V1 + rng.normal(0, 1e-9, n), np.zeros(n), np.zeros(n), V2 + rng.normal(0, 1e-12, n),
            V3, 0.2 * V3, np.full(n, I), np.zeros(n)]
    lines = [LOCKIN_HEADER.format(I=I)]
    lines += ["\t".join(f"{c[i]:.10g}" for c in cols) for i in range(n)]
    path.write_text("\n".join(lines))


def write_lockin_rt(path, I=1e-5, r0=50.0, slope=5.0, T0=10.0):
    """R(T) at zero field: R = r0 + slope*T, centred so that R(T0) = r0 + slope*T0."""
    T = np.linspace(2, 30, 400)
    n = T.size
    cols = [np.arange(n) * 1.0, T, np.zeros(n), np.zeros(n), np.full(n, 317.0),
            I * (r0 + slope * T), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
            np.full(n, I), np.zeros(n)]
    lines = [LOCKIN_HEADER.format(I=I)]
    lines += ["\t".join(f"{c[i]:.10g}" for c in cols) for i in range(n)]
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- AFM


def afm_terraces(n=256, size_nm=2000.0, step=0.3905, terrace_nm=250.0, tilt=(2e-3, -1e-3),
                 row_sigma=0.3, scars=((60, 0.8), (150, -0.6)), pits=8, seed=0):
    """Vicinal surface: terraces of width terrace_nm (steps along x), plus an
    instrument tilt, random line offsets, two scars and some pits (2 nm deep).
    Returns (z_measured, z_true_levelled) in nm."""
    rng = np.random.default_rng(seed)
    dx = size_nm / n
    y, x = np.mgrid[:n, :n] * dx
    edge = x + 40 * np.sin(2 * np.pi * y / size_nm)        # meandering step edges
    true = -step * np.floor(edge / terrace_nm)
    for _ in range(pits):
        cx, cy = rng.uniform(0, size_nm, 2)
        true = np.where((x - cx) ** 2 + (y - cy) ** 2 < 30.0 ** 2, true - 2.0, true)
    z = true + tilt[0] * x + tilt[1] * y + rng.normal(0, 0.02, true.shape)
    z += rng.normal(0, row_sigma, n)[:, None]
    for row, h in scars:
        z[row, n // 4: n // 4 + n // 3] += h
    return z, true


def write_nanoscope(path, channels, size_nm=2000.0, zsens=7.471396):
    """Minimal NanoScope v9 file. channels: list of (name, z_nm) with 32-bit data
    and 'Bytes/pixel: 2' in the header, as written by NanoScope 9."""
    ny, nx = channels[0][1].shape
    zscale_v = 10.0
    lsb_nm = zscale_v / 65536 * zsens
    header_len = 8192
    blocks = []
    off = header_len
    for name, _ in channels:
        blocks.append(
            "\\*Ciao image list\r\n"
            f"\\Data offset: {off}\r\n\\Data length: {nx * ny * 4}\r\n\\Bytes/pixel: 2\r\n"
            f"\\Samps/line: {nx}\r\n\\Number of lines: {ny}\r\n"
            f"\\Scan Size: {size_nm / 1e3:g} {size_nm / 1e3:g} ~m\r\n\\Line Direction: Retrace\r\n"
            f'\\@2:Image Data: S [{name}] "{name}"\r\n'
            f"\\@2:Z scale: V [Sens. Zsens] (0.006713867 V/LSB) {zscale_v} V\r\n")
        off += nx * ny * 4
    head = ("\\*File list\r\n\\Version: 0x09700106\r\n\\Data length: 8192\r\n"
            "\\*Ciao scan list\r\n"
            f"\\Scan Size: {size_nm:g} nm\r\n\\Samps/line: {nx}\r\n\\Lines: {ny}\r\n"
            f"\\@Sens. Zsens: V {zsens} nm/V\r\n" + "".join(blocks) + "\\*File list end\r\n")
    hb = head.encode("latin-1")
    hb += b"\x00" * (header_len - len(hb))
    data = b"".join(np.flipud(np.round(z / lsb_nm)).astype("<i4").tobytes() for _, z in channels)
    Path(path).write_bytes(hb + data)
    return lsb_nm


# ---------------------------------------------------------------- lock-in program (ZI) files
def zi_loop_table(n_down=60, I1=2.5e-6, I2=1.25e-6, R=48.0, Rxy0=0.02, seed=0):
    """Rows like the 'data' table of the lock-in program: idle rows (phase 0), a field
    loop +2 T → −2 T → +2 T with settling (2) and averaging (3) rows, then the same loop
    with a second excitation current. Two lock-ins: DEV1 (xx, current on d3) and DEV2 (xy)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    B = np.concatenate([np.linspace(2, -2, n_down), np.linspace(-2, 2, n_down)])
    rows = []
    t = 1.7e9
    for k in range(3):                               # idle
        rows.append(dict(H=2.0, phase=0, I=I1)); t += 1
    for I in (I1, I2):
        for b in B:
            rows.append(dict(H=b, phase=2, I=I))      # settling: wrong value
            for _ in range(3):
                rows.append(dict(H=b, phase=3, I=I))
    out = []
    for i, r in enumerate(rows):
        b, I = r["H"], r["I"]
        good = r["phase"] == 3
        Rxx = R * (1 + 0.01 * b ** 2) * (1 if good else 1.5)
        Rxy = Rxy0 * b + 0.001 * np.sign(b)
        row = {"time": t + i, "t_rel": float(i), "T_K": 1.8 + rng.normal(0, 1e-3), "H_T": b,
               "T_set_K": np.nan, "H_set_T": b, "angle_deg": 90.0, "angle_set_deg": np.nan, "f_Hz": 771.0,
               "ppms_age_s": 1.0, "step": i // 4, "phase": float(r["phase"])}
        for dev, Rv in (("DEV1", Rxx), ("DEV2", Rxy)):
            row[f"{dev}_d0_x"] = Rv * I + rng.normal(0, 1e-9)
            row[f"{dev}_d0_y"] = rng.normal(0, 1e-9)
            row[f"{dev}_d1_x"] = 1e-3 * Rv * I
            row[f"{dev}_d1_y"] = 0.0
            row[f"{dev}_d2_x"] = 1e-4 * Rv * I
            row[f"{dev}_d2_y"] = 0.0
            row[f"{dev}_R1_x"] = Rv
            row[f"{dev}_rho1_x"] = Rv * 1.8e-8
        row["DEV1_d3_x"] = I
        row["DEV1_d3_y"] = 0.0
        out.append(row)
    return pd.DataFrame(out)


def write_zi_h5(path, df, devices_config=True):
    import json
    import h5py
    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        for c in df.columns:
            g.create_dataset(c, data=df[c].to_numpy(float), chunks=True)
        cfg = {"lockins": {"devices": [
            {"serial": "DEV1", "enabled": True, "label": "MFLI 1 (Leader)", "n_demods": 4,
             "harmonics": {"voltage_demods": [0, 1, 2], "current_demod": 3, "role": "xx"}},
            {"serial": "DEV2", "enabled": True, "label": "MFLI 2", "n_demods": 4,
             "harmonics": {"voltage_demods": [0, 1, 2], "current_from": "DEV1_d3", "role": "xy"}}]}}
        if devices_config:
            f.attrs["config"] = json.dumps(cfg)
        f.attrs["lockin_settings"] = json.dumps({"DEV1": [{"timeconstant": 0.03, "order": 4}]})
        f.attrs["mode"] = "stepRH"


def write_noise_h5(path, channels, fs, label="test", reference=0, conditions=None, settings=None,
                   gap_at=None, gap_s=0.0):
    """channels: dict name -> (x, y) arrays. Optional time gap after sample gap_at."""
    import json
    import h5py
    with h5py.File(path, "w") as f:
        f.attrs["kind"] = "noise_spectrum"
        f.attrs["label"] = label
        f.attrs["reference"] = reference
        f.attrs["conditions"] = json.dumps(conditions or {"T_K": 2.0, "H_T": 0.1, "f_Hz": 771.0, "I_A": 1e-6})
        f.attrs["settings"] = json.dumps(settings or {})
        for name, (x, y) in channels.items():
            n = len(x)
            t = 1000.0 + np.arange(n) / fs
            if gap_at is not None:
                t[gap_at:] += gap_s
            g = f.create_group(name)
            g.create_dataset("t", data=t, chunks=(4096,), compression="gzip")
            g.create_dataset("x", data=x, chunks=(4096,), compression="gzip")
            g.create_dataset("y", data=y, chunks=(4096,), compression="gzip")


# ------------------------------------------------------------------ TEM
def write_dm(path, data, scale=0.02, units="nm", name="HAADF", version=4, voltage=200000.0, mag=8e6,
             extra_images=()):
    """Minimal Gatan DigitalMicrograph file (DM3 or DM4) with a thumbnail and the image
    ``data`` (2D, or 3D spectrum image with energy as the first numpy axis). ``scale``:
    one value for all axes or a list per DM axis (x first) of (scale, units)."""
    import struct

    v4 = version == 4
    N = ">Q" if v4 else ">I"

    def tag_data(name, info, payload):
        body = b"%%%%" + struct.pack(N, len(info)) + b"".join(struct.pack(N, i) for i in info) + payload
        return b"\x15" + struct.pack(">H", len(name)) + name.encode("latin-1") + \
            (struct.pack(">Q", len(body)) if v4 else b"") + body

    def tag_group(name, entries):
        body = b"\x00\x00" + struct.pack(N, len(entries)) + b"".join(entries)
        return b"\x14" + struct.pack(">H", len(name)) + name.encode("latin-1") + \
            (struct.pack(">Q", len(body)) if v4 else b"") + body

    def f32(name, v):
        return tag_data(name, [6], struct.pack("<f", v))

    def u32(name, v):
        return tag_data(name, [5], struct.pack("<I", v))

    def text(name, s):
        raw = s.encode("utf-16-le")
        return tag_data(name, [20, 4, len(s)], raw)

    def image(idx, arr, dtype_code, cal, nm, tags):
        arr = np.ascontiguousarray(arr)
        dims = list(arr.shape[::-1])
        etype = {np.dtype("<f4"): 6, np.dtype("<u4"): 5, np.dtype("<u2"): 4, np.dtype("<i2"): 2}[arr.dtype]
        calib = [tag_group("", [f32("Origin", 0.0), f32("Scale", s), text("Units", u)]) for s, u in cal]
        img_data = tag_group("ImageData", [
            tag_group("Calibrations", [tag_group("Dimension", calib)]),
            tag_data("Data", [20, etype, arr.size], arr.astype(arr.dtype.newbyteorder("<")).tobytes()),
            u32("DataType", dtype_code),
            tag_group("Dimensions", [u32("", d) for d in dims])])
        return tag_group("", [img_data, tag_group("ImageTags", tags), text("Name", nm)])

    data = np.asarray(data)
    if np.isscalar(scale):
        cal = [(scale, units)] * data.ndim
    else:
        cal = list(scale)
    mic = tag_group("Microscope Info", [f32("Voltage", voltage), f32("Indicated Magnification", mag),
                                        text("Operation Mode", "SCANNING")])
    thumb = image(0, np.zeros((4, 4), "<u4"), 23, [(1.0, "")] * 2, "thumb", [])
    imgs = [thumb, image(1, data.astype("<f4"), 2, cal, name, [mic])]
    for k, (arr, cal_k, nm) in enumerate(extra_images, 2):
        imgs.append(image(k, np.asarray(arr, "<f4"), 2, cal_k, nm, [mic]))
    root = b"\x00\x00" + struct.pack(N, 1) + tag_group("ImageList", imgs)
    head = struct.pack(">i", version) + (struct.pack(">Q", len(root)) if v4 else struct.pack(">I", len(root))) + \
        struct.pack(">i", 1)
    Path(path).write_bytes(head + root + b"\x00" * 8)


def tem_cross_section(nx=512, ny=384, px=0.04, angle_deg=0.0, film=(7.0, 17.0),
                      sub=(0.390, 0.390), film_rep=(0.404, 0.392), width=0.3, seed=3):
    """Synthetic HAADF cross section: substrate (repeat ⟂, ∥ = ``sub`` nm), film between
    ``film`` (nm along the normal, normal at ``angle_deg`` from +x towards +y) with
    repeats ``film_rep`` and brighter atoms, an amorphous cap above the film. Interfaces
    are blurred with an erf of sigma ``width`` / 2.563 (10–90 % = width)."""
    from scipy import ndimage, special
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[0:ny, 0:nx] + 0.5) * px
    th = np.radians(angle_deg)
    s = x * np.cos(th) + y * np.sin(th)
    t = -x * np.sin(th) + y * np.cos(th)
    s0 = s.min()
    s = s - s0
    sig = width / 2.5631
    step = lambda pos: 0.5 * (1 + special.erf((s - pos) / (np.sqrt(2) * sig)))
    w_film = step(film[0]) - step(film[1])
    w_cap = step(film[1])
    w_sub = 1 - step(film[0])

    def lattice(pp, pt):
        # atoms: product of cosines raised to a power -> sharp maxima on a rectangular grid
        # (phase of the planes continuous through the interface: s measured in units of the repeat)
        return (0.5 * (1 + np.cos(2 * np.pi * s / pp)) * 0.5 * (1 + np.cos(2 * np.pi * t / pt))) ** 3

    img = 1.0 * w_sub * (0.3 + lattice(*sub)) + 1.4 * w_film * (0.3 + lattice(*film_rep))
    blob = ndimage.gaussian_filter(rng.normal(size=(ny, nx)), 0.4 / px)
    img += w_cap * (0.25 + 0.6 * blob / blob.std() * 0.1)
    img = ndimage.gaussian_filter(img, 0.04 / px)
    img = rng.poisson(np.clip(img, 0, None) * 400).astype(np.float32)
    return img
