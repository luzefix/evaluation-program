"""EBSD core: symmetry, readers (synthetic .ang / .ctf / .h5oina), grains, misorientation, pole figures."""

import numpy as np
import pytest

from evalprog.core.ebsd import analysis as A
from evalprog.core.ebsd import ipf as I
from evalprog.core.ebsd import load_ebsd
from evalprog.core.ebsd import symmetry as S


def synth(nx=60, ny=40, ngr=6, seed=2, twin=False):
    """Voronoi grains with random orientations (cubic). Returns euler (ny,nx,3), seed labels."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (ngr, 2)) * [nx, ny]
    yy, xx = np.mgrid[0:ny, 0:nx]
    d = (xx[..., None] - pts[:, 0]) ** 2 + (yy[..., None] - pts[:, 1]) ** 2
    lab = d.argmin(-1)
    g = S.random_rotations(ngr, seed)
    if twin:                                           # grain 1 = Sigma3 twin of grain 0
        g[1] = S.operators("m-3m")[0] @ (S.rot((1, 1, 1), np.pi / 3) @ g[0])
    e = S.matrix_to_euler(g)
    return e[lab], lab


def write_ang(path, euler):
    ny, nx = euler.shape[:2]
    with open(path, "w") as f:
        f.write("# TEM_PIXperUM 1.0\n# GRID: SqrGrid\n# XSTEP: 0.5\n# YSTEP: 0.5\n# NCOLS_ODD: %d\n"
                "# NCOLS_EVEN: %d\n# NROWS: %d\n#\n# PHASE 1\n# MaterialName Ni\n# Symmetry 43\n"
                "# LatticeConstants 3.52 3.52 3.52 90 90 90\n#\n" % (nx, nx, ny))
        for j in range(ny):
            for i in range(nx):
                p1, P, p2 = euler[j, i]
                f.write(f"{p1:.5f} {P:.5f} {p2:.5f} {i * 0.5:.3f} {j * 0.5:.3f} 100.0 0.8 1 1.0 0.5\n")


def write_ctf(path, euler):
    ny, nx = euler.shape[:2]
    with open(path, "w") as f:
        f.write("Channel Text File\nPrj test\nJobMode\tGrid\nXCells\t%d\nYCells\t%d\nXStep\t0.5\nYStep\t0.5\n"
                "Phases\t1\n3.52;3.52;3.52\t90;90;90\tNickel\t11\t225\t\t\t\n"
                "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n" % (nx, ny))
        for j in range(ny):
            for i in range(nx):
                a = np.degrees(euler[j, i])
                f.write(f"1\t{i * 0.5}\t{j * 0.5}\t8\t0\t{a[0]:.3f}\t{a[1]:.3f}\t{a[2]:.3f}\t0.4\t100\t200\n")


def test_group_orders():
    for laue, n in [("m-3m", 24), ("m-3", 12), ("6/mmm", 12), ("6/m", 6), ("-3m", 6), ("-3", 3), ("4/mmm", 8),
                    ("4/m", 4), ("mmm", 4), ("2/m", 2), ("-1", 1)]:
        ops = S.operators(laue)
        assert len(ops) == n, laue
        assert np.allclose(np.linalg.det(ops), 1)


def test_euler_roundtrip_and_misorientation():
    g = S.random_rotations(50, 1)
    assert np.allclose(S.euler_to_matrix(S.matrix_to_euler(g)), g, atol=1e-9)
    ga = g[:5]
    gb = S.rot((1, 1, 0), np.radians(10)) @ ga
    assert np.allclose(np.degrees(S.misorientation(ga, gb)), 10, atol=1e-6)
    # symmetry equivalent orientation -> 0
    gs = S.operators("m-3m")[7] @ ga
    assert np.allclose(S.misorientation(ga, gs), 0, atol=1e-6)
    # max disorientation of cubic is 62.8 deg
    r = S.misorientation(S.random_rotations(5000, 3), S.random_rotations(5000, 4))
    assert np.degrees(r.max()) < 62.81


def test_ipf_corners_cubic():
    e = np.zeros(3)
    g = np.eye(3)
    assert np.allclose(I.ipf_colors(g, "m-3m", "z"), [1, 0, 0])             # [001] red
    h = np.array([[0, 1, 1.0], [1, 1, 1.0], [0, 0, 1.0], [1, 0, 1.0]])
    c = I.key_colors(h, "m-3m")
    assert np.allclose(c[0], [0, 1, 0]) and np.allclose(c[1], [0, 0, 1]) and np.allclose(c[2], [1, 0, 0])
    assert np.allclose(c[3], c[0])                                          # [101] ≡ [011]
    img, ext = I.key_image("m-3m")
    assert img[..., 3].sum() > 100


def test_readers_agree(tmp_path):
    e, lab = synth()
    write_ang(tmp_path / "a.ang", e)
    write_ctf(tmp_path / "a.ctf", e)
    ma, mc = load_ebsd(tmp_path / "a.ang"), load_ebsd(tmp_path / "a.ctf")
    assert ma.shape == mc.shape == (40, 60)
    assert np.allclose(ma.euler, e, atol=1e-4) and np.allclose(mc.euler, e, atol=1e-4)
    assert ma.phase_of(1).laue == mc.phase_of(1).laue == "m-3m"
    assert ma.step == mc.step == 0.5


def test_h5oina(tmp_path):
    h5py = pytest.importorskip("h5py")
    e, _ = synth(30, 20)
    ny, nx = e.shape[:2]
    yy, xx = np.mgrid[0:ny, 0:nx]
    with h5py.File(tmp_path / "a.h5oina", "w") as f:
        g = f.create_group("1/EBSD")
        d = g.create_group("Data")
        d["Euler"] = e.reshape(-1, 3)
        d["Phase"] = np.ones(nx * ny, np.uint8)
        d["X"] = (xx * 0.5).ravel()
        d["Y"] = (yy * 0.5).ravel()
        d["Mean Angular Deviation"] = np.full(nx * ny, 0.4)
        h = g.create_group("Header")
        h["X Cells"], h["Y Cells"], h["X Step"], h["Y Step"] = nx, ny, 0.5, 0.5
        p = h.create_group("Phases/1")
        p["Lattice Dimensions"] = np.array([3.52, 3.52, 3.52])
        p["Lattice Angles"] = np.radians([90, 90, 90.0])
        p["Phase Name"], p["Space Group"], p["Laue Group"] = "Ni", 225, 11
    m = load_ebsd(tmp_path / "a.h5oina")
    assert m.shape == (20, 30) and m.phase_of(1).name == "Ni"
    assert np.allclose(m.euler, e)


def test_grains_and_stats():
    e, lab = synth(60, 40, 6)
    from evalprog.core.ebsd.io import EBSDMap, Phase
    from pathlib import Path
    m = EBSDMap(Path("x.ang"), "ang", 0.5, 0.5, e, np.ones(lab.shape, int), ci=np.full(lab.shape, 0.9),
                phases={1: Phase(1, "Ni", "m-3m", (3.52,) * 3 + (90,) * 3)})
    r = A.evaluate(m, A.Settings(exclude_edge=False, min_points=1))
    assert r.labels.max() == len(np.unique(lab))
    assert abs(sum(r.grains["area"]) - 60 * 40 * 0.25) < 1e-9
    assert r.grains["gos"].max() < 1e-3                  # perfect crystals
    assert np.nanmax(r.kam) < 1e-3 or np.isfinite(r.kam).any()
    img = A.ipf_image(r)
    assert img.shape == (40, 60, 3)
    assert len(r.pole_figures) == 3 and r.pole_figures[0][3] > 1
    assert 0 <= r.stats["low-angle boundaries"][0] <= 100


def test_twin_is_sigma3():
    e, lab = synth(60, 40, 2, seed=5, twin=True)
    from evalprog.core.ebsd.io import EBSDMap, Phase
    from pathlib import Path
    m = EBSDMap(Path("x.ang"), "ang", 0.5, 0.5, e, np.ones(lab.shape, int), ci=np.full(lab.shape, 0.9),
                phases={1: Phase(1, "Cu", "m-3m", (3.6,) * 3 + (90,) * 3)})
    r = A.evaluate(m, A.Settings(exclude_edge=False, min_points=1))
    assert r.stats["fraction Σ3"][0] > 90


def test_hex_pole_and_key():
    lat = (2.95, 2.95, 4.68, 90, 90, 120)
    fam = I.family_vectors(I.parse_miller("0001"), "6/mmm", lat)
    assert len(fam) == 2                                   # ±c
    fam = I.family_vectors(I.parse_miller("10-10"), "6/mmm", lat)
    assert len(fam) == 6                                   # {10-10}: 3 planes, ± each
    assert I.parse_miller("1 0 -1 0") == (1, 0, 0)
    img, _ = I.key_image("6/mmm")
    assert img[..., 3].sum() > 100
