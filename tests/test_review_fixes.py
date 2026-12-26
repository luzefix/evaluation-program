"""Bugs found in the run-through of 2026-12-26 (as in the lab: growth ... database)."""

import numpy as np
import pytest

from evalprog.core.lsq import inv_normal
from evalprog.core import afm
from evalprog.core.ellipsometry import io as eio
from evalprog.core.xrd import io as xio


def test_inv_normal_keeps_small_columns():
    """Amplitudes in µV next to a time constant in s: pinv of J^T J dropped the small direction."""
    t = np.linspace(0, 3000, 400)
    J = np.c_[np.exp(-t / 600), 1e-7 * t * np.exp(-t / 600) / 600 ** 2, np.ones_like(t)]
    scale = np.array([1, 1e-7, 1])
    ref = np.linalg.inv((J / scale).T @ (J / scale)) / np.outer(scale, scale)
    assert np.allclose(inv_normal(J), ref, rtol=1e-6)
    assert inv_normal(np.c_[t, 0 * t])[1, 1] == 0


def test_ka2_is_never_fitted(tmp_path):
    p = tmp_path / "S1_theta-2theta hybrid monochromator.xy"
    p.write_text("\n".join(f"{20 + 0.01 * i:.2f} {100 + i % 7}" for i in range(200)))
    assert xio.load_scan(p).ka2_ratio == 0
    q = tmp_path / "S1_Parallel Mirror.xy"
    q.write_text(p.read_text())
    s = xio.load_scan(q)
    assert s.ka2_ratio == 0 and "parallel mirror" in s.meta["ka2"]


def test_roughness_error_matches_scatter_between_images():
    from scipy import ndimage
    rng = np.random.default_rng(0)
    im = [ndimage.gaussian_filter(rng.standard_normal((160, 160)), 4)[16:-16, 16:-16] for _ in range(60)]
    true = np.std([afm.roughness(z)["Sq"] for z in im])
    assert 0.7 < np.mean([afm.roughness_errors(z)["Sq"] for z in im]) / true < 1.4
    mask = np.zeros((128, 128), bool)
    mask[:40, :40] = True
    assert set(afm.roughness_errors(im[0], mask)) == {"Sq", "Sa", "Ssk", "Sku"}


def test_converted_and_headerless_ellipsometry_files(tmp_path):
    de = lambda *v: "\t".join(f"{x:.10f}".replace(".", ",") for x in v)
    head = ("Time [s]\tIntensity [a.u.]\tDelta [deg]\tPsi [deg]\tPhase_f [deg]\tPhase_2f [deg]\tIntf\tInt2f\t"
            "Current [A]\tPyrometer [°C]\tSyringe 1")
    p = tmp_path / "S1ConvWithoutDeposition.txt"
    p.write_text(head + "\n" + "\n".join(de(t, 2.0, 1, 1, 0, 180, 0.961196 * 0.01, 1.16014653 * 0.02, 50, 640, 0)
                                       for t in (0.0, 1.0, 2.0)), encoding="utf-8")
    d = eio.load_log(p).df
    assert np.allclose(d["R_f"], 0.02) and np.allclose(d["x_2f"], -0.02) and np.allclose(d["T"], 640)
    q = tmp_path / "dep_S1.txt"
    q.write_text("\n".join(de(t, 1e-3, 1e-2, 0.04, 0.17, 4.0) for t in (2.2, 2.3, 2.4)))
    d = eio.load_log(q).df
    assert len(d) == 3 and np.allclose(d["x_f"], 0.01) and np.allclose(d["I"], 4.0)
    q.write_text("\n".join(de(t, 1e-3, 1e-2, 0.04, 0.17) for t in (2.2, 2.3, 2.4)))
    with pytest.raises(ValueError, match="V_DC"):
        eio.load_log(q)


def test_entry_marked_by_hand(tmp_path):
    from evalprog.db import quality, store
    db = store.Database(tmp_path / "t.sqlite")
    mid = db.save_measurement(store.Measurement(sample="S1", technique="XRD", settings={"check": ["look at the peak"]}))
    assert quality.flagged(db) == {mid: ["look at the peak"]}
