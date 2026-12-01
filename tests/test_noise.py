import numpy as np
import pandas as pd
import pytest

from evalprog.core import noise as nz

from synth import write_noise_h5

FS = 1000.0


def _white(n, level, seed=0):
    """White noise with one-sided PSD = level (V²/Hz) around 1 mV."""
    return 1e-3 + np.random.default_rng(seed).normal(0, np.sqrt(level * FS / 2), n)


def test_white_level_line_and_blocks(tmp_path):
    n = 400_000
    t = np.arange(n) / FS
    x = _white(n, 1e-14) + 2e-6 * np.sin(2 * np.pi * 21.0 * t)      # |771 − 15·50| Hz
    p = tmp_path / "n.h5"
    write_noise_h5(p, {"DEV1_d0": (x, np.zeros(n))}, FS)
    nf = nz.open_noise(p)
    assert nf.channels["DEV1_d0"].fs == pytest.approx(FS)
    # small blocks: the result must not depend on the block size
    a = nz.analyse(p, "DEV1_d0", "x", segment_s=10, block=50_000)
    b = nz.analyse(p, "DEV1_d0", "x", segment_s=10, block=1 << 20)
    assert a.nperseg == 8192 and a.n_seg == b.n_seg == (n - 8192) // 4096 + 1
    assert np.allclose(a.psd, b.psd, rtol=1e-9)
    f, S, e = nz.view(a)
    band = (f > 50) & (f < 400)
    assert np.mean(S[band]) == pytest.approx(1e-14, rel=0.02)
    # relative error per bin ≈ 1/sqrt(K_eff), and the scatter agrees with it
    assert np.std(S[band] / 1e-14) == pytest.approx(1 / np.sqrt(a.k_eff), rel=0.15)
    I = nz.integrate(f, S, e, 100, 300)
    assert I["P"] == pytest.approx(200 * 1e-14, rel=0.02)
    lines = nz.find_lines(a, 10)
    assert any(abs(ln["f"] - 21) < 0.2 and "15×50" in ln["label"] for ln in lines)
    assert a.mean == pytest.approx(1e-3, rel=1e-3)


def test_gap_restarts_segments(tmp_path):
    n = 200_000
    x = _white(n, 1e-14, 1)
    p = tmp_path / "gap.h5"
    write_noise_h5(p, {"DEV1_d0": (x, x)}, FS, gap_at=120_000, gap_s=3.0)
    sp = nz.analyse(p, "DEV1_d0", "x", segment_s=8.192)   # 8192 samples, step 4096
    assert sp.gaps == 1 and sp.gap_time_s == pytest.approx(3.0, abs=0.01)
    # segments only inside the two continuous pieces
    assert sp.n_seg == (120_000 - 8192) // 4096 + 1 + (80_000 - 8192) // 4096 + 1
    assert sp.n_samples == n


def test_csv_equals_h5(tmp_path):
    n = 120_000
    x, y = _white(n, 1e-14, 2), _white(n, 4e-14, 3)
    p = tmp_path / "n.h5"
    write_noise_h5(p, {"DEV1_d0": (x, y)}, FS)
    c = tmp_path / "n.csv"
    pd.DataFrame({"t": 1000 + np.arange(n) / FS, "DEV1_d0_x": x, "DEV1_d0_y": y}).to_csv(c, index=False,
                                                                                          float_format="%.17g")
    nf = nz.open_noise(c)
    assert "DEV1_d0" in nf.channels and nf.n_estimated
    for which in ("x", "r"):
        a = nz.analyse(p, "DEV1_d0", which, segment_s=4)
        b = nz.analyse(c, "DEV1_d0", which, segment_s=4, block=30_000)
        assert a.n_seg == b.n_seg
        assert np.allclose(a.psd, b.psd, rtol=1e-6)


def test_compare_and_fit(tmp_path):
    n = 300_000
    p1, p2, p3 = tmp_path / "m.h5", tmp_path / "r.h5", tmp_path / "r2.h5"
    write_noise_h5(p1, {"D_d0": (_white(n, 2e-14, 4), np.zeros(n))}, FS, label="meas")
    write_noise_h5(p2, {"D_d0": (_white(n, 1e-14, 5), np.zeros(n))}, FS, label="ref", reference=1)
    write_noise_h5(p3, {"D_d0": (_white(n, 1e-14, 6), np.zeros(n))}, FS, label="ref2", reference=1)
    m, r, r2 = (nz.view(nz.analyse(p, "D_d0", "x", segment_s=4)) for p in (p1, p2, p3))
    c = nz.compare(m, r, 1, 400, 20)
    assert c["mean_ratio"] == pytest.approx(2.0, rel=0.05)
    assert c["p"] < 1e-6 and c["sigma"] > 10
    same = nz.compare(r2, r, 1, 400, 20)
    assert same["p"] > 1e-3 and abs(same["sigma"]) < 4
    # power law fit on an analytic spectrum
    f = np.linspace(0.01, 100, 20000)
    S = 1e-12 / f ** 1.2 + 1e-14
    e = 0.02 * S
    ft = nz.fit_power_law(f, S, e, 0.02, 80)
    assert ft["ok"] and ft["alpha"] == pytest.approx(1.2, abs=0.01)
    assert ft["A"] == pytest.approx(1e-12, rel=0.02) and ft["W"] == pytest.approx(1e-14, rel=0.05)


def test_filter_correction_and_normalisation(tmp_path):
    n = 200_000
    p = tmp_path / "n.h5"
    write_noise_h5(p, {"DEV1_d0": (_white(n, 1e-14, 7), np.zeros(n))}, FS,
                   settings={"DEV1": [{"timeconstant": 0.01, "order": 2, "rate": FS}]})
    sp = nz.analyse(p, "DEV1_d0", "x", segment_s=4)
    assert sp.bandwidth == pytest.approx(np.sqrt(2 ** 0.5 - 1) / (2 * np.pi * 0.01))
    f, S, _ = nz.view(sp, correct_filter=True)
    g = sp.filter_gain(f)
    assert np.isnan(S[g < 0.01]).all() and np.isfinite(S[g > 0.5]).all()
    fn, Sn, _ = nz.view(sp, normalise=True)
    assert np.allclose(Sn * sp.mean ** 2, nz.view(sp)[1])


def test_cancel(tmp_path):
    n = 300_000
    p = tmp_path / "n.h5"
    write_noise_h5(p, {"DEV1_d0": (_white(n, 1e-14), np.zeros(n))}, FS)
    with pytest.raises(nz.Cancelled):
        nz.analyse(p, "DEV1_d0", "x", segment_s=1, block=10_000, cancel=lambda: True)
