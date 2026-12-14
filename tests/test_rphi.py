"""R(φ) angle scans (AMR / planar Hall effect): detection, Fourier fit, results – synthetic data only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evalprog.core import harmonics as hh


def _scan(n=360, R0=100.0, A2=2.0, phi2=20.0, A1=0.0, I=1e-5, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    phi = np.linspace(0, 358, n)
    R = R0 + A2 * np.cos(np.deg2rad(2 * (phi - phi2))) + A1 * np.cos(np.deg2rad(phi - 70)) + noise * rng.normal(size=n)
    df = pd.DataFrame({hh.TEMP_COL: 10.0 + 0.005 * rng.normal(size=n), hh.FIELD_COL: np.full(n, 90000.0),
                       hh.ANGLE_COL: phi, hh.RE1: R * I, "Re I [A]": I, "Im I [A]": 0.0})
    return df, {"I": I, "f_Hz": 317.0}


def test_classify_angle_scan():
    df, _ = _scan()
    assert hh.classify(df, 10.0) == "rphi"


def test_classify_rt_unchanged():
    df, _ = _scan()
    df[hh.ANGLE_COL] = 0.0
    df[hh.TEMP_COL] = np.linspace(2, 300, len(df))
    assert hh.classify(df, 10.0) == "rt"


def test_fit_recovers_amr_parameters():
    df, _ = _scan(noise=0.02)
    fit = hh.fit_rphi(df[hh.ANGLE_COL], df[hh.RE1] / 1e-5, (2,))
    assert fit["c0"] == pytest.approx(100.0, abs=0.01)
    assert fit["A"][2] == pytest.approx(2.0, abs=0.02)
    assert fit["phi0"][2] == pytest.approx(20.0, abs=0.5)
    assert fit["R2"] > 0.99


def test_fit_with_first_order_and_results():
    df, _ = _scan(A1=0.5)
    fit = hh.fit_rphi(df[hh.ANGLE_COL], df[hh.RE1] / 1e-5, (1, 2))
    assert fit["A"][1] == pytest.approx(0.5, abs=1e-6)
    assert fit["phi0"][1] == pytest.approx(70.0, abs=1e-4)
    res = {k: v for k, v, _ in hh.rphi_results(fit, "Ω", "AMR")}
    assert res["AMR"] == pytest.approx(2 * 2.0 / 100.0 * 100, rel=1e-6)
    assert res["R max"] == pytest.approx(102.0)
    phe = {k: v for k, v, _ in hh.rphi_results(fit, "Ω", "PHE")}
    assert "AMR" not in phe and phe["PHE amplitude"] == pytest.approx(2.0)


def test_process_df_returns_rphi_curve():
    df, header = _scan()
    s = hh.Settings(geometry="xx", L_um=100, w_um=10, t_um=0.05, make_plots=False, write_files=False)
    rp = hh.process_df(Path("scan.txt"), df, header, s, log=lambda m: None)
    assert isinstance(rp, hh.RPhiCurve)
    y, unit = hh.rphi_signal(rp, hh.RE1, "R")
    assert unit == "Ω" and y.mean() == pytest.approx(100.0, rel=1e-3)
    y, unit = hh.rphi_signal(rp, hh.RE1, "rho")
    assert unit == "µΩ cm" and y.mean() > 0


def test_bins_fold_multiple_revolutions():
    phi = np.concatenate([np.linspace(0, 358, 180), np.linspace(360, 718, 180)])
    y = np.cos(np.deg2rad(2 * phi))
    pc, ym, _, n = hh.bin_phi(phi, y, 10.0)
    assert n.min() >= 2 and np.allclose(ym, np.cos(np.deg2rad(2 * pc)), atol=0.2)
