"""Errors from repeated fits: size for correlated noise, all three fits, storing, panels."""
import json

import numpy as np
import pytest
from scipy.signal import lfilter

from evalprog.core import boot, hall_fit as hf, mr_fit as mf, xrr


def _noise(rng, n, s):          # correlated over about 9 points
    return lfilter([1], [1, -0.8], rng.normal(size=n + 300))[300:] * 0.6 * s


def test_robust_errors():
    H = np.linspace(-5, 5, 500)
    y0 = hf.model([0.02, 1.0, 0.8, 0.25], H, 1) + 0.3 * np.exp(-((H - 1.6) / 0.25) ** 2)
    fits, ratio, the = [], [], []
    for s in range(12):
        y = y0 + _noise(np.random.default_rng(s), 500, 0.02)
        f = hf.fit_branch(H, y, hf.make_mask(H, [(0.9, 2.4)]), 1, 4)
        f.exclude = [(0.9, 2.4)]
        f.boot, f.band = hf.robust_errors(H, y, f, 80)
        fits.append(np.r_[f.p, hf.the_features(H, y, f)["THE_max"]])
        ratio.append(f.boot.err[:4] / f.err)
        the.append(f.boot.err[:5])
    true = np.std(fits, axis=0)                              # real scatter of 12 'measurements'
    assert np.all(np.median(ratio, axis=0) > 1.8)            # covariance errors are too small here
    assert np.all((np.median(the, axis=0) / true > 0.5) & (np.median(the, axis=0) / true < 2))
    g = hf.rebuild_stage(H, y, json.loads(json.dumps(hf.stage_state(f))))
    assert g.best_err == pytest.approx(f.best_err) and g.boot.get("THE_max") == f.boot.get("THE_max")

    rng = np.random.default_rng(0)
    B = np.linspace(-9, 9, 361)
    a, b = mf.two_band_rho(B, [2e26, 5e25], [0.02, 0.15], ("h", "e"))
    t = mf.fit_two_band(B, a + _noise(rng, 361, 0.01 * a.max()), B, b + _noise(rng, 361, 0.01 * np.ptp(b) / 2))
    t.set_boot(mf.two_band_errors(t, 60))
    assert abs(t.n[0] - 2e26) < 4 * t.n_err[0] < 2e26 and len(t.ranges()) == 4

    m = xrr.Model([xrr.Layer("f", "SrRuO3", 6.3, 238.0, 4.0), xrr.Layer("s", "SrTiO3", 5.12, 0, 2.5)], I0=3e6, bkg=100)
    tt = np.linspace(0.1, 5, 500)
    y = rng.poisson(m.intensity(tt)).astype(float)
    free = {n: xrr.default_bounds(n, m.get(n)) for n in ("I0", "f.rho", "f.d", "f.sigma", "s.sigma", "bkg")}
    xrr.fit(m, tt, y, free, 0.35)
    e = xrr.robust_errors(m, tt, y, free, 0.35, n_fits=50)
    assert e.get(xrr.TOTAL_D) == e.get("f.d") and 0 < e.get("f.d")[0] < 1 and abs(m.layers[0].d - 238) < 5 * e.get("f.d")[0]


def test_buttons():
    pytest.importorskip("PySide6")
    from pathlib import Path
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from evalprog.gui.hall_fit_panel import HallFitPanel
    from evalprog.gui.mr_fit_panel import MRFitPanel
    from evalprog.core import harmonics as hh
    from evalprog.gui.widgets import combo
    from evalprog.gui.xrr_tab import XRRTab
    QApplication.instance() or QApplication([])
    tab = XRRTab()
    tab.db.auto = lambda: None                               # nothing goes to a database
    m = tab.model
    tt = np.linspace(0.1, 4, 300)
    scan = SimpleNamespace(two_theta=tt, intensity=np.random.default_rng(1).poisson(m.intensity(tt)).astype(float) + 1, path="")
    tab._scan = lambda: scan
    free = {n: xrr.default_bounds(n, m.get(n)) for n in ("I0", "film.d", "film.sigma")}
    tab._fit_args = (scan, free, 0.3, 4.0, {})
    tab._fit_done(xrr.fit(m, tt, scan.intensity, free, 0.3, 4.0))
    tab.on_errors(wait=True)
    assert tab.robust() is not None and tab._total_error() == pytest.approx(tab.errors["film.d"] / 10)
    m.layers[0].d += 1
    assert tab.robust() is None                              # belongs to another model now

    logs = []
    combos = SimpleNamespace(cb_sweep=combo(["s"]), cb_sig=combo([hh.RE1]), value=lambda: 0.0, set_info=lambda _t: None)
    h = HallFitPanel(SimpleNamespace(log=logs.append, sweeps={}, _sweep_by_label=lambda _l: None), combos)
    H = np.linspace(-5, 5, 400)
    y = hf.model([0.02, 1.0, 0.8, 0.25], H, 1) + 0.02 * np.random.default_rng(3).normal(size=400)
    f = hf.fit_branch(H, y, hf.make_mask(H, [(0.9, 2.0)]), 1, 2)
    f.exclude = [(0.9, 2.0)]
    res = SimpleNamespace(path=Path("x.txt"))
    h.runs["k"] = {"H": H, "y": y, "unit": "µΩ cm", "stages": [f]}
    h._current = lambda create=True: (res, h.runs["k"])
    h.redraw = lambda: None
    h.on_errors(wait=True)
    assert f.boot.n == 200 and any("68 %" in t for t in logs)
    hf.plot_fit(h.plot.figure, H, y, f, "µΩ cm")
    B = np.linspace(-9, 9, 361)
    p = MRFitPanel(SimpleNamespace(log=logs.append, _sorted_sweeps=lambda: [], _sweep_by_label=lambda _l: None))
    a, b = mf.two_band_rho(B, [2e26, 5e25], [0.02, 0.15], ("h", "e"))
    rng = np.random.default_rng(2)
    fit = mf.fit_two_band(B, a * (1 + 0.01 * rng.normal(size=361)), B, b + 0.01 * a.max() * rng.normal(size=361))
    p.last = ("two_band", fit, "test", SimpleNamespace(path="x"))
    p.runs[("two_band", "x")], p.run_cfg[("two_band", "x")] = (fit, "test"), {}
    p.on_errors(wait=True)
    assert "errors" in p.run_cfg[("two_band", "x")] and p.table.item(0, 5).text() == "repeated fits"
    assert boot.Boot.from_state(p.run_cfg[("two_band", "x")]["errors"]).n == fit.boot.n
