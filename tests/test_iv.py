"""IV tab: loader and evaluation on synthetic files (the schema of the IV program, see core/iv/io.py).

Written from the format description; no real measurement file existed yet. Run with
    pytest tests/test_iv.py
"""

import json
import math

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from evalprog.core.iv import analysis as an  # noqa: E402
from evalprog.core.iv import io as ivio  # noqa: E402

IMAX, N = 4e-3, 40
GRID = np.arange(1, N + 1) * IMAX / N          # 0.1 ... 4 mA in steps of 0.1 mA
R0 = 10.0


def iv_columns(vfun, last_neg=N, nan_vm=True):
    """Default path [0, 1, 0, -1, 0]: branches 1 (0 -> +I), 2 (+I -> 0), 3, 4. Branch 3 can stop early."""
    b1 = np.r_[0.0, GRID]
    b2 = np.r_[GRID[-2::-1], 0.0]
    b3 = -GRID[:last_neg]
    b4 = np.r_[-GRID[last_neg - 2::-1], 0.0] if last_neg > 1 else np.array([0.0])
    I = np.concatenate([b1, b2, b3, b4])
    br = np.concatenate([np.full(len(b), k + 1) for k, b in enumerate((b1, b2, b3, b4))]).astype(float)
    V = np.array([vfun(i, int(b)) for i, b in zip(I, br)])
    n = len(I)
    return {"t_rel": np.arange(n, dtype=float), "I_set_A": I.copy(), "I_A": I.copy(), "V_V": V,
            "V_smu_V": V.copy(), "V_vm_V": np.full(n, np.nan) if nan_vm else V.copy(), "branch": br,
            "compliance": np.zeros(n), "T_K": np.full(n, 5.0), "H_T": np.zeros(n), "ppms_age_s": np.zeros(n),
            "repeat": np.zeros(n)}


def switching(ic_p, ic_m, r=R0, ir=None):
    """V = 0 inside the critical current, linear (slope r) outside; retrapping branches at |I| = ir."""
    def f(i, b):
        pos = b in (1, 2)                                        # branches 1, 2 run on the +I side
        ic = abs(ic_p if pos else ic_m)
        lim = ic if (b in (1, 3) or ir is None) else ir
        return math.copysign(r * max(abs(i) - lim, 0.0), 1.0 if pos else -1.0)
    return f


def ohmic(h, gamma=100.0, v0=2e-6, r=R0):
    """V = R I (1 + gamma I H) + V0 : V_oe = R I, V_eo = R gamma I^2 H, V_ee = V0."""
    return lambda i, b: r * i * (1 + gamma * i * h) + v0


def attrs_for(kind="iv", T=5.0, H=0.0, sample="S1"):
    return {"kind": kind, "T_set_K": T, "H_set_T": H, "T_start_K": T, "H_start_T": H, "T_stable": 1, "H_stable": 1,
            "created": "2026-12-22T10:00:00", "started": "2026-12-22T10:01:00", "smu_idn": "KEITHLEY 2611A",
            "vm_idn": "", "sequence": "- iv: {}",
            "config_iv": json.dumps({"sample": sample, "voltmeter": {"model": "2182A"}}),
            "smu_settings": json.dumps({"nplc": 1}), "iv_params": json.dumps({"path": [0, 1, 0, -1, 0], "repeats": 1})}


def write_single(path, cols, attrs, steps=None):
    with h5py.File(path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        g = f.create_group("data")
        for k, v in cols.items():
            g.create_dataset(k, data=np.asarray(v, float))
        if steps:
            s = f.create_group("steps")
            for k, v in steps.items():
                s.create_dataset(k, data=np.asarray(v, float))
    return path


def load_one(path):
    runs, msgs = ivio.load_paths([str(path)])
    assert not msgs
    return runs


# ------------------------------------------------------------------------------------ loader
def test_single_file(tmp_path):
    p = write_single(tmp_path / "20261222_100000_S1_IV_5K_+0T.h5", iv_columns(switching(2e-3, -1.5e-3)), attrs_for())
    assert ivio.is_iv_file(p)
    (r,) = load_one(p)
    assert r.kind == "iv" and r.sample == "S1" and r.T_set == 5.0 and r.H_set == 0.0
    assert r.voltmeter == "2182A" and r.n_points == len(r.col("I_A"))
    assert an.pick_voltage(r, "V_vm_V") == "V_V"        # voltmeter column only NaN -> falls back


def test_lockin_file_is_not_iv(tmp_path):
    p = tmp_path / "zi.h5"
    with h5py.File(p, "w") as f:
        f.attrs["config"] = "{}"
        f.create_group("data")
    assert not ivio.is_iv_file(p)
    runs, msgs = ivio.load_paths([str(p)])
    assert runs == [] and msgs


def test_manual_run_uses_start_values(tmp_path):
    a = attrs_for(T=float("nan"), H=float("nan"))
    a["T_start_K"], a["H_start_T"] = 7.5, 0.25
    p = write_single(tmp_path / "m.h5", iv_columns(switching(2e-3, -2e-3)), a)
    (r,) = load_one(p)
    assert r.T_set == 7.5 and r.H_set == 0.25


def test_sequence_file_attributes_fall_back_to_file(tmp_path):
    p = tmp_path / "seq.h5"
    with h5py.File(p, "w") as f:
        f.attrs["kind"] = "sequence"
        f.attrs["config_iv"] = json.dumps({"sample": "SEQ"})
        for k, (T, H) in enumerate([(5.0, 0.1), (5.0, -0.1)], start=1):
            g = f.create_group(f"{k:03d}_IV_{T}K_{H:+g}T")
            a = attrs_for(T=T, H=H)
            a.pop("config_iv")
            for kk, v in a.items():
                g.attrs[kk] = v
            d = g.create_group("data")
            for kk, v in iv_columns(switching(2e-3, -1.5e-3)).items():
                d.create_dataset(kk, data=v)
    assert ivio.is_iv_file(p)
    runs = load_one(p)
    assert len(runs) == 2 and {r.sample for r in runs} == {"SEQ"}
    assert sorted(r.H_set for r in runs) == [-0.1, 0.1]


def test_empty_and_aborted_files_do_not_crash(tmp_path):
    p = tmp_path / "empty.h5"
    with h5py.File(p, "w") as f:
        for k, v in attrs_for().items():
            f.attrs[k] = v
    (r,) = load_one(p)
    assert r.n_points == 0 and r.problems
    assert math.isnan(an.ic_run(r, 1e-4)["Ic_plus_A"])
    assert an.symmetric_curve(r)["n_pairs"] == 0


def test_csv_takes_attributes_from_h5(tmp_path):
    import pandas as pd
    cols = iv_columns(switching(2e-3, -1.5e-3))
    write_single(tmp_path / "a.h5", cols, attrs_for(T=12.0))
    pd.DataFrame(cols).to_csv(tmp_path / "a.csv", index=False)
    (r,) = ivio.load_file(tmp_path / "a.csv")
    assert r.kind == "iv" and r.T_set == 12.0 and r.from_csv
    assert ivio.expand_paths([tmp_path]) == [tmp_path / "a.h5"]       # the CSV copy is not loaded twice


# ------------------------------------------------------------------------------------ Ic
def test_ic_values_and_branches(tmp_path):
    p = write_single(tmp_path / "a.h5", iv_columns(switching(2e-3, -1.5e-3, ir=1e-3)), attrs_for())
    (r,) = load_one(p)
    assert an.branch_roles(r) == {"sw+": 1, "ret+": 2, "sw-": 3, "ret-": 4}
    q = an.ic_run(r, 1e-4)
    # V = R (|I| - Ic) on the grid, so the interpolated crossing is exactly Ic + V_crit / R
    assert q["Ic_plus_A"] == pytest.approx(2e-3 + 1e-5)
    assert q["Ic_minus_A"] == pytest.approx(-(1.5e-3 + 1e-5))
    assert q["s_Ic_plus_A"] == pytest.approx(0.5e-4)               # half the local step
    assert q["Ir_plus_A"] == pytest.approx(1e-3 + 1e-5)
    assert q["Ir_minus_A"] == pytest.approx(-(1e-3 + 1e-5))


def test_other_path_roles():
    assert an.branch_roles([0, -1, 0, 1, 0]) == {"sw-": 1, "ret-": 2, "sw+": 3, "ret+": 4}


def test_aborted_branch_is_not_extrapolated(tmp_path):
    cols = iv_columns(switching(2e-3, -1.5e-3), last_neg=4)           # negative side stops at -0.4 mA
    p = write_single(tmp_path / "a.h5", cols, attrs_for())
    (r,) = load_one(p)
    q = an.ic_run(r, 1e-4)
    assert math.isfinite(q["Ic_plus_A"]) and math.isnan(q["Ic_minus_A"])      # no switching reached
    c = an.symmetric_curve(r)
    assert len(c["I"]) == 4 and c["I"].max() == pytest.approx(0.4e-3)          # only common |I|


def test_compliance_is_flagged_and_excluded(tmp_path):
    cols = iv_columns(switching(2e-3, -2e-3))
    cols["compliance"][N] = 1.0                                       # last point of branch 1
    (r,) = load_one(write_single(tmp_path / "a.h5", cols, attrs_for()))
    assert r.n_compliance == 1
    c = an.symmetric_curve(r)
    assert GRID[-1] not in np.round(c["I"], 12)                       # compliance point not paired
    assert any("compliance" in w for w in an.warn_points([r]))


def test_power_law_exponent():
    I = np.linspace(1e-4, 1e-3, 20)
    n, s, k = an.power_law_n(I, 5.0 * I ** 3, (0, 0))
    assert n == pytest.approx(3.0, abs=1e-9) and k == 20
    assert math.isnan(an.power_law_n(I[:2], I[:2])[0])


def test_resistance_from_odd_part(tmp_path):
    (r,) = load_one(write_single(tmp_path / "a.h5", iv_columns(ohmic(0.0, gamma=0.0, v0=5e-6)), attrs_for()))
    q = an.resistance(r, use_odd=True)
    assert q["R_Ohm"] == pytest.approx(R0) and q["source"] == "V_odd"      # offset V0 does not matter


# ------------------------------------------------------------------------------------ diode effect
def make_runs(tmp_path, specs):
    runs = []
    for k, (T, H, icp, icm) in enumerate(specs):
        p = write_single(tmp_path / f"r{k}.h5", iv_columns(switching(icp, icm)), attrs_for(T=T, H=H))
        runs += load_one(p)
    return runs


def test_diode_table_and_partner(tmp_path):
    runs = make_runs(tmp_path, [(5, 0.1, 2e-3, -1.5e-3), (5, -0.1, 1.5e-3, -2e-3), (5, 0.3, 2e-3, -1.8e-3)])
    t = an.diode_table(an.ic_points(runs, 1e-4))
    row = {round(h, 3): i for i, h in enumerate(t["H"])}
    d = (2e-3 - 1.5e-3)                                               # dIc at +0.1 T (the offsets cancel)
    assert t["dIc"][row[0.1]] == pytest.approx(d)
    tot = 3.5e-3 + 2e-5                                               # Ic+ + |Ic-| (each with + V_crit / R)
    assert t["eta"][row[0.1]] == pytest.approx(d / tot)
    assert t["dIc"][row[-0.1]] == pytest.approx(-d)
    assert t["dIc_anti"][row[0.1]] == pytest.approx(d)
    assert t["eta_anti"][row[0.1]] == pytest.approx(d / tot)
    assert t["eta_sym"][row[0.1]] == pytest.approx(0.0, abs=1e-12)
    assert t["has_partner"][row[0.1]] and not t["has_partner"][row[0.3]]       # shown, not dropped
    assert math.isnan(t["dIc_anti"][row[0.3]])


def test_remanence_warning(tmp_path):
    runs = make_runs(tmp_path, [(5, 0.0, 2e-3, -1.5e-3)])
    t = an.diode_table(an.ic_points(runs, 1e-4))
    assert an.warn_remanence(t) and "H = 0" in an.warn_remanence(t)[0]


def test_ic_file_mean_and_std(tmp_path):
    cols = {"time": np.arange(3.0), "T_K": [5.0] * 3, "H_T": [0.2] * 3, "T_set_K": [5.0] * 3, "H_set_T": [0.2] * 3,
            "repeat": [0, 1, 2], "Ic_plus_A": [2.0e-3, 2.2e-3, 1.8e-3], "Ic_minus_A": [-1.0e-3, -1.0e-3, -1.0e-3],
            "dIc_A": [1e-3, 1.2e-3, 0.8e-3]}
    (r,) = load_one(write_single(tmp_path / "ic.h5", cols, {**attrs_for("ic"), "ic_params": "{}"}))
    t = an.diode_table(an.ic_points([r], 1e-4))
    assert len(t["T"]) == 1 and t["n"][0] == 3
    assert t["Ic_plus"][0] == pytest.approx(2.0e-3) and t["s_Ic_plus"][0] == pytest.approx(0.2e-3)
    assert t["dIc"][0] == pytest.approx(1.0e-3)


def test_vcrit_sign_flip_warning():
    a = {"T": np.array([5.0]), "H": np.array([0.1]), "eta": np.array([0.02])}
    b = {"T": np.array([5.0]), "H": np.array([0.1]), "eta": np.array([-0.02])}
    w = an.warn_vcrit([a, b], [1e-6, 4e-6])
    assert w and "not reliable" in w[0]
    assert not an.warn_vcrit([a, a], [1e-6, 4e-6])


def test_hysteresis_warning(tmp_path):
    (r,) = make_runs(tmp_path, [(5, 0.0, 2e-3, -2e-3)])
    (r2,) = load_one(write_single(tmp_path / "h.h5", iv_columns(switching(2e-3, -2e-3, ir=1e-3)), attrs_for()))
    assert an.warn_hysteresis(an.ic_points([r2], 1e-4))
    assert not an.warn_hysteresis(an.ic_points([r], 1e-4))


# ------------------------------------------------------------------------------------ symmetry in I and H
def test_decompose_returns_vo_components_and_gamma(tmp_path):
    gamma, v0 = 100.0, 2e-6
    specs = [(5.0, h) for h in (0.5, -0.5, 1.0, -1.0, 0.2)]           # +0.2 T has no -0.2 T partner
    runs = []
    for k, (T, h) in enumerate(specs):
        runs += load_one(write_single(tmp_path / f"s{k}.h5", iv_columns(ohmic(h, gamma, v0)), attrs_for(T=T, H=h)))
    dec = an.decompose(runs, 5.0)
    assert list(dec["H"]) == [0.5, 1.0] and dec["unpaired"] == [0.2]
    I = dec["I"]
    for i, h in enumerate(dec["H"]):
        assert dec["oe"][i] == pytest.approx(R0 * I)
        assert dec["oo"][i] == pytest.approx(0.0, abs=1e-12)
        assert dec["ee"][i] == pytest.approx(v0)
        assert dec["eo"][i] == pytest.approx(R0 * gamma * I ** 2 * h)
        assert dec["gamma"][i] == pytest.approx(gamma)
    g = an.gamma_summary(dec, I_max=0.5e-3)
    assert [x[0] for x in g] == [0.5, 1.0] and all(x[1] == pytest.approx(gamma) for x in g)


def test_decompose_other_temperature_is_ignored(tmp_path):
    runs = make_runs(tmp_path, [(5, 0.5, 2e-3, -2e-3), (5, -0.5, 2e-3, -2e-3), (10, 0.5, 2e-3, -2e-3)])
    assert an.decompose(runs, 5.0)["n_runs"] == 2
    assert an.decompose(runs, 5.0, tol_T=20.0)["n_runs"] == 3


def test_dc_nr_steps_and_error_propagation(tmp_path):
    amp = np.array([1e-4, 2e-4, 3e-4])
    runs = []
    for k, h in enumerate((0.5, -0.5)):
        steps = {"amplitude_A": amp, "V_plus_V": 0 * amp, "V_minus_V": 0 * amp, "V_odd_V": R0 * amp,
                 "V_even_V": R0 * 100.0 * amp ** 2 * h, "sem_V": np.full(3, 1e-7), "n": [10, 10, 10],
                 "T_K": [5.0] * 3, "H_T": [h] * 3, "T_set_K": [5.0] * 3, "H_set_T": [h] * 3, "R_odd_Ohm": [R0] * 3}
        runs += load_one(write_single(tmp_path / f"nr{k}.h5", {"t_rel": [0.0], "I_A": [0.0]},
                                      attrs_for("dc_nr", T=5.0, H=h), steps=steps))
    dec = an.decompose(runs, 5.0)
    assert list(dec["H"]) == [0.5]
    assert dec["eo"][0] == pytest.approx(R0 * 100.0 * amp ** 2 * 0.5)
    assert dec["gamma"][0] == pytest.approx(100.0)
    assert dec["sem"][0] == pytest.approx(1e-7 / math.sqrt(2))


def test_rectify_dc():
    class R:
        def col(self, name, source="data"):
            return {"amplitude_A": np.array([1, 1, 1, 1.0]), "I_A": np.array([1, 1, -1, -1.0]),
                    "V_V": np.array([3.0, 3.0, -1.0, -1.0])}[name]
    out = an.rectify_dc(R())
    assert out["V_dc_V"][0] == pytest.approx(1.0)                      # [3 + (-1)] / 2
