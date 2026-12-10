import numpy as np
import pandas as pd
import pytest

from evalprog.core import harmonics as hh

from synth import write_lockin_rt, write_lockin_sweep


@pytest.fixture
def files(tmp_path):
    paths = []
    for k, T in enumerate((5.0, 10.0, 15.0)):
        p = tmp_path / f"sweep_{k}.txt"
        write_lockin_sweep(p, T=T, v2=3e-11 * (k + 1), seed=k)
        paths.append(p)
    rt = tmp_path / "rt.txt"
    write_lockin_rt(rt)
    return paths, rt


def test_sweep_symmetrisation_and_hall(files):
    paths, rt_path = files
    s = hh.Settings(geometry="xy", t_um=0.02, make_plots=False)
    res = hh.process_path(paths[1], s, log=lambda m: None)[0]
    assert isinstance(res, hh.FileResult)
    assert res.current_A == pytest.approx(1e-5)
    assert res.T_K == pytest.approx(10.0, abs=0.01)
    v = res.vloop
    B = v[hh.FIELD_COL].to_numpy()
    anti = v[f"{hh.RE1}_antisym"].to_numpy()
    sym = v[f"{hh.RE1}_sym"].to_numpy()
    # sym part contains R0 + MR, antisym part Hall + hysteresis
    i0 = np.argmin(np.abs(B))
    assert sym[i0] == pytest.approx(1e-5 * 100, rel=1e-3)
    fit = hh.fit_normal_hall(res, hh.RE1, 5.0, "sat")
    assert fit["slope_V_per_Oe"] == pytest.approx(1e-5 * 2e-6, rel=1e-3)
    nums = hh.hall_numbers(res, fit, 0.02e-6)
    assert nums["dRxy/dB [Ohm/T]"] == pytest.approx(2e-6 * 1e4, rel=1e-3)
    assert (res.path.parent / "output").is_dir()


def test_rt_heating_and_comparison(files):
    paths, rt_path = files
    s = hh.Settings(make_plots=False)
    rt = hh.process_path(rt_path, s, log=lambda m: None)[0]
    assert isinstance(rt, hh.RTCurve)
    R0, dRdT, _ = hh.rt_local_fit(rt, 10.0, 2.0)
    assert dRdT == pytest.approx(5.0, rel=1e-3)
    sweeps = [hh.process_path(p, s, log=lambda m: None)[0] for p in paths]
    summary, last = hh.run_heating(sweeps, [rt], 2.0, log=lambda m: None, write_summary=True)
    assert len(summary) == 3
    res, rt_used, out, fit = last
    i0 = np.argmin(np.abs(out[hh.FIELD_COL].to_numpy()))
    v3 = np.hypot(1e-12, 0.2e-12)
    assert out["dT_2w [K]"].to_numpy()[i0] == pytest.approx(2 * v3 / (1e-5 * 5.0), rel=1e-3)

    curves, unit, skipped = hh.build_comparison(sweeps, "ImZ 2nd Harm [V]", "antisym", "V", "none", 0, "T")
    assert not skipped and unit == "V"
    dep = hh.dependence(curves, 1e4)
    assert np.allclose(dep["y"], [3e-11 * 1e4 * (k + 1) for k in range(3)], rtol=1e-2)
    fit = hh.power_fit(dep["x"].to_numpy(), dep["y"].to_numpy())
    assert fit["n"] == pytest.approx(np.log(3) / np.log(3), rel=0.05)  # y ∝ T here
    args = (curves, unit, "ImZ2 antisym", "T", 0.0, "both", dep, fit, True, 1e4)
    base = hh.export_comparison({"args": args, "col": "ImZ 2nd Harm [V]", "comp": "antisym", "quantity": "V",
                                 "norm": "none", "param": "T", "first": sweeps[0], "n": 0})
    assert (paths[0].parent / "output" / f"{base}_curves.csv").is_file()
    assert hh.same_series(sweeps[0], sweeps[1], "T")
    assert not hh.same_series(sweeps[0], sweeps[1], "I")


def test_restart_in_same_file(tmp_path):
    p = tmp_path / "a.txt"
    write_lockin_sweep(p)
    q = tmp_path / "b.txt"
    write_lockin_sweep(q, seed=3)
    text = p.read_text() + "\n" + q.read_text()  # second header line -> second section
    r = tmp_path / "restart.txt"
    r.write_text(text)
    segs = hh.read_segments(r)
    assert len(segs) == 2
    s = hh.Settings(restart="each", make_plots=False)
    assert len(hh.process_path(r, s, log=lambda m: None)) == 2


def test_steps_symmetrised_without_grid():
    B = np.array([2000.0, 1000.0, 0.0, -1000.0, -2000.0])
    down = pd.DataFrame({hh.FIELD_COL: B, "v": 1.0 + B / 1e4})
    up = pd.DataFrame({hh.FIELD_COL: B[::-1], "v": 1.0 + B[::-1] / 1e4 + 0.1})
    loop = hh.symmetrize_steps(down, up, ["v"])
    d = loop[loop[hh.BRANCH] == "down"]
    assert list(d[hh.FIELD_COL]) == list(B)              # the steps themselves, no grid
    assert np.allclose(d["v_sym"], 1.05) and not loop["mirror_interp"].any()


def test_long_paths_are_shortened(tmp_path):
    deep = tmp_path / "slow measurement"
    deep.mkdir(parents=True)
    stem = "HoAgGeL12_Hparab_jparab_MR_slow_RvsH_777.000_Hz_3.00000000_V_2.000_K_90.000_°_" * 2
    sweep = deep / f"{stem}.txt"
    d = hh.img_dir(sweep)
    f = hh.fit_path(d / f"{stem}_ReZ_1st_Harm_uOhm_cm_sym_antisym.png")
    assert len(str(f)) <= 260 and f.name.endswith("_sym_antisym.png")
    f.write_bytes(b"x")                       # must be creatable
    other = hh.fit_path(d / f"{stem}_ImZ_1st_Harm_uOhm_cm_sym_antisym.png")
    assert other != f


def test_comparison_style():
    from matplotlib.figure import Figure
    res = type("R", (), {"path": __import__("pathlib").Path("x.txt")})()
    B = np.array([-1e4, 0.0, 1e4, 1e4, 0.0, -1e4])
    br = np.array(["down"] * 3 + ["up"] * 3)
    curves = [{"res": res, "B": B, hh.BRANCH: br, "y": B * (k + 1), "p": float(k)} for k in range(3)]
    for same in (True, False):
        fig = Figure()
        hh.plot_comparison(fig, curves, "V", "S", "T", 0.0, "both", None, None, False, None,
                           show_right=False, style={"cmap": "plasma", "ls": "dotted", "lw": 3.0,
                                                    "same_updown": same, "ls_up": "dash-dot", "lw_up": 1.0})
        lines = fig.axes[0].lines
        up = lines[1]
        assert lines[0].get_linestyle() == ":" and lines[0].get_linewidth() == 3.0
        assert (up.get_linestyle() == ":" and up.get_linewidth() == 3.0) if same else \
            (up.get_linestyle() == "-." and up.get_linewidth() == 1.0)


def test_orientation_from_name_and_relation():
    o = hh.orientation_from_name("HoAgGeL12_Hparab_jparab_MR_slow_RvsH_777.000_Hz.txt")
    assert (o.j_axis, o.H_axis) == ("b", "b") and o.relation() == "H ∥ j (longitudinal)"
    o = hh.orientation_from_name("x_Hperpb_jparab_y.txt")
    assert o.H_axis == "⊥b" and o.relation() == "H ⊥ j (transverse)"
    t = hh.Orientation(j_axis="a", H_axis="c", normal="c")
    assert "H ⊥ j (transverse)" in t.relation() and "out of plane" in t.relation()
    assert hh.orientation_from_name("nothing.txt").is_empty()
    assert hh.Orientation(j_axis="[110]", H_axis="b").relation() == ""
    from matplotlib.figure import Figure
    fig = Figure()
    hh.plot_orientation(fig, t, "x")
    hh.plot_orientation(fig, hh.Orientation(j_axis="[110]", H_axis="⊥b", contacts="I: 1-4, V: 2-3"))
    assert fig.axes


def test_orientation_in_results(tmp_path):
    p = tmp_path / "s_Hparab_jparab.txt"
    write_lockin_sweep(p, T=5.0, seed=1)
    o = hh.orientation_from_name(p.name)
    res = hh.process_path(p, hh.Settings(make_plots=False, orientation=o), log=lambda m: None)[0]
    assert res.orientation is o and res.meta["Orientation H vs j"].startswith("H ∥ j")
    assert "Field direction H along crystal axis: b" in res.csv_path.read_text(encoding="utf-8-sig")
    hh.apply_orientation(res, hh.Orientation(j_axis="a", H_axis="c"))
    assert res.meta["Orientation H vs j"] == "H ⊥ j (transverse)"
    assert dict(hh.orientation_results(res.orientation))["H axis"] == "c"


def test_series_title(tmp_path):
    o = hh.Orientation(j_axis="a", H_axis="b")
    res = []
    for k, T in enumerate((5.0, 10.0, 15.0)):
        p = tmp_path / f"sw{k}.txt"
        write_lockin_sweep(p, T=T, seed=k)
        res.append(hh.process_path(p, hh.Settings(make_plots=False, write_files=False, orientation=o),
                                   log=lambda m: None)[0])
    assert hh.series_title(res[:1]) == "Single R(H) - H ∥ b, j ∥ a"
    assert hh.series_title(res) == "Temperature series R(H) - H ∥ b, j ∥ a"
    res[1].orientation = hh.Orientation(j_axis="a", H_axis="c")
    assert "orientations: H ∥ b, j ∥ a | H ∥ c, j ∥ a" in hh.series_title(res)
    res[0].orientation = res[1].orientation = res[2].orientation = None
    assert hh.series_title(res).endswith("orientation not specified")
    assert hh.varying_parameters(res) == ["T"]


def test_comparison_legend():
    from matplotlib.figure import Figure
    import pathlib
    o = hh.Orientation(j_axis="a", H_axis="b")
    res = type("R", (), {"path": pathlib.Path("x.txt"), "orientation": o, "T_K": 5.0, "current_A": 1e-5,
                         "f_Hz": 317.0, "angle": 0.0})()
    B = np.array([-1e4, 0.0, 1e4, 1e4, 0.0, -1e4])
    br = np.array(["down"] * 3 + ["up"] * 3)
    curves = [{"res": res, "B": B, hh.BRANCH: br, "y": B * (k + 1), "p": 5.0 + k} for k in range(2)]
    assert hh.curve_label(curves[0], "T", ["param", "orientation"]) == "5 K, H ∥ b, j ∥ a"
    assert hh.curve_label(curves[0], "T", ["T", "I", "f", "file"]) == "5 K, 10 µA, 317 Hz, x"
    for pos in ("upper left", "outside right", "off"):
        fig = Figure()
        hh.plot_comparison(fig, curves, "V", "S", "T", 0.0, "both", None, None, False, None, show_right=False,
                           style={"legend": pos, "legend_size": 11, "legend_fields": ["param", "orientation"],
                                  "legend_common": False})
        leg = fig.axes[0].get_legend()
        if pos == "off":
            assert leg is None
        else:
            assert leg.get_texts()[0].get_text() == "5 K, H ∥ b, j ∥ a" and leg.get_texts()[0].get_fontsize() == 11
    # default: values common to all curves (here the orientation) go once into the legend title
    fig = Figure()
    hh.plot_comparison(fig, curves, "V", "S", "T", 0.0, "both", None, None, False, None, show_right=False,
                       style={"legend": "upper left", "legend_fields": ["param", "orientation"]})
    leg = fig.axes[0].get_legend()
    assert leg.get_texts()[0].get_text() == "5 K" and "H ∥ b, j ∥ a" in leg.get_title().get_text()
    fig = Figure()
    hh.plot_comparison(fig, curves, "V", "S", "T", 0.0, "both", None, None, False, None, show_right=False,
                       style={"legend_note": "HoAgGe L12"})
    assert fig.axes[0].get_legend().get_title().get_text() == "HoAgGe L12"
    fig = Figure()
    hh.plot_comparison(fig, curves, "V", "S", "T", 0.0, "both", None, None, False, None, show_right=False,
                       style={"legend": "off", "legend_note": "HoAgGe L12"})
    assert fig.axes[0].get_legend() is None and any(t.get_text() == "HoAgGe L12" for t in fig.axes[0].texts)
