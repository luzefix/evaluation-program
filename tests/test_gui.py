import os

from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from evalprog.materials import get_substrate  # noqa: E402

from synth import (afm_terraces, rsm_grid, write_nanoscope, write_lockin_rt, write_lockin_sweep, write_qd_sc,  # noqa: E402
                   write_xrdml_map, write_xy, xrd_scan)


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    os.environ["EVALPROG_DB"] = str(tmp_path_factory.mktemp("db") / "test.sqlite")
    os.environ["EVALPROG_NO_SYNC"] = "1"
    os.environ["EVALPROG_ARCHIVE_ROOT"] = str(tmp_path_factory.mktemp("chair"))
    from evalprog.db import elab
    elab.CONFIG_PATH = elab.ALT_CONFIG_PATH = tmp_path_factory.mktemp("cfg") / "none.json"   # never touch elabFTW
    from evalprog.gui import app as app_mod, rsm_tab, rt_tab, xrd_tab
    MainWindow = app_mod.MainWindow

    def raiser(parent, title, exc, **_kw):
        raise AssertionError(f"{title}: {exc}")

    from evalprog.gui import afm_tab, fsweep_tab, harmonics_tab, lockin_fit_tab, mpms_tab, noise_tab, relaxation_tab, rocking_tab
    from evalprog.gui import tem_tab
    from evalprog.gui import common, db_widgets, hall_fit_panel, induction_panel
    from evalprog.gui import widgets as widgets_mod
    for mod in (rsm_tab, rt_tab, xrd_tab, harmonics_tab, afm_tab, mpms_tab, noise_tab, rocking_tab, common,
                widgets_mod, db_widgets, lockin_fit_tab, relaxation_tab, fsweep_tab, hall_fit_panel,
                induction_panel, tem_tab):
        mod.show_error = raiser
    from evalprog.gui import substrate_prompt
    substrate_prompt.ask_new_sample = lambda *a, **k: ""      # modal question, nobody answers in a test
    db_widgets.ask_sample = lambda parent, technique, path="", guess="", stype="": (   # 'Which sample?' dialog
        guess or "TestSample", stype or "film", False)
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.show()
    yield w
    w.close()


def _wait_jobs(tab, name, timeout=30):
    import time
    t0 = time.time()
    while name in tab.__dict__.get("_async_jobs", {}) and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.02)


def test_xrd_tab(window, tmp_path):
    tab = window.xrd
    x, y = xrd_scan(get_substrate("SrTiO3", "(001)"))
    p = tmp_path / "s.xy"
    write_xy(p, x, y)
    tab.load(str(p))
    tab.on_fit_substrate()                  # background thread
    _wait_jobs(tab, "fit_substrate")
    assert len(tab.sub_result.peaks) == 4
    assert tab.correction.zero_shift == pytest.approx(0.05, abs=0.01)
    tab._on_span(45.0, 47.0)  # SRO (002) at ~46.2 deg, STO (002) at 46.47
    tab.sp_l.setValue(2)
    tab.chk_fextra.setChecked(True)
    tab.on_fit_film()
    assert tab.film_peaks
    df = tab.results_frame()
    # the automatic peak search already found the film peaks; the manual fit replaces (002), no duplicate
    assert (df["type"] == "substrate").sum() == 4
    assert (df[df["type"] == "film"]["hkl"] == "(0 0 2)").sum() == 1


def test_rsm_tab(window, tmp_path):
    tab = window.rsm
    TT, OM, I, qf = rsm_grid()
    p = tmp_path / "m.xrdml"
    write_xrdml_map(p, TT, OM, I)
    tab.load(str(p))
    tab.on_offset()
    _wait_jobs(tab, "fit_offset")
    assert tab.offset.d_omega == pytest.approx(0.12, abs=5e-3)
    tab.roi = (qf[0] - 0.03, qf[0] + 0.03, qf[1] - 0.04, qf[1] + 0.04)
    tab.on_fit()
    st = tab.peaks[0]["strain"]
    assert abs(st.relaxation) < 0.1
    tab.table.selectRow(0)
    window.rsm.plot.figure.savefig(tmp_path / "rsm.png")


def test_rt_tab(window, tmp_path):
    tab = window.rt
    p = tmp_path / "eto.dat"
    write_qd_sc(p)
    tab.add_file(str(p))
    assert tab.list.count() == 2
    tab.cb_mode.setCurrentIndex(0)
    tab.sp_win.setValue(0.3)
    tab.on_analyse()
    assert tab.results[-1][5] == pytest.approx(30.0, abs=0.3)  # T_mid
    tab.cb_qty.setCurrentIndex(1)
    tab.cb_branch.setCurrentIndex(2)
    tab.on_analyse()
    tab.cb_mode.setCurrentIndex(2)
    tab.cb_branch.setCurrentIndex(0)
    tab.on_analyse()
    assert len(tab.results) == 4                 # loading the file analyses the highlighted curve once


def test_harmonics_tab(window, tmp_path):
    tab = window.harmonics
    paths = []
    for k, T in enumerate((5.0, 10.0)):
        p = tmp_path / f"sw{k}.txt"
        write_lockin_sweep(p, T=T, seed=k)
        paths.append(p)
    rt = tmp_path / "rt.txt"
    write_lockin_rt(rt)
    tab.add_files(paths + [rt])
    tab.chk_plots.setChecked(False)
    assert tab.tbl_orient.rowCount() == 3
    tab.cb_o_j.setCurrentText("b")
    tab.cb_o_H.setCurrentText("c")
    tab.tbl_orient.selectAll()
    tab._apply_orient_selected()
    assert tab.orient[paths[0]].j_axis == "b" and "transverse" in tab.tbl_orient.item(0, 5).text()
    tab.on_run()
    assert len(tab.sweeps) == 2 and len(tab.rts) == 1
    assert all(r.orientation and r.orientation.H_axis == "c" for r in tab.sweeps.values())
    from evalprog.core import harmonics as hh_
    lib_o = hh_.Orientation(j_axis="[100]", H_axis="[001]", normal="(001)", angle_jH=90.0, out_of_plane=True,
                            source="Probenbibliothek: X | 2026-11-20")
    tab._apply_orientations({paths[0]: lib_o, paths[1]: None})    # as if chosen from the library
    assert tab.orient[paths[0]] is lib_o and tab.tbl_orient.cellWidget(0, 2).currentText() == "[001]"
    assert tab._row_orientation(0).source == lib_o.source          # extras survive while the axes are unchanged
    assert all(r.meta.get("Orientation source") for r in tab.sweeps.values() if r.path.stem.startswith(paths[0].stem))
    tab.cb_o_H.setCurrentText("b")
    tab._apply_orient_selected()       # after the run: results follow
    assert tab.series_title() == "Temperature series R(H) + R(T) - H ∥ b, j ∥ b" or \
        tab.series_title().startswith("Temperature series R(H)")
    assert "Temperature series R(H)" in tab.db.title()
    tab.tbl_orient.clearSelection()
    tab.cb_o_n.setCurrentText("c")
    tab._apply_orient_selected(only_selected=False)   # whole batch
    assert {o.normal for o in tab.orient.values()} == {"c"}
    assert all(r.meta["Orientation H vs j"].startswith("H ∥ j") for r in tab.sweeps.values())
    tab.on_rt_plot(save=True)
    tab.on_heating(all_=True)
    assert all(r.heating is not None for r in tab.sweeps.values())
    tab.file_list.selectAll()      # the Hall fit works on the measurements marked in the left column
    tab.on_hall()
    assert all(r.hall for r in tab.sweeps.values())
    hf_ = tab.hall_fit                           # Hall fit (AHE/THE) sub-tab
    assert hf_.cb_sweep.count() == 2
    hf_.cb_q.setCurrentText(hh_.HALL_QUANT["R"])
    hf_.sp_starts.setValue(3)
    hf_.on_sequence()
    _wait_jobs(hf_, "fit_stages")
    run = hf_._current()[1]
    assert [f.n for f in run["stages"]] == [1, 2, 3]
    hf_.ed_win.setText("0.05, 0.3")
    hf_.ed_bounds.setText("1:Hc=0.0,0.5")
    hf_.sp_n.setValue(2)
    hf_.on_stage()
    _wait_jobs(hf_, "fit_stages")
    assert run["stages"][-1].exclude == [(0.05, 0.3)] and hf_.table.rowCount() == 4
    hf_.btn_pick.setChecked(True)
    hf_._on_span(-0.3, -0.05)
    assert "-0.3" in hf_.ed_win.text()
    hf_.on_save()
    assert list((tmp_path / "output").glob("*_hallfit_*_comparison.csv"))
    ind_ = tab.induction                         # Inductance sub-tab
    ind_.sp_C.setValue(1.0)
    assert ind_.sl_C.value() == 100
    bar = tab.ind_page.bar                        # shared phase bar
    bar.cb_sig.setCurrentText(hh_.RE1)
    bar.cb_range.setCurrentText("±10°")
    bar.sl.setValue(bar.sl.maximum() // 2 + 100)     # window ±10°: 100 ticks = 0.5°
    assert abs(bar.value() - 0.5) < 1e-6 and abs(ind_.phi() - 0.5) < 1e-6
    bar.set_value(2.5)
    assert abs(tab.ind_page.phase.res().hall_phi["1st"] - 2.5) < 1e-6
    ind_.redraw()
    ind_.sp_ref_lo.setValue(5.0)
    ind_.sp_ref_hi.setValue(9.0)
    ind_.on_ref()
    for i in range(ind_.cb_comp.count()):
        ind_.cb_comp.setCurrentIndex(i)
        ind_.redraw()
    ind_.on_save()
    assert list((tmp_path / "output").glob("*_induction.csv"))
    tab.list_cmp.selectAll()
    tab.on_compare()
    tab.cb_cmp_sig2.setCurrentIndex(1)           # second signal on a right y-axis (replots)
    assert len(tab.plot_cmp.figure.axes) >= 3    # left, right axis, right plot (+ colour bar)
    tab.cb_cmap.setCurrentText("plasma")         # colours / line style (replots)
    tab.sp_lw.setValue(2.5)
    tab.cb_ls.setCurrentText("dotted")
    tab.chk_same_ud.setChecked(True)
    assert not tab.cb_ls_up.isEnabled() and tab._last_cmp["kw"]["style"]["cmap"] == "plasma"
    assert tab._last_cmp["kw"]["style"]["same_updown"] and tab._last_cmp["kw"]["style"]["lw"] == 2.5
    tab.chk_same_ud.setChecked(False)
    tab.cb_legend.setCurrentText("lower left")   # legend position / size / text
    tab.sp_leg.setValue(10)
    tab.act_leg["orientation"].setChecked(True)
    tab.ed_legnote.setText("HoAgGe L12")
    tab.ed_legnote.editingFinished.emit()
    assert tab._last_cmp["kw"]["style"]["legend_note"] == "HoAgGe L12"
    st = tab._last_cmp["kw"]["style"]
    assert st["legend"] == "lower left" and st["legend_size"] == 10 and "orientation" in st["legend_fields"]
    tab.chk_right_plot.setChecked(False)         # right plot off
    assert tab._last_cmp["kw"]["show_right"] is False
    tab.on_compare_save()
    tab.chk_right_plot.setChecked(True)
    tab.cb_cmp_sig2.setCurrentIndex(0)
    import sys
    errors = []
    old_hook, sys.excepthook = sys.excepthook, lambda *a: errors.append(a[1])
    try:
        assert tab.rb_rh.isChecked() or tab.rb_sym.isChecked()
        for rb in (tab.rb_rh, tab.rb_raw, tab.rb_sym, tab.rb_rh):
            rb.setChecked(True)
        for i in range(tab.cb_quant.count()):
            tab.cb_quant.setCurrentIndex(i)
        tab.cb_harm.setCurrentIndex(tab.cb_harm.count() - 1)
        tab.chk_err.setChecked(True)
    finally:
        sys.excepthook = old_hook
    assert not errors, errors
    tab.rb_raw.setChecked(True)
    assert (tmp_path / "output").is_dir()
    from evalprog.gui.db_widgets import current_db
    tab.db.ed_sample.setText("CIO9")
    tab.db.on_save()
    t = current_db().table()
    rh = t[t["technique"] == "R(H)"]
    assert len(rh) == 2 and rh["R(H) T (K)"].notna().all()
    assert current_db().curves(int(rh["id"].iloc[0]))


def test_afm_tab(window, tmp_path):
    tab = window.afm
    z, _ = afm_terraces()
    p = tmp_path / "img.spm"
    write_nanoscope(p, [("Height", z), ("Phase", z * 0)])
    tab.load(str(p))
    assert tab.wait()
    assert tab.cb_channel.count() == 2
    assert tab.result is not None
    tab.cb_bg.setCurrentText("terraces (facet level)")
    tab.cb_rows.setCurrentText("median of differences")
    assert tab.wait()
    steps = tab.hist.steps[tab.hist.steps > 0.2]
    assert np.median(steps) == pytest.approx(0.3905, abs=0.03)
    tab.set_profile((100.0, 1000.0), (1900.0, 1000.0))
    assert tab.wait()
    assert tab.profile is not None
    tab.cb_kind.setCurrentText("pits")
    tab.sp_thr.setValue(1.0)
    tab.on_features()                       # background thread
    _wait_jobs(tab, "find_features")
    assert tab.features.summary["count"] >= 5
    tab.chk_showmask.setChecked(True)
    tab.flush_plots()
    tab.plot.figure.savefig(tmp_path / "afm.png")
    # step analysis: wide profile across the steps, then a region
    tab.cb_smooth.setCurrentText("gaussian")
    tab.sp_smooth.setValue(8.0)
    tab.sp_width.setValue(10)
    tab.sp_edge.setValue(60.0)
    tab.set_profile((20.0, 300.0), (1980.0, 300.0))
    assert tab.wait()
    ps = tab.prof_steps
    assert len(ps.heights) >= 5
    assert np.median(np.abs(ps.heights)) == pytest.approx(0.3905, abs=0.03)
    tab.set_roi((300.0, 1000.0, 1100.0, 1900.0))
    assert tab.wait()
    assert tab.levelfit is not None and len(tab.levelfit.centers) >= 2
    assert tab.levelfit.ladder["step"] == pytest.approx(0.3905, abs=0.04)
    tab.flush_plots()
    tab.plot_hist.figure.savefig(tmp_path / "afm_hist.png")
    # lab book: step heights visible, image and histogram together in one row
    row = tab.db.labbook_row([tab.db_record()], "AFM")
    main = [r[0] for r in row.groups[0][1]]
    assert main[0] == "Sq" and "Step height, all levels (histogram)" in main and "Mean |step| (profile)" in main
    assert not any(n.startswith(("Level", "Profile step")) for n in main)
    figs = tab.db._labbook_paths(tmp_path / "lb.png", [])
    assert [p.name for p in figs] == ["lb.png", "lb_2.png"] and all(p.exists() for p in figs)
    tab.clear_roi()
    tab.cb_bow.setCurrentText("3")
    assert tab.wait()
    tab.on_auto_profile()
    _wait_jobs(tab, "auto_profile")
    assert tab.wait()
    assert tab.profile is not None and tab.auto is not None
    assert tab.sp_width.value() == tab.auto.width_px
    assert abs(tab.auto.steps.direction[0]) > 0.9   # synthetic steps run along y


def test_afm_manual_and_stale(window, tmp_path):
    """Manual mode only flags changes; a burst of changes ends with the newest settings."""
    tab = window.afm
    z, _ = afm_terraces()
    p = tmp_path / "img2.spm"
    write_nanoscope(p, [("Height", z)])
    tab.load(str(p))
    assert tab.wait()
    key = tab._key
    tab.chk_auto.setChecked(False)
    tab.sp_mask.setValue(3.0)
    assert tab.runner.is_idle() and tab._key == key
    assert "Evaluate" in tab.lbl_state.text()
    tab.btn_eval.click()
    assert tab.wait()
    assert tab._key != key and "mask_sigma=3.0" in tab._key[1]
    tab.chk_auto.setChecked(True)
    for v in (3.5, 4.0, 4.5, 5.0):          # burst: only the last one counts
        tab.sp_mask.setValue(v)
    assert tab.wait()
    assert "mask_sigma=5.0" in tab._key[1]
    assert "mask_sigma=5.0" in tab.db_record().settings["corrections"]


def test_database(window, tmp_path):
    from evalprog.gui.db_widgets import current_db
    x, y = xrd_scan(get_substrate("SrTiO3", "(001)"))
    p = tmp_path / "CIO9_xrd.xy"
    write_xy(p, x, y)
    tab = window.xrd
    tab.load(str(p))
    assert tab.db.sample() == "CIO9"
    tab.on_fit_substrate()
    tab._on_span(45.0, 47.0)
    tab.sp_l.setValue(2)
    tab.on_fit_film()
    tab.db.on_save()
    tab.db.on_save()                       # overwrite, not duplicate
    rt = window.rt
    rt.on_clear()
    rt.ed_name.setText("")
    q = tmp_path / "CIO9_eto.dat"
    write_qd_sc(q)
    rt.add_file(str(q))
    assert rt.ed_name.text() == "CIO9"
    rt.cb_mode.setCurrentIndex(0)
    rt.on_analyse()
    rt.db.on_save()
    db = current_db()
    t = db.table()
    n0 = len(t)
    assert (t["technique"] == "XRD").sum() == 1
    assert t["R(T) Tc_mid (K)"].dropna().item() == pytest.approx(30.0, abs=0.5)
    dbt = window.database
    dbt.reload()
    assert dbt.per_sample_mode()                          # one row per sample by default
    dbt._on_double_click(dbt.model.index(0, 0))           # -> the measurements of that sample
    assert not dbt.per_sample_mode() and dbt.only_sample and dbt.model.rowCount() >= 1
    dbt.b_all.click()
    assert dbt.per_sample_mode() and not dbt.only_sample
    dbt.cb_view.setCurrentText("per measurement")
    assert dbt.model.rowCount() == n0
    dbt.cb_tech.setCurrentText("XRD")
    assert dbt.model.rowCount() == 1
    dbt.cb_tech.setCurrentText("all")
    dbt.add_filter()
    f = dbt.filters[-1]
    f.cb_col.setCurrentText("R(T) Tc_mid (K)")
    f.cb_op.setCurrentText(">")
    f.ed_val.setText("20")
    dbt.refilter()
    assert dbt.model.rowCount() == 1
    dbt.remove_filter(f)
    dbt.view.selectAll()
    dbt._update_curve_names()
    dbt.cb_curve.setCurrentIndex(0)
    dbt.on_overlay()
    db.set_params("CIO9", {"T_Dep": 720})
    dbt.reload()
    dbt.cb_x.setCurrentText("syn: T_Dep")
    dbt.cb_y.setCurrentText("R(T) Tc_mid (K)")
    dbt.on_scatter()
    dbt.plot.figure.savefig(tmp_path / "db.png")
    # one row per sample
    dbt.cb_view.setCurrentText("per sample")
    df = dbt.model.df
    row = df[df["sample"] == "CIO9"].iloc[0]
    assert "XRD" in row["techniques"] and "R(T)" in row["techniques"]
    assert row["R(T) Tc_mid (K)"] == pytest.approx(30.0, abs=0.5)
    assert "XRD c mean (Å)" in df.columns
    dbt.cb_x.setCurrentText("syn: T_Dep")
    dbt.cb_y.setCurrentText("R(T) Tc_mid (K)")
    dbt.on_scatter()
    dbt.view.selectRow(int(df.index[df["sample"] == "CIO9"][0]))
    assert len(dbt.selected()) == row["measurements"]
    dbt.cb_view.setCurrentText("per measurement")
    # exported files are referenced, automatic saving is armed after an evaluation
    csv = tmp_path / "CIO9_xrd_results.csv"
    csv.write_text("x")
    tab.db.on_save()                       # the last fit is not saved yet: a path is only linked to a saved evaluation
    tab.db.attach(csv, "results csv")
    t = db.table()
    mid = int(t.loc[t["technique"] == "XRD", "id"].item())
    assert ("results csv", str(csv)) in db.files(mid)
    tab.db.on_save()                       # re-saving keeps the file reference
    t = db.table()
    mid = int(t.loc[t["technique"] == "XRD", "id"].item())
    assert [r for r, _p in db.files(mid)].count("results csv") == 1
    root = Path(os.environ["EVALPROG_ARCHIVE_ROOT"])
    tab.db.on_archive()
    folder = root / "CIO" / "CIO9" / "XRD"
    assert (folder / "CIO9_xrd_results.csv").exists() and (folder / "CIO9_xrd_curves.csv").exists()
    assert (root / "CIO" / "CIO_overview.csv").exists()
    tab._on_span(45.3, 47.0)                 # another range: identical results would not be written again
    tab.on_fit_film()
    tab.db._timer.stop()
    tab.db.on_archive()                      # second evaluation of the same file: v2, v1 stays
    assert (folder / "CIO9_xrd_results_v2.csv").exists() and (folder / "CIO9_xrd_results.csv").exists()
    t = db.table()
    mid = int(t.loc[t["technique"] == "XRD", "id"].item())
    assert any(f[1].endswith("CIO9_xrd_results_v2.csv") for f in db.files(mid))
    assert db.get_sample("CIO9")["series"] == "CIO"
    tab.on_fit_film()
    assert not tab.db._timer.isActive()      # saved only with the button ...
    tab.db.chk_auto.setChecked(True)         # ... unless automatic saving is switched on
    tab.on_fit_film()
    assert tab.db._timer.isActive()
    tab.db._timer.stop()
    # elabFTW dialog and the results that would be appended
    from evalprog.gui.elab_dialog import ElabTargetDialog
    row = tab.db.labbook_row([tab.db_record()], "XRD: x.xy")
    assert row.results and row.results[0][0].startswith("c")
    assert row.section == "XRD 2θ-ω" and any(p[0] == "Substrat" for p in row.params)
    ents = [{"id": 3, "title": "CIO8_STO(001)", "category_title": "Thin Film Growth", "status_title": "Running",
             "date": "2026-11-01", "fullname": "A", "modified_at": "2026-11-02 10:00:00"},
            {"id": 12, "title": "CIO9_STO(001)", "category_title": "Thin Film Growth", "status_title": "Success",
             "date": "2026-11-20", "fullname": "B", "modified_at": "2026-11-21 10:00:00"},
            {"id": 40, "title": "Termination STO", "category_title": "Sample Preparation", "status_title": "",
             "date": "2026-11-22", "fullname": "A", "modified_at": "2026-11-22 10:00:00"}]
    dlg = ElabTargetDialog(None, "XRD: x.xy", "CIO9", None, entries=ents)
    assert dlg.target() == ("experiments", 12)          # preselected from the sample name
    # R(H) into a sample entry: section 'Auswertung', existing groups and rows offered, default: add
    from evalprog.db import labbook
    from evalprog.db.store import Measurement, Result
    old = labbook.build_row("R(H)", [Measurement("CIO9", "R(H)", results=[Result("R_H", 1e-9, None, "m^3/C")])], "old")
    ents[1]["body"] = labbook.add_evaluation("", old.section, labbook.row_html(old), "H ∥ c")
    d2 = ElabTargetDialog(None, "new", "CIO9", None, entries=ents, technique="R(H)", same=lambda b, thin: old.ref)
    d2._update_place()
    assert d2.replace_ref() == "" and d2.cb_group.findText("H ∥ c") > 0 and "already in the entry" in d2.lbl_place.text()
    d2.cb_group.setCurrentText("H ∥ a")
    assert d2.group() == "H ∥ a" and "H ∥ a" in d2.lbl_place.text()
    d2.cb_replace.setCurrentIndex(1)
    assert d2.replace_ref() == old.ref and d2.group() == ""
    d3 = ElabTargetDialog(None, "x", "CIO9", None, entries=ents, technique="XRD")
    d3._update_place()
    assert "row 'XRD'" in d3.lbl_place.text() and not d3.cb_group.isEnabled()
    dlg.ed_search.setText("termination")
    assert sum(not dlg.table.isRowHidden(i) for i in range(3)) == 1
    dlg.ed_search.setText("")
    dlg.cb_cat_f.setCurrentText("Thin Film Growth")
    assert sum(not dlg.table.isRowHidden(i) for i in range(3)) == 2
    dlg.table.sortItems(0)
    assert dlg.table.item(0, 0).text() == "3"
    dlg.rb_new.setChecked(True)
    assert dlg.new_entry()["title"] == "CIO9"
    dlg.close()
    # one click: raw file back into its tab
    row = t[t["technique"] == "XRD"].to_dict("records")
    n = len(window.xrd.entries)          # the XRD tab keeps a list of scans; a file that is already open is not loaded twice
    window.open_measurements(row)
    assert len(window.xrd.entries) == n and window.xrd.scan is not None
    assert window.current_tab() is window.xrd


def test_noise_tab(window, tmp_path):
    from synth import write_noise_h5
    tab = window.noise
    fs, n = 1000.0, 150_000
    rng = np.random.default_rng(0)
    paths = []
    for i, (lvl, ref) in enumerate(((2e-14, 0), (1e-14, 1))):
        p = tmp_path / f"noise{i}.h5"
        x = 1e-3 + rng.normal(0, np.sqrt(lvl * fs / 2), n)
        write_noise_h5(p, {"DEV1_d0": (x, x * 0)}, fs, label=f"file {i}", reference=ref,
                       settings={"DEV1": [{"timeconstant": 0.002, "order": 4}]})
        paths.append(p)
        tab.add_file(p)
    assert tab.list.count() == 2 and tab.cb_ref.currentIndex() == 2   # reference = file 2
    tab.sp_seg.setValue(4.0)
    tab.run_blocking()
    assert len(tab.spectra) == 2
    tab.sp_f1.setValue(1.0)
    tab.sp_f2.setValue(30.0)
    from evalprog.gui.common import flush_debounced
    flush_debounced(tab)                    # spin boxes are debounced
    cmp = dict(tab.comparisons)
    cr = next(iter(cmp.values()))
    assert cr["mean_ratio"] == pytest.approx(2.0, rel=0.1)
    tab.chk_norm.setChecked(True)
    saved = tab.save()
    assert all(p.exists() for p in saved)
    assert (tmp_path / "output" / "noise0_DEV1_d0_x_noise_psd.csv").exists()
    # background thread with progress
    tab.on_run()
    from PySide6.QtWidgets import QApplication
    import time
    t0 = time.time()
    while tab._thread is not None and time.time() - t0 < 30:
        QApplication.processEvents()
        time.sleep(0.02)
    assert tab._thread is None and tab.bar.value() == 100   # cleared in test_noise_database


def test_noise_database(window, tmp_path):
    tab = window.noise
    assert tab.spectra, "runs after test_noise_tab"
    tab.db.ed_sample.setText("NZ1")
    m = tab.db_record()
    assert m.technique == "Noise" and {r.key for r in m.results} >= {"alpha", "P_band"}
    assert m.curves and m.curves[0].x_label == "f (Hz)"
    tab.clear()


def test_comparison_panels(window, tmp_path):
    """Every tab with a Comparison sub-tab draws it without error."""
    for tab in (window.noise, window.xrd, window.rt, window.mpms, window.rocking):
        cmp = getattr(tab, "cmp", None)
        assert cmp is not None, type(tab).__name__


def test_plot_font_dialog(window, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from evalprog.core import plotstyle as ps
    from evalprog.gui import common

    ini = QSettings(str(tmp_path / "fonts.ini"), QSettings.IniFormat)
    monkeypatch.setattr(common, "settings", lambda: ini)   # never write the user's settings
    common.PlotFontsDialog._instance = None
    dlg = common.PlotFontsDialog.open_dialog(window)
    try:
        dlg.sp_all.setValue(16)
        assert ps.FONTS == {k: 16.0 for k in ps.FONT_KEYS}
        dlg.spins["tick"].setValue(12)
        assert ps.FONTS["tick"] == 12 and ps.FONTS["label"] == 16
        assert float(ini.value("plot_font/tick")) == 12
        plot = window.rt.plot
        ax = plot.figure.axes[0] if plot.figure.axes else plot.figure.add_subplot()
        ax.set_xlabel("T (K)", fontsize=7)
        plot.canvas.draw()
        assert ax.xaxis.label.get_fontsize() == 16
        # remembered: loaded again at start-up
        ps.set_fonts(label=0, tick=0, legend=0, title=0)
        common.load_plot_fonts()
        assert ps.FONTS["tick"] == 12
        dlg.reset()
        assert not any(ps.FONTS.values())
        plot.canvas.draw()
        assert ax.xaxis.label.get_fontsize() == 7
    finally:
        dlg.close()
        common.PlotFontsDialog._instance = None
        ps.set_fonts(label=0, tick=0, legend=0, title=0)


def test_presets_batch_watch(window, tmp_path, monkeypatch):
    from evalprog.gui import workflow
    monkeypatch.setattr(workflow, "PRESET_DIR", tmp_path / "presets")
    tab = window.xrd
    assert workflow.preset_group(tab) == "xrd"
    tab.sp_npeaks.setValue(3)
    workflow.save_preset(tab, "STO test")
    tab.sp_npeaks.setValue(1)
    assert workflow.apply_preset(tab, "STO test") == []
    assert tab.sp_npeaks.value() == 3
    # batch: two scans, results of both collected
    load = workflow.tab_loaders(window)[tab]
    rows = []
    for i in range(2):
        x, y = xrd_scan(get_substrate("SrTiO3", "(001)"))
        p = tmp_path / f"b{i}.xy"
        write_xy(p, x, y)
        rows.append(workflow.results_rows(p, workflow.evaluate_file(tab, load, p, "STO test")))
    assert [r["file"] for r in rows] == ["b0.xy", "b1.xy"]
    assert all(len(r) > 2 for r in rows)
    # watch folder: a new file is loaded once its size is stable
    d = tmp_path / "watch"
    d.mkdir()
    n0 = len(tab.entries)
    w = workflow.FolderWatcher(window, tab, load, d, exts=["xy"], settle_s=0.0)
    write_xy(d / "new.xy", x, y)
    (d / "ignore.txt").write_text("x")
    w.check()
    w.check()
    w.stop()
    assert len(tab.entries) == n0 + 1


def test_evaluation_menu_every_page(window):
    """The Evaluation menu builds for every page (start page, database, sub-tabs ...)."""
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Evaluation")
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        menu.aboutToShow.emit()
        assert menu.actions()
    window.tabs.setCurrentIndex(0)


# ---------------------------------------------------------------- smoke tests: tabs without own tests
def test_rocking_tab(window, tmp_path):
    tab = window.rocking
    om = np.linspace(15.5, 17.5, 401)
    y = 50 + 1e4 * np.exp(-0.5 * ((om - 16.5) / 0.02) ** 2) + 300 * np.exp(-0.5 * ((om - 16.5) / 0.3) ** 2)
    p = tmp_path / "rc.xy"
    write_xy(p, om, y)
    tab.add_files([str(p)])
    assert len(tab.entries) == 1
    tab.on_fit()
    _wait_jobs(tab, "fit")
    df = tab.results_frame()
    assert len(df) >= 1
    tab.plot.figure.savefig(tmp_path / "rc.png")


def test_xrr_tab(window, tmp_path):
    from evalprog.core import xrr
    tab = window.xrr
    lam = 1.5406
    tt = np.linspace(0.2, 6.0, 1200)
    q = 4 * np.pi / lam * np.sin(np.radians(tt / 2))
    r = xrr.parratt(q, [0, 4.0e-5 - 2e-7j, 3.9e-5 - 1e-7j], [200.0], [3.0, 2.0])
    write_xy(tmp_path / "xrr.xy", tt, 1e6 * r + 1.0)
    tab.add_files([str(tmp_path / "xrr.xy")])
    assert len(tab.scans) == 1
    tab.plot.figure.savefig(tmp_path / "xrr.png")


def test_ellipsometry_tab(window, tmp_path):
    tab = window.ellipsometry
    cols = ["Time[s]", "Intensity[V]", "R_f", "Theta_f", "f_SEN", "f_factor", "R_2f", "Theta_2f", "2f_SEN",
            "2f_factor", "Heater Current [A]", "Pyrometer Temperature [°C]", "Syringe1", "Syringe2",
            "Syringe3", "Syringe4", "Status"]
    lines = ["\t".join(cols)]
    for i in range(300):
        t = i * 1.0
        lines.append("\t".join(str(v) for v in [t, 1.0, 0.01 + 1e-5 * t, 10.0, 1, 1, 0.005, 20.0, 1, 1, 2.0,
                                                 650.0, 0, 0, 0, 0, "growth" if i > 100 else "heat"]))
    p = tmp_path / "run.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    tab.load_film(str(p))
    assert tab.film is not None and len(tab.film.df) == 300
    tab.plot.figure.savefig(tmp_path / "ell.png")


def test_fsweep_tab(window, tmp_path):
    tab = window.fsweep
    f = np.logspace(1, 5, 60)
    z = 100 / (1 + 1j * f / 1e4)
    p = tmp_path / "DEV1_fscan.csv"
    p.write_text("# V/I sweep DEV1\nf_Hz,abs,phase_deg\n"
                 + "\n".join(f"{a},{abs(b)},{np.degrees(np.angle(b))}" for a, b in zip(f, z)), encoding="utf-8")
    tab.add_files([str(p)])                 # read in the background
    _wait_jobs(tab, "_load_job")
    assert tab.series and tab.files
    tab.plot.figure.savefig(tmp_path / "fs.png")


def test_relaxation_tab(window, tmp_path):
    from synth import write_zi_h5, zi_loop_table
    tab = window.relaxation
    p = tmp_path / "20260101_000000_S1_relax.h5"
    write_zi_h5(p, zi_loop_table(n_down=20))
    tab.add_files([str(p)])
    _wait_jobs(tab, "_load_job")
    assert tab.series and tab.files
    tab.plot.figure.savefig(tmp_path / "relax.png")


def test_phase_and_plan_tabs(window):
    window.phase.reload()
    window.phase.reload_points()
    window.plan.on_load(quiet=True)


def test_help_for_every_page(window):
    from evalprog.gui import help as page_help
    text = page_help.readme_path().read_text(encoding="utf-8")
    for title, heading in page_help.SECTIONS.items():
        assert page_help.section(text, heading), f"README has no section '## {heading}' for page {title}"
    window.tabs.setCurrentIndex(1)
    dlg = page_help.show_help(window)
    assert "Help" in dlg.windowTitle()
    dlg.close()
    window.tabs.setCurrentIndex(0)


def test_precursor_dialog(window, tmp_path, monkeypatch):
    """Database column 'precursors' and the dialog writing into a fake elabFTW entry."""
    import json as _json

    from evalprog.db import elab, elab_users
    from evalprog.db import precursors as P
    from evalprog.db.store import Measurement
    from evalprog.gui import precursor_dialog as pd_mod
    from evalprog.gui.db_tab import PRECURSOR_COL
    from evalprog.gui.db_widgets import current_db
    from test_precursors import BODY

    db = current_db()
    ent = {"id": 872, "title": "LSCO77_LSAO", "body": BODY, "category_title": "Thin Film Growth",
           "modified_at": "t0", "locked": 0, "items_links": []}
    elab.apply_entry(db, elab.entry_from_entity(ent))
    db.save_measurement(Measurement(sample="LSCO77", technique="XRD", raw_path=str(tmp_path / "x.xy")))
    tab = window.database
    tab.reload()
    assert tab.full.loc[tab.full["sample"] == "LSCO77", PRECURSOR_COL].iloc[0] == "missing: Prec2 m"

    calls = []

    class Fake:
        def _get(self, path, **_):
            return dict(ent)

        def _request(self, method, path, data=None, ctype=None):
            calls.append((method, path))
            if method == "PATCH":
                ent["body"] = _json.loads(data)["body"]
                ent["modified_at"] = "t1"
            return 200, {}, ""

    monkeypatch.setattr(elab_users, "client_for", lambda user: Fake())
    monkeypatch.setattr(elab_users.Users, "names", lambda self: ["tester"])
    monkeypatch.setattr(elab_users.Users, "save", lambda self: None)
    monkeypatch.setattr(P, "load_cache", lambda path=None: ([P.Resource(224, "Strontium (II) acetylacetonate",
                                                                         "Chemicals")], "today"))
    monkeypatch.setattr(pd_mod.QMessageBox, "question", lambda *a, **k: pd_mod.QMessageBox.Yes)
    monkeypatch.setattr(pd_mod.QMessageBox, "information", lambda *a, **k: None)
    dlg = pd_mod.PrecursorDialog(db, "LSCO77", window)
    ed = {(c.layer + c.label): (f, cb) for c, f, cb in dlg._editors}
    assert "cap Prec1" not in ed and "T_Dep" in ed           # capping layer unused -> hidden
    assert dlg.table.columnCount() == 6
    f3, cb3 = ed["Prec3"]
    cb3.setCurrentIndex(1)
    f3["mass"].setText("5,2")
    ed["Prec2"][0]["mass"].setText("74.6")
    assert not ed["Prec1"][0]["mass"].isEnabled()           # filled mass is not editable
    assert not ed["Dep"][0]["volume"].isEnabled()
    dlg.on_write(dry=False)
    assert [m for m, _ in calls] == ["PATCH", "POST"]
    tab.reload()
    assert tab.full.loc[tab.full["sample"] == "LSCO77", PRECURSOR_COL].iloc[0] == "complete"
    p = db.get_params("LSCO77").set_index("key")
    assert float(p.loc["Prec3 m", "value"]) == 5.2
    dlg.close()


def test_xrd_fringe_panel(window, tmp_path, monkeypatch):
    from evalprog.core.xrd import fringes as F
    from evalprog.gui import xrd_fringe_panel

    def raiser(parent, title, exc, **_kw):
        raise AssertionError(f"{title}: {exc}")
    monkeypatch.setattr(xrd_fringe_panel, "show_error", raiser)
    tab = window.xrd
    tab.chk_autorun.setChecked(False)          # a pure fringe scan: no automatic substrate / peak search
    x, y = F.synth_laue_scan(c=3.95, n_cells=40, l=2)
    p = tmp_path / "laue.xy"
    write_xy(p, x, y)
    tab.load(str(p))
    pan = tab.fringes
    tab.tabs.setCurrentWidget(pan)
    tab.span_range = (x.min(), x.max())
    pan.on_take_range()
    pan.sp_l.setValue(2)
    pan.on_fringes()
    assert abs(pan._res()["laue"].thickness - 158) < 8
    pan.on_fit_laue()
    _wait_jobs(pan, "fit_laue")
    assert abs(pan._res()["laue_fit"].params["N"] - 40) < 1.5
    keys = [r.key for r in pan.db_results()]
    assert "thickness (Laue fit)" in keys and "thickness (Laue fringes)" in keys
    rec = tab.db_record()
    assert any(c.name == "Laue model" for c in rec.curves)

    x, y = F.synth_superlattice_scan(n_a=8, n_b=4, n_rep=10, l=2)
    p = tmp_path / "sl.xy"
    write_xy(p, x, y)
    tab.load(str(p))
    tab.span_range = (x.min(), x.max())
    pan.on_take_range()
    pan.sp_da.setValue(3.905)
    pan.sp_db.setValue(3.95)
    pan.sp_na.setValue(8)
    pan.sp_nb.setValue(4)
    pan.sp_nsat.setValue(3)
    pan.on_satellites()
    assert abs(pan._res()["sat"].period - 47.04) < 1.5
    pan.on_suggest()
    pan.on_fit_sl()
    _wait_jobs(pan, "fit_superlattice")
    assert abs(pan._res()["sl_fit"].params["period"] - 47.04) < 0.1
    pan.on_clear()
    assert pan.db_results() == []


def test_tem_tab(window, tmp_path):
    from synth import tem_cross_section, write_dm
    tab = window.tem
    img = tem_cross_section(px=0.04, film=(7.0, 17.0), width=1.0)
    p = tmp_path / "Rutu_TEM_0001.dm4"
    write_dm(p, img, scale=0.04, units="nm", name="HAADF")
    tab.load(str(p))
    assert tab.wait(120)
    r = tab.result
    assert r is not None
    assert r.film_layer().thickness == pytest.approx(10.0, abs=0.3)
    assert any(q.startswith("Layer") for q, *_ in tab.results)
    # region: only substrate and film
    tab.set_roi((0.0, 14.0, 2.0, 12.0))
    assert tab.wait(120)
    assert len(tab.result.interfaces) == 1
    tab.clear_roi()
    assert tab.wait(120)
    # calibration with a substrate from the list
    i = tab.cb_sub.findText("SrTiO3")
    tab.cb_sub.setCurrentIndex(i)
    assert tab.wait(120)
    assert tab.result.settings.ref_perp_nm == pytest.approx(0.3905)
    tab.on_save_results()
    tab.on_save_profile()
    tab.on_save_figs()
    out = tmp_path / "output"
    assert (out / "Rutu_TEM_0001_TEM_results.csv").exists()
    assert (out / "Rutu_TEM_0001_TEM_profile.csv").exists()
    assert (out / "Rutu_TEM_0001_TEM.png").exists()
    ms = tab.db_record()
    assert ms.technique == "TEM"
    keys = {r.key for r in ms.results}
    assert "thickness" in keys and "strain_perp" in keys
    for w in (tab.plot_prof, tab.plot_fft):
        tab.tabs.setCurrentWidget(w)
    tab.on_clear()
    assert tab.result is None


def test_resources_tab(window):
    import time
    from test_resources import ITEMS, UNITS, FakeClient
    from evalprog.db import resources as R
    from evalprog.gui.db_widgets import current_db
    tab = window.resources
    db = current_db()
    db.ensure_sample("RES1", material="CIO", substrate="STO", orientation="(001)")
    db.set_params("RES1", {"Prec1": "Kupfer(II)-acetylacetonat", "Prec1 m": 15.7,
                           "Substrate": "STO (001) BOE terminated", "elab: date": "2026-12-15"}, source="elabFTW")
    tab._fetched(R.build(ITEMS, UNITS), None)            # automatic booking is off in tests
    assert len(R.load_from_db(db)[0]) == len(ITEMS)       # kept in the (shared) database
    window.sidebar.select("Resources")
    assert tab.table.rowCount() == 6                     # substrates + chemicals, not the PPMS
    tab.scope.setCurrentIndex(1)
    assert tab.table.rowCount() == 2
    tab.scope.setCurrentIndex(0)
    tab.search.setText("airlock")
    assert tab.table.rowCount() == 2
    tab.search.setText("")
    tab.low_only.setChecked(True)
    names = [tab.table.item(i, 0).text() for i in range(tab.table.rowCount())]
    assert set(names) == {"STO (001) BOE terminated", "Kupfer(II)-acetylacetonat"}
    tab.table.selectRow(names.index("Kupfer(II)-acetylacetonat"))
    states = {tab.use_table.item(i, 0).text(): tab.use_table.item(i, 4).text()
              for i in range(tab.use_table.rowCount())}
    assert states["RES1"] == "not booked yet"
    tab.low_only.setChecked(False)
    # opening tabs books nothing: in tests the labbook check is off (EVALPROG_NO_SYNC)
    tab._fetched(None, RuntimeError("offline"))          # keeps what is shown
    assert "not reachable" in tab.status.text() and tab.table.rowCount() == 6


def test_todo_tab(window, tmp_path, monkeypatch):
    from datetime import datetime
    from test_todos import FakeElab
    from evalprog.db import todos as T
    from evalprog.gui import todo_tab
    monkeypatch.setattr(T, "CACHE", tmp_path / "todos.json")
    el = FakeElab()
    T.add(el, T.PROBLEM, "Contacts open", {"kind": "experiments", "id": 872, "title": "LSCO55_LSAO(001)"},
          author="Anna Muster", to="Ludwig Scheuchenpflug")
    tab = window.todos
    window.sidebar.select("To-dos")

    def fetched():
        return {"todos": T.fetch(el, "team", T.load_known()), "me": T.me(el), "people": T.team_names(el),
                "bookings": T.bookings(el, 8, now=datetime(2026, 12, 12, 9, 0))}

    tab._fetched_all(fetched(), None)
    assert tab.table.rowCount() == 3                     # open only: personal, Pump T-piece, problem
    assert tab.table.item(0, 0).text() == "Problem"      # problems first
    assert tab.table.item(0, 3).text() == "Ludwig Scheuchenpflug" and "1 for you" in tab.status.text()
    assert "PPMS Dynacool 9T" in tab.lbl_book.text()
    tab.people_sel.setCurrentIndex(1)
    assert tab.table.rowCount() == 1
    tab.people_sel.setCurrentIndex(2)
    assert tab.table.rowCount() == 0
    tab.people_sel.setCurrentIndex(0)
    tab.show_sel.setCurrentIndex(1)
    assert tab.table.rowCount() == 4
    tab.kind.setCurrentIndex(2)
    assert tab.table.rowCount() == 1
    tab.kind.setCurrentIndex(0)
    tab.search.setText("pump")
    assert tab.table.rowCount() == 1
    tab.search.setText("")
    tab.show_sel.setCurrentIndex(0)
    monkeypatch.setattr(tab, "client", lambda: el)
    monkeypatch.setattr(tab, "reload", lambda *a: tab._fetched_all(fetched(), None))
    tab.table.selectRow(0)
    t = tab.current()
    assert t.text == "Contacts open" and tab.b_done.isEnabled() and not tab.b_reopen.isEnabled()
    tab._comments_done(("experiments", 872), [], None)
    assert "No comments yet" in tab.disc.toPlainText()
    tab.ed_comment.setText("Bonding tomorrow")
    tab.on_comment()
    assert "Bonding tomorrow" in tab.disc.toPlainText() and tab.ed_comment.text() == ""
    monkeypatch.setattr(todo_tab.QInputDialog, "getText", lambda *a, **k: ("rebonded", True))
    tab.on_done()
    assert tab.table.rowCount() == 2 and "0 open problems" in tab.status.text()

    dlg = todo_tab.TodoDialog(lambda: el, [{"kind": "experiments", "id": 872, "title": "LSCO55"}], T.TODO,
                              people=T.team_names(el))
    assert dlg.cb_entry.currentData() == todo_tab.GROUP and dlg.chk_dead.isEnabled()
    dlg.cb_entry.setCurrentIndex(1)
    assert dlg.cb_entry.currentData() is None and not dlg.chk_dead.isEnabled() and not dlg.cb_to.isEnabled()
    dlg.ed_search.setText("PPMS")
    dlg.on_search()
    assert dlg.cb_entry.currentData()["id"] == 9 and dlg.chk_dead.isEnabled()
    dlg.ed_text.setPlainText("Refill helium")
    dlg.cb_to.setCurrentText("Anna Muster")
    v = dlg.values()
    assert v["entity"]["kind"] == "items" and v["to"] == "Anna Muster"

    tab.chk_remind.setChecked(True)
    monkeypatch.setattr(todo_tab, "settings", lambda: _MemSettings())
    due = tab.remind(datetime(2026, 12, 14, 7, 0))
    assert len(due) == 1 and due[0][4] == "in 30 min"
    assert tab.remind(datetime(2026, 12, 14, 7, 10)) == []
    tab._fetched(None, RuntimeError("offline"))
    assert "not reachable" in tab.status.text() and tab.table.rowCount() == 2


class _MemSettings:
    store = {}

    def value(self, k, default=None, type=None):
        return self.store.get(k, default)

    def setValue(self, k, v):
        self.store[k] = v


def test_induction_workflow(window, tmp_path):
    """Induction page: Apply writes the analysed file, steps 2-4 need the applied phase, a new phase makes
    later steps stale, and a fresh tab reads the analysed file again."""
    import json
    tab = window.harmonics
    p = tmp_path / "sw0.txt"
    write_lockin_sweep(p, T=5.0, seed=0)
    tab.add_files([p])
    tab.chk_plots.setChecked(False)
    tab.on_run()
    pg = tab.ind_page
    mine = tab.sweeps[str(p)]
    # the window is shared with other tests: earlier sweeps with the same file name, T and I must not be mixed up
    twins = [r for k, r in tab.sweeps.items() if k != str(p) and r.path.name == p.name and r.T_K == mine.T_K]
    assert twins and len({r.label for r in tab.sweeps.values()}) == len(tab.sweeps)
    assert mine.label_suffix and "sw0" in mine.label
    ana = lambda: [tab.ana_list.item(i).data(256 + 1) for i in range(tab.ana_list.count())]
    assert mine.label not in ana()                                             # nothing applied yet
    twins = [r for k, r in tab.sweeps.items() if k != str(p) and r.path.name == p.name and r.T_K == mine.T_K]
    assert twins and len({r.label for r in tab.sweeps.values()}) == len(tab.sweeps)
    assert mine.label_suffix and "sw0" in mine.label
    tab.select_sweeps([mine])                                                  # as a click in the left column
    res = pg.phase.res()
    assert res is not None
    tab.tabs.setCurrentWidget(pg.wrappers[0][1])        # Phase step
    pg.bar.set_value(1.5)
    tab.tabs.setCurrentWidget(pg.wrappers[1][1])        # leaving the phase step applies the turned phase
    assert res.hall_phi["1st"] == 1.5 and tab.records.has_phase(tab.key_of(res))
    tab.tabs.setCurrentWidget(pg.wrappers[0][1])
    pg.bar.set_value(2.0)
    pg.on_apply()
    f = tmp_path / "analyzed"
    jf = list(f.glob("*.json"))
    assert len(jf) == 1 and mine.label in ana()
    data = json.loads(jf[0].read_text(encoding="utf-8"))
    assert data["steps"]["phase"]["hall_phi"] and data["curves"]
    tab.tabs.setCurrentWidget(pg.wrappers[1][1])        # inductance, apply
    pg.on_apply()
    tab.tabs.setCurrentWidget(pg.wrappers[3][1])        # Hall AHE + THE
    pg.on_apply()
    st = tab.records.status(tab.key_of(res))
    assert st["phase"] == "done" and st["inductance"] == "done" and st["hallfit"] == "done"
    tab.tabs.setCurrentWidget(pg.wrappers[0][1])
    pg.bar.set_value(4.0)
    pg.on_apply()                                       # new phase → later steps outdated
    st = tab.records.status(tab.key_of(res))
    assert st["inductance"] == "stale" and st["hallfit"] == "stale"
    assert any("⚠" in tab.ana_list.item(i).text() for i in range(tab.ana_list.count())
               if tab.ana_list.item(i).data(256 + 1) == mine.label)
    n = len(res.vloop)
    pg.phase.sp_cut.setValue(5.0)                       # cut the high-field points and apply it
    assert len(res.vloop) < n and float(res.vloop["Field [Oe]"].abs().max()) <= 5.0 * 1e4 + 1
    pg.on_apply()
    pg.phase.sp_cut.setValue(100.0)
    assert len(res.vloop) == n
    pg.phase.sp_cut.setValue(5.0)
    pg.on_apply()
    tab.tabs.setCurrentWidget(pg.phase)                 # a turned phase is kept when going on to the next step
    pg.phase.bar.set_value(12.0)
    tab.tabs.setCurrentWidget(pg.wrappers[2][1])
    assert res.hall_phi["1st"] == pytest.approx(12.0)
    assert tab.records.get(tab.key_of(res), "phase")["hall_phi"]["1st"] == pytest.approx(12.0)
    from evalprog.core import harmonics as hh_          # THE (residual of the applied fit) in the comparison
    tab.tabs.setCurrentWidget(pg.wrappers[3][1])       # fit AHE + THE and apply, then drop the fit in memory
    tab.hall_fit._fit([1], wait=True)
    assert tab.hall_fit.the_curve(res) is not None
    pg.on_apply()
    tab.hall_fit.runs.clear()
    res.hall_phi["1st"] = 4.0
    tab.records.data[tab.key_of(res)]["hallfit"].update(phase_ref=dict(tab.records.get(tab.key_of(res), "phase")["hall_phi"]),
                                                        cut_ref=tab.records.get(tab.key_of(res), "phase").get("h_max_T"))
    res.the_resid = tab._the_of(res)
    B_, br_, y_, u_ = hh_.get_curve(res, hh_.THE_COL, "sym", "V")
    assert len(B_) == len(br_) == len(y_) and len(y_) > 10 and u_
    res.hall_phi["1st"] = 12.0
    tab.records.data.clear()                            # as after a restart: read the file again
    res.hall_phi.clear()
    tab.sync_records()
    assert abs(next(v for v in res.hall_phi.values() if v) - 12.0) < 1e-6
    tab.tabs.setCurrentWidget(tab.rh_page.wrappers[1][1])
    tab.rh_page.select([mine])
    from evalprog.gui import phase_page as pp_
    errs = []
    pp_.show_error = lambda parent, title, e: errs.append(str(e))
    tab.rh_page.phase.on_auto()
    tab.rh_page.phase.cb_crit.setCurrentIndex(1)
    tab.rh_page.phase.on_auto()
    assert not errs, errs
    tab.list_cmp.selectAll()                            # Comparison after the Induction steps
    tab.on_compare()


def test_nhe_uses_turned_phase_and_analyzed_click(window, tmp_path):
    """Hall − NHE works on the rotated signal (known φ, R0, A) and follows a click under 'Analyzed files'."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from evalprog.core import hall_fit as hf_, harmonics as hh_
    R0, A = 0.8, 2.0                                    # Ω/T, Ω
    H = np.r_[np.arange(60000, -60001, -200.0), np.arange(-60000, 60001, 200.0)]
    hc = np.where(np.arange(H.size) < H.size // 2, -0.4, 0.4)
    paths = []
    for name, phi in (("phaseA", 40), ("phaseB", -65)):
        z = (R0 * H / 1e4 + A * np.tanh((H / 1e4 - hc) / 0.15) + 5) * np.exp(1j * np.radians(phi))
        p = tmp_path / f"{name}.txt"
        p.write_text("1.000,_Harm_,1000.000,_Hz_,5.0,_V_,j= ,4.8e7,_Tc=_,1.1,0.000,°,A=,2.0,I=,0.0001,R=,0.000\n"
                     "Feld [Oe],ReZ [V],ImZ [V],Tempertur [K]\n"
                     + "\n".join(f"{h:.4f},{v.real:.10f},{v.imag:.10f},2.0" for h, v in zip(H, z)), encoding="utf-8")
        paths.append(p)
    tab = window.harmonics
    tab.on_clear()
    tab.rb_xy.setChecked(True)
    tab.chk_plots.setChecked(False)
    tab.add_files(paths)
    tab.on_run()
    pg = tab.ind_page
    window.sidebar.select("Induction")

    def shown():                    # value at the highest field after the subtraction, as plotted
        line = pg.nhe.plot.figure.axes[1].get_lines()[0]
        return float(np.asarray(line.get_ydata())[np.argmax(line.get_xdata())])
    for p, phi in zip(paths, (40, -65)):
        res = tab.sweeps[str(p)]
        tab.tabs.setCurrentWidget(pg.wrappers[0][1])
        tab.select_sweeps([res])
        pg.phase.on_auto()
        assert pg.bar.value() == pytest.approx(phi, abs=0.1)
        tab.tabs.setCurrentWidget(pg.wrappers[2][1])
        pg.nhe.on_fit()
        assert shown() == pytest.approx(A, rel=1e-3)
        B, br, y, _u = hh_.get_curve(res, hh_.RE1, "hall", "R")
        assert y[np.argmax(B)] == pytest.approx(A, rel=1e-3)
        _h, y, _u = hf_.branch_data(res, hh_.RE1, "up", "R", True, phi)     # the AHE step stays in the signal
        assert y[-1] == pytest.approx(A, rel=1e-3)
        pg.on_apply()
    assert len(tab.db_record()) == 2                    # saving to the database works with the rotated fit
    for r in tab.sweeps.values():
        r.hall.clear()                                  # as after a restart: only the analysed files know the fit
    for row in (0, 1, 1, 0):
        it = tab.ana_list.item(row)
        QTest.mouseClick(tab.ana_list.viewport(), Qt.LeftButton, pos=tab.ana_list.visualItemRect(it).center())
        QApplication.processEvents()
        assert pg.phase.res().path == paths[row] and [r.path for r in tab._selected_left()] == [paths[row]]
        assert paths[row].stem in pg.nhe.plot.figure.axes[0].get_legend().get_texts()[0].get_text()
        assert shown() == pytest.approx(A, rel=1e-3)
    tab.tabs.setCurrentWidget(tab.tabs.widget(0))
    tab._on_ana_open(tab.ana_list.item(1))              # double-click: first open step
    assert tab.tabs.currentWidget() is pg.wrappers[3][1]


def test_first_open_of_induction_shows_its_own_tabs(tmp_path, window):
    """Building the R(H) tab on first use must not leave the sidebar on 'R(H)' (with R(T), R(φ) ...)."""
    from evalprog.gui import app as app_mod
    w = app_mod.MainWindow()
    w.sidebar.select("Induction")
    h = w.harmonics.tabs
    assert w.sidebar.current_name() == "Induction"
    assert [h.tabText(i) for i in range(h.count()) if h.isTabVisible(i)] == [
        "Preview", "Phase", "MR inductance", "Hall − NHE", "Hall AHE + THE", "Comparison"]
    w.close()
