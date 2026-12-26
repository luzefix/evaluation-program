"""Lab book rows: same structure for all techniques, only the configured parameters."""

from datetime import datetime

from evalprog.db import labbook
from evalprog.db.store import Measurement, Result

WHEN = datetime(2026, 12, 3, 18, 20)


def _rh(T, path="20261203_MP007_RH_2K.h5"):
    res = [Result("T", T, None, "K"), Result("I", 1e-5, None, "A"), Result("f", 771.0, None, "Hz"),
           Result("angle", 0.0, None, "deg"), Result("B_max", 9.0, None, "T"), Result("geometry", "xy"),
           Result("j axis", "a"), Result("R_H", 1.23e-9, None, "m^3/C", "Vxy"), Result("BIC", 12.0, None, "")]
    return Measurement("HoAgGe_L13", "R(H)", raw_path=path, label=f"{T} K", results=res,
                       settings={"unit": "Ohm", "field_step_Oe": 100, "Instrument header": "x" * 300})


def test_only_configured_parameters():
    row = labbook.build_row("R(H)", [_rh(2.0)], "R(H) 2 K", when=WHEN)
    names = [p[0] for p in row.params]
    assert names == ["T", "I", "f", "Winkel", "B_max", "Geometrie"]
    assert ("I", "10", "µA") in row.params and ("Winkel", "0", "°") in row.params
    assert [r[0] for r in row.results] == ["R_H [Vxy]"]          # no BIC, no header dump, no T/I
    assert row.day == "2026-12-03" and row.section == "R(H) kontinuierlich"


def test_several_measurements_condense():
    ms = [_rh(T) for T in (2.0, 5.0, 10.0)]
    row = labbook.build_row("R(H)", ms, "R(H) series", when=WHEN)
    assert ("T", "2, 5, 10", "K") in row.params and ("I", "10", "µA") in row.params
    assert [r[0] for r in row.results] == ["2.0 K: R_H [Vxy]", "5.0 K: R_H [Vxy]", "10.0 K: R_H [Vxy]"]
    ms = [_rh(float(T)) for T in range(2, 30, 3)]
    row = labbook.build_row("R(H)", ms, "R(H) series", when=WHEN)
    assert dict((n, v) for n, v, _ in row.params)["T"] == "2 … 29 (10 Werte)"


def test_numbers():
    assert labbook.value_error(1.2346, 0.0123) == "1.235 ± 0.012"
    assert labbook.value_error(-3.0, 0.5) == "−3.00 ± 0.50"
    for vals, unit, want, wunit in (([2e-6], "A", 2.0, "µA"), ([5000.0], "nm", 5.0, "µm"),
                                    ([771.0], "Hz", 771.0, "Hz"), ([2.0], "K", 2.0, "K")):
        v, u = labbook.si(vals, unit)
        assert u == wunit and abs(v[0] - want) < 1e-9


def test_row_layout_same_for_all():
    for tech, m in [("R(H)", _rh(2.0)),
                    ("XRD", Measurement("CIO9", "XRD", raw_path="CIO9.xy", settings={"substrate": "STO"},
                                        results=[Result("c", 3.95, 0.002, "Å", "CIO")])),
                    ("AFM", Measurement("CIO9", "AFM", raw_path="CIO9.spm", settings={"width_nm": 5000.0},
                                        results=[Result("Sq", 0.21, None, "nm")]))]:
        row = labbook.build_row(tech, [m], "t", note="n", user="U", data=["\\\\srv\\x"], figures=["img.png"],
                                when=WHEN)
        tr = labbook.row_html(row)
        parts = ["t</strong>", "<p>n</p>", "<summary>Details</summary>", "Daten", "\\\\srv\\x",
                 "Stand", "2026-12-03 18:20, U, Auswerteprogramm · Ref: ap/", '<img src="img.png"']
        pos = [tr.index(p) for p in parts]
        assert pos == sorted(pos), tech
        assert tr.count("<details") == 1 and tr.count(row.ref) == 1 and tr.count("srv") == 1      # nothing twice


def test_series_is_one_table():
    ms = [_rh(T) for T in (2.0, 5.0)]
    tr = labbook.row_html(labbook.build_row("R(H)", ms, "series", when=WHEN))
    visible = tr[:tr.index("<details")]
    assert "<strong>R_H [Vxy]</strong> (m³/C)" in visible and "<td>5.0 K</td><td>" in visible
    many = labbook.build_row("R(H)", [_rh(float(T)) for T in range(2, 30)], "series", when=WHEN)
    tr = labbook.row_html(many)
    assert "28 Kurven" in tr[:tr.index("<details")] and tr.index("<strong>R_H [Vxy]") > tr.index("<details")


def test_short_title_and_old_row_found():
    p = "20261203_LSCO56.xy"
    assert labbook.short_title(f"XRD: {p}", "XRD", [p], thin=True) == "XRD 2θ-ω"
    assert labbook.short_title("R(H): a b.dat", "R(H)", ["G:\\x\\a b.dat"]) == "a b"
    assert labbook.short_title("H ∥ b series", "R(H)", [p]) == "H ∥ b series"
    row = labbook.build_row("XRD", [_xrd()], "XRD 2θ-ω", data=["\\\\srv\\" + p], figures=["n.png"], when=WHEN)
    titles = [row.title, row.row_title, f"XRD: {p}"]
    old_ref = "ap/20261201-1000-abcdef"
    key = f"<p><strong>2026-12-01</strong><br>c = 1 Å<br><span>Ref: {old_ref}</span></p>"
    fig = f'<p><img src="app/download.php?name=o.png" /><br><em>XRD: {p}, 2026-12-01 · Ref: {old_ref}</em></p>'
    det = (f"<details><summary>XRD: {p} (2026-12-01)</summary><p><strong>XRD: {p}</strong></p>"
           f"<p><em>Daten: \\\\srv\\{p} · Ref: {old_ref}</em></p></details>")
    old = TEMPLATE.replace("<tr><td>XRD</td><td><p>Overview:</p><details><summary>Detailed Information</summary>",
                           f"<tr><td>XRD{key}</td><td><p>Overview:</p>{fig}<details><summary>Detailed "
                           f"Information</summary>{det}")
    assert labbook.find_ref(old, titles, row.data, thin=True) == old_ref
    row.ref = old_ref
    body = labbook.insert_thin_film(old, "XRD", row)
    assert "c = 1 Å" not in body and body.count(f"Ref: {old_ref}") == 2
    assert body.index("name=o.png") > body.index("Previous evaluations") > body.index("Detailed Information")
    # another evaluation of the same file is not mistaken for it, although it is in the same table row
    fr = labbook.build_row("XRF", [_xrd()], "Laue fringes / superlattice", data=row.data, when=WHEN)
    body = labbook.insert_thin_film(body, "XRD", fr)
    assert labbook.find_ref(body, [fr.title], fr.data, thin=True) == fr.ref
    assert labbook.find_ref(body, [row.title], row.data, thin=True) == old_ref
    # rows outside the characterisation table of a thin-film entry are never touched by an export to the fixed place
    day = _add(TEMPLATE, row)
    assert labbook.find_ref(day, [row.title, row.row_title], row.data) == old_ref
    assert labbook.find_ref(day, [row.title, row.row_title], row.data, thin=True) == ""
    assert labbook.remove_ref(day, old_ref) == day


def _add(body, row):
    return labbook.add_evaluation(body, row.section, labbook.row_html(row), row.group)


def test_evaluation_section_adds_and_replaces():
    day = ('<details class="mce-accordion"><summary>Messprogramm: Messtag 2026-12-03</summary>'
           "<h3>R(H) kontinuierlich</h3><table><tr><td>mp</td></tr></table></details>")
    row = labbook.build_row("R(H)", [_rh(2.0, "20261203_a.h5")], "first", when=WHEN)
    body = _add("<p>Text</p>" + day + "<p>after</p>", row)
    # visible (no accordion) and before the day block of the lock-in program, which stays as it is
    assert body.startswith("<p>Text</p>") and body.endswith(day + "<p>after</p>")
    assert body.index("<h2>Auswertung</h2>") < body.index("first") < body.index("Messtag 2026-12-03")
    assert "gemessen 2026-12-03" in body
    # the same evaluation again: added, nothing overwritten, same table
    again = labbook.build_row("R(H)", [_rh(2.0, "20261203_a.h5")], "first", when=WHEN)
    body = _add(body, again)
    assert body.count("<strong>first</strong>") == 2 and body.count("<h2>") == 1
    assert body.count("<h3>R(H) kontinuierlich</h3>") == 2 and body.endswith(day + "<p>after</p>")
    # groups below the method; R(T) after R(H) although sent later than the groups
    for title, group in (("g1", "H ∥ c"), ("g2", "H ∥ a"), ("g3", "H ∥ c"), ("plain", "")):
        r = labbook.build_row("R(H)", [_rh(5.0, "20261203_a.h5")], title, when=WHEN)
        r.group = group
        body = _add(body, r)
    rt = labbook.build_row("R(T)", [Measurement("S", "R(T)", results=[Result("Tc_mid", 27.3, None, "K")])], "rt", when=WHEN)
    body = _add(body, rt)
    assert labbook.groups_in(body, "R(H) kontinuierlich") == ["H ∥ c", "H ∥ a"]
    order = ["<h2>Auswertung", "<strong>plain", "<h4>H ∥ c", "<strong>g1", "<strong>g3", "<h4>H ∥ a", "<strong>g2",
             "<h3>R(T)", "<strong>rt", "Messtag 2026-12-03"]
    pos = [body.index(x) for x in order]
    assert pos == sorted(pos)
    # rows that can be replaced: this method only; the replaced one is kept collapsed
    refs = [r for r, _ in labbook.rows_for(body, "R(H) kontinuierlich")]
    assert row.ref in refs and rt.ref not in refs and len(refs) == 6
    row.title = "first, corrected"
    new = labbook.replace_row(body, labbook.row_html(row), row.ref)
    assert new.count(f"Ref: {row.ref}") == 1 and new.count(f"Ref (earlier): {row.ref}") == 1
    assert new.index("first, corrected") < new.index("Previous evaluations") and again.ref in new
    assert labbook.replace_row(body, "<tr></tr>", "ap/20200101-0000-000000") is None
    # text written by hand below the section stays below it
    body = _add(_add("", row) + "<p>Fazit</p>", rt)
    assert body.endswith("<p>Fazit</p>") and body.index("<strong>rt") < body.index("Fazit")


def test_saved_by_elab_without_tbody():
    row = labbook.build_row("R(H)", [_rh(2.0), _rh(5.0)], "first", when=WHEN)
    body = _add("", row).replace("<tbody>", "").replace("</tbody>", "")       # elabFTW drops tbody
    row2 = labbook.build_row("R(H)", [_rh(5.0)], "second", when=WHEN)
    body = _add(body, row2)
    assert body.count("<h3>") == 1 and body.index("first") < body.index("second") < body.rindex("</table>")
    assert [d for s, e, d in labbook._pairs(body, "tr") if s < body.index("second") < e] == [0]


# ---------------------------------------------------------------- thin films: fixed places
TEMPLATE = """<table border="1"><tr><td>Stack</td><td> </td></tr></table>
<table style="min-width:25%;" border="1">
<tr><td>Parameter</td><td>$d$ in nm</td><td>$R$ in nm</td><td>$c$ in Å</td><td>$a$ in Å</td><td>$RRR$</td></tr>
<tr><td>Results</td><td> </td><td> </td><td> </td><td> </td><td> </td></tr>
</table>
<p> </p>
<table style="min-width:25%;" border="1">
<tr><td><p><a href="database.php?mode=view&amp;id=14">Synthesis equipment - MAD</a>:</p><p>Ellipsometry</p></td><td> </td></tr>
<tr><td><p><a href="x">General Equipment - Atomic Force Microscope</a>:</p></td>
<td><p>Overview:</p><details><summary>Detailed Information</summary><p>Accordion body...</p></details></td></tr>
<tr><td><p><a href="x">X-ray characterization - Empyrean</a>:</p><p>XRR</p></td>
<td><p>Overview:</p><details><summary>Detailed Information</summary></details></td></tr>
<tr><td>XRD</td><td><p>Overview:</p><details><summary>Detailed Information</summary></details></td></tr>
<tr><td>RSM</td><td><p><img src="old.png" /></p><p>Film already slightly relaxed!</p></td></tr>
<tr><td>R(T)</td><td><p>Overview:</p><details><summary>Detailed Information</summary></details></td></tr>
</table>
<p>Analysis with programs</p>"""


def _xrd():
    return Measurement("LSCO56", "XRD", raw_path="20261203_LSCO56.xy", settings={"substrate": "LSAO"},
                       results=[Result("c", 13.19, 0.0072, "Å", "LSCO"), Result("zero shift Z", 0.12, 0.23, "deg")])


def test_thin_film_fixed_place():
    row = labbook.build_row("XRD", [_xrd()], "XRD 2θ-ω", figures=["f_REF.png"], when=WHEN)
    row.figures = [f"fig_{labbook.ref_key(row.ref)}.png"]
    first = row.figures[0]
    assert row.summary == {"c": [("LSCO", "13.1900 ± 0.0072")]}
    body = labbook.insert_thin_film(TEMPLATE, "XRD", row)
    xrd = body.index("<tr><td>XRD")
    rsm = body.index("<tr><td>RSM")
    img, det = body.index(f'src="{first}"'), body.index("<strong>XRD 2θ-ω</strong>")
    # figure under "Overview:", parameters/results in the Detailed Information accordion, in the XRD row
    assert xrd < body.index("Overview:", xrd) < img < body.index("Detailed Information", xrd) < det < rsm
    assert "Messtag" not in body and "Substrat = LSAO" in body[det:rsm] and body.count("<details") == TEMPLATE.count("<details")
    # sent again (same Ref): replaced, not doubled
    row.figures = [f"fig2_{labbook.ref_key(row.ref)}.png"]
    body = labbook.insert_thin_film(body, "XRD", row)
    assert body.count(f"Ref: {row.ref}") == 2 and "fig2_" in body
    assert body.count("Previous evaluations") == 1 and body.index(first) > body.index("Previous evaluations")
    # main results also in the left cell, under the method name (once, also after sending again)
    left = body[xrd:body.index("</td>", xrd + 10)]
    assert "c [LSCO] = 13.1900 ± 0.0072 Å" in left and body.count("c [LSCO] = ") == 1
    # row without "Detailed Information" (RSM, written by hand): hand text stays, accordion added
    rsm_row = labbook.build_row("RSM", [Measurement("S", "RSM", results=[Result("a_ip", 3.8, None, "Å")])],
                                "RSM", when=WHEN)
    body = labbook.insert_thin_film(body, "RSM", rsm_row)
    cell = body[body.index("<tr><td>RSM"):body.index("<tr><td>R(T)")]
    assert "Film already slightly relaxed!" in cell and "old.png" in cell and "<strong>RSM</strong>" in cell
    # summary table: only empty cells
    body, filled, skipped = labbook.fill_summary(body, row.summary)
    assert filled == ["c"] and "<td>13.1900 ± 0.0072</td>" in body
    body, filled, skipped = labbook.fill_summary(body, {"c": [("LSCO", "1")]})
    assert filled == [] and skipped and "<td>1</td>" not in body


def test_thin_film_missing_place_from_template():
    row = labbook.build_row("AFM", [Measurement("S", "AFM", results=[Result("Sq", 0.2, None, "nm")])],
                            "AFM", when=WHEN)
    old = "<p>Synthese von Hand</p>"
    table = labbook.characterisation_table(TEMPLATE)
    body = labbook.insert_thin_film(old, "Atomic Force Microscope", row, table)
    assert body.startswith(old) and "<tr><td>XRD" in body
    afm = body.index("Atomic Force Microscope")
    assert afm < body.index("<strong>AFM</strong>") < body.index("<tr><td><p><a href=\"x\">X-ray")
    # entry with the table but without the row of a method: row added
    no_rt = TEMPLATE.replace("<tr><td>R(T)</td><td><p>Overview:</p><details><summary>Detailed Information"
                             "</summary></details></td></tr>", "")
    rt = labbook.build_row("R(T)", [Measurement("S", "R(T)", results=[Result("Tc_mid", 27.3, None, "K")])],
                           "R(T)", when=WHEN)
    # an earlier export left a nested results table in the XRD row: the new row still goes
    # into the characterisation table itself
    no_rt = labbook.insert_thin_film(no_rt, "XRD", labbook.build_row("XRD", [_xrd()], "XRD", when=WHEN))
    body = labbook.insert_thin_film(no_rt, "R(T)", rt)
    assert body.count("<table") == no_rt.count("<table") + 1 and "<tr><td>R(T)" in body
    rt_at = body.index("<tr><td>R(T)")
    assert body.index("Stand", body.index("<tr><td>XRD")) < body.rindex("</tbody>", 0, rt_at) < rt_at
    assert rt_at < body.index("<strong>R(T)</strong>") < body.index("Analysis with programs")


def test_old_thin_film_entry_gets_results_bar():
    char = labbook.characterisation_table(TEMPLATE)
    old = "<table><tr><td>Stack</td><td>CIO</td></tr></table>\n" + char.replace(
        "<p>Overview:</p>", "").replace("<details><summary>Detailed Information</summary></details>", "")
    assert labbook.summary_table(old) is None and labbook.find_char_table(old)   # found by method names
    body = labbook.ensure_summary_table(old, TEMPLATE)
    assert body.index("Stack") < body.index("<td>Parameter</td>") < body.index("XRD")
    row = labbook.build_row("XRD", [_xrd()], "XRD", when=WHEN)
    body = labbook.insert_thin_film(body, "XRD", row)
    body, filled, _ = labbook.fill_summary(body, row.summary)
    assert filled == ["c"] and body.count("<tr><td>XRD") == 1


def test_summary_xrr_thickness_and_afm_roughness():
    xrr = Measurement("S", "XRR", results=[
        Result("thickness", 24.1, 0.2, "nm", "LSCO"), Result("roughness", 0.4, 0.05, "nm", "LSCO"),
        Result("roughness", 0.3, None, "nm", "LSAO"), Result("total thickness", 24.1, 0.2, "nm")])
    row = labbook.build_row("XRR", [xrr], "XRR", when=WHEN)
    assert row.summary == {"d": [("", "24.10 ± 0.20")]}
    assert row.key[:2] == ["thickness [LSCO] = 24.10 ± 0.20 nm", "roughness [LSCO] = 0.400 ± 0.050 nm"]
    afm = Measurement("S", "AFM", results=[Result("Sq", 0.21, None, "nm"), Result("Sa", 0.17, None, "nm")])
    assert labbook.build_row("AFM", [afm], "AFM", when=WHEN).summary == {"R": [("", "0.21")]}
    phase = Measurement("S", "AFM", results=[Result("Sq", 3.0, None, "deg")])
    assert labbook.build_row("AFM", [phase], "AFM", when=WHEN).summary == {}
    body = labbook.insert_thin_film(TEMPLATE, "XRR", row)
    body, filled, _ = labbook.fill_summary(body, row.summary)
    afm_row = labbook.build_row("AFM", [afm], "AFM", when=WHEN)
    body = labbook.insert_thin_film(body, "Atomic Force Microscope", afm_row)
    body, filled2, _ = labbook.fill_summary(body, afm_row.summary)
    assert filled == ["d"] and filled2 == ["R"]
    assert "<td>24.10 ± 0.20</td><td>0.21</td>" in body


def test_afm_steps_and_image_width():
    res = [Result("Sq", 0.21, None, "nm"), Result("Sa", 0.17, None, "nm"),
           Result("Mean |step| (profile)", 0.391, 0.004, "nm"), Result("Mean terrace width (profile)", 210., 12., "nm"),
           Result("Miscut angle", 0.107, None, "deg"), Result("Line step 1 (line fit)", 0.388, 0.003, "nm")]
    m = Measurement("S", "AFM", raw_path="20261214_S.spm", results=res, settings={"width_nm": 5000.0})
    row = labbook.build_row("AFM", [m], "AFM", when=WHEN, figures=["a.png", "b.png"])
    body = labbook.insert_thin_film(TEMPLATE, "Atomic Force Microscope", row)
    left = body[body.index("Force Microscope</a>"):body.index("Overview:")]
    assert "2026-12-14, 5 µm" in left and "Mean |step| (profile) = 0.3910 ± 0.0040 nm" in left
    assert "Line step 1 (line fit)" in left and "Miscut angle = 0.107 °" in left and "Sa =" not in left
    assert "a.png" in body and "b.png" in body


def test_main_axes_only_export(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from evalprog.core.export import save_main_axes
    fig = Figure(layout="constrained")
    FigureCanvasAgg(fig)
    ax, axr = fig.subplots(2, 1, sharex=True)
    ax.plot([1, 2], [1, 2])
    axr.plot([1, 2], [0, 0])
    axr.set_xlabel("2θ (°)")
    tw = axr.twinx()
    p = save_main_axes(fig, ax, tmp_path / "x.png", 50, ["d = 24 nm"])
    assert p.exists()
    # on-screen figure unchanged afterwards
    assert axr.get_visible() and tw.get_visible() and not ax.get_xlabel() and len(ax.artists) == 0
    assert ax.get_subplotspec() != axr.get_subplotspec()


def test_other_evaluation_of_same_file_gets_own_row_in_order():
    xrd = labbook.build_row("XRD", [_xrd()], "XRD", when=WHEN)
    rh = labbook.build_row("R(H)", [_rh(2.0, "20261203_x.h5")], "rh", when=WHEN)
    fr = _xrd()
    fr.technique = "XRF"
    fr.results = [Result("thickness (Laue fit)", 20.0, 0.1, "nm")]
    fri = labbook.build_row("XRF", [fr], "Fringes", when=WHEN)
    body = ""
    for r in (rh, fri, xrd):          # fringes, XRD after R(H): sorted by section order, not appended
        body = _add(body, r)
    assert fri.section == "Laue fringes / superlattice" and "thickness (Laue fit)" in body
    assert body.index("<h3>R(H)") < body.index("<h3>XRD") < body.index("<h3>Laue fringes")
    assert "Previous evaluations" not in body
