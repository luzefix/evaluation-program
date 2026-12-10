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
        parts = ["<strong>t</strong>", "2026-12-03 18:20, U, Auswerteprogramm", "<p>n</p>",
                 "<strong>Messparameter</strong>", "<strong>Ergebnisse</strong>", "Daten: \\\\srv\\x · Ref: ap/",
                 '<img src="img.png"']
        pos = [tr.index(p) for p in parts]
        assert pos == sorted(pos), tech


def test_insert_row_day_section_and_replace():
    row = labbook.build_row("R(H)", [_rh(2.0)], "first", when=WHEN)
    body = labbook.insert_row("<p>Synthese</p>", row.day, row.section, labbook.row_html(row), row.ref)
    assert body.startswith("<p>Synthese</p>")
    assert body.count("<summary>Messtag 2026-12-03</summary>") == 1 and body.count("<h3>") == 1
    # second row, same day and section: same table
    row2 = labbook.build_row("R(H)", [_rh(5.0)], "second", when=WHEN)
    body = labbook.insert_row(body, row2.day, row2.section, labbook.row_html(row2), row2.ref)
    assert body.count("<summary>Messtag") == 1 and body.count("<h3>") == 1
    assert body.index("first") < body.index("second") < body.rindex("</details>")
    # another technique on the same day: new section in the same day block
    xrd = labbook.build_row("XRD", [Measurement("S", "XRD", raw_path="20261203_S.xy")], "xrd", when=WHEN)
    body = labbook.insert_row(body, xrd.day, xrd.section, labbook.row_html(xrd), xrd.ref)
    assert body.count("<summary>Messtag") == 1 and "<h3>XRD 2θ-ω</h3>" in body
    # same Ref again: replaced, not duplicated
    row2.title = "second, corrected"
    body = labbook.insert_row(body, row2.day, row2.section, labbook.row_html(row2), row2.ref)
    assert "second, corrected" in body and body.count(row2.ref) == 1
    # another day: new block at the end; the old program's summary is recognised
    other = labbook.build_row("R(H)", [_rh(2.0, "20261204_x.h5")], "next day", when=WHEN)
    body = labbook.insert_row(body, other.day, other.section, labbook.row_html(other), other.ref)
    assert body.rstrip().endswith("</details>") and body.index("Messtag 2026-12-04") > body.index("xrd")
    old = '<details class="mce-accordion"><summary>Messprogramm: Messtag 2026-12-03</summary><p>x</p></details>'
    new = labbook.insert_row(old, "2026-12-03", "R(H) kontinuierlich", "<tr><td>r</td></tr>")
    assert new.count("<details") == 1 and "<h3>R(H) kontinuierlich</h3>" in new
