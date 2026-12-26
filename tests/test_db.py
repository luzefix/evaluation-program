import numpy as np
import pytest

from evalprog.db import elab
from evalprog.db.naming import guess_sample
from evalprog.db.store import Curve, Database, Measurement, Result

BODY = """
<table>
<tr><td>Stack</td><td>Substrate: <a href="x">Substrate - STO (001) BOE terminated</a></td>
<td>Batch: <a href="y">Sample Preparation - STO - BOE - 11/26</a></td><td>Substrate Nr: 3</td></tr>
<tr><td>&nbsp;</td><td><strong>Material</strong>: CaIrO$_3$ CIO</td>
<td><strong>Prec1</strong>: <a href="z">Chemicals - Calcium acetylacetonate</a> &nbsp; <strong>m</strong>:&nbsp; 13,6&nbsp; mg</td>
<td><strong>Prec3</strong>:&nbsp;&nbsp; <strong>m</strong>:&nbsp; mg</td>
<td><strong>Dep</strong>:&nbsp;1000&nbsp;µl&nbsp;in 200 sps</td>
<td><strong>3 </strong>ml <a href="d">Chemicals - Dimethylformamide</a></td></tr>
<tr><td>&nbsp;</td><td><strong>Material</strong>:</td><td><strong>Dep</strong>: &nbsp; µl in sps</td>
<td>ml <a href="d">Chemicals - Dimethylformamide</a></td></tr>
<tr><td>Repetitions:</td><td>&nbsp;</td><td>5min USB @ 30°C</td></tr>
<tr><td>&nbsp;</td><td>T<sub>Dep&nbsp;</sub>= 720 °C</td><td>Air-Flow = 1,55m<sup>3</sup>/h</td>
<td>V<sub>Heater</sub>= V</td></tr>
</table>
<table><tr><td>Parameter</td><td>$d$ in nm</td><td>$RRR$</td></tr>
<tr><td>Results</td><td>21,5</td><td>&nbsp;</td></tr></table>
"""


@pytest.mark.parametrize("path, name", [
    ("CIO9_RSM_103.xrdml", "CIO9"), ("2026-01-03_CIO12_XRD.xy", "CIO12"), ("XRD_SRO4b.xy", "SRO4b"),
    ("RT1_CIO3.dat", "CIO3"), ("sample.dat", ""), ("C:/data/CIO7/afm_001.spm", "CIO7")])
def test_guess_sample(path, name):
    assert guess_sample(path) == name


def test_guess_known():
    assert guess_sample("lam-a3 RT.dat", known=["Lam-A3"]) == "Lam-A3"


def test_store_roundtrip(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    x = np.linspace(20, 80, 50)
    m = Measurement("CIO9", "XRD", raw_path="a.xy", results=[Result("c", 3.95, 0.01, "Å", "CaIrO3"),
                                                            Result("substrate", "STO (001)")],
                    curves=[Curve("scan", x, x ** 2, "2θ", "I")])
    db.save_measurement(m)
    db.save_measurement(m, replace=True)
    db.save_measurement(Measurement("Lam1", "R(T)", sample_type="lamella", results=[Result("Tc_mid", 30.1)]))
    t = db.table()
    assert len(t) == 2
    assert t.loc[t["sample"] == "CIO9", "XRD c mean (Å)"].item() == pytest.approx(3.95)
    assert "XRD c mean (Å)" in t.attrs["main"]
    assert t.loc[t["sample"] == "Lam1", "sample_type"].item() == "lamella"
    mid = int(t.loc[t["sample"] == "CIO9", "id"].item())
    c = db.curves(mid)[0]
    assert np.allclose(c.y, x ** 2)
    db.set_params("CIO9", {"T_Dep": "720", "note": "ok"}, units={"T_Dep": "°C"})
    t = db.table()
    assert t.loc[t["sample"] == "CIO9", "syn: T_Dep (°C)"].item() == 720
    db.rename_sample("Lam1", "CIO9")      # merge
    assert db.sample_names() == ["CIO9"]
    assert len(db.table()) == 2


def test_parse_body():
    p, u = elab.parse_body(BODY)
    assert p["Material"] == "CaIrO3"
    assert p["Prec1"] == "Calcium acetylacetonate" and p["Prec1 m"] == pytest.approx(13.6)
    assert "Prec3" not in p and "L2 Solvent" not in p
    assert p["Dep volume"] == 1000 and p["Dep sps"] == 200
    assert p["Solvent"] == "Dimethylformamide" and p["Solvent volume"] == 3
    assert p["T_Dep"] == 720 and u["T_Dep"] == "°C"
    assert p["Air-Flow"] == pytest.approx(1.55)
    assert p["Substrate Nr"] == 3
    assert p["Repetitions"] == "5min USB @ 30°C"
    assert p["result: d"] == pytest.approx(21.5) and u["result: d"] == "nm"
    assert "V_Heater" not in p


def test_entry_and_apply(tmp_path):
    e = {"id": 1165, "title": "CIO38_STO(001)", "body": BODY, "metadata": None,
         "category_title": "Thin Film Growth", "modified_at": "2026-11-23 15:01:06", "date": "2026-11-23"}
    entry = elab.entry_from_entity(e)
    assert entry.sample == "CIO38"
    assert entry.fields["substrate"] == "STO" and entry.fields["orientation"] == "(001)"
    db = Database(tmp_path / "t.sqlite")
    assert elab.apply_entry(db, entry) == "created"
    assert elab.apply_entry(db, entry) == "unchanged"
    s = db.get_sample("CIO38")
    assert s["material"] == "CaIrO3" and s["sample_type"] == "thin film"
    assert (db.get_params("CIO38")["key"] == "T_Dep").any()


def test_sync_with_fake_client(tmp_path, monkeypatch):
    ents = [{"id": 1, "title": "CIO40_STO(001)", "body": BODY, "category_title": "Thin Film Growth",
             "modified_at": "x"},
            {"id": 2, "title": "Termination STO", "body": "", "category_title": "Sample Preparation"}]
    monkeypatch.setattr(elab.Client, "entities", lambda self, kind: iter(ents))
    db = Database(tmp_path / "t.sqlite")
    rep = elab.sync(db, cfg={"url": "https://x", "api_key": "k", "categories": ["Thin Film Growth"]}, log=None)
    assert rep.created == ["CIO40"] and rep.skipped == 1
    assert not elab.due(db)


def test_main_and_detail_columns(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    res = [Result("a_ip", 3.90, 0.01, "Å", "LSCO (1 0 9)"), Result("a_ip", 3.92, 0.01, "Å", "LSCO (1 0 3)"),
           Result("a_ip", 3.91, 0.007, "Å", "LSCO"), Result("Qx", 1.1, None, "1/Å", "LSCO (1 0 9)")]
    db.save_measurement(Measurement("LSCO1", "RSM", results=res))
    db.save_measurement(Measurement("LSCO2", "RSM", results=[Result("a_ip", 3.89, 0.01, "Å", "LSCO (1 0 9)")]))
    t = db.table()
    assert t.attrs["main"] == ["RSM a_ip (Å)"]                    # mean, or the single reflection
    assert "RSM a_ip [LSCO (1 0 9)] (Å)" in t.attrs["detail"]
    assert list(t["RSM a_ip (Å)"]) == [3.91, 3.89]


def test_append_row(tmp_path, monkeypatch):
    from evalprog.db import labbook
    calls = []
    cfg = {"url": "https://elab.test", "api_key": "k"}
    c = elab.Client(cfg)
    c._api = None

    def fake_request(method, path, data=None, content_type=None):
        calls.append((method, path, data, content_type))
        return 201, {"Location": "https://elab.test/api/v2/experiments/7/uploads/42"}, ""

    def fake_get(path, **kw):
        if path == "experiments/7/uploads/42":
            return {"id": 42, "real_name": "fig.png", "long_name": "ab/abc.png", "storage": 1}
        if path == "experiments/7":
            return {"body": "<p>old</p>"}
        raise AssertionError(path)

    monkeypatch.setattr(c, "_request", fake_request)
    monkeypatch.setattr(c, "_get", fake_get)
    fig = tmp_path / "fig.png"
    fig.write_bytes(b"\x89PNG")
    m = Measurement("CIO9", "XRD", raw_path="20261203_CIO9.xy", settings={"substrate": "STO"},
                    results=[Result("c", 3.95, 0.002, "Å", "CIO")])
    row = labbook.build_row("XRD", [m], "XRD: CIO9.xy", note="after anneal", user="L. S.")
    link = elab.append_row(cfg, "experiments", 7, row, [fig], client=c)
    assert link == "https://elab.test/experiments.php?mode=view&id=7"
    up, patch = calls
    assert up[0] == "POST" and up[1] == "experiments/7/uploads" and f'filename="fig_{labbook.ref_key(row.ref)}.png"'.encode() in up[2]
    body = __import__("json").loads(patch[2])["body"]
    assert patch[0] == "PATCH" and body.startswith("<p>old</p>")
    assert "<h2>Auswertung</h2>" in body and "Messtag" not in body and "<h3>XRD 2θ-ω</h3>" in body
    assert "app/download.php?" in body and "f=ab%2Fabc.png" in body and "3.9500 ± 0.0020" in body
    assert "after anneal" in body and "Substrat = STO" in body and "L. S., Auswerteprogramm" in body


def test_create_experiment(monkeypatch):
    calls = []
    c = elab.Client({"url": "https://elab.test", "api_key": "k"})

    def fake_request(method, path, data=None, content_type=None):
        calls.append((method, path, __import__("json").loads(data)))
        return 201, {"Location": "https://elab.test/api/v2/experiments/99"}, ""

    monkeypatch.setattr(c, "_request", fake_request)
    eid = c.create_experiment("CIO40_STO(001)", template=10, category=3, status=26, date="2026-11-27",
                              tags=["Thin Film"])
    assert eid == 99
    assert calls[0] == ("POST", "experiments", {"template": 10})
    assert calls[1] == ("PATCH", "experiments/99", {"title": "CIO40_STO(001)", "category": 3, "status": 26,
                                                   "date": "2026-11-27"})
    assert calls[2] == ("POST", "experiments/99/tags", {"tag": "Thin Film"})


def _meas(raw, extra=()):
    x = np.linspace(0, 1, 5)
    return Measurement("CIO9", "XRD", raw_path=raw, results=[Result("c", 3.9, 0.01, "Å", "CIO"), *extra],
                       curves=[Curve("scan", x, x ** 2, "2θ (°)", "Intensity")])


def test_series_of():
    from evalprog.db.archive import series_of
    assert series_of("CIO27") == "CIO" and series_of("LSCOCIO8") == "LSCOCIO"
    assert series_of("cio3", "My Series") == "My Series" and series_of("123") == "123"


def test_archive_versions(tmp_path):
    from evalprog.db import archive as ar
    root = tmp_path / "chair"
    m = _meas(r"C:\data\CIO9_xrd.xy")
    ar.archive(root, [m])
    r2 = ar.archive(root, [m])                       # identical -> no new version
    assert r2.unchanged == 1
    m2 = _meas(r"C:\data\CIO9_xrd.xy", [Result("eps_zz", 0.5, None, "%", "CIO")])
    ar.archive(root, [m2])
    ar.archive(root, [_meas(r"C:\data\CIO9_xrd.xy", [Result("eps_zz", 0.7, None, "%", "CIO")])])
    names = sorted(f.name for f in (root / "CIO" / "CIO9" / "XRD").iterdir())
    assert names == ["CIO9_xrd_curves.csv", "CIO9_xrd_curves_v2.csv", "CIO9_xrd_curves_v3.csv",
                     "CIO9_xrd_results.csv", "CIO9_xrd_results_v2.csv", "CIO9_xrd_results_v3.csv"]
    first = (root / "CIO/CIO9/XRD/CIO9_xrd_results.csv").read_text(encoding="utf-8-sig")
    assert "eps_zz" not in first and "# raw file: C:\\data\\CIO9_xrd.xy" in first     # v1 untouched
    fig = tmp_path / "f.png"
    fig.write_bytes(b"PNG1")
    ar.archive(root, [m], fig)
    fig.write_bytes(b"PNG2")
    ar.archive(root, [m], fig)
    assert (root / "CIO/CIO9/XRD/CIO9_xrd_figure_v2.png").read_bytes() == b"PNG2"


def test_archive_overview(tmp_path):
    from evalprog.db import archive as ar
    db = Database(tmp_path / "t.sqlite")
    for n in ("CIO10", "CIO9", "LSCO3"):
        db.ensure_sample(n)
        db.set_params(n, {"T_Dep": 700 + len(n)}, units={"T_Dep": "°C"}, source="elabFTW")
    db.save_measurement(_meas("a/CIO9_xrd.xy"))
    out = ar.series_overview(db, tmp_path / "chair", "CIO9")
    text = out[0].read_text(encoding="utf-8-sig").splitlines()
    assert out[0].name == "CIO_overview.csv"
    assert text[0].split(",")[0] == "sample" and "syn: T_Dep (°C)" in text[0] and "XRD c mean (Å)" in text[0]
    assert [l.split(",")[0] for l in text[1:]] == ["CIO9", "CIO10"]       # natural order, no LSCO3


def test_location_paragraph(monkeypatch):
    sent = []
    c = elab.Client({"url": "https://elab.test", "api_key": "k"})
    body = {"body": "<p>old text</p>"}
    monkeypatch.setattr(c, "_get", lambda path, **kw: dict(body))
    monkeypatch.setattr(c, "_request", lambda m, p, data=None, ct=None: sent.append(__import__("json").loads(data)))
    para = elab.location_html(r"\\srv\share\CIO\CIO9", r"\\srv\share\CIO\CIO_overview.csv", r"G:\CIO\CIO9")
    assert c.update_location("experiments", 1, para)
    assert sent[0]["body"].startswith("<h2>Übersicht</h2>")                  # head block (LABBOOK_STYLE 2.1)
    assert "<strong>Datenablage:</strong>" in sent[0]["body"]
    assert sent[0]["body"].endswith("<p>old text</p>")
    body["body"] = sent[0]["body"]
    assert not c.update_location("experiments", 1, para)                      # unchanged: no write
    para2 = elab.location_html(r"\\srv\share\CIO\CIO9b")
    assert c.update_location("experiments", 1, para2)
    assert sent[1]["body"].count("Datenablage") == 1 and "CIO9b" in sent[1]["body"]
    assert sent[1]["body"].endswith("<p>old text</p>")


def test_migration_and_copy(tmp_path):
    import sqlite3
    old = tmp_path / "old.sqlite"
    con = sqlite3.connect(old)
    con.executescript("CREATE TABLE samples (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, "
                      "sample_type TEXT NOT NULL DEFAULT 'thin film', material TEXT, substrate TEXT, orientation TEXT, "
                      "thickness_nm REAL, parent TEXT, notes TEXT, elab_kind TEXT, elab_id INTEGER, "
                      "elab_modified TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);"
                      "INSERT INTO samples (name, created, updated) VALUES ('CIO1', 'x', 'x');")
    con.commit()
    con.close()
    db = Database(old)
    assert db.get_sample("CIO1")["series"] is None
    db.update_sample("CIO1", series="CIO")
    db.copy_to(tmp_path / "share" / "copy.sqlite")
    assert Database(tmp_path / "share" / "copy.sqlite").get_sample("CIO1")["series"] == "CIO"


def test_labbook_rejects_data_files(tmp_path):
    c = elab.Client({"url": "https://elab.test", "api_key": "k"})
    f = tmp_path / "curves.csv"
    f.write_text("a,b"+chr(10)+"1,2"+chr(10))
    with pytest.raises(ValueError, match="chair drive"):
        c.upload("experiments", 7, f)


def _library_entity():
    import json
    body = ("<p>Probenbibliothek</p><table><tbody><tr><td>Probe</td><td>kontaktiert</td><td>Kontaktierung</td>"
            "<td>Orientierung</td></tr>"
            "<tr><td>HoAgGe_Lamella13_run5</td><td>2026-11-20</td><td>I1→3, I2→4</td><td>(001) [100]</td></tr>"
            "<tr><td>HoAgGe_Lamella13_run5</td><td>2026-11-27</td><td>I1→5, I2→6</td><td>(100) [010]</td></tr>"
            "<tr><td>CIO9</td><td>2026-11-01</td><td></td><td></td></tr></tbody></table>")
    cr = {"system": "ortho", "a": 4.0, "b": 5.0, "c": 6.0, "normal": "001", "xdir": "100", "bplane": "x"}
    cr2 = dict(cr, normal="100", xdir="010")
    meta = {"lockin_samples": {
        "HoAgGe_Lamella13_run5|2026-11-20": {"bdir": "+z", "crystal": cr},
        "HoAgGe_Lamella13_run5|2026-11-27": {"bdir": "x", "crystal": cr2}}}
    return {"body": body, "metadata": json.dumps(meta)}


def test_library_rows_and_orientation():
    from evalprog.core import harmonics as hh
    from evalprog.db import library
    rows = library.parse_library(_library_entity())
    assert [r["name"] for r in rows] == ["HoAgGe_Lamella13_run5", "HoAgGe_Lamella13_run5", "CIO9"]
    assert rows[0]["crystal"]["normal"] == "001" and rows[2]["crystal"] == {}
    m = library.match_rows(rows, "20261128_HoAgGe_Lamella13_run5_RH-step_1.79K.csv")
    assert [r["contacted"] for r in m] == ["2026-11-27", "2026-11-20"]       # newest first
    assert library.match_rows([{"name": "CIO1"}, {"name": "CIO13"}], "x_CIO13_y.txt") == [{"name": "CIO13"}]
    assert library.match_rows([{"name": "CIO1"}], "x_CIO13_y.txt") == []
    o = hh.orientation_from_library(rows[0])                                   # field along the normal z
    assert (o.j_axis, o.H_axis, o.normal) == ("[100]", "[001]", "(001)")
    assert o.angle_jH == 90.0 and o.out_of_plane is True and o.contacts == "I1→3, I2→4"
    assert o.relation() == "H ⊥ j (transverse); H ⊥ sample plane (out of plane)"
    assert o.label() == "H ∥ [001], j ∥ [100]" and "Probenbibliothek" in o.meta()["Orientation source"]
    o2 = hh.orientation_from_library(rows[1])                                  # field along x = current
    assert o2.relation().startswith("H ∥ j (longitudinal)") and o2.out_of_plane is False
    assert hh.orientation_from_library(rows[2]).label() == ""                 # no crystal data


HETERO = """<table>
<tr><td>Stack</td><td>Substrate: STO</td></tr>
<tr><td>&nbsp;</td><td><strong>Material</strong>: LSCO overdoped</td><td><strong>Dep</strong>: 450 µl in 1000 sps</td></tr>
<tr><td>&nbsp;</td><td><strong>Material</strong>: CIO</td><td><strong>Dep</strong>: 75 µl in 200 sps</td></tr>
<tr><td>Capping layer?:</td><td><strong>Material</strong>:</td><td><strong>Dep</strong>: µl in sps</td></tr>
<tr><td>LSCO overdoped</td><td>T<sub>Dep</sub>= 901 °C</td><td>T<sub>Shutter</sub>= 860 °C</td></tr>
<tr><td>&nbsp;</td><td>V<sub>Heater</sub>= 21,5 V</td></tr>
<tr><td>CIO</td><td>T<sub>Dep</sub>= 721 °C</td></tr>
<tr><td>CIO</td><td>V<sub>Heater</sub>= 18,7 V</td></tr>
</table>"""


def test_parse_body_heterostructure_temperatures():
    p, _ = elab.parse_body(HETERO)
    assert p["T_Dep"] == 901 and p["T_Shutter"] == 860 and p["V_Heater"] == 21.5
    assert p["L2 T_Dep"] == 721 and p["L2 V_Heater"] == pytest.approx(18.7)
    assert p["L2 Dep volume"] == 75 and "cap Dep volume" not in p


def test_parser_change_forces_resync(tmp_path, monkeypatch):
    ents = [{"id": 1, "title": "CIO41_STO(001)", "body": BODY, "category_title": "Thin Film Growth",
             "modified_at": "x"}]
    monkeypatch.setattr(elab.Client, "entities", lambda self, kind: iter(ents))
    cfg = {"url": "https://x", "api_key": "k", "categories": ["Thin Film Growth"]}
    db = Database(tmp_path / "t.sqlite")
    elab.sync(db, cfg=cfg, log=None)
    assert db.get_meta("elab_parser") == elab.PARSER_VERSION and not elab.due(db)
    db.set_meta("elab_parser", "1")                   # synced with the old parser
    assert elab.due(db)
    rep = elab.sync(db, cfg=cfg, log=None)
    assert rep.updated == ["CIO41"] and db.get_meta("elab_parser") == elab.PARSER_VERSION


def test_table_all_samples(tmp_path):
    from evalprog.db.overview import per_sample
    db = Database(tmp_path / "t.sqlite")
    e = {"id": 1, "title": "CIO42_STO(001)", "body": BODY, "category_title": "Thin Film Growth", "modified_at": "x"}
    elab.apply_entry(db, elab.entry_from_entity(e))          # lab-book sample, no measurement
    db.save_measurement(Measurement(sample="CIO9", technique="XRD", raw_path="a.xy"))
    assert list(db.table()["sample"]) == ["CIO9"]
    t = db.table(all_samples=True)
    assert sorted(t["sample"]) == ["CIO42", "CIO9"] and t["id"].isna().sum() == 1
    ps = per_sample(t).set_index("sample")
    assert ps.loc["CIO42", "measurements"] == 0 and ps.loc["CIO42", "ids"] == []
    assert ps.loc["CIO42", "syn: T_Dep (°C)"] == 720 and ps.loc["CIO9", "measurements"] == 1
