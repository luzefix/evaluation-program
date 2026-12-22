import json

import pytest

from evalprog.core.ellipsometry import load_log
from evalprog.core.ellipsometry.header import load_headers, parse_headers
from evalprog.db import elab
from evalprog.db import growth_import as G
from evalprog.db import precursors as P

COLS = ("Time[s]\tIntensity[V]\tR_f\tTheta_f\tf_SEN\tf_factor\tR_2f\tTheta_2f\t2f_SEN\t2f_factor\tHeater Current [A]\t"
        "Pyrometer Temperature [°C]\tSyringe1\tSyringe2\tSyringe3\tSyringe4\tStatus")
DATA = "\n".join(f"{t},5\t1,0\t0,1\t10\t1\t1\t0,2\t20\t1\t1\t5\t{600 + t}\t0\t0\t0\t0\tStart Deposition" for t in range(3))
HEAD = """# pyramad_precursors: 1
# columns: the data table starts at the line beginning with Time[s]
# sample: SRO12_STO(001)
# substrate: SrTiO3 (001), 5x5 mm
# date: 2026-12-22
# layer: 1; syringe: 1; material: SrRuO3; solvent: Dimethylformamide; volume_ml: 10; conc_mol_l: 0.04
# precursor: Strontium (II) acetylacetonate; mass_mg: 57.2468; solvent: Dimethylformamide; volume_ml: 10; layer: 1; molar_mass_g_mol: 285.84; lot: A: 7
# precursor: Ruthenium(III) acetylacetonate; mass_mg: 79.7; solvent: Dimethylformamide; volume_ml: 10; layer: 1; molar_mass_g_mol: 398.4; lot:
# layer: 2; syringe: 2; material: SrTiO3; solvent: Dimethylformamide; volume_ml: 5; conc_mol_l:
# precursor: Titanium precursor; mass_mg: 52.4; solvent: Dimethylformamide; volume_ml: 5; layer: 2; molar_mass_g_mol: ; lot:
# syringe: 1; layer: 1; material: SrRuO3; precursors: a + b; conc_mol_l: 0.04
# syringe: 2; layer: 2; material: SrTiO3; precursors: c; conc_mol_l:
# recipe_stack: 1; name: Layers; repeats: 1
# recipe_step: 1; stack: 1; layer: 2; syringe: 2; material: SrTiO3; volume_ul: 50; speed_sps: 1000; pause_ms: 30000; count: 1
"""
SUPERLATTICE = HEAD + """# recipe_stack: 2; name: Group A; repeats: 10
# recipe_step: 1; stack: 2; layer: 1; syringe: 1; material: SrRuO3; volume_ul: 10; speed_sps: 1000; pause_ms: 10000; count: 5
# recipe_step: 2; stack: 2; layer: 2; syringe: 2; material: SrTiO3; volume_ul: 10; speed_sps: 1000; pause_ms: 15000; count: 2
"""
BILAYER = HEAD + """# recipe_stack: 2; name: Group A; repeats: 10
# recipe_step: 1; stack: 2; layer: ; syringe: 1; material: SrRuO3; volume_ul: 12.5; speed_sps: 900; pause_ms: 10000; count: 4
"""


def _row(first):
    prec = "".join(f"<td><strong>Prec{n}</strong>:&nbsp; <strong>m</strong>:&nbsp; mg</td>" for n in (1, 2, 3))
    return (f"<tr><td>{first}</td><td><strong>Material</strong>:</td>{prec}<td><strong>Dep</strong>: &nbsp;µl in sps</td>"
            '<td>ml <a href="database.php?mode=view&amp;id=235">Chemicals - Dimethylformamide</a></td></tr>')


TEMPLATE = ("<table><tr><td>Stack</td><td>Solution:</td></tr>" + _row("&nbsp;") + _row("&nbsp;") + _row("&nbsp;")
            + _row("Capping layer?:") + "<tr><td>Film</td><td>T<sub>Dep</sub>= 900 °C</td></tr></table>"
            "<p>my notes</p><table><tr><td>Parameter</td><td>$d$ in nm</td></tr><tr><td>Results</td><td></td></tr></table>")
CHEMS = [P.Resource(224, "Strontium (II) acetylacetonate", "Chemicals"),
         P.Resource(223, "Ruthenium(III) acetylacetonate", "Chemicals")]


def _header(text):
    return parse_headers(text)[-1]


def _file(tmp_path, *heads):
    p = tmp_path / "run.txt"
    p.write_bytes("".join(h + COLS + "\n" + DATA + "\n" for h in heads).replace("\n", "\r\n").encode("utf-16"))
    return p


def test_reader_with_header_blocks(tmp_path):
    p = _file(tmp_path, HEAD, SUPERLATTICE)
    log = load_log(p)
    assert len(log.df) == 6 and log.df["status"].eq("Start Deposition").all()
    hs = load_headers(p)
    assert [len(h.stacks) for h in hs] == [1, 2]
    p = _file(tmp_path, HEAD.replace("# columns: the data table starts at the line beginning with Time[s]\n", ""))
    assert len(load_log(p).df) == 3                                  # 'Time[s]' far down
    p = _file(tmp_path, "")
    assert len(load_log(p).df) == 3
    with pytest.raises(ValueError):
        load_headers(p)


def test_header_values():
    h = _header(SUPERLATTICE)
    assert (h.sample, h.date, [x.layer for x in h.layers]) == ("SRO12_STO(001)", "2026-12-22", ["1", "2"])
    assert [p.mass_mg for p in h.layers[0].precursors] == [57.2468, 79.7] and h.layers[1].conc_mol_l is None
    assert h.total_volume("1") == 500 and h.total_volume("2") == 250 and h.total_volume("cap") is None
    assert not h.is_contiguous("1") and not h.is_contiguous("2")
    b = _header(BILAYER)                                              # layer from the syringe assignment
    assert b.total_volume("1") == 500 and b.is_contiguous("1") and b.speed("1") == 900 and not b.warnings


def test_plan_fills_template():
    h = _header(BILAYER)
    p = G.plan(TEMPLATE, h, G.match_all(h, CHEMS))
    v, _ = elab.parse_body(p.body)
    assert v["Material"] == "SrRuO3" and v["Prec1 m"] == pytest.approx(57.247) and v["Prec2 m"] == pytest.approx(79.7)
    assert v["Dep volume"] == 500 and v["Dep sps"] == 900 and v["Solvent volume"] == 10
    assert v["L2 Material"] == "SrTiO3" and v["L2 Prec1 m"] == pytest.approx(52.4) and v["L2 Dep volume"] == 50
    assert v["T_Dep"] == 900 and "L3 Material" not in v and "cap Material" not in v
    assert p.links == [224, 223] and any("Titanium" in n for n in p.notes)
    assert "<p>my notes</p>" in p.body and p.body.index(G.HEADING) < p.body.index("my notes")


def test_superlattice_leaves_dep_empty():
    h = _header(SUPERLATTICE)
    p = G.plan(TEMPLATE, h, G.match_all(h, CHEMS))
    v, _ = elab.parse_body(p.body)
    assert "Dep volume" not in v and "L2 Dep volume" not in v and v["Material"] == "SrRuO3"
    assert sum("alternating" in n for n in p.notes) == 2


def test_second_import_replaces_block_and_keeps_values():
    h = _header(BILAYER)
    chems = G.match_all(h, CHEMS)
    one = G.plan(TEMPLATE, h, chems)
    two = G.plan(one.body, h, chems)
    assert two.replaces and not two.changes and two.body.count(G.HEADING) == 1
    h.layers[0].precursors[1].mass_mg = 81.0
    kept = G.plan(one.body, h, chems)
    assert not kept.changes and any("79.7" in n for n in kept.notes)
    over = G.plan(one.body, h, chems, overwrite=True)
    assert elab.parse_body(over.body)[0]["Prec2 m"] == 81.0 and len(over.changes) == 1
    with pytest.raises(RuntimeError):                                 # end of the block edited by hand
        G.plan(one.body.replace(G.END_MARK, "x"), h, chems)


def test_other_material_and_other_chemical_are_kept():
    h = _header(BILAYER)
    chems = G.match_all(h, CHEMS)
    body = TEMPLATE.replace("<strong>Material</strong>:", "<strong>Material</strong>: CaIrO3", 1)
    p = G.plan(body, h, chems)
    v, _ = elab.parse_body(p.body)
    assert v["Material"] == "CaIrO3" and "Prec1 m" not in v and v["L2 Material"] == "SrTiO3"
    cell = P.cell_html(1, CHEMS[1], "", None)                         # ruthenium stands in Prec1 already
    body = TEMPLATE.replace("<strong>Prec1</strong>:&nbsp; <strong>m</strong>:&nbsp; mg", cell, 1)
    v, _ = elab.parse_body(G.plan(body, h, chems).body)
    assert v["Prec1 m"] == pytest.approx(79.7) and v["Prec2"].startswith("Strontium")


class FakeClient:
    def __init__(self):
        self.entries = {5: {"id": 5, "title": "SRO12_STO(001)", "body": TEMPLATE, "modified_at": "t0",
                            "category_title": "Thin Film Growth"},
                        6: {"id": 6, "title": "SRO120_STO(001)", "body": "", "modified_at": "t0"}}
        self.links = []

    def _get(self, path, **_):
        if path == "experiments_templates":
            return [{"id": 10, "title": "MAD Sample", "body": TEMPLATE}]
        if path == "experiments":
            return list(self.entries.values())
        return dict(self.entries[int(path.split("/")[1])])

    def _request(self, method, path, data=None, ctype=None):
        self.entries[int(path.split("/")[1])].update(json.loads(data))
        return 200, {}, ""

    def create_experiment(self, title, template=None, date=None, **_):
        self.entries[7] = {**self.entries[5], "id": 7, "title": title, "date": date, "body": TEMPLATE}
        return 7

    def link_entries(self, kind, eid, target_kind, target_id):
        self.links.append((eid, target_id))
        return True


def test_write_existing_and_new():
    h = _header(BILAYER)
    c, chems = FakeClient(), G.match_all(h, CHEMS)
    assert [t.id for t in G.find_entries(c, h.sample)] == [5]
    with pytest.raises(RuntimeError):
        G.write(c, h, 5, chems=chems, expected_modified="older")
    r = G.write(c, h, 5, chems=chems, expected_modified="t0")
    assert not r.created and G.HEADING in c.entries[5]["body"] and c.links == [(5, 224), (5, 223)]
    r = G.write(c, h, None, h.sample, chems)
    assert r.created and r.eid == 7 and c.entries[7]["date"] == "2026-12-22" and not r.warnings
    assert elab.entry_from_entity(r.entity).sample == "SRO12"
