"""Characterization columns of samples, materials defaults and the column choice."""

import sqlite3

import pytest

from evalprog.db.overview import chosen_columns, column_group, default_columns, per_sample
from evalprog.db.store import MISMATCH_COLUMN, Database, Measurement, Result
from evalprog.materials.structure import lattice_mismatch, resolve, structure_info


def test_structure_info_and_aliases():
    assert resolve("CIO") == "CaIrO3" and resolve("STO(001)") == "SrTiO3" and resolve("srtio3") == "SrTiO3"
    assert resolve("unknown") is None and resolve(None) is None
    i = structure_info("SrTiO3")
    assert i["space_group"] == "Pm-3m" and i["bulk_a"] == i["bulk_b"] == i["bulk_c"] == 3.905
    assert structure_info("CaIrO3")["crystal_system"] == "orthorhombic"
    assert structure_info("") == {}


def test_lattice_mismatch():
    mm = lattice_mismatch("CaIrO3", "STO", "(001)")
    assert mm == pytest.approx(100 * (3.905 - 3.856) / 3.856, abs=1e-3)
    assert lattice_mismatch("CaIrO3", "STO", "001") == mm
    assert lattice_mismatch("CaIrO3", "nothing") is None


def _old_db(path):
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE samples (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, "
                      "sample_type TEXT NOT NULL DEFAULT 'thin film', material TEXT, substrate TEXT, orientation TEXT, "
                      "thickness_nm REAL, parent TEXT, notes TEXT, elab_kind TEXT, elab_id INTEGER, "
                      "elab_modified TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);"
                      "INSERT INTO samples (name, material, substrate, orientation, created, updated) "
                      "VALUES ('CIO1', 'CaIrO3', 'STO', '(001)', 'x', 'x');")
    con.commit()
    con.close()


def test_migration_makes_backup_and_keeps_version(tmp_path):
    p = tmp_path / "old.sqlite"
    _old_db(p)
    db = Database(p)
    backups = list((tmp_path / "backups").glob("old_before-columns_*.sqlite"))
    assert len(backups) == 1 and "backup" in db.migration_note
    cols = {r[1] for r in sqlite3.connect(backups[0]).execute("PRAGMA table_info(samples)")}
    assert "space_group" not in cols                     # the backup is the old file
    assert db.get_meta("schema_version") == "2"          # older programs keep writing
    db.update_sample("CIO1", space_group="P1", bulk_a=5.0)
    assert db.get_sample("CIO1")["space_group"] == "P1"
    db.close()
    Database(p).close()                                   # second open: nothing to migrate
    assert len(list((tmp_path / "backups").glob("*.sqlite"))) == 1


def test_new_db_no_backup(tmp_path):
    Database(tmp_path / "new.sqlite").close()
    assert not (tmp_path / "backups").exists()


def test_table_defaults_and_typed_values(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    db.ensure_sample("CIO9", material="CaIrO3", substrate="STO", orientation="(001)")
    db.ensure_sample("X1", material="Unobtainium", space_group="P2_1/c", bulk_a=4.2)
    db.save_measurement(Measurement("CIO9", "XRD", results=[Result("c", 3.95, 0.01, "Å", "CaIrO3")]))
    db.save_measurement(Measurement("X1", "R(T)", results=[Result("Tc_mid", 30.1, None, "K")]))
    db.update_sample("CIO9", space_group="Pbnm (film)")
    t = db.table().set_index("sample")
    assert t.loc["CIO9", "space_group"] == "Pbnm (film)"          # typed value wins
    assert t.loc["CIO9", "crystal_system"] == "orthorhombic"       # default from the materials database
    assert t.loc["CIO9", "bulk_c"] == pytest.approx(7.67)
    assert t.loc["CIO9", MISMATCH_COLUMN] == pytest.approx(1.271, abs=1e-3)
    assert t.loc["X1", "space_group"] == "P2_1/c" and t.loc["X1", "bulk_a"] == 4.2
    ps = per_sample(db.table()).set_index("sample")
    assert ps.loc["CIO9", "crystal_system"] == "orthorhombic" and "XRD c mean (Å)" in ps.columns
    cols = default_columns(db.table(), db.table().attrs, False, False, False)
    assert "space_group" in cols and MISMATCH_COLUMN in cols and "bulk_a" not in cols


def test_column_groups_and_choice():
    attrs = {"main": ["XRD c mean (Å)"], "detail": ["XRD c [a] (Å)"], "syn_key": ["syn: T_Dep (°C)", "precursors"],
             "syn": ["syn: elab: id", "syn: foo"]}
    assert column_group("space_group", attrs) == "Structure / characterization"
    assert column_group("precursors", attrs) == "Synthesis (key parameters)"
    assert column_group("XRD c mean (Å)", attrs) == "Results: XRD"
    assert column_group("XRD c [a] (Å)", attrs) == "Details: XRD"
    assert column_group("syn: elab: id", attrs) == "elabFTW entry"
    assert column_group("syn: foo", attrs) == "Synthesis (all parameters)"
    default = ["sample", "material", "XRD c mean (Å)", "R(T) Tc_mid (K)"]
    avail = default + ["syn: foo"]
    assert chosen_columns(default, avail, None, None) == default
    # saved before 'R(T) Tc_mid' existed: the new default column is added at the end
    assert chosen_columns(default, avail, ["material", "sample"], ["sample", "material", "XRD c mean (Å)",
                                                                    "syn: foo"]) == \
        ["material", "sample", "R(T) Tc_mid (K)"]
    # settings of an older version (no list of known columns): the ticked ones, the new default
    # characterization columns and the row identifiers
    default = ["sample", "technique", "material", "space_group", MISMATCH_COLUMN, "XRD c mean (Å)"]
    avail = default + ["bulk_a"]
    assert chosen_columns(default, avail, ["material"], None) == \
        ["sample", "technique", "material", "space_group", MISMATCH_COLUMN]
    assert chosen_columns(["sample", "techniques"], ["sample", "techniques", "x"], ["x", "sample"],
                          ["sample", "techniques", "x"]) == ["x", "sample", "techniques"]
