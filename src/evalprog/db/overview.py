"""Overview tables: one row per sample with the main results and key synthesis parameters."""

from __future__ import annotations

import pandas as pd

from .store import BASE_COLUMNS, CHAR_FIELDS, MISMATCH_COLUMN

# characterization columns of the sample (structure, mismatch)
CHARACTERIZATION = CHAR_FIELDS + [MISMATCH_COLUMN]
SAMPLE_BASE = ["sample", "sample_type", "material", "substrate", "orientation", "thickness_nm"] + \
    CHARACTERIZATION + ["measurements", "techniques"]


def per_sample(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sample. Result columns (already '<technique> <key> (unit)') take the
    latest saved value, synthesis parameters are taken once. Column 'ids' lists the
    measurements that went into the row."""
    if df.empty:
        return pd.DataFrame(columns=SAMPLE_BASE + ["ids"])
    res_cols = [c for c in df.columns[len(BASE_COLUMNS):] if not str(c).startswith("syn: ")]
    syn_cols = [c for c in df.columns if str(c).startswith("syn: ")]
    df = df.sort_values("saved_at", kind="stable")
    df.attrs = {}                      # pandas copies attrs (long column lists) with every selection
    values = [c for c in res_cols + syn_cols if df[c].notna().any()]
    last = df.groupby("sample", sort=False)[values].last()       # latest value that is set, per column
    rows = []
    for sample, g in df.groupby("sample", sort=False):
        first = g.iloc[0]
        meas = g[g["id"].notna()]          # samples without measurements: one row with empty id
        row = {"sample": sample, "sample_type": first["sample_type"], "material": first["material"],
               "substrate": first["substrate"], "orientation": first["orientation"],
               "thickness_nm": first["thickness_nm"],
               **{c: first[c] for c in CHARACTERIZATION if c in g.columns}, "measurements": len(meas),
               "techniques": ", ".join(sorted(meas["technique"].dropna().unique())),
               "ids": [int(i) for i in meas["id"]]}
        rows.append(row)
    out = pd.DataFrame(rows)
    if values:
        last = last.reindex(out["sample"]).reset_index(drop=True).infer_objects()
        out = pd.concat([out, last], axis=1)
    out = out[[c for c in SAMPLE_BASE if c in out.columns] + ["ids"] +
              [c for c in res_cols + syn_cols if c in out.columns]]
    for c in res_cols:
        if c in out.columns:
            conv = pd.to_numeric(out[c], errors="coerce")
            if conv.notna().sum() == out[c].notna().sum():
                out[c] = conv
    return out


def default_columns(df: pd.DataFrame, attrs: dict, sample_view: bool, details: bool, all_syn: bool) -> list:
    """Visible columns in display order: sample info, key synthesis parameters, main
    results, then (on request) details, remaining synthesis parameters and file info."""
    head = (["sample", "backup", "material", "substrate", "orientation", "thickness_nm", "space_group", MISMATCH_COLUMN,
             "techniques", "measurements"] if sample_view else
            ["sample", "technique", "date", "backup", "material", "substrate", "orientation", "thickness_nm", "space_group",
             MISMATCH_COLUMN])
    cols_ = head + attrs.get("syn_key", []) + attrs.get("main", [])
    if details:
        cols_ += attrs.get("detail", [])
    if all_syn or details:
        cols_ += attrs.get("syn", [])
    if details:
        cols_ += [c for c in CHARACTERIZATION if c not in cols_]
        cols_ += ["sample_type"] if sample_view else ["sample_type", "label", "measured_at", "saved_at",
                                                      "raw_path", "files"]
    return [c for c in dict.fromkeys(cols_) if c in df.columns]


SAMPLE_INFO = ["sample", "backup", "technique", "sample_type", "material", "substrate", "orientation", "thickness_nm",
               "series", "techniques", "measurements"]
FILE_INFO = ["date", "label", "measured_at", "saved_at", "raw_path", "files"]


def column_group(col, attrs: dict) -> str:
    """Group of a table column for the column picker."""
    col = str(col)
    if col in SAMPLE_INFO:
        return "Sample"
    if col in CHARACTERIZATION:
        return "Structure / characterization"
    if col in attrs.get("syn_key", []):
        return "Synthesis (key parameters)"
    if col.startswith("syn: elab:"):
        return "elabFTW entry"
    if col.startswith("syn: "):
        return "Synthesis (all parameters)"
    if col in FILE_INFO:
        return "Files and dates"
    tech = col.split(" ", 1)[0]
    if col in attrs.get("main", []):
        return f"Results: {tech}"
    if col in attrs.get("detail", []):
        return f"Details: {tech}"
    return "Other"


# columns that identify a row; always shown, also with a saved choice that lacks them
ESSENTIAL = {"sample", "technique", "techniques"}


def chosen_columns(default: list, available: list, saved: list | None, known: list | None) -> list:
    """Visible columns from a saved choice: the ticked ones in their saved order, plus

    * columns that did not exist when the choice was saved and are shown by default (new
      results, new columns of a newer program version). A choice saved by an older version
      (``known`` None) did not know the characterization columns: their default ones are added;
    * the row identifiers of :data:`ESSENTIAL` that the view has, at their default place.
    """
    avail = set(available)
    if saved is None:
        return [c for c in default if c in avail]
    out = [c for c in saved if c in avail]
    known = set(known) if known is not None else set(available) - set(CHARACTERIZATION)
    out += [c for c in default if c in avail and c not in known and c not in out]
    for c in default:
        if c in ESSENTIAL and c in avail and c not in out:
            i = default.index(c)
            before = [d for d in default[:i] if d in out]
            out.insert(out.index(before[-1]) + 1 if before else 0, c)
    return out
