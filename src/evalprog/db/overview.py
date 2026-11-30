"""Overview tables: one row per sample with the main results and key synthesis parameters."""

from __future__ import annotations

import pandas as pd

from .store import BASE_COLUMNS


SAMPLE_BASE = ["sample", "sample_type", "material", "substrate", "orientation", "thickness_nm",
               "measurements", "techniques"]


def per_sample(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sample. Result columns (already '<technique> <key> (unit)') take the
    latest saved value, synthesis parameters are taken once. Column 'ids' lists the
    measurements that went into the row."""
    if df.empty:
        return pd.DataFrame(columns=SAMPLE_BASE + ["ids"])
    res_cols = [c for c in df.columns[len(BASE_COLUMNS):] if not str(c).startswith("syn: ")]
    syn_cols = [c for c in df.columns if str(c).startswith("syn: ")]
    df = df.sort_values("saved_at", kind="stable")
    rows = []
    for sample, g in df.groupby("sample", sort=False):
        first = g.iloc[0]
        row = {"sample": sample, "sample_type": first["sample_type"], "material": first["material"],
               "substrate": first["substrate"], "orientation": first["orientation"],
               "thickness_nm": first["thickness_nm"], "measurements": len(g),
               "techniques": ", ".join(sorted(g["technique"].unique())), "ids": list(g["id"])}
        for c in res_cols + syn_cols:
            s = g[c].dropna()
            if len(s):
                row[c] = s.iloc[-1]
        rows.append(row)
    out = pd.DataFrame(rows)
    out = out[SAMPLE_BASE + ["ids"] + [c for c in res_cols + syn_cols if c in out.columns]]
    for c in res_cols:
        if c in out.columns:
            conv = pd.to_numeric(out[c], errors="coerce")
            if conv.notna().sum() == out[c].notna().sum():
                out[c] = conv
    return out


def default_columns(df: pd.DataFrame, attrs: dict, sample_view: bool, details: bool, all_syn: bool) -> list:
    """Visible columns in display order: sample info, key synthesis parameters, main
    results, then (on request) details, remaining synthesis parameters and file info."""
    head = (["sample", "material", "substrate", "orientation", "thickness_nm", "techniques", "measurements"]
            if sample_view else ["sample", "technique", "material", "substrate", "orientation", "thickness_nm"])
    cols_ = head + attrs.get("syn_key", []) + attrs.get("main", [])
    if details:
        cols_ += attrs.get("detail", [])
    if all_syn or details:
        cols_ += attrs.get("syn", [])
    if details:
        cols_ += ["sample_type"] if sample_view else ["sample_type", "label", "measured_at", "saved_at",
                                                      "raw_path", "files"]
    return [c for c in dict.fromkeys(cols_) if c in df.columns]
