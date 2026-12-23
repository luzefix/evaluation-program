"""Analysed files of the Induction workflow: one JSON per measurement in the folder ``analyzed``
next to the raw data (the raw file is never changed).

A step (phase, inductance, nhe, hallfit) is written only when it is applied with its button, not
while a slider moves.  The JSON keeps the settings of every applied step, so a later session can
read them back.  Steps after the phase remember which phase they were made with: if the phase of
the measurement is applied again with another value they count as outdated ('stale').
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

STEPS = ("phase", "inductance", "nhe", "hallfit")
TITLES = {"phase": "Phase", "inductance": "Inductance", "nhe": "Hall − NHE", "hallfit": "Hall fit"}
NEEDS_PHASE = ("inductance", "nhe", "hallfit")       # steps that work on the phase of the 'phase' step
VERSION = 1


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s).strip("_")


def file_for(res) -> Path:
    tag = _safe(res.tag) if getattr(res, "tag", "") else ""
    return Path(res.path).parent / "analyzed" / (f"{Path(res.path).stem}__{tag}.json" if tag
                                                 else f"{Path(res.path).stem}.json")


class Records:
    """Applied steps of all loaded measurements (key = key of ``tab.sweeps``)."""

    def __init__(self):
        self.data: dict[str, dict] = {}

    def load(self, key: str, res) -> dict:
        """Read the analysed file of a measurement (if any) into memory; returns its steps."""
        if key in self.data:
            return self.data[key]
        steps = {}
        p = file_for(res)
        if p.is_file():
            try:
                steps = json.loads(p.read_text(encoding="utf-8")).get("steps", {})
            except (OSError, ValueError):
                steps = {}
        self.data[key] = steps
        return steps

    def curves(self, res) -> dict:
        """The evaluated curves stored in the analysed file of a measurement (name -> curve)."""
        try:
            return json.loads(file_for(res).read_text(encoding="utf-8")).get("curves", {})
        except (OSError, ValueError):
            return {}

    def get(self, key: str, step: str) -> dict | None:
        return self.data.get(key, {}).get(step)

    def put(self, key: str, res, step: str, state: dict, curves=None) -> Path:
        """Store an applied step and rewrite the analysed file of the measurement."""
        steps = self.data.setdefault(key, {})
        rec = dict(state)
        rec["applied"] = datetime.now().isoformat(timespec="seconds")
        if step in NEEDS_PHASE:
            ph = steps.get("phase")
            rec["phase_ref"] = dict(ph["hall_phi"]) if ph else None
            rec["cut_ref"] = ph.get("h_max_T") if ph else None
        steps[step] = rec
        p = file_for(res)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": VERSION, "file": Path(res.path).name, "label": res.label, "steps": steps}
        if curves is not None:         # evaluated curves of the measurement as they are now (to continue with them)
            payload["curves"] = {c.name: {"x_label": c.x_label, "y_label": c.y_label, "kind": c.kind,
                                          "fit_of": c.fit_of, "main": bool(c.main),
                                          "x": _round(c.x), "y": _round(c.y)} for c in curves}
        p.write_text(json.dumps(payload, indent=1, default=_json_default), encoding="utf-8")
        return p

    def status(self, key: str) -> dict:
        """step -> None (not applied), 'done' or 'stale' (the phase was applied again later)."""
        steps = self.data.get(key, {})
        ph = steps.get("phase")
        out = {"phase": "done" if ph else None}
        for s in NEEDS_PHASE:
            r = steps.get(s)
            if not r:
                out[s] = None
            elif ph is None or r.get("phase_ref") != ph.get("hall_phi") or r.get("cut_ref") != ph.get("h_max_T"):
                out[s] = "stale"
            else:
                out[s] = "done"
        return out

    def has_phase(self, key: str) -> bool:
        return self.get(key, "phase") is not None

    def forget(self, keys):
        for k in list(keys):
            self.data.pop(k, None)


def _round(a):
    import numpy as np
    return [None if not np.isfinite(v) else float(f"{v:.7g}") for v in np.asarray(a, float)]


def _json_default(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)


def summary(status: dict) -> str:
    mark = {"done": "✓", "stale": "⚠", None: "·"}
    return "  ".join(f"{TITLES[s]} {mark[status[s]]}" for s in STEPS)
