"""'Use evaluated data' of the Comparison sub-tab: curves exactly as saved in the database.

:class:`EvaluatedSource` belongs to one :class:`~evalprog.gui.common.ComparisonPanel`. It lists the
saved evaluations of the tab's method (one line per evaluated curve) and builds the plot from the
stored curves only: nothing is evaluated again, so subtractions, corrections and geometry are those
of the moment of saving. Entries of older program versions have no analysis steps; their curves can
be marked too, but are not selected on their own.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QCheckBox

from evalprog.db import evaluated as ev

from .widgets import combo, nothing_left

SCOPES = ["loaded files", "samples of the loaded files", "whole database"]
MAIN = "as evaluated (main curve)"
AXES = {"as saved": None, "linear": "", "log y": "logy", "log x": "logx", "log x and y": "loglog"}
MAX_AUTO = 60              # more curves than this are listed, but not all marked at once


def split_label(text: str) -> tuple[str, str]:
    """'M (emu/g)' -> ('M', 'emu/g')"""
    m = re.match(r"^(.*?)\s*[(\[]([^()\[\]]*)[)\]]\s*$", text or "")
    return (m.group(1), m.group(2)) if m else (text or "", "")


class EvaluatedSource:
    def __init__(self, panel, db):
        from .common import pair
        self.panel, self.db = panel, db
        self.cb_scope = combo(SCOPES)
        self.cb_scope.setToolTip("Which saved evaluations are listed")
        self.cb_curve = combo([MAIN])
        self.cb_curve.setToolTip("Quantity to compare. 'as evaluated' is the final curve of each evaluation.")
        self.chk_fit = QCheckBox("saved fits (dashed)")
        self.chk_fit.setChecked(True)
        self.chk_norm = QCheckBox("normalise to the maximum")
        self.cb_axes = combo(AXES)
        self.page = pair([("Show", self.cb_scope), ("Curve", self.cb_curve)],
                         [("Axes", self.cb_axes), ("", self.chk_fit), ("", self.chk_norm)])
        self.lines: dict = {}               # list key (text) -> (Entry, curve name; None: old entry)
        self._curves: dict = {}             # Entry.key -> {curve name: Curve}
        self.cb_scope.currentIndexChanged.connect(lambda *_: panel.refresh_saved())
        self.cb_curve.currentIndexChanged.connect(panel.replot)
        self.cb_axes.currentIndexChanged.connect(panel.replot)
        self.chk_fit.toggled.connect(panel.replot)
        self.chk_norm.toggled.connect(panel.replot)

    # ------------------------------------------------------------ list
    def items(self) -> list:
        """Lines of the list: dict(key, text, tip, enabled, select)."""
        idx = self.db.marks.index()
        loaded = self.db.loaded_files()
        scope = self.cb_scope.currentText()
        found, missing = [], []
        for p in loaded:
            es = idx.find(p)
            found += es
            if not es:
                missing.append(p)
        if scope == SCOPES[1]:
            names = {e.sample.lower() for e in found} | {self.db.sample().lower()} | \
                    {self.db.sample_for(p).lower() for p in loaded}
            found = [e for e in idx.items if e.sample.lower() in names - {""}]
        elif scope == SCOPES[2]:
            found = list(idx.items)
        found = list({e.key: e for e in found}.values())

        def key(e, cname):
            k = f"{e.id}\x1f{e.saved_at}\x1f{'' if cname is None else cname}"
            self.lines[k] = (e, cname)
            return k
        newest = {self._same(e): e.key for e in found}      # oldest first: the last one stays
        self.lines = {}
        out = []
        for e in found:
            latest = newest[self._same(e)] == e.key
            name = Path(e.raw_path).name if e.raw_path else "(no file)"
            head = f"{e.sample} | {name}" + (f" | {e.label}" if e.label else "")
            tip = f"{e.raw_path}\nsaved {e.when}"
            if e.evaluation is None:
                out.append(dict(key=key(e, None), text=f"{head}  (saved without analysis steps)", tip=tip,
                                enabled=True, select=False))
                continue
            mains = e.mains()
            for cname, part in mains:
                steps = (e.curves[cname].get("steps") or []) + e.steps
                txt = head
                if part and part != e.label:
                    txt += f" | {part}"
                elif len(mains) > 1:
                    txt += f" | {cname}"
                if not latest:
                    txt += f"  (earlier evaluation, {e.when})"
                out.append(dict(key=key(e, cname), text=txt, enabled=True, select=latest,
                                tip=tip + "".join(f"\n{n}. {ev.step_text(s)}" for n, s in enumerate(steps, 1))))
            if not mains:
                out.append(dict(key=key(e, ""), text=f"{head}  (saved results only, no curve)", tip=tip,
                                enabled=False, select=False))
        if len(out) > MAX_AUTO:
            for it in out:
                it["select"] = False
        for p in missing if scope != SCOPES[2] else []:
            out.append(dict(key=f"\x1f{p}", text=f"{Path(p).name}  (not saved yet)", enabled=False, select=False,
                            tip="Evaluate this file and press 'Save to database' to compare it here."))
        self._fill_kinds(found)
        return out

    @staticmethod
    def _same(e):
        return e.sample.lower(), e.technique, ev.norm_path(e.raw_path), e.label

    def _fill_kinds(self, found):
        kinds = list(dict.fromkeys(k for e in found for k in e.kinds()))
        cur = self.cb_curve.currentText()
        self.cb_curve.blockSignals(True)
        self.cb_curve.clear()
        self.cb_curve.addItems([MAIN] + kinds)
        self.cb_curve.setCurrentText(cur if cur in kinds else MAIN)
        self.cb_curve.blockSignals(False)

    # ------------------------------------------------------------ curves
    def _load(self, e) -> dict:
        if e.key not in self._curves:
            if len(self._curves) > 200:
                self._curves.clear()
            from .db_widgets import current_db
            self._curves[e.key] = {c.name: c for c in current_db().curves(e.id)} if e.id >= 0 else {}
        return self._curves[e.key]

    def _pick(self, e, cname, kind) -> list:
        """Names of the stored curves of one list line for the chosen quantity."""
        if cname is None:                               # old entry: no description of its curves
            names = list(self._load(e))
            if kind != MAIN:
                return [n for n in names if n == kind][:1]
            data = [n for n in names if not re.search(r"\b(fit|model|background|theory)\b", n, re.I)]
            return (data or names)[:1]
        if kind == MAIN:
            return [cname]
        part = e.curves[cname].get("part", "")
        same = [n for n, d in e.curves.items() if (d.get("kind") or n) == kind and not d.get("fit_of")]
        return [n for n in same if e.curves[n].get("part", "") == part] or \
            [n for n in same if not e.curves[n].get("part")]

    def build(self, keys, param, _right=None) -> dict:
        kind = self.cb_curve.currentText()
        skipped, rows, seen = [], [], set()
        for k in keys:
            if k not in self.lines:
                continue
            e, cname = self.lines[k]
            who = f"{e.sample} | {Path(e.raw_path).stem if e.raw_path else e.label}"
            if e.id < 0:
                skipped.append(f"{who}: kept on this computer until the shared database is back")
                continue
            names = self._pick(e, cname, kind)
            if not names:
                skipped.append(f"{who}: no curve '{kind}' saved")
            for n in names:
                c = self._load(e).get(n)
                if (e.key, n) in seen:
                    continue
                seen.add((e.key, n))
                if c is None or np.size(c.x) == 0:
                    skipped.append(f"{who}: curve '{n}' is empty")
                    continue
                rows.append((e, n, c, e.curves.get(n, {})))
        if not rows:
            raise nothing_left("None of the marked evaluations has this curve", skipped) if keys else \
                ValueError("Mark saved evaluations in the list.")
        xl = Counter(c.x_label for _e, _n, c, _d in rows).most_common(1)[0][0]
        curves, units, axes, ylabels, proc, old = [], {}, Counter(), [], ev.Processing(), 0
        for e, n, c, d in rows:
            stem = Path(e.raw_path).stem if e.raw_path else ""
            part = d.get("part") or ""
            name = " | ".join(x for x in dict.fromkeys((e.sample, stem, e.label, part)) if x)
            if c.x_label != xl:
                skipped.append(f"{name}: other x axis ({c.x_label})")
                continue
            x, y = np.asarray(c.x, float), np.asarray(c.y, float)
            fits = [self._load(e)[m] for m, dd in e.curves.items()
                    if dd.get("fit_of") == n and m in self._load(e)] if self.chk_fit.isChecked() else []
            fit = None
            if fits:                        # several fits (e.g. two temperature ranges): one line with gaps
                fit = (np.concatenate([np.append(np.asarray(f.x, float), np.nan) for f in fits]),
                       np.concatenate([np.append(np.asarray(f.y, float), np.nan) for f in fits]))
            if self.chk_norm.isChecked() and np.isfinite(y).any():
                m = float(np.nanmax(np.abs(y))) or 1.0
                y = y / m
                fit = (fit[0], fit[1] / m) if fit else None
            steps = d.get("steps") or []
            parts = {"file": stem, "sample": e.sample, "part": part or e.label or n, "channel": e.label or part,
                     "segment": part or e.label, "steps": " → ".join(ev.step_names(steps))}
            pv = {}
            for k, v in (d.get("params") or {}).items():
                try:
                    val, unit = (v[0], v[1] if len(v) > 1 else "") if isinstance(v, (list, tuple)) else (v, "")
                    pv[k] = float(val)
                except (TypeError, ValueError, IndexError):
                    continue
                units.setdefault(k, unit or "")
                parts.setdefault(k, f"{pv[k]:.4g} {unit or ''}".strip())
            p = pv.get(param)
            if p is not None:
                parts["param"] = parts[param]
            curves.append({"x": x, "y": y, "p": p, "parts": parts, "name": name, "fit": fit, "steps": steps,
                           "analysis": e.steps})
            axes[d.get("axes", "")] += 1
            if c.y_label not in ylabels:
                ylabels.append(c.y_label)
            if e.evaluation is None:
                old += 1
            else:
                proc.add(name, steps)
        notes = [w for w in (proc.warning(),) if w]
        if old:
            notes.append(f"{old} curve(s) saved without analysis steps: how they were processed is not known")
        if len(ylabels) > 1 and not self.chk_norm.isChecked():
            notes.append("different quantities or units on the y axis: " + " / ".join(ylabels))
        ax = AXES[self.cb_axes.currentText()]
        ax = axes.most_common(1)[0][0] if ax is None else ax
        yl = " / ".join(ylabels[:3])
        yname, yunit = split_label(ylabels[0]) if len(ylabels) == 1 else (yl, "")
        if self.chk_norm.isChecked():
            yl, yunit = f"{split_label(yl)[0]} (normalised)", "norm."
        have = {ev.norm_path(p): p for p in self.db.loaded_files()}
        raw = [e.raw_path for e, *_ in rows if e.raw_path]
        path = next((p for p in raw if ev.norm_path(p) in have), next(iter(have.values()), raw[0] if raw else None))
        return {"curves": curves, "xlabel": xl, "ylabel": yl, "skipped": skipped, "path": path,
                "param_units": units, "columns": (*split_label(xl), yname, yunit), "notes": notes,
                "xlog": ax in ("logx", "loglog"), "ylog": ax in ("logy", "loglog")}
