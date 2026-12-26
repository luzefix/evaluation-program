"""Push everything known about a sample to the chair drive (or another shared folder).

One click in the Database tab copies, for every measurement of the sample saved in the
database:

* the raw data file                         -> ``<method>/raw/<file>``
* every evaluated / exported file attached   -> ``<method>/evaluated/<file>``  (folders recursively)
* the results and curves stored in the DB   -> ``<method>/<raw file>_results.csv`` / ``_curves.csv``
  (same format and versioning as *Archive to chair drive*)

plus ``sample_info.csv`` (sample fields and synthesis parameters), ``links.txt`` (elabFTW
links attached to measurements) and the series overview. Everything goes below the same
folder as the archive::

    <root>/<series>/<sample>/...

Pushing again only copies what is new or changed (size + modification time). Nothing on the
drive is deleted, and a file of the same name from a different source never overwrites
another one: it gets ``_2``, ``_3`` ... A small ``.evalprog_push.json`` in the sample folder
remembers which source file went where.

The drive is accessed through a :class:`Transport` so that other targets (WebDAV /
Nextcloud, ...) can be added later without touching the planning logic; for now there is
:class:`FolderTransport` for any folder that is reachable as a path (mapped network drive,
synced folder).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Callable

import pandas as pd

from . import archive as ar
from .store import Database, Measurement, Result

MANIFEST = ".evalprog_push.json"


# --------------------------------------------------------------- transport
class Transport:
    """Where pushed files go. Paths are relative, '/'-separated, below the target root."""

    def describe(self, rel: str = "") -> str:
        raise NotImplementedError

    def stat(self, rel: str) -> tuple[int, float] | None:
        """(size, mtime) of a file, or None if it does not exist."""
        raise NotImplementedError

    def listdir(self, rel: str) -> list[str]:
        raise NotImplementedError

    def read(self, rel: str) -> bytes | None:
        raise NotImplementedError

    def write(self, rel: str, data: bytes):
        raise NotImplementedError

    def copy(self, rel: str, src: Path):
        """Copy a local file, keeping its modification time."""
        raise NotImplementedError

    def local_root(self) -> Path | None:
        """Local path of the root if the target is a folder (enables the series overview)."""
        return None


class FolderTransport(Transport):
    """A folder reachable as a path, e.g. ``G:\\LUS`` on the chair drive."""

    def __init__(self, root):
        self.root = Path(root)

    def _p(self, rel: str) -> Path:
        return self.root.joinpath(*PurePosixPath(rel).parts) if rel else self.root

    def describe(self, rel: str = "") -> str:
        return ar.unc_path(self._p(rel))

    def stat(self, rel):
        try:
            st = self._p(rel).stat()
        except OSError:
            return None
        return (st.st_size, st.st_mtime) if not os.path.isdir(self._p(rel)) else None

    def listdir(self, rel):
        try:
            return [f.name for f in self._p(rel).iterdir()]
        except OSError:
            return []

    def read(self, rel):
        try:
            return self._p(rel).read_bytes()
        except OSError:
            return None

    def write(self, rel, data):
        p = self._p(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)

    def copy(self, rel, src):
        p = self._p(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, p)

    def local_root(self):
        return self.root


# -------------------------------------------------------------------- plan
@dataclass
class Item:
    kind: str                 # raw data / evaluated / results / curves / info
    rel: str                  # destination below the root
    src: Path | None = None   # local file to copy, or
    data: bytes | None = None  # content to write
    label: str = ""           # what it is, for the report


@dataclass
class Report:
    sample: str
    target: str = ""
    copied: list = field(default_factory=list)      # (kind, rel)
    unchanged: int = 0
    missing: list = field(default_factory=list)     # (kind, source path) not found
    errors: list = field(default_factory=list)      # (rel, message)
    skipped_in_target: int = 0                      # evaluated files already below the root
    cancelled: bool = False
    measurements: int = 0
    overview: str = ""
    elab: str = ""

    def summary(self) -> str:
        kinds = {}
        for k, _ in self.copied:
            kinds[k] = kinds.get(k, 0) + 1
        parts = [f"{n} {k}" for k, n in kinds.items()] or ["nothing new"]
        s = (f"{self.sample}: {self.measurements} measurement(s) -> {self.target}\n"
             f"copied: {', '.join(parts)}; unchanged: {self.unchanged}")
        if self.skipped_in_target:
            s += f"; already on the drive: {self.skipped_in_target}"
        if self.missing:
            s += f"\nnot found ({len(self.missing)}): " + "; ".join(str(p) for _, p in self.missing[:8])
            if len(self.missing) > 8:
                s += " ..."
        if self.errors:
            s += f"\nerrors ({len(self.errors)}): " + "; ".join(f"{r}: {e}" for r, e in self.errors[:5])
        if self.overview:
            s += f"\nseries overview: {self.overview}"
        if self.elab:
            s += f"\nelabFTW: {self.elab}"
        if self.cancelled:
            s += "\ncancelled - push again to copy the rest"
        return s


def _is_link(p: str) -> bool:
    return str(p).startswith(("http://", "https://"))


def _below(path: Path, root: Path | None) -> bool:
    """True if ``path`` already lies in the target (e.g. written by *Archive to chair drive*)."""
    if root is None:
        return False
    try:
        a = os.path.normcase(str(Path(ar.unc_path(path.resolve()))))
        b = os.path.normcase(str(Path(ar.unc_path(root.resolve()))))
    except OSError:
        return False
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def measurement_object(db: Database, mid: int) -> Measurement:
    """Rebuild the :class:`Measurement` of a database entry (results, curves, settings)."""
    d = db.measurement(mid)
    res = []
    for _, r in d["results"].iterrows():
        v = r["value"] if pd.notna(r["value"]) else (r["text"] if isinstance(r["text"], str) else None)
        res.append(Result(r["key"], v, r["error"] if pd.notna(r["error"]) else None,
                          r["unit"] if isinstance(r["unit"], str) else "",
                          r["label"] if isinstance(r["label"], str) else ""))
    return Measurement(sample=d["sample"], technique=d["technique"], raw_path=d["raw_path"],
                       label=d["label"] or "", measured_at=d["measured_at"], settings=d["settings"],
                       results=res, curves=db.curves(mid), notes=d["notes"] or "")


def _sample_info(db: Database, sample: str) -> bytes:
    s = db.get_sample(sample) or {}
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["field", "value", "unit", "source"])
    from .store import CHAR_FIELDS
    for k in ("name", "sample_type", "material", "substrate", "orientation", "thickness_nm", *CHAR_FIELDS,
              "parent", "series", "notes", "elab_kind", "elab_id"):
        if s.get(k) not in (None, ""):
            unit = "nm" if k == "thickness_nm" else "Å" if k.startswith("bulk_") else ""
            w.writerow([k, s[k], unit, "sample"])
    for _, r in db.get_params(sample).iterrows():
        w.writerow([r["key"], r["value"], r["unit"] or "", r["source"]])
    return out.getvalue().encode("utf-8-sig")


class _Names:
    """Destination names inside the sample folder, without clashes between different sources."""

    def __init__(self, t: Transport, base: str, manifest: dict):
        self.t, self.base, self.manifest = t, base, manifest      # manifest: rel -> source
        self.taken: dict[str, str] = {}                            # rel -> source (this push)

    def get(self, folder: str, name: str, src: str) -> str:
        stem, ext = os.path.splitext(name)
        n = 1
        while True:
            fname = name if n == 1 else f"{stem}_{n}{ext}"
            rel = f"{self.base}/{folder}/{fname}"
            owner = self.taken.get(rel) or self.manifest.get(rel)
            if owner == src or (owner is None and self.t.stat(rel) is None):
                break
            # taken by another source, or a file we did not put there: keep it, try the next name
            n += 1
        self.taken[rel] = src
        return rel


def plan(db: Database, sample: str, t: Transport, series: str | None = None,
         rep: Report | None = None) -> tuple[list[Item], dict, str]:
    """Everything to push for ``sample``. Returns (items, new manifest, sample folder rel)."""
    s = db.get_sample(sample)
    if s is None:
        raise KeyError(f"Sample {sample!r} is not in the database")
    series = series or s.get("series") or None
    base = f"{ar.series_of(sample, series)}/{ar.safe(sample)}"
    try:
        manifest = json.loads((t.read(f"{base}/{MANIFEST}") or b"{}").decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        manifest = {}
    names = _Names(t, base, manifest)
    rep = rep or Report(sample)
    root = t.local_root()
    items: list[Item] = []
    links = []
    walked: set = set()             # (method folder, output folder): many sweeps name the same one
    pushed = {src: rel for rel, src in manifest.items()}      # keeps its place from earlier pushes
    mids = [r[0] for r in db.con.execute(
        "SELECT m.id FROM measurements m JOIN samples s ON s.id = m.sample_id WHERE s.name = ? "
        "ORDER BY m.saved_at", (sample,))]
    rep.measurements = len(mids)
    for mid in mids:
        m = measurement_object(db, mid)
        mdir = ar.method_dir(m.technique)
        what = f"{m.technique} {Path(str(m.raw_path)).name if m.raw_path else ''} {m.label}".strip()
        # raw data
        if m.raw_path:
            from evalprog.core.harmonics import real_path     # '<file>_DEV…_xx.h5' → '<file>.h5'
            src = real_path(m.raw_path)
            if src.is_file():
                if _below(src, root):
                    rep.skipped_in_target += 1
                else:
                    items.append(Item("raw data", names.get(f"{mdir}/raw", src.name, str(src)), src, label=what))
            else:
                rep.missing.append(("raw data", m.raw_path))
        # evaluated / exported files
        for role, path in db.files(mid):
            if _is_link(path):
                links.append(f"{m.technique}\t{m.label or ''}\t{role}\t{path}")
                continue
            src = Path(path)
            if _below(src, root):
                rep.skipped_in_target += 1
                continue
            if (mdir, str(src)) in walked:
                continue
            if src.is_dir():
                walked.add((mdir, str(src)))
                # all evaluation folders are called 'output': the folder of the raw data tells them apart
                dname = ar.safe(f"{src.parent.name}_{src.name}" if src.name == "output" and src.parent.name else src.name)
                for f in sorted(src.rglob("*")):
                    if f.is_file():
                        sub = "/".join(f.relative_to(src).parent.parts)
                        folder = f"{mdir}/evaluated/{dname}" + (f"/{sub}" if sub else "")
                        old = pushed.get(str(f), "")
                        rel = old if old.startswith(f"{base}/{mdir}/evaluated/") else names.get(folder, f.name, str(f))
                        names.taken[rel] = str(f)
                        items.append(Item("evaluated", rel, f, label=what))
            elif src.is_file():
                items.append(Item("evaluated", names.get(f"{mdir}/evaluated", src.name, str(src)), src,
                                  label=what))
            else:
                rep.missing.append((role, path))
        # results and curves from the database (archive format)
        items += _result_items(t, base, mdir, m, ar.series_of(sample, series), what)
    items.append(Item("info", f"{base}/sample_info.csv", data=_sample_info(db, sample), label="sample"))
    if links:
        items.append(Item("info", f"{base}/links.txt",
                          data=("technique\tlabel\trole\tlink\n" + "\n".join(links) + "\n").encode("utf-8"),
                          label="links"))
    new_manifest = dict(manifest)
    for it in items:
        if it.src is not None:
            new_manifest[it.rel] = str(it.src)
    return items, new_manifest, base


def _result_items(t: Transport, base: str, mdir: str, m: Measurement, series: str, what: str) -> list[Item]:
    """Results/curves files like :func:`archive.archive`: a new ``_vN`` only if they changed."""
    if not m.results and not m.curves:
        return []
    folder = f"{base}/{mdir}"
    stem = ar.safe(ar._file_stem(m.raw_path)) if m.raw_path else ar.safe(f"{m.sample}_{m.technique}")
    fbase = stem + (f"_{ar.safe(m.label)}" if m.label and m.technique != "RSM" else "")
    text = ar._results_text(m, series).encode("utf-8-sig")
    existing = t.listdir(folder)
    pat = re.compile("^" + re.escape(fbase + "_results") + r"(?:_v(\d+))?\.csv$")
    versions = [int(mm.group(1) or 1) for n in existing if (mm := pat.match(n))]
    last = max(versions) if versions else 0
    name = lambda suffix, v: (f"{fbase}{suffix}" if v <= 1 else
                              f"{fbase}{os.path.splitext(suffix)[0]}_v{v}{os.path.splitext(suffix)[1]}")
    # unchanged results: check the latest version (restores deleted curve files), else a new one
    v = last if last and t.read(f"{folder}/{name('_results.csv', last)}") == text else last + 1
    out = [Item("results", f"{folder}/{name('_results.csv', v)}", data=text, label=what)]
    for i, g in enumerate(ar._curve_groups(m.curves)):
        df = pd.DataFrame(ar.curve_columns(g))
        suffix = "_curves.csv" if i == 0 else f"_curves{i + 1}.csv"
        out.append(Item("curves", f"{folder}/{name(suffix, v)}",
                        data=df.to_csv(index=False, lineterminator="\n").encode("utf-8-sig"), label=what))
    return out


_RAW_LOCK = threading.Lock()           # several tabs may save at the same time (one manifest per sample)


def copy_raw(t: Transport, sample: str, technique: str, raw_path, series: str | None = None):
    """Copy one raw file to ``<series>/<sample>/<method>/raw/``, the place :func:`push_sample` uses.
    Returns its path / address there, None if the file already lies below the target. Never
    overwrites the file of another source, and an unchanged file is not copied again."""
    from evalprog.core.harmonics import real_path
    src = real_path(raw_path)
    if not src.is_file():
        raise FileNotFoundError(f"{src} not found")
    if _below(src, t.local_root()):
        return None
    base = f"{ar.series_of(sample, series)}/{ar.safe(sample)}"
    with _RAW_LOCK:
        old = t.read(f"{base}/{MANIFEST}")
        try:
            manifest = json.loads((old or b"{}").decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            manifest = {}
        it = Item("raw data", _Names(t, base, manifest).get(f"{ar.method_dir(technique)}/raw", src.name, str(src)), src)
        if not _same(t, it):
            t.copy(it.rel, src)
        if manifest.get(it.rel) != str(src):
            manifest[it.rel] = str(src)
            t.write(f"{base}/{MANIFEST}", json.dumps(manifest, indent=1, ensure_ascii=False).encode("utf-8"))
    return t.describe(it.rel)


def _on_share(path, root) -> bool:
    """``path`` lies on the network share of ``root`` (or below ``root``, if that is a local folder)."""
    r = ar.unc_path(root).replace("/", "\\")
    if not r.startswith("\\\\"):
        return _below(Path(str(path)), Path(root))
    share = r.lower().split("\\")[:4]                      # '', '', server, share
    return ar.unc_path(path).replace("/", "\\").lower().split("\\")[:4] == share


def backed_up(root, sample: str, raw_path, recorded=(), series: str | None = None,
              manifests: dict | None = None, checked: bool = False) -> bool | None:
    """Is the raw file safe: already on the chair drive, or copied there? None if that cannot be
    told (no chair drive configured or not reachable). A copy made before the file changed (saved
    while the measurement was still running) does not count. ``checked``: ``root`` is known to exist."""
    if not raw_path or not root or not (checked or Path(root).is_dir()):
        return None
    if _on_share(raw_path, root):
        return True
    copy = find_copy(root, sample, raw_path, recorded, series, manifests)
    if copy is None:
        return False
    from evalprog.core.harmonics import real_path
    try:
        return real_path(raw_path).stat().st_size == copy.stat().st_size
    except OSError:                        # the original is gone: the copy is what there is
        return True


def find_copy(root, sample: str, raw_path, recorded=(), series: str | None = None,
              manifests: dict | None = None) -> Path | None:
    """The copy of a raw file below ``root`` (chair drive), for when the original (e.g. on a USB
    stick) is not there: a path recorded with the measurement, else looked up in the manifest of
    the sample folder. None if there is none."""
    from evalprog.core.harmonics import _VIRTUAL
    p = Path(str(raw_path))
    # '<file>_DEV123_xx.h5' is one lock-in of '<file>.h5'; real_path cannot tell without the file
    wanted = [p, p.with_name(_VIRTUAL.sub("", p.stem) + p.suffix)]
    names = {w.name.lower() for w in wanted}
    for r in recorded:
        if Path(r).name.lower() in names and Path(r).is_file():
            return Path(r)
    if not root:
        return None
    # a file with one sample per bridge is copied once, under the sample it was saved for
    from evalprog.db.naming import channel_samples
    folders = [Path(root) / ar.series_of(sample, series) / ar.safe(sample)]
    folders += [Path(root) / ar.series_of(n) / ar.safe(n) for _c, n in channel_samples(p, [])
                if n.lower() != sample.lower()]
    for folder in folders:
        file = folder / MANIFEST
        manifest = (manifests or {}).get(file)
        if manifest is None:
            try:
                manifest = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            if manifests is not None:          # several entries of one sample: read the file once
                manifests[file] = manifest
        for w in wanted:
            for rel, src in manifest.items():
                if "/raw/" in rel and os.path.normcase(str(src)) == os.path.normcase(str(w)):
                    c = Path(root) / rel
                    if c.is_file():
                        return c
    return None


# --------------------------------------------------------------------- run
def _same(t: Transport, it: Item) -> bool:
    st = t.stat(it.rel)
    if st is None:
        return False
    if it.src is not None:
        try:
            s = it.src.stat()
        except OSError:
            return False
        return st[0] == s.st_size and abs(st[1] - s.st_mtime) < 2.0     # FAT/SMB: 2 s resolution
    return st[0] == len(it.data) and t.read(it.rel) == it.data


def push_sample(db: Database, sample: str, t: Transport, series: str | None = None,
                progress: Callable[[int, int, str], None] | None = None,
                cancelled: Callable[[], bool] | None = None, overview: bool = True) -> Report:
    """Copy all measurements and evaluations of ``sample`` to the target. See module doc."""
    rep = Report(sample)
    items, manifest, base = plan(db, sample, t, series, rep)
    rep.target = t.describe(base)
    n = len(items)
    for i, it in enumerate(items):
        if cancelled and cancelled():
            rep.cancelled = True
            break
        if progress:
            progress(i, n, it.rel.split("/")[-1])
        try:
            if _same(t, it):
                rep.unchanged += 1
                continue
            if it.src is not None:
                t.copy(it.rel, it.src)
            else:
                t.write(it.rel, it.data)
            rep.copied.append((it.kind, it.rel))
        except OSError as exc:
            rep.errors.append((it.rel, str(exc)))
            if it.src is not None:
                manifest.pop(it.rel, None)
    try:
        t.write(f"{base}/{MANIFEST}", json.dumps(
            {"_pushed": datetime.now().isoformat(timespec="seconds"), **{k: v for k, v in manifest.items()
                                                                         if k != "_pushed"}},
            indent=1, ensure_ascii=False).encode("utf-8"))
    except OSError as exc:
        rep.errors.append((MANIFEST, str(exc)))
    if progress:
        progress(n, n, "")
    root = t.local_root()
    if overview and root is not None and not rep.cancelled:
        try:
            out = ar.series_overview(db, root, sample, series or (db.get_sample(sample) or {}).get("series"))
            rep.overview = ar.unc_path(out[0]) if out else ""
        except Exception as exc:          # the overview is a bonus, never fail the push for it
            rep.errors.append(("series overview", str(exc)))
    return rep
