"""Loading test with real measurement files (kept out of the repository).

Set ``EVALPROG_REALDATA`` to a folder with one sub-folder per tab and some real files in
each, e.g.::

    realdata/
        xrd/          *.xrdml, *.xy        (symmetric 2θ-ω)
        rsm/          *.xrdml              (maps)
        xrr/          *.xrdml, *.xy
        rocking/      *.xrdml, *.xy
        rt/           QD .dat, lock-in .h5/.csv
        harmonics/    lock-in field sweeps
        lockin/       Python lock-in program .h5/.csv (relaxation, f-scan)
        noise/        noise time series
        afm/          *.spm, ASCII matrices
        ellipsometry/ run logs

Every file must load without an exception; a file name starting with ``bad_`` must
instead fail with a readable error (not a crash deep inside numpy). Without the
variable the test is skipped, so CI and colleagues without the data are not affected.

    $env:EVALPROG_REALDATA = "C:\\...\\realdata"; python -m pytest tests/test_realdata.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = os.environ.get("EVALPROG_REALDATA")


def _loaders():
    from evalprog.core import afm
    from evalprog.core import harmonics as hh
    from evalprog.core import noise as nz
    from evalprog.core.ellipsometry.io import load_log
    from evalprog.core.lockin.io import read_series
    from evalprog.core.rt.io import load_rt
    from evalprog.core.xrd import io as xio
    from evalprog.core.xrd.rocking import load_rocking

    return {
        "xrd": xio.load_scan,
        "rsm": xio.load_area,
        "xrr": xio.load_scan,
        "rocking": load_rocking,
        "rt": load_rt,
        "harmonics": hh.read_segments,
        "lockin": read_series,
        "noise": nz.open_noise,
        "afm": afm.load_afm,
        "ellipsometry": load_log,
    }


def _cases():
    if not ROOT:
        return []
    out = []
    for sub in sorted(Path(ROOT).iterdir()):
        if sub.is_dir():
            out += [(sub.name, f) for f in sorted(sub.iterdir()) if f.is_file() and not f.name.startswith(".")]
    return out


@pytest.mark.skipif(not ROOT, reason="EVALPROG_REALDATA not set")
@pytest.mark.parametrize("kind,path", _cases(), ids=lambda v: v.name if isinstance(v, Path) else v)
def test_real_file_loads(kind, path):
    loaders = _loaders()
    if kind not in loaders:
        pytest.skip(f"no loader for folder '{kind}'")
    load = loaders[kind]
    if path.name.startswith("bad_"):
        with pytest.raises((ValueError, KeyError, OSError)):
            load(path)
        return
    result = load(path)
    assert result is not None
