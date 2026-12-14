import numpy as np

from evalprog.core.xrd.auto import auto_analyze, film_from_names, prefix_of_name
from evalprog.materials import get_substrate

from synth import xrd_scan


def test_prefix_and_film_from_name():
    assert prefix_of_name("CIO9b") == "CIO"
    assert film_from_names(None, "CIO9")[0] == "CaIrO3"


def test_auto_with_sample_name():
    x, y = xrd_scan(get_substrate("SrTiO3", "(001)"), film_c=3.88)
    res = auto_analyze(x, y, sample_name="CIO9", sample_info={"substrate": "STO", "orientation": "(001)"})
    assert res.substrate.name == "SrTiO3"
    assert res.film_name == "CaIrO3"
    assert len(res.film_peaks) >= 2
    c = np.mean([fp["peak"].lattice for fp in res.film_peaks])
    assert abs(c - 3.88) < 0.02


def test_auto_proposal():
    x, y = xrd_scan(get_substrate("SrTiO3", "(001)"), film_c=3.95)
    res = auto_analyze(x, y)
    assert res.substrate.name == "SrTiO3"
    assert res.film_name is not None and res.film_proposals
