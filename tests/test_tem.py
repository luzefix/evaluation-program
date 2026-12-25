import numpy as np
import pytest

from evalprog.core.tem import analysis as A
from evalprog.core.tem import load_dm

from synth import tem_cross_section, write_dm


@pytest.mark.parametrize("version", [3, 4])
def test_dm_roundtrip(tmp_path, version):
    img = np.arange(12 * 20, dtype=np.float32).reshape(12, 20)
    p = tmp_path / f"a.dm{version}"
    write_dm(p, img, scale=0.5, units="Å", name="HAADF image", version=version)
    f = load_dm(p)
    assert f.version == version
    assert len(f.images) == 1                         # thumbnail skipped
    im = f.main_image()
    assert im.name == "HAADF image"
    assert im.kind == "image"
    np.testing.assert_array_equal(im.data, img)
    assert im.pixel_nm == pytest.approx(0.05)
    assert im.microscope()["High tension (kV)"] == pytest.approx(200)


def test_dm_spectrum_image(tmp_path):
    si = np.random.default_rng(0).random((64, 5, 7)).astype(np.float32)   # (E, y, x)
    p = tmp_path / "si.dm4"
    write_dm(p, si, scale=[(1.0, "nm"), (1.0, "nm"), (0.01, "keV")], name="EDS Spectrum Image")
    im = load_dm(p).images[0]
    assert im.shape == (64, 5, 7)
    assert im.kind == "spectrum image"
    assert im.axes[0].units == "keV"
    img, px = A.image_2d(im)
    np.testing.assert_allclose(img, si.sum(axis=0), rtol=1e-5)
    assert px == 1.0


def test_not_dm(tmp_path):
    p = tmp_path / "x.dm4"
    p.write_bytes(b"\x00\x00\x00\x07" + b"\x00" * 40)
    with pytest.raises(ValueError):
        load_dm(p)


def test_scale_bar_length():
    assert A.scale_bar_length(33.0) == 5
    assert A.scale_bar_length(1000.0) == 200
    assert A.scale_bar_length(9.0) == 1


@pytest.mark.parametrize("angle", [0.0, 3.0, 90.0])
def test_cross_section(angle):
    px = 0.04
    nx, ny = (512, 384) if angle != 90.0 else (384, 512)
    img = tem_cross_section(nx=nx, ny=ny, px=px, angle_deg=angle, film=(7.0, 17.0), width=1.0)
    r = A.evaluate(img, px)
    assert abs((r.angle - angle + 90) % 180 - 90) < 0.5
    film = r.film_layer()
    assert film is not None and film.crystalline
    # thickness 10 nm, interfaces 1 nm wide (10-90 %)
    assert film.thickness == pytest.approx(10.0, abs=0.25)
    lower = min(r.interfaces, key=lambda i: abs(i.position - film.start))
    assert lower.width == pytest.approx(1.0, abs=0.3)
    ref = r.reference_layer
    assert ref.index == 0 and ref.crystalline            # substrate first: left / top
    assert ref.perp.period == pytest.approx(0.390, rel=0.01)
    assert ref.par.period == pytest.approx(0.390, rel=0.01)
    rp, _ = r.ratio(film, "perp")
    rq, _ = r.ratio(film, "par")
    assert 100 * (rp - 1) == pytest.approx(100 * (0.404 / 0.390 - 1), abs=0.5)
    assert 100 * (rq - 1) == pytest.approx(100 * (0.392 / 0.390 - 1), abs=0.5)
    # the amorphous cap is the last segment and has no lattice
    assert not r.layers[-1].crystalline
    mr = r.main_results()
    assert mr["thickness"][0] == pytest.approx(10.0, abs=0.25)
    assert "strain_perp" in mr


def test_calibration_and_roi():
    px = 0.04
    img = tem_cross_section(px=px, film=(7.0, 17.0))
    # pixel size 2 % too small: the known substrate repeat fixes the lengths
    r = A.evaluate(img, px * 0.98, A.Settings(ref_perp_nm=0.780, ref_par_nm=0.390))
    assert r.harmonic_perp == 2
    film = r.film_layer()
    assert film.thickness * r.scale_perp == pytest.approx(10.0, abs=0.3)
    assert any(q.startswith("Calibration") for q, *_ in r.rows())
    # region without the cap: two segments, one interface
    r2 = A.evaluate(img, px, A.Settings(roi=(0.0, 14.0, 2.0, 12.0)))
    assert len(r2.interfaces) == 1
    assert r2.interfaces[0].position == pytest.approx(7.0, abs=0.3)


def test_manual_angle_and_reverse():
    px = 0.04
    img = tem_cross_section(px=px, film=(7.0, 17.0))
    r = A.evaluate(img, px, A.Settings(angle=0.0, reverse=True, reference="last"))
    assert r.angle == pytest.approx(180.0) or r.angle == pytest.approx(-180.0)
    film = r.film_layer()
    assert film.thickness == pytest.approx(10.0, abs=0.3)


def test_interfaces_set_by_hand():
    y, x = np.mgrid[0:200, 0:300]
    img = 100.0 + 50.0 * (x > 120) + 10.0 * np.cos(2 * np.pi * x / 8.0)
    r = A.evaluate(img, 0.05, A.Settings(angle=0.0, lattice=False, positions=(6.0, 11.0)))
    assert [i.position for i in r.interfaces] == [6.0, 11.0]
    assert r.main_results()["thickness"][0] == pytest.approx(5.0)
