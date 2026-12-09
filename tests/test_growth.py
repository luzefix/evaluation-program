import pytest

from evalprog.core import growth
from evalprog.db.store import get_db


def test_calibration_and_prediction(tmp_path):
    db = get_db(str(tmp_path / "g.sqlite"))
    base = {"Prec1 m": "15", "Prec2 m": "75", "Solvent volume": "6", "Substrate": "STO (001) BOE terminated"}
    for name, vol, d in (("LSCO1", 400, 14.4), ("LSCO2", 1000, 36.0)):
        db.set_params(name, {**base, "Material": "LSCO", "Dep volume": str(vol), "result: d": str(d)})
    db.set_params("LSCO3", {**base, "Material": "LSCO", "Dep volume": "500", "L2 Material": "CIO",
                            "L2 Dep volume": "300", "L2 Prec1 m": "13.6", "L2 Prec2 m": "29.4",
                            "L2 Solvent volume": "3"})
    sub, layers, cal = growth.predict(db, "LSCO3")
    assert sub == "SrTiO3" and [L.formula for L in layers] == ["La1.85Sr0.15CuO4", "CaIrO3"]
    assert layers[0].d_nm == pytest.approx(18.0, rel=1e-3)          # 0.036 nm/µl
    assert layers[1].d_nm is None and "calibration" in layers[1].note
