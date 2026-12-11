"""Error messages for real-file problems and the error log."""

import logging

from evalprog import errlog


def test_explain_error_hints():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from evalprog.gui.widgets import explain_error
    assert "open in another program" in explain_error(PermissionError("denied"))
    assert "right file type" in explain_error(KeyError("T_K"))
    assert "decimal comma" in explain_error(ValueError("could not convert string to float: '1,5'"))
    assert explain_error(ValueError("plain")) == "plain"


def test_errlog_writes_file(tmp_path):
    f = tmp_path / "evalprog.log"
    handlers = list(errlog.log.handlers)
    try:
        errlog.log.handlers = [h for h in handlers if not isinstance(h, logging.FileHandler)]
        assert errlog.install(f) == f
        try:
            raise ValueError("broken header")
        except ValueError:
            errlog.log.warning("could not read x", exc_info=True)
        for h in errlog.log.handlers:
            h.flush()
        text = f.read_text(encoding="utf-8")
        assert "could not read x" in text and "broken header" in text
    finally:
        for h in errlog.log.handlers:
            if h not in handlers:
                h.close()
        errlog.log.handlers = handlers


def test_exports_carry_program_and_settings(tmp_path, monkeypatch):
    import numpy as np
    from matplotlib.figure import Figure
    from PIL import Image

    from evalprog import provenance
    from evalprog.core.export import save_canvas, write_origin
    monkeypatch.setattr(provenance, "SETTINGS_PROVIDER", lambda: {"sp_search": 0.5, "cb_model": "auto"})
    write_origin(tmp_path / "a.csv", {"Content": "test"}, [("x", "K", "", np.arange(3.0))])
    text = (tmp_path / "a.csv").read_text(encoding="utf-8-sig")
    assert "# Program: Evaluation Program" in text and "sp_search=0.5" in text
    fig = Figure()
    fig.add_subplot().plot([0, 1])
    save_canvas(fig, tmp_path / "a.png", dpi=50)
    info = Image.open(tmp_path / "a.png").text
    assert info["Software"].startswith("Evaluation Program") and "cb_model" in info["Comment"]
