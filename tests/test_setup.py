"""Setup dialog and update check (no network, no writes to the real settings)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_setup_not_shown_in_tests(monkeypatch):
    from evalprog.gui import setup_dialog
    monkeypatch.setenv("EVALPROG_DB", "x.sqlite")
    assert not setup_dialog.needed()


def test_version_compare_and_offline(monkeypatch):
    from evalprog.gui import setup_dialog
    assert setup_dialog._vtuple("v0.10.0") > setup_dialog._vtuple("0.9.3")
    assert setup_dialog._vtuple("v0.2.0") == setup_dialog._vtuple("0.2.0")

    def offline(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(setup_dialog.urllib.request, "urlopen", offline)
    assert setup_dialog.latest_release() is None


def test_version_single_source():
    import re
    from pathlib import Path

    import evalprog
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = {attr = "evalprog.__version__"}' in text
    assert re.fullmatch(r"\d+\.\d+\.\d+", evalprog.__version__)
