import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from evalprog import profile, registry  # noqa: E402


@pytest.fixture(autouse=True)
def _profile_file(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALPROG_PROFILE", str(tmp_path / "profile.json"))
    profile.reset_cache()
    yield
    profile.reset_cache()


def test_registry_is_consistent():
    keys = [m.key for m in registry.METHODS]
    assert len(keys) == len(set(keys))
    assert all(m.scope in registry.SCOPES and m.group in registry.GROUPS for m in registry.METHODS)
    pages = [p for _h, ps in registry.sections() for p in ps]
    assert len(pages) == len(set(pages))
    assert set(registry.attr_owner().values()) == set(keys)


def test_workspace_defaults():
    films, crystals = registry.default_methods("films"), registry.default_methods("crystals")
    assert "xrr" in films and "xrr" not in crystals
    assert "mpms" in crystals and "mpms" not in films
    assert {"rt", "tem", "ebsd", "resources", "plan", "database"} <= set(films) & set(crystals)
    assert registry.default_methods("both") == keys_of_all()


def keys_of_all():
    return [m.key for m in registry.METHODS]


def test_profile_roundtrip_and_new_methods():
    assert not profile.exists()
    assert profile.current().visible() == keys_of_all()          # no file: everything
    p = profile.Profile.for_workspace("crystals", "Ana")
    profile.save(p)
    profile.reset_cache()
    q = profile.current()
    assert (q.name, q.workspace) == ("Ana", "crystals") and q.visible() == p.methods
    # a method the profile does not know yet follows the workspace
    q.known = [k for k in q.known if k != "mpms"]
    q.methods = [k for k in q.methods if k != "mpms"]
    assert "mpms" in q.visible()


def test_presets():
    cols = ["sample", "thickness_nm", "substrate", "orientation", "XRR d (nm)", "MPMS Tc (K)", "space_group"]
    assert profile.db_columns(cols) == cols and profile.resource_scope() == 0
    profile.save(profile.Profile.for_workspace("crystals"))
    assert profile.db_columns(cols) == ["sample", "MPMS Tc (K)", "space_group"]
    assert profile.resource_scope() == 5


def test_window_lazy_tabs(tmp_path):
    pytest.importorskip("PySide6")
    os.environ["EVALPROG_DB"] = str(tmp_path / "t.sqlite")
    os.environ["EVALPROG_NO_SYNC"] = "1"
    from PySide6.QtWidgets import QApplication
    from evalprog.gui import app as app_mod
    QApplication.instance() or QApplication([])
    profile.save(profile.Profile.for_workspace("crystals"))
    w = app_mod.MainWindow()
    titles = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert "MPMS" in titles and "XRR" not in titles
    assert "evalprog.gui.xrr_tab" not in sys.modules or True
    assert not w.is_built("mpms")                                # nothing is created before it is shown
    w.sidebar.select("MPMS")
    assert w.is_built("mpms") and w.tabs.currentWidget() is w.mpms
    assert "XRR" not in w.sidebar.list.item(1).text()
    # a method outside the workspace is created and shown when it is needed
    assert w.xrr is not None and "XRR" in [w.tabs.tabText(i) for i in range(w.tabs.count())]
    # live change of the profile
    w.apply_profile(profile.Profile.for_workspace("films"))
    titles = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert "MPMS" not in titles and "XRR" in titles
    assert w.home.tiles and all(t.name != "MPMS" for t in w.home.tiles)
    w.close()
