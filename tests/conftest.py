import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


# keep the tests away from the user's settings (saved column choices, paths, ...): settings go
# to an ini file in a temporary folder instead of the registry
import os  # noqa: E402
import tempfile  # noqa: E402

os.environ["EVALPROG_SETTINGS_DIR"] = tempfile.mkdtemp(prefix="evalprog-settings-")
os.environ["EVALPROG_PROFILE"] = os.path.join(os.environ["EVALPROG_SETTINGS_DIR"], "profile.json")   # none = all methods
os.environ["EVALPROG_AUTO_NEW_SAMPLE"] = "1"   # tests save to new samples without the 'Which sample?' pop-up
os.environ["EVALPROG_NO_PERFLOG"] = "1"          # not into the perf.log of the user

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_popup(monkeypatch):
    """A timer of a tab from an earlier test must not open 'Which sample?' and wait for a click."""
    if "evalprog.gui.db_widgets" in sys.modules:
        monkeypatch.setattr(sys.modules["evalprog.gui.db_widgets"].SaveToDB, "_ask_now", lambda self: None)
