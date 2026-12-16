import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


# keep the tests away from the user's settings (saved column choices, paths, ...): settings go
# to an ini file in a temporary folder instead of the registry
import os  # noqa: E402
import tempfile  # noqa: E402

os.environ["EVALPROG_SETTINGS_DIR"] = tempfile.mkdtemp(prefix="evalprog-settings-")
os.environ["EVALPROG_PROFILE"] = os.path.join(os.environ["EVALPROG_SETTINGS_DIR"], "profile.json")   # none = all methods
