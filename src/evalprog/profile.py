"""Per-user profile: name, workspace (thin films / crystals / both) and the methods shown.

Stored as JSON in ``~/.evaluation_program/profile.json`` (``EVALPROG_PROFILE`` overrides the
path, used by the tests). Without a profile file every method is shown, as before. The
profile also remembers which methods existed when it was saved (``known``): a method that is
added by a later program version is shown if its scope fits the workspace.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import registry

WORKSPACES = {"films": "Thin films", "crystals": "Crystals", "both": "Both"}
FILM_ONLY_TECHNIQUES = ("XRR", "RSM", "AFM", "Ellipsometry")      # result columns of film-only methods
FILM_COLUMNS = ("thickness_nm", "substrate", "orientation")


def profile_path() -> Path:
    env = os.environ.get("EVALPROG_PROFILE")
    return Path(env) if env else Path.home() / ".evaluation_program" / "profile.json"


@dataclass
class Profile:
    name: str = ""
    workspace: str = "both"
    methods: list = field(default_factory=lambda: [m.key for m in registry.METHODS])
    known: list = field(default_factory=lambda: [m.key for m in registry.METHODS])

    @classmethod
    def for_workspace(cls, workspace: str, name: str = "") -> "Profile":
        return cls(name, workspace, registry.default_methods(workspace), [m.key for m in registry.METHODS])

    def visible(self) -> list[str]:
        """Keys of the methods to show (registry order); new methods follow the workspace."""
        new = set(registry.default_methods(self.workspace)) - set(self.known)
        keep = set(self.methods) | new
        return [m.key for m in registry.METHODS if m.key in keep]


_current: Profile | None = None
_loaded = False


def load() -> Profile | None:
    """The saved profile, None if there is none (yet)."""
    try:
        d = json.loads(profile_path().read_text(encoding="utf-8"))
        ws = d.get("workspace", "both")
        return Profile(str(d.get("name", "")), ws if ws in WORKSPACES else "both",
                       [k for k in d.get("methods", []) if k in registry.BY_KEY],
                       list(d.get("known", [])))
    except (OSError, ValueError, AttributeError):
        return None


def save(p: Profile):
    global _current, _loaded
    p.known = [m.key for m in registry.METHODS]
    f = profile_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"version": 1, "name": p.name, "workspace": p.workspace,
                             "methods": p.methods, "known": p.known}, indent=1), encoding="utf-8")
    _current, _loaded = p, True


def current() -> Profile:
    """The active profile (everything shown when none was saved)."""
    global _current, _loaded
    if not _loaded:
        _current, _loaded = load(), True
    return _current or Profile()


def exists() -> bool:
    return profile_path().exists()


def reset_cache():
    global _current, _loaded
    _current, _loaded = None, False


# ------------------------------------------------------------------ workspace presets
def db_columns(cols: list) -> list:
    """Default columns of the Database tab for the workspace: crystals drop the film columns
    (thickness, substrate, orientation, mismatch) and the results of film-only methods."""
    if current().workspace != "crystals":
        return cols
    from .db.overview import MISMATCH_COLUMN
    drop = set(FILM_COLUMNS) | {MISMATCH_COLUMN}
    return [c for c in cols if c not in drop and str(c).split(" ", 1)[0] not in FILM_ONLY_TECHNIQUES]


def resource_scope() -> int:
    """Index of the default 'Show' filter of the Resources tab (see resources_tab.SCOPES)."""
    return 5 if current().workspace == "crystals" else 0
