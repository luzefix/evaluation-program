"""Which program version produced a file: written into every exported CSV and PNG so a
figure in a paper can be traced back to the code (and settings) that made it."""

from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

from evalprog import __version__

# The GUI sets this to a function returning the settings of the visible tab
# (gui/workflow.current_values); scripts leave it None.
SETTINGS_PROVIDER = None


@lru_cache(maxsize=1)
def commit() -> str:
    """Short git commit of the running code; in the stand-alone app the commit baked in at
    build time (evalprog/_build.txt); '' if unknown."""
    here = Path(__file__).resolve().parent
    baked = here / "_build.txt"
    if baked.exists():
        return baked.read_text(encoding="utf-8").strip()
    try:
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        sha = out.stdout.strip() if out.returncode == 0 else ""
        if sha:
            dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=3,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
            return sha + ("+modified" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def program() -> str:
    c = commit()
    return f"Evaluation Program {__version__}" + (f" ({c})" if c else "")


def settings() -> dict:
    if SETTINGS_PROVIDER is None:
        return {}
    try:
        return dict(SETTINGS_PROVIDER() or {})
    except Exception:
        return {}


def settings_text() -> str:
    """Settings of the visible tab as 'key=value; ...' ('' outside the GUI)."""
    return "; ".join(f"{k}={v}" for k, v in settings().items())


def settings_json() -> str:
    s = settings()
    return json.dumps(s, ensure_ascii=False, separators=(",", ":")) if s else ""


def meta() -> dict:
    return {"Program": program(), "Settings": settings_text()}
