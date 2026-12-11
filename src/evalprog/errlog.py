"""Error log: problems that do not stop the program (a failed side calculation, an
attribute that could not be read) are written to ~/.evaluation_program/evalprog.log
instead of being silently ignored. ``install()`` is called once at program start;
without it (scripts, tests) the messages go to Python's normal logging."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FILE = Path.home() / ".evaluation_program" / "evalprog.log"
log = logging.getLogger("evalprog")


def install(path: Path = LOG_FILE) -> Path | None:
    if any(isinstance(h, RotatingFileHandler) for h in log.handlers):
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=1, encoding="utf-8")
    except OSError:
        return None
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    return path
