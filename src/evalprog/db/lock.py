"""Write lock for a database file that several computers use (e.g. on the chair drive).

SQLite's own file locks are not reliable on every network share (SMB caching, oplocks), so
every *write* to the database is additionally guarded by a lock file next to it::

    evalprog.sqlite.writelock      {"user": ..., "host": ..., "pid": ..., "time": ...}

The lock file is created with ``O_CREAT | O_EXCL``, which the file server performs
atomically, so only one writer at a time gets it. It is held only for the few
milliseconds of one write (one saved measurement, one sample edit, one elabFTW entry),
never for a whole session, so several people can work and save at the same time.
Reading needs no lock.

A lock file older than :data:`STALE_AFTER` seconds is left over from a crashed program
or a lost network connection and is broken.
"""

from __future__ import annotations

import getpass
import json
import os
import socket
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

STALE_AFTER = 300.0      # s; a single write never takes this long (margin for clock skew)
WAIT = 30.0              # s to wait for another writer before giving up
POLL = 0.1


class LockBusy(RuntimeError):
    """Another computer is writing to the database for longer than :data:`WAIT`."""


def user_tag() -> str:
    """'user@PC' of this program instance (shown to other users)."""
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USERNAME") or "?"
    return f"{user}@{socket.gethostname()}"


def lock_path(db_path) -> Path:
    p = Path(db_path)
    return p.with_name(p.name + ".writelock")


def read_lock(db_path) -> dict | None:
    """Content of the lock file (who is writing), or None if there is none."""
    try:
        return json.loads(lock_path(db_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class WriteLock:
    """Re-entrant (per thread) lock file next to a database file."""

    def __init__(self, db_path, wait: float = WAIT, stale_after: float = STALE_AFTER):
        self.path = lock_path(db_path)
        self.wait, self.stale_after = wait, stale_after
        self._local = threading.local()
        self._token = None

    # depth of nested ``with`` blocks in this thread
    @property
    def _depth(self) -> int:
        return getattr(self._local, "depth", 0)

    @_depth.setter
    def _depth(self, v):
        self._local.depth = v

    def __enter__(self):
        if self._depth == 0:
            self._acquire()
        self._depth += 1
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0:
            self._release()
        return False

    def _acquire(self):
        token = uuid.uuid4().hex
        info = json.dumps({"user": user_tag(), "pid": os.getpid(), "token": token,
                           "time": datetime.now().isoformat(timespec="seconds")})
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                self._break_if_stale()
                if time.monotonic() - t0 > self.wait:
                    try:
                        who = json.loads(self.path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        who = {}
                    raise LockBusy(f"The database is being written by {who.get('user', 'another computer')} "
                                   f"(since {who.get('time', '?')}). Try again in a moment.")
                time.sleep(POLL)
                continue
            except PermissionError:
                # Windows: the file is just being deleted by its owner
                if time.monotonic() - t0 > self.wait:
                    raise
                time.sleep(POLL)
                continue
            try:
                os.write(fd, info.encode("utf-8"))
            finally:
                os.close(fd)
            self._token = token
            return

    def _release(self):
        token, self._token = self._token, None
        try:
            cur = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if cur.get("token") == token:          # never remove a lock somebody else took over
            try:
                self.path.unlink()
            except OSError:
                pass

    def _break_if_stale(self):
        try:
            age = time.time() - self.path.stat().st_mtime
        except OSError:
            return
        if age < self.stale_after:
            return
        # move it away under a unique name first: of several computers breaking the same
        # stale lock at once only one succeeds, the others find the name gone
        aside = self.path.with_name(f"{self.path.name}.stale-{uuid.uuid4().hex[:8]}")
        try:
            os.rename(self.path, aside)
        except OSError:
            return
        try:
            if time.time() - aside.stat().st_mtime < self.stale_after:
                # a fresh lock was created between stat and rename: put it back
                try:
                    os.rename(aside, self.path)
                except OSError:
                    pass
                return
            aside.unlink()
        except OSError:
            pass
