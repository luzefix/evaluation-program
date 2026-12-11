"""Performance log: finds out *where* the window freezes.

A timer in the GUI thread ticks every 50 ms. A watcher thread notices when the ticks stop
(the GUI thread is busy) and samples the GUI thread's Python stack every 20 ms until it
continues. Every freeze longer than ``THRESHOLD_S`` is written to
``~/.evaluation_program/perf.log``: duration, open tab, and the code lines in which the
samples were taken (most frequent first) – a small sampling profiler that only looks at
freezes. Background jobs (``perf_log``) are logged with their run time as well.

Switch off with the environment variable ``EVALPROG_NO_PERFLOG=1``.
"""

from __future__ import annotations

import collections
import datetime
import os
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

PERF_LOG = Path.home() / ".evaluation_program" / "perf.log"
THRESHOLD_S = 0.25       # freezes shorter than this are not logged
TICK_MS = 50
SAMPLE_S = 0.02
MAX_SIZE = 3_000_000

_lock = threading.Lock()
_fh = None


def _open():
    global _fh
    if _fh is None:
        try:
            PERF_LOG.parent.mkdir(parents=True, exist_ok=True)
            if PERF_LOG.exists() and PERF_LOG.stat().st_size > MAX_SIZE:
                PERF_LOG.replace(PERF_LOG.with_suffix(".log.old"))
            _fh = open(PERF_LOG, "a", encoding="utf-8", buffering=1)
        except OSError:
            _fh = False
    return _fh or None


def perf_log(msg: str):
    """One line with time stamp (any thread)."""
    if os.environ.get("EVALPROG_NO_PERFLOG"):
        return
    with _lock:
        fh = _open()
        if fh:
            fh.write(f"{datetime.datetime.now():%H:%M:%S.%f}"[:-3] + f"  {msg}\n")


def _frame_lines(frame, limit=40):
    """Stack of a frame, innermost first, as 'file:line function'."""
    out = []
    while frame is not None and len(out) < limit:
        co = frame.f_code
        fn = co.co_filename.replace("\\", "/")
        i = fn.rfind("/evalprog/")
        short = fn[i + 1:] if i >= 0 else "/".join(fn.split("/")[-2:])
        out.append(f"{short}:{frame.f_lineno} {co.co_name}")
        frame = frame.f_back
    return out


class StallWatch(QObject):
    def __init__(self, window, threshold_s=THRESHOLD_S):
        super().__init__(window)
        self.window = window
        self.threshold = threshold_s
        self.gui_ident = threading.get_ident()
        self.last = time.perf_counter()
        self.context = ""
        self.samples = []                     # stacks taken during the current freeze
        self._slock = threading.Lock()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(TICK_MS)
        self._stop = False
        threading.Thread(target=self._watch, name="stallwatch", daemon=True).start()
        perf_log(f"===== start {datetime.datetime.now():%Y-%m-%d} (freezes > {threshold_s:g} s are logged) =====")

    def stop(self):
        self._stop = True
        self._timer.stop()

    def _context(self):
        try:
            tabs = self.window.tabs
            name = tabs.tabText(tabs.currentIndex())
            w = tabs.currentWidget()
            sub = getattr(w, "tabs", None)
            if sub is not None and hasattr(sub, "tabText"):
                name += " / " + sub.tabText(sub.currentIndex())
            return name.replace("&&", "&")
        except Exception:
            return ""

    # GUI thread
    def _tick(self):
        now = time.perf_counter()
        gap = now - self.last
        self.last = now
        with self._slock:
            samples, self.samples = self.samples, []
        if gap - TICK_MS / 1000 > self.threshold:
            self._report(gap, samples)
        self.context = self._context()

    def _report(self, gap, samples):
        lines = [f"FREEZE {gap:.2f} s   tab: {self.context or '?'}   ({len(samples)} stack samples)"]
        if samples:
            own = collections.Counter()
            inner = collections.Counter()
            for st in samples:
                inner[st[0]] += 1
                mine = next((f for f in st if f.startswith("evalprog/")), None)
                if mine:
                    own[mine] += 1
            n = len(samples)
            lines.append("  program code (share of the freeze):")
            lines += [f"    {100 * c / n:5.0f} %  {f}" for f, c in own.most_common(6)]
            lines.append("  innermost function (incl. numpy / matplotlib):")
            lines += [f"    {100 * c / n:5.0f} %  {f}" for f, c in inner.most_common(6)]
            top = collections.Counter(tuple(s) for s in samples).most_common(1)[0][0]
            lines.append("  most frequent stack (innermost first):")
            lines += [f"      {f}" for f in top[:25]]
        else:
            lines.append("  (no samples: the time was spent in C code that holds the Python lock)")
        perf_log("\n".join(lines))

    # watcher thread
    def _watch(self):
        while not self._stop:
            time.sleep(SAMPLE_S)
            if time.perf_counter() - self.last > TICK_MS / 1000 + 0.1:
                frame = sys._current_frames().get(self.gui_ident)
                if frame is not None:
                    st = _frame_lines(frame)
                    with self._slock:
                        if len(self.samples) < 5000:
                            self.samples.append(st)
                del frame


def install(window):
    if os.environ.get("EVALPROG_NO_PERFLOG"):
        return None
    return StallWatch(window)
