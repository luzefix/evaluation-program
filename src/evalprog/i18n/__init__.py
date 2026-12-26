"""German and English user interface.

Most of the program is written in English, a few pages (crystal growth) in German. At start the
Qt and matplotlib methods that put text on the screen are wrapped and look the text up in the
catalogue of the chosen language: de.py (English -> German) or en.py (German -> English), "{}"
stands for a value. The matching getters (text(), currentText(), tabText() ...) still return
the original of the source code, so program logic, settings, the database and the lab book do
not depend on the language.

A new label needs no change in the tab code: add one line to de.py. A text without an entry
is shown as written in the code.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

LANGUAGES = {"en": "English", "de": "Deutsch"}

_active = "en"
_MAP: dict[str, str] = {}      # source text -> shown text
_PATTERNS: list = []          # (longest literal chunk, regex, German template)

SRC, SHOWN = 32 + 9100, 32 + 9101      # item data roles (Qt.UserRole + ...)


def language() -> str:
    return _active


def saved_language() -> str:
    from ..gui.widgets import settings

    lang = os.environ.get("EVALPROG_LANG") or str(settings().value("language", "en"))
    return lang if lang in LANGUAGES else "en"


def set_saved_language(lang: str):
    from ..gui.widgets import settings

    settings().setValue("language", lang)


# ------------------------------------------------------------------ lookup

def _compile():
    _PATTERNS.clear()
    for en, de in _MAP.items():
        if "{}" not in en:
            continue
        parts = en.split("{}")
        if len(re.findall(r"[^\W\d_]", "".join(parts))) < 3:     # too unspecific: would match anything
            continue
        rx = "(.*?)".join(re.escape(p) for p in parts)
        _PATTERNS.append((max(parts, key=len), re.compile(rx, re.S), de))
    _PATTERNS.sort(key=lambda p: -len(p[1].pattern))


def _exact(s: str) -> str | None:
    hit = _MAP.get(s)
    if hit is not None:
        return hit
    core = s.strip()
    hit = _MAP.get(core) if core != s else None
    if hit is None:
        return None
    a = len(s) - len(s.lstrip())
    return s[:a] + hit + s[a + len(core):]


@lru_cache(maxsize=8192)
def _lookup(s: str) -> str:
    hit = _exact(s)
    if hit is not None:
        return hit
    for chunk, rx, de in _PATTERNS:
        if chunk not in s:
            continue
        m = rx.fullmatch(s)
        if m:
            values = [(_exact(g) or g) if " " in g else g for g in m.groups()]
            pieces = de.split("{}")
            out = pieces[0]
            for k, piece in enumerate(pieces[1:]):
                out += (values[k] if k < len(values) else "") + piece
            return out
    return s


def tr(s):
    """The shown text for a source text; anything unknown (and anything that is no str) unchanged."""
    if not _MAP or not isinstance(s, str) or not s:
        return s
    out = _lookup(s)
    return out


def _tr_exact(s):
    """For list / table entries, which may hold data: whole known texts only."""
    if not _MAP or not isinstance(s, str) or not s:
        return s
    out = _exact(s)
    if out is None or out == s:
        return s
    return out


def install(lang: str):
    """Switch the running process to `lang`; call once, before any widget is built."""
    global _active
    if _MAP or lang not in LANGUAGES:
        return
    from . import _qt

    if lang == "de":
        from .de import DE as catalogue
    else:
        from .en import EN as catalogue
    _MAP.update(catalogue)
    _compile()
    _active = lang
    _qt.patch()
