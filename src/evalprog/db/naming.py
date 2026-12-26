"""Guess the sample name from a measurement file name.

Convention for thin films: element initials in capitals followed by the sample
number, e.g. ``CIO9`` (CaIrO3 no. 9), optionally with a letter suffix for pieces
(``CIO9b``). Known sample names from the database are preferred, so names that
do not follow the convention (bulk crystals, lamellae) are found once they exist.
"""

from __future__ import annotations

import re
from pathlib import Path

# tokens that look like sample names but are measurement types / instruments
STOPWORDS = {"XRD", "XRC", "RSM", "AFM", "RT", "RH", "MPMS", "NOISE", "PPMS", "ETO", "VSM", "TEM", "SEM", "EDX", "FIB",
             "XRR", "HR", "OMEGA", "PHI", "SCAN", "MAP", "SPM", "LVM", "RUN", "T", "H", "K",
             "MR", "AMR", "HALL", "RXX", "RXY", "RHO", "ZFC", "FC",
             "DEV", "MF", "MFLI", "HF", "UHF", "STEM", "HAADF", "EDS", "EELS"}   # DEV30985: lock-in serial

PATTERN = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,10})(\d{1,4})([a-z]?)(?![0-9A-Za-z])")


def _tokens(stem: str):
    for m in PATTERN.finditer(stem):
        letters, num, suf = m.groups()
        if letters in STOPWORDS:
            continue
        yield m.start(), letters + num + suf


def _plain(text) -> str:
    """For comparing names: 'HoAgGe_Lamella13' and 'HoAgGe Lamella 13' are the same."""
    t = re.sub(r"[\s_\-.]+", " ", str(text).lower())
    return re.sub(r"(?<=[a-z])(?=\d)", " ", t)


def guess_sample(path: str | Path, known: list[str] | None = None) -> str:
    """Best guess of the sample name for ``path`` ('' if nothing fits)."""
    p = Path(str(path))
    candidates = [p.stem] + [part for part in reversed(p.parent.parts[-3:])]
    if known:
        series = {m.group(1) for n in known if (m := PATTERN.match(str(n)))}
        for text in candidates:
            low = _plain(text)
            best = ""
            for name in known:
                n = _plain(name)
                if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![0-9])", low) and len(n) > len(best):
                    best = name
            if best:
                return best
            # a sample of a known series that is not in the database yet (CIO44 in the folder of
            # CIO9): not the sample of the folder
            for _pos, tok in _tokens(text):
                if PATTERN.match(tok).group(1) in series:
                    return tok
    for text in candidates:
        toks = list(_tokens(text))
        if toks:
            return toks[0][1]
    return ""


# ------------------------------------------------------------------ several samples in one file
_CHANNEL = re.compile(r"(?<![A-Za-z])ch[_ ]?(\d)(?!\d)", re.I)
_LOOSE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,10})(\d{1,4})([a-z]?)(?![0-9A-Za-z])")


def _sample_in(text: str, known) -> str:
    """Sample name in a piece of a file name, also written in lower case ('cio38' -> 'CIO38')."""
    name = guess_sample(text, known)
    if name:
        return name
    for m in _LOOSE.finditer(text):
        if m.group(1).upper() not in STOPWORDS:
            return m.group(1).upper() + m.group(2) + m.group(3)
    return ""


def channel_samples(path: str | Path, known: list[str] | None = None) -> list[tuple[int, str]]:
    """[(channel number, sample)] named in a file name such as 'R_T_Ch1_cio38_Ch2_LSCO56_300_2K.dat'
    -> [(1, 'CIO38'), (2, 'LSCO56')]. Also the order 'SROSTO24_Ch1_SIO3_Ch3'. [] without channels."""
    stem = Path(str(path)).stem.replace("\\", "/").rsplit("/", 1)[-1]
    hits = list(_CHANNEL.finditer(stem))
    if not hits:
        return []
    ends = [m.start() for m in hits[1:]] + [len(stem)]
    after = [_sample_in(stem[m.end():e], known) for m, e in zip(hits, ends)]
    starts = [0] + [m.end() for m in hits[:-1]]
    before = [_sample_in(stem[a:m.start()], known) for a, m in zip(starts, hits)]
    names = before if all(before) and not after[-1] else after
    return [(int(m.group(1)), n) for m, n in zip(hits, names) if n]


def channel_number(label: str) -> int | None:
    """Channel of a measured column: 'Bridge 3 Resistance (Ohms)' -> 3, 'Resistance Ch2 (Ohms)' -> 2."""
    m = re.search(r"(?<![A-Za-z])(?:bridge|ch)[_ ]?(\d)(?!\d)", str(label), re.I)
    return int(m.group(1)) if m else None


def assign_channels(named: list[tuple[int, str]], measured) -> dict[int, str]:
    """{measured channel: sample}. A channel with the same number as in the file name gets that
    sample. The second sample of a pair is often called 'Ch2' although it was measured on bridge 3
    (or the other way round): it gets the channel that is left. Channels that stay unclear are
    missing in the result."""
    measured = sorted(set(measured))
    out, rest = {}, []
    for ch, name in named:
        if ch in measured and ch not in out:
            out[ch] = name
        else:
            rest.append((ch, name))
    free = [c for c in measured if c not in out]
    second = [(ch, n) for ch, n in rest if ch != 1 or any(c == 1 and m != n for c, m in out.items())]
    if len(second) == 1 and len(free) == 1 and free[0] != 1:
        out[free[0]] = second[0][1]
    return out
