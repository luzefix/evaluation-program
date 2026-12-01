"""Noise spectra of lock-in time series (streaming, constant memory).

Input
-----
* HDF5 files of the Python lock-in program with ``kind = noise_spectrum``: one group
  per demodulator (``DEV30985_d0`` …) with datasets ``t`` (s, device clock), ``x``, ``y``
  (V for voltage inputs, A for the current input); root attributes ``label``,
  ``reference`` (1 = reference measurement), ``conditions`` (T_K, H_T, f_Hz, I_A),
  ``settings`` (per demodulator: rate, time constant, filter order, harmonic),
  ``sample``.
* CSV time series (first line = column names, a time column ``t``/``time`` and
  signal columns, e.g. ``<name>_x``/``<name>_y``). Read with pandas in chunks.

Nothing is loaded completely: the signal is read in blocks (default 2^20 samples),
segments are Fourier transformed as they become complete, and only the running sums
of the periodograms are kept. Memory is a few tens of MB independent of file size.

Method
------
Welch PSD: segments of ``segment_s`` seconds, Hann window, 50 % overlap, mean (or
linear trend) removed per segment, one-sided PSD in V²/Hz (A²/Hz for currents)::

    S(f) = 2 |FFT(w·v)|² / (fs Σw²)

Uncertainty: each periodogram value is χ²-distributed with 2 degrees of freedom, the
average of K segments has a relative error 1/√K_eff with K_eff = K / (1 + 2ρ²)
(ρ = overlap correlation of the window, 0.167 for Hann/50 %).

Time stamps are checked block by block: a step > 1.5 × the nominal dt is a gap; the
segment in progress is discarded and the analysis restarts after the gap (no
interpolation across gaps). Small jitter is reported.

The lock-in output X(t) is the sample signal demodulated at the reference frequency
f_ref, so the PSD at frequency f is the sample noise at f_ref ± f, filtered by the
demodulator low-pass: |H(f)|² = [1 + (2π f τ)²]^(−n) (time constant τ, order n). Above
the −3 dB bandwidth f_3dB = √(2^(1/n) − 1) / (2πτ) the spectrum shows the filter, not
the sample; the optional correction divides by |H|² where the attenuation is < 20 dB.
Resistance fluctuations give S_X / X² = S_R / R² (normalised spectrum).
Mains interference appears at |f_ref − n·50 Hz| (and n·50 Hz).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, optimize, signal, stats

SIGNALS = {"x": "X", "y": "Y", "r": "R = √(X² + Y²)", "theta": "θ (rad)"}
BLOCK = 1 << 20


class Cancelled(Exception):
    pass


# =============================================================== files


@dataclass
class NoiseChannel:
    name: str
    n: int                      # number of samples (estimate for CSV)
    fs: float                   # sampling rate (Hz)
    settings: dict = field(default_factory=dict)  # timeconstant, order, harmonic, …
    cols: tuple = ()            # CSV: (time column, x column, y column or None)

    @property
    def duration(self) -> float:
        return self.n / self.fs if self.fs else np.nan

    @property
    def bandwidth(self) -> float:
        """−3 dB bandwidth of the demodulator filter (Hz), NaN if unknown."""
        tc, n = self.settings.get("timeconstant"), self.settings.get("order")
        if not tc or not n:
            return np.nan
        return float(np.sqrt(2 ** (1 / n) - 1) / (2 * np.pi * tc))


@dataclass
class NoiseFile:
    path: Path
    kind: str                   # 'h5' or 'csv'
    channels: dict
    label: str = ""
    reference: bool | None = None
    conditions: dict = field(default_factory=dict)
    sample: dict = field(default_factory=dict)
    size_bytes: int = 0
    n_estimated: bool = False

    def describe(self) -> str:
        c = self.conditions
        parts = [self.label or self.path.stem]
        if "H_T" in c:
            parts.append(f"B = {c['H_T']:.4g} T")
        if "T_K" in c:
            parts.append(f"T = {c['T_K']:.3g} K")
        if "I_A" in c:
            parts.append(f"I = {c['I_A'] * 1e6:.3g} µA")
        if self.reference:
            parts.append("reference")
        return ", ".join(parts)


def _json(v):
    if isinstance(v, bytes):
        v = v.decode()
    try:
        return json.loads(v)
    except Exception:
        return {}


def open_noise(path) -> NoiseFile:
    """Read only the structure / metadata of a noise file."""
    path = Path(path)
    size = path.stat().st_size
    if path.suffix.lower() in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            settings = _json(f.attrs.get("settings", "{}"))
            chans = {}
            for g in f:
                if not isinstance(f[g], h5py.Group) or "x" not in f[g]:
                    continue
                n = int(min(f[g][k].shape[0] for k in ("t", "x", "y") if k in f[g]))
                fs = np.nan
                if "t" in f[g] and n > 2:
                    t = f[g]["t"][: min(n, 2049)]
                    dt = np.median(np.diff(t))
                    fs = 1.0 / dt if dt > 0 else np.nan
                st = {}
                dev, _, d = g.partition("_d")
                try:
                    st = dict(settings.get(dev, [])[int(d)])
                except (ValueError, IndexError, TypeError):
                    pass
                if not np.isfinite(fs) and st.get("rate"):
                    fs = float(st["rate"])
                chans[g] = NoiseChannel(g, n, float(fs), st)
            label = f.attrs.get("label", "")
            label = label.decode() if isinstance(label, bytes) else str(label)
            ref = f.attrs.get("reference")
            return NoiseFile(path, "h5", chans, label,
                             None if ref is None else bool(int(ref)),
                             _json(f.attrs.get("conditions", "{}")), _json(f.attrs.get("sample", "{}")), size)
    # CSV: column names + the first rows only
    head = pd.read_csv(path, nrows=2000)
    cols = [str(c).strip() for c in head.columns]
    head.columns = cols
    tcol = next((c for c in cols if c.lower() in ("t", "time", "t_s", "time_s", "timestamp")), None)
    if tcol is None:
        tcol = next((c for c in cols if c.lower().startswith("t")), cols[0])
    fs = np.nan
    if len(head) > 2:
        dt = np.median(np.diff(head[tcol].to_numpy(float)))
        fs = 1.0 / dt if dt > 0 else np.nan
    with open(path, "rb") as fh:
        first = fh.read(1 << 20)
    nl = max(1, first.count(b"\n") - 1)
    bytes_per_row = (len(first) - first.find(b"\n") - 1) / nl
    n_est = int(max(0, size / bytes_per_row - 1))
    chans = {}
    used = {tcol}
    for c in cols:
        if c in used:
            continue
        if c.endswith("_x"):
            base = c[:-2]
            y = base + "_y" if base + "_y" in cols else None
            chans[base] = NoiseChannel(base, n_est, float(fs), {}, (tcol, c, y))
            used.update({c, y})
    for c in cols:
        if c not in used and pd.api.types.is_numeric_dtype(head[c]):
            chans[c] = NoiseChannel(c, n_est, float(fs), {}, (tcol, c, None))
    return NoiseFile(path, "csv", chans, path.stem, None, {}, {}, size, n_estimated=True)


def _signal(x, y, which):
    if which == "x":
        return x
    if which == "y":
        return y
    if y is None:
        raise ValueError("signal needs both X and Y")
    if which == "r":
        return np.hypot(x, y)
    if which == "theta":
        return np.arctan2(y, x)
    raise ValueError(which)


def iter_blocks(nf: NoiseFile, channel: str, which="x", block=BLOCK, start=0, stop=None):
    """Yield (t, v, bytes_read) blocks of the selected signal."""
    ch = nf.channels[channel]
    if nf.kind == "h5":
        import h5py
        with h5py.File(nf.path, "r") as f:
            g = f[channel]
            n = ch.n if stop is None else min(ch.n, stop)
            for i in range(start, n, block):
                j = min(n, i + block)
                t = g["t"][i:j]
                x = g["x"][i:j]
                y = g["y"][i:j] if (which != "x" and "y" in g) else None
                yield t, _signal(x, y, which), (j - i) * 8 * (2 if y is None else 3)
        return
    tcol, xcol, ycol = ch.cols
    use = [tcol, xcol] + ([ycol] if ycol and which != "x" else [])
    done = 0
    rdr = pd.read_csv(nf.path, usecols=use, chunksize=block, dtype=np.float64,
                      skiprows=range(1, start + 1) if start else None)
    for chunk in rdr:
        if stop is not None and done >= stop - start:
            break
        if stop is not None:
            chunk = chunk.iloc[: stop - start - done]
        done += len(chunk)
        x = chunk[xcol].to_numpy()
        y = chunk[ycol].to_numpy() if ycol in chunk else None
        yield chunk[tcol].to_numpy(), _signal(x, y, which), int(chunk.memory_usage(index=False).sum())


# =============================================================== Welch accumulator


def overlap_correlation(win: np.ndarray, step: int) -> float:
    """Correlation ρ of the periodograms of neighbouring segments (Welch 1967)."""
    n = len(win)
    s = 0.0
    k = 1
    while k * step < n:
        s += (np.sum(win[: n - k * step] * win[k * step:]) / np.sum(win ** 2)) ** 2
        k += 1
    return float(np.sqrt(s)) if s else 0.0


@dataclass
class Spectrum:
    path: Path
    label: str
    channel: str
    signal: str
    fs: float
    nperseg: int
    f: np.ndarray
    psd: np.ndarray             # V²/Hz
    psd_std: np.ndarray         # standard deviation of the single periodograms
    n_seg: int
    k_eff: float
    mean: float                 # mean of the signal (all used samples)
    std: float
    n_samples: int
    duration_s: float
    gaps: int
    gap_time_s: float
    jitter: float               # max |dt/dt0 − 1| without gaps
    drift_t: np.ndarray
    drift_mean: np.ndarray
    drift_std: np.ndarray
    spec_t: np.ndarray          # start time of each segment (s)
    spec_f: np.ndarray          # log-spaced frequency bins of the spectrogram
    spec: np.ndarray            # (segments, bins) PSD
    settings: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)
    reference: bool | None = None
    seconds: float = 0.0
    mb_read: float = 0.0
    truncated: bool = False

    @property
    def psd_err(self) -> np.ndarray:
        return self.psd / np.sqrt(max(self.k_eff, 1e-12))

    @property
    def df(self) -> float:
        return self.fs / self.nperseg

    @property
    def bandwidth(self) -> float:
        tc, n = self.settings.get("timeconstant"), self.settings.get("order")
        if not tc or not n:
            return np.nan
        return float(np.sqrt(2 ** (1 / n) - 1) / (2 * np.pi * tc))

    def filter_gain(self, f=None) -> np.ndarray:
        f = self.f if f is None else np.asarray(f, float)
        tc, n = self.settings.get("timeconstant"), self.settings.get("order")
        if not tc or not n:
            return np.ones_like(f)
        return (1 + (2 * np.pi * f * tc) ** 2) ** (-float(n))


class _Welch:
    def __init__(self, fs, nperseg, overlap=0.5, detrend="constant", spec_bins=120, batch=None):
        self.fs, self.n = fs, int(nperseg)
        self.step = max(1, int(round(self.n * (1 - overlap))))
        self.win = signal.windows.hann(self.n, sym=False)
        self.scale = 2.0 / (fs * np.sum(self.win ** 2))
        self.detrend = detrend
        self.f = np.fft.rfftfreq(self.n, 1 / fs)
        self.sum = np.zeros(self.f.size)
        self.sum2 = np.zeros(self.f.size)
        self.count = 0
        self.buf = np.empty(0)
        self.buf_t0 = 0.0
        self.batch = batch or max(1, (1 << 21) // self.n)
        fpos = self.f[1:]
        if fpos.size > 2:
            edges = np.unique(np.geomspace(fpos[0], fpos[-1], spec_bins + 1))
        else:
            edges = np.array([0.0, fs / 2])
        self.spec_edges = edges
        self.spec_idx = np.clip(np.searchsorted(edges, self.f, side="right") - 1, -1, len(edges) - 2)
        self.spec_idx[0] = -1
        self.spec_cnt = np.bincount(self.spec_idx[self.spec_idx >= 0], minlength=len(edges) - 1)
        self.spec_rows = []
        self.spec_t = []

    def reset(self, t0):
        self.buf = np.empty(0)
        self.buf_t0 = t0

    def push(self, v, t0):
        if self.buf.size == 0:
            self.buf_t0 = t0
        self.buf = np.concatenate([self.buf, v]) if self.buf.size else np.asarray(v, float)
        nseg = (self.buf.size - self.n) // self.step + 1 if self.buf.size >= self.n else 0
        if nseg <= 0:
            return
        view = np.lib.stride_tricks.sliding_window_view(self.buf, self.n)[:: self.step][:nseg]
        for a in range(0, nseg, self.batch):
            seg = np.array(view[a:a + self.batch], dtype=float)
            if self.detrend == "linear":
                seg = signal.detrend(seg, axis=1, type="linear")
            else:
                seg -= seg.mean(axis=1, keepdims=True)
            P = np.abs(np.fft.rfft(seg * self.win, axis=1)) ** 2 * self.scale
            P[:, 0] /= 2
            if self.n % 2 == 0:
                P[:, -1] /= 2
            self.sum += P.sum(axis=0)
            self.sum2 += (P ** 2).sum(axis=0)
            self.count += P.shape[0]
            ok = self.spec_idx >= 0
            for row in P:
                s = np.bincount(self.spec_idx[ok], weights=row[ok], minlength=len(self.spec_cnt))
                row_b = np.where(self.spec_cnt > 0, s / np.maximum(self.spec_cnt, 1), np.nan)
                self.spec_rows.append(row_b.astype(np.float32))
            self.spec_t.extend(self.buf_t0 + (a + np.arange(P.shape[0])) * self.step / self.fs)
        used = nseg * self.step
        self.buf = self.buf[used:].copy()
        self.buf_t0 += used / self.fs


class _Drift:
    """Mean and standard deviation of the signal per interval of n samples."""

    def __init__(self, n):
        self.n = max(1, int(n))
        self.buf = np.empty(0)
        self.t, self.m, self.s = [], [], []
        self.t0 = None

    def push(self, t, v):
        if self.buf.size == 0:
            self.t0 = t[0]
        self.buf = np.concatenate([self.buf, v]) if self.buf.size else np.asarray(v, float)
        k = self.buf.size // self.n
        if k:
            a = self.buf[: k * self.n].reshape(k, self.n)
            self.m.extend(a.mean(axis=1))
            self.s.extend(a.std(axis=1))
            dt = (t[-1] - t[0]) / max(len(t) - 1, 1) if len(t) > 1 else 0.0
            self.t.extend(self.t0 + (np.arange(k) + 0.5) * self.n * dt)
            self.t0 = self.t0 + k * self.n * dt
            self.buf = self.buf[k * self.n:].copy()


def analyse(path, channel, which="x", segment_s=60.0, overlap=0.5, detrend="constant",
            max_samples=None, start_s=0.0, spec_bins=120, drift_s=None, block=BLOCK,
            progress=None, cancel=None, nf: NoiseFile | None = None) -> Spectrum:
    """Welch PSD of one channel, read in blocks. ``progress(fraction, text)`` and
    ``cancel() -> bool`` are optional callbacks (for the GUI)."""
    t_start = time.perf_counter()
    nf = nf or open_noise(path)
    if channel not in nf.channels:
        raise KeyError(f"channel {channel!r} not in {nf.path.name}: {list(nf.channels)}")
    ch = nf.channels[channel]
    fs = ch.fs
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate unknown (time column?)")
    dt0 = 1.0 / fs
    nper = int(2 ** np.round(np.log2(max(16, segment_s * fs))))
    start = int(round(start_s * fs))
    stop = None if not max_samples else start + int(max_samples)
    n_total = ch.n if stop is None else min(ch.n, stop)
    if n_total - start < nper:
        nper = int(2 ** np.floor(np.log2(max(16, n_total - start))))
    W = _Welch(fs, nper, overlap, detrend, spec_bins)
    drift_s = drift_s or max(1.0, (n_total - start) / fs / 2000)
    D = _Drift(drift_s * fs)
    gaps, gap_time, jitter, n_used, s1, s2 = 0, 0.0, 0.0, 0, 0.0, 0.0
    last_t, mb, nread = None, 0.0, 0
    for t, v, nbytes in iter_blocks(nf, channel, which, block, start, stop):
        if cancel is not None and cancel():
            raise Cancelled()
        mb += nbytes / 1e6
        valid = np.isfinite(v) & np.isfinite(t)
        if last_t is None:
            d = np.concatenate([[dt0], np.diff(t)])
        else:
            d = np.diff(np.concatenate([[last_t], t]))
        rel = d / dt0
        gap = (rel > 1.5) | (rel <= 0) | ~np.isfinite(rel)
        if last_t is None:
            gap[0] = False
        okj = ~gap & np.isfinite(rel)
        if okj.any():
            jitter = max(jitter, float(np.max(np.abs(rel[okj] - 1))))
        # a new continuous piece starts after a time gap or after invalid samples
        brk = gap | np.concatenate([[False], ~valid[:-1]])
        starts = np.flatnonzero(brk & valid)
        bounds = [0] + starts.tolist() + [len(v)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a in starts:
                if gap[a]:
                    gaps += 1
                    gap_time += max(0.0, float(d[a]) - dt0) if np.isfinite(d[a]) else 0.0
                W.reset(t[a])
                D.buf = np.empty(0)
            m = valid[a:b]
            if not m.any():
                continue
            seg = v[a:b][m]
            W.push(seg, t[a])
            D.push(t[a:b][m], seg)
            n_used += seg.size
            s1 += float(seg.sum())
            s2 += float((seg ** 2).sum())
        nread += len(t)
        last_t = t[-1]
        if progress is not None:
            progress(min(1.0, nread / max(n_total - start, 1)) if nf.kind == "h5" else
                     min(0.99, mb * 1e6 / max(nf.size_bytes, 1)),
                     f"{n_used / 1e6:.1f} M samples, {W.count} segments")
    if W.count == 0:
        raise ValueError("No complete segment – shorter segment length or longer data needed.")
    K = W.count
    psd = W.sum / K
    var = np.maximum(W.sum2 / K - psd ** 2, 0)
    rho = overlap_correlation(W.win, W.step)
    k_eff = K / (1 + 2 * rho ** 2)
    mean = s1 / max(n_used, 1)
    std = float(np.sqrt(max(s2 / max(n_used, 1) - mean ** 2, 0)))
    edges = W.spec_edges
    spec_f = np.sqrt(edges[:-1] * edges[1:]) if edges[0] > 0 else 0.5 * (edges[:-1] + edges[1:])
    return Spectrum(
        path=nf.path, label=nf.label or nf.path.stem, channel=channel, signal=which, fs=fs, nperseg=nper,
        f=W.f, psd=psd, psd_std=np.sqrt(var), n_seg=K, k_eff=float(k_eff), mean=float(mean), std=std,
        n_samples=n_used, duration_s=n_used / fs, gaps=gaps, gap_time_s=gap_time, jitter=jitter,
        drift_t=np.asarray(D.t), drift_mean=np.asarray(D.m), drift_std=np.asarray(D.s),
        spec_t=np.asarray(W.spec_t), spec_f=spec_f,
        spec=np.array(W.spec_rows, dtype=np.float32) if W.spec_rows else np.zeros((0, len(spec_f))),
        settings=dict(ch.settings), conditions=dict(nf.conditions), reference=nf.reference,
        seconds=time.perf_counter() - t_start, mb_read=mb,
        truncated=stop is not None and stop < ch.n)


# =============================================================== analysis


def view(sp: Spectrum, normalise=False, correct_filter=False, max_atten_db=20.0):
    """(f, S, σ_S) without DC, optionally S/⟨v⟩² and divided by the demodulator filter
    gain (only where its attenuation is < max_atten_db; NaN elsewhere)."""
    f, S, e = sp.f[1:], sp.psd[1:].copy(), sp.psd_err[1:].copy()
    if correct_filter:
        g = sp.filter_gain(f)
        lim = 10 ** (-max_atten_db / 10)
        S = np.where(g >= lim, S / g, np.nan)
        e = np.where(g >= lim, e / g, np.nan)
    if normalise and sp.mean:
        S, e = S / sp.mean ** 2, e / sp.mean ** 2
    return f, S, e


def log_bin(f, S, e, nbins=60, fmin=None, fmax=None, edges=None):
    """Average onto log-spaced bins: returns (f_centre, S_mean, σ, n_points)."""
    ok = np.isfinite(S) & (f > 0)
    f, S, e = f[ok], S[ok], e[ok]
    if edges is None:
        lo = fmin or f.min()
        hi = fmax or f.max()
        edges = np.geomspace(lo, hi * (1 + 1e-9), nbins + 1)
    idx = np.searchsorted(edges, f, side="right") - 1
    m = (idx >= 0) & (idx < len(edges) - 1)
    idx, f, S, e = idx[m], f[m], S[m], e[m]
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb)
    sS = np.bincount(idx, weights=S, minlength=nb)
    sE = np.bincount(idx, weights=e ** 2, minlength=nb)
    sF = np.bincount(idx, weights=np.log(f), minlength=nb)
    k = cnt > 0
    return (np.exp(sF[k] / cnt[k]), sS[k] / cnt[k], np.sqrt(sE[k]) / cnt[k], cnt[k])


def integrate(f, S, e, f1, f2) -> dict:
    """∫ S df over [f1, f2] (rectangle rule on the FFT grid) ± error; rms = √∫."""
    m = (f >= f1) & (f <= f2) & np.isfinite(S)
    if m.sum() < 1:
        return {"P": np.nan, "P_err": np.nan, "rms": np.nan, "rms_err": np.nan, "n": 0}
    dfr = np.median(np.diff(f))
    P = float(np.sum(S[m]) * dfr)
    Pe = float(np.sqrt(np.sum(e[m] ** 2)) * dfr)
    rms = np.sqrt(P) if P > 0 else np.nan
    return {"P": P, "P_err": Pe, "rms": rms, "rms_err": Pe / (2 * rms) if rms else np.nan, "n": int(m.sum())}


def fit_power_law(f, S, e, f1, f2, white=True, nbins=40) -> dict:
    """S(f) = A / f^α (+ W). Fitted to log-binned data in [f1, f2], least squares in
    ln S with σ_lnS = σ/S. A = value of the 1/f part at 1 Hz."""
    fb, Sb, eb, _ = log_bin(f, S, e, nbins, f1, f2)
    ok = np.isfinite(Sb) & (Sb > 0) & (eb > 0)
    fb, Sb, eb = fb[ok], Sb[ok], eb[ok]
    if fb.size < (4 if white else 3):
        return {"ok": False, "msg": "too few points in the band"}
    y, sy = np.log(Sb), eb / Sb
    lf = np.log(fb)

    def model(lf, lnA, alpha, lnW=None):
        one = lnA - alpha * lf
        return np.logaddexp(one, lnW) if lnW is not None else one

    a0 = -np.polyfit(lf, y, 1)[0]
    p0 = [y[0] + a0 * lf[0], max(a0, 0.1)]
    if white:
        p0.append(np.log(np.min(Sb)) - 0.5)
        fun = model
    else:
        fun = lambda lf, lnA, alpha: model(lf, lnA, alpha)  # noqa: E731
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optimize.OptimizeWarning)
            p, cov = optimize.curve_fit(fun, lf, y, p0=p0, sigma=sy, absolute_sigma=True, maxfev=20000)
    except Exception as exc:
        return {"ok": False, "msg": str(exc)}
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    if not np.all(np.isfinite(err)):
        if white:   # 1/f part and white floor cannot be separated in this band
            out = fit_power_law(f, S, e, f1, f2, white=False, nbins=nbins)
            if out.get("ok"):
                out["note"] = "white floor not separable in this band – pure power law fitted"
            return out
        return {"ok": False, "msg": "fit not determined (band too narrow or beyond the lock-in bandwidth?)"}
    chi2 = float(np.sum(((y - fun(lf, *p)) / sy) ** 2))
    dof = max(1, fb.size - len(p))
    red = chi2 / dof
    sc = np.sqrt(max(red, 1.0))
    out = {"ok": True, "A": float(np.exp(p[0])), "A_err": float(np.exp(p[0]) * err[0] * sc),
           "alpha": float(p[1]), "alpha_err": float(err[1] * sc), "chi2_red": red, "n": int(fb.size),
           "f1": f1, "f2": f2, "f_fit": fb, "S_fit": np.exp(fun(lf, *p))}
    if white:
        out.update({"W": float(np.exp(p[2])), "W_err": float(np.exp(p[2]) * err[2] * sc)})
        out["f_corner"] = float((out["A"] / out["W"]) ** (1 / out["alpha"])) if out["alpha"] > 0 else np.nan
    return out


def find_lines(sp: Spectrum, factor=10.0, mains=50.0, f_ref=None, fmax=None, max_lines=30) -> list:
    """Narrow lines: points more than ``factor`` above the running median (window ≈ 2 %
    of the frequency, at least 9 bins). Labels n·50 Hz and |f_ref − n·50 Hz|."""
    f, S = sp.f[1:], sp.psd[1:]
    if fmax:
        m = f <= fmax
        f, S = f[m], S[m]
    if S.size < 20:
        return []
    lS = np.log(np.maximum(S, 1e-300))
    base = ndimage.median_filter(lS, size=max(9, int(S.size / 200) | 1), mode="nearest")
    ratio = np.exp(lS - base)
    pk, _ = signal.find_peaks(ratio, height=factor, distance=3)
    pk = pk[np.argsort(ratio[pk])[::-1]][:max_lines]
    tol = 2.5 * sp.df
    f_ref = f_ref or sp.conditions.get("f_Hz") or sp.settings.get("frequency")
    out = []
    for i in sorted(pk):
        fi = f[i]
        lab = ""
        n = round(fi / mains)
        if n >= 1 and abs(fi - n * mains) <= max(tol, 0.002 * fi):
            lab = f"{n}×{mains:g} Hz"
        elif f_ref:
            n = round(f_ref / mains)
            for k in range(max(1, n - 40), n + 41):
                if abs(fi - abs(f_ref - k * mains)) <= max(tol, 0.002 * fi):
                    lab = f"|f_ref − {k}×{mains:g}| Hz"
                    break
        out.append({"f": float(fi), "ratio": float(ratio[i]), "S": float(S[i]), "label": lab})
    return out


def compare(a: tuple, b: tuple, f1, f2, nbins=40) -> dict:
    """Compare two spectra (f, S, σ) in [f1, f2] on common log bins: ratio a/b and
    difference a − b with errors, χ² of the difference (H0: same spectrum) with
    p-value, integrated difference ± error."""
    edges = np.geomspace(f1, f2 * (1 + 1e-9), nbins + 1)
    fa, Sa, ea, _ = log_bin(*a, edges=edges)
    fb, Sb, eb, _ = log_bin(*b, edges=edges)
    # common bins
    ka = {round(np.log(x), 6): i for i, x in enumerate(fa)}
    ia, ib = [], []
    for j, x in enumerate(fb):
        i = np.argmin(np.abs(np.log(fa) - np.log(x))) if fa.size else None
        if i is not None and abs(np.log(fa[i]) - np.log(x)) < np.log(edges[1] / edges[0]) / 2:
            ia.append(i)
            ib.append(j)
    del ka
    ia, ib = np.array(ia, int), np.array(ib, int)
    if ia.size == 0:
        return {"ok": False, "msg": "no common frequencies"}
    f = np.sqrt(fa[ia] * fb[ib])
    A, eA, B, eB = Sa[ia], ea[ia], Sb[ib], eb[ib]
    diff = A - B
    ediff = np.hypot(eA, eB)
    ratio = A / B
    eratio = ratio * np.hypot(eA / A, eB / B)
    z = diff / ediff
    chi2 = float(np.sum(z ** 2))
    dof = int(z.size)
    p = float(stats.chi2.sf(chi2, dof))
    Ia = integrate(*a, f1, f2)
    Ib = integrate(*b, f1, f2)
    dP = Ia["P"] - Ib["P"]
    edP = float(np.hypot(Ia["P_err"], Ib["P_err"]))
    return {"ok": True, "f": f, "ratio": ratio, "ratio_err": eratio, "diff": diff, "diff_err": ediff,
            "chi2": chi2, "dof": dof, "p": p, "mean_ratio": float(np.exp(np.mean(np.log(ratio)))),
            "dP": dP, "dP_err": edP, "sigma": dP / edP if edP else np.nan, "Ia": Ia, "Ib": Ib}


# =============================================================== output


def _origin(path, meta, columns):
    from .harmonics import write_origin
    write_origin(path, meta, columns)


def spectrum_meta(sp: Spectrum) -> dict:
    c = sp.conditions
    st = sp.settings
    return {
        "File": sp.path.name, "Label": sp.label, "Channel": sp.channel, "Signal": SIGNALS.get(sp.signal, sp.signal),
        "Reference": {True: "yes", False: "no"}.get(sp.reference, "?"),
        "T [K]": f"{c['T_K']:.4g}" if "T_K" in c else "", "B [T]": f"{c['H_T']:.5g}" if "H_T" in c else "",
        "I [A]": f"{c['I_A']:.4e}" if "I_A" in c else "", "f_ref [Hz]": f"{c['f_Hz']:.6g}" if "f_Hz" in c else "",
        "Sampling rate [Hz]": f"{sp.fs:.6g}", "Samples": sp.n_samples, "Duration [s]": f"{sp.duration_s:.1f}",
        "Segment": f"{sp.nperseg} samples = {sp.nperseg / sp.fs:.3g} s, Hann, 50 % overlap",
        "Segments averaged": f"{sp.n_seg} (K_eff = {sp.k_eff:.1f})",
        "Lock-in filter": (f"tau = {st['timeconstant']:.4g} s, order {st.get('order')}, "
                           f"-3 dB bandwidth {sp.bandwidth:.4g} Hz") if st.get("timeconstant") else "",
        "Mean of signal": f"{sp.mean:.6e}", "Time gaps": f"{sp.gaps} ({sp.gap_time_s:.3g} s missing)",
        "dt jitter (max)": f"{sp.jitter:.2e}", "Only first part": "yes" if sp.truncated else "",
    }


def save_spectrum(sp: Spectrum, out: Path, base: str, normalise=False, correct_filter=False, nbins=80):
    out.mkdir(parents=True, exist_ok=True)
    f, S, e = view(sp, normalise, correct_filter)
    unit = "1/Hz" if normalise else "V^2/Hz"
    meta = spectrum_meta(sp)
    meta["Content"] = ("normalised PSD S/<v>^2" if normalise else "PSD") + \
        (", divided by the lock-in filter gain" if correct_filter else "")
    _origin(out / f"{base}_psd.csv", meta,
            [("f", "Hz", "", f), ("S", unit, sp.label, S), ("dS", unit, "1 sigma", e)])
    fb, Sb, eb, nb = log_bin(f, S, e, nbins)
    _origin(out / f"{base}_psd_logbinned.csv", {**meta, "Content": meta["Content"] + ", log-binned"},
            [("f", "Hz", "", fb), ("S", unit, sp.label, Sb), ("dS", unit, "1 sigma", eb), ("n", "", "FFT bins", nb)])
    _origin(out / f"{base}_drift.csv", {**meta, "Content": "mean and std of the signal per interval"},
            [("t", "s", "", sp.drift_t), ("mean", "V", sp.label, sp.drift_mean), ("std", "V", "", sp.drift_std)])


def plot_overview(spectra: list, fig, normalise=False, correct_filter=False, nbins=80, fits=None,
                  band=None, compare_res=None):
    """PSD of all spectra (fine + log-binned), ratio to the first reference, drift."""
    fig.clear()
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1.4, 1.2])
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1])
    axr.set_xscale("log")
    axd = fig.add_subplot(gs[2])
    colors = ["tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange"]
    unit = "1/Hz" if normalise else "V²/Hz"
    for i, sp in enumerate(spectra):
        c = colors[i % len(colors)]
        f, S, e = view(sp, normalise, correct_filter)
        ax.loglog(f, S, "-", color=c, lw=0.4, alpha=0.35)
        fb, Sb, eb, _ = log_bin(f, S, e, nbins)
        lab = sp.label if sum(s.label == sp.label for s in spectra) == 1 else f"{sp.label} [{sp.channel} {sp.signal}]"
        ax.errorbar(fb, Sb, eb, fmt="o-", ms=2.5, lw=1, color=c, label=lab)
        if np.isfinite(sp.bandwidth):
            ax.axvline(sp.bandwidth, color=c, ls=":", lw=0.8)
        if fits and fits.get(i, {}).get("ok"):
            ft = fits[i]
            ax.loglog(ft["f_fit"], ft["S_fit"], "--", color="k", lw=0.9)
        if sp.drift_t.size:
            axd.plot(sp.drift_t - sp.drift_t[0], sp.drift_mean / (sp.mean or 1), "-", color=c, lw=0.8)
    if band:
        for b in band:
            ax.axvline(b, color="0.5", lw=0.6, ls="--")
    ax.set_ylabel(f"S ({unit})")
    ax.set_title("PSD (thin: FFT bins, points: log-binned ± 1σ; dotted: lock-in −3 dB bandwidth)")
    ax.legend(fontsize=7)
    if compare_res:
        for j, (lab, cr) in enumerate(compare_res):
            if cr.get("ok"):
                axr.errorbar(cr["f"], cr["ratio"], cr["ratio_err"], fmt="o-", ms=2.5, lw=1,
                             color=colors[(j + 1) % len(colors)],
                             label=f"{lab}: χ²/dof = {cr['chi2']:.0f}/{cr['dof']}, p = {cr['p']:.2g}")
        axr.axhline(1, color="0.4", lw=0.8)
        axr.set_yscale("log")
        axr.legend(fontsize=7)
    else:
        axr.text(0.5, 0.5, "no reference selected", ha="center", va="center", transform=axr.transAxes,
                 color="0.5")
    axr.set_ylabel("ratio to reference")
    axr.set_xlabel("f (Hz)")
    axd.set_xlabel("t (s)")
    axd.set_ylabel("block mean / mean")
    axd.set_title("drift of the signal", fontsize=8)


def plot_spectrogram(sp: Spectrum, fig, normalise=False):
    fig.clear()
    ax = fig.add_subplot(111)
    if sp.spec.size == 0:
        return
    S = sp.spec / (sp.mean ** 2 if normalise and sp.mean else 1)
    t = sp.spec_t - sp.spec_t[0]
    ok = sp.spec_f > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.log10(np.where(S[:, ok] > 0, S[:, ok], np.nan)).T
    im = ax.pcolormesh(t, sp.spec_f[ok], Z, shading="nearest", cmap="viridis")
    ax.set_yscale("log")
    ax.set_xlabel("segment start (s)")
    ax.set_ylabel("f (Hz)")
    ax.set_title(f"{sp.label}: log10 S per segment")
    fig.colorbar(im, ax=ax, label="log10 S")
