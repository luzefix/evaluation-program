"""Fit errors from repeated fits (bootstrap), for models with correlated parameters.

Why not the covariance matrix alone: ``(JᵀJ)⁻¹·s²`` assumes a model that is linear around the
minimum and residuals that are independent and equally large everywhere. Neither holds here:
points interpolated on a field grid (and a small misfit of the model) give residuals that are
correlated over many points, so the covariance error comes out too small; XRR residuals grow
towards high angles; and strongly correlated parameters have curved, asymmetric error ranges.
A classic bootstrap that draws single residuals makes the same mistake with the correlation, a
profile likelihood needs the noise level and correlation as input.

Method: residual bootstrap with an autoregressive noise model ("sieve bootstrap", Bühlmann, Bernoulli
3, 123 (1997)). The residuals are divided by their local size (running rms, so noise that grows along
the curve is kept), an AR(p) model is fitted to them (order from the AIC, p = 0 for independent
residuals) and new noise with the same size and correlation is generated from randomly drawn
innovations. Every synthetic data set ``fit + new noise`` is fitted again from the best fit with the
same bounds. Drawing blocks of residuals, or multiplying them with smooth random factors, is the
usual alternative, but fails for a parameter that is fixed by a few points only (Hc of a sharp
step): inside one block the residuals are already balanced by the fit and nothing moves.

Result: 68 % range (16th … 84th percentile) and 95 % range of every parameter, error = half the
68 % range.

What it does not contain: other minima far from the best fit (e.g. another fringe order), a wrong
model (number of channels, layers), and systematic errors of the input (geometry, phase φ, density
of the substrate …). If the residuals are systematic over a large part of the curve (few independent
pieces, N / correlation length), the numbers are only a rough estimate; :meth:`Boot.warnings` says so.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

MIN_PIECES = 10          # independent pieces (N / correlation length) below which the result is only a rough estimate
MIN_FITS = 50
BURN_IN = 500


def local_rms(r, width: int) -> np.ndarray:
    """Running size of the residuals (window ``width`` points; at the ends the window is cut): the
    mean of ln r² is taken, so that a noise that changes by orders of magnitude within the window
    (XRR near the critical edge) is followed; the scale is set such that r / result has rms 1."""
    r = np.asarray(r, float)
    N = len(r)
    if not np.any(r):
        return np.full(N, 1e-300)
    l2 = np.log(r ** 2 + 1e-6 * np.median(r ** 2) + 1e-12 * np.mean(r ** 2))
    w = min(width, N)
    c = np.cumsum(np.r_[0.0, l2])
    i = np.arange(N)
    lo, hi = np.clip(i - w // 2, 0, N), np.clip(i + w // 2 + 1, 0, N)
    s = np.exp(0.5 * (c[hi] - c[lo]) / (hi - lo))
    return s * np.sqrt(np.mean((r / s) ** 2))


def ar_model(z) -> tuple[np.ndarray, np.ndarray]:
    """(coefficients a, innovations e) of z_t = Σ a_k z_{t−k} + e_t; order from the AIC (Yule–Walker,
    so the model is always stationary)."""
    z = np.asarray(z, float) - np.mean(z)
    N = len(z)
    pmax = min(int(10 * np.log10(max(N, 2))), N // 5)
    c = np.array([np.dot(z[:N - k], z[k:]) / N for k in range(pmax + 1)])
    if N < 20 or c[0] <= 0:
        return np.zeros(0), z
    best, a, var = (N * np.log(c[0]), np.zeros(0)), np.zeros(0), c[0]
    for p in range(1, pmax + 1):                       # Levinson–Durbin recursion
        ref = (c[p] - np.dot(a, c[p - 1:0:-1][:p - 1])) / var if p > 1 else c[1] / var
        a = np.r_[a - ref * a[::-1], ref]
        var *= 1 - ref ** 2
        if var <= 1e-12 * c[0]:
            break
        aic = N * np.log(var) + 2 * p
        if aic < best[0]:
            best = (aic, a.copy())
    a = best[1]
    p = len(a)
    if not p:
        return a, z
    e = z[p:] - sum(a[k] * z[p - 1 - k: N - 1 - k] for k in range(p))
    return a, e - e.mean()


def correlation_length(a, nmax: int) -> float:
    """1 + 2·Σρ_k of the AR model (points per independent point), 1 … nmax."""
    if not len(a):
        return 1.0
    imp = lfilter([1.0], np.r_[1.0, -a], np.r_[1.0, np.zeros(8 * nmax)])
    return float(np.clip(imp.sum() ** 2 / np.dot(imp, imp), 1.0, nmax))


def noise(N: int, a, e, rng) -> np.ndarray:
    """N points of the AR process with innovations drawn from ``e``."""
    if not len(a):
        return rng.choice(e, N)
    return lfilter([1.0], np.r_[1.0, -a], rng.choice(e, N + BURN_IN))[BURN_IN:]


@dataclass
class Boot:
    names: list
    values: np.ndarray            # best fit
    err: np.ndarray               # half the 68 % range
    lo: np.ndarray                # 16th percentile
    hi: np.ndarray                # 84th percentile
    lo95: np.ndarray
    hi95: np.ndarray
    n: int                        # fits used
    failed: int
    L: list                       # correlation length of the residuals per data series (points)
    N: list                       # points per data series
    at_bound: dict = field(default_factory=dict)      # name -> fraction of the fits at a bound
    present: dict = field(default_factory=dict)       # name -> fraction of the fits that have the value
    samples: np.ndarray | None = None                 # (n, len(names)), not stored

    def get(self, name):
        """(error, lo, hi) of one quantity, or None."""
        if name not in self.names:
            return None
        i = self.names.index(name)
        return (float(self.err[i]), float(self.lo[i]), float(self.hi[i])) if np.isfinite(self.err[i]) else None

    @property
    def pieces(self) -> float:
        return min(n / l for n, l in zip(self.N, self.L))

    def method(self) -> str:
        return f"bootstrap ({self.n} fits, residuals correlated over {' / '.join(f'{v:.0f}' for v in self.L)} points)"

    def warnings(self) -> list:
        w = []
        if self.pieces < MIN_PIECES:
            w.append("residuals are systematic over a large part of the curve: the model does not describe the "
                     "data within the noise, the errors are only a rough estimate (rather too small)")
        b = [f"{k} ({100 * v:.0f} %)" for k, v in self.at_bound.items() if v >= 0.05]
        if b:
            w.append("fits ending at a bound: " + ", ".join(b) + "; these errors are cut off by the bound")
        p = [f"{k} ({100 * v:.0f} %)" for k, v in self.present.items() if v < 0.95]
        if p:
            w.append("not found in every repeated fit: " + ", ".join(p))
        if self.failed > 0.1 * (self.n + self.failed):
            w.append(f"{self.failed} of {self.n + self.failed} repeated fits failed")
        return w

    def state(self) -> dict:
        """JSON-able summary for the database."""
        def lst(a):
            return [float(v) if np.isfinite(v) else None for v in a]
        return {"names": list(self.names), "values": lst(self.values), "err": lst(self.err), "lo": lst(self.lo),
                "hi": lst(self.hi), "lo95": lst(self.lo95), "hi95": lst(self.hi95), "n": self.n,
                "failed": self.failed, "L": list(self.L), "N": list(self.N), "at_bound": self.at_bound,
                "present": self.present}

    @classmethod
    def from_state(cls, d: dict) -> "Boot":
        def arr(k):
            return np.array([np.nan if v is None else v for v in d[k]], float)
        return cls(list(d["names"]), arr("values"), arr("err"), arr("lo"), arr("hi"), arr("lo95"), arr("hi95"),
                   int(d["n"]), int(d["failed"]), list(d["L"]), list(d["N"]), dict(d.get("at_bound") or {}),
                   dict(d.get("present") or {}))


def run(names, values, series, k: int, refit, n: int = 200, seed: int = 1, max_seconds: float = 60.0,
        threads: int = 1, centred=()) -> Boot:
    """Bootstrap of a fit.

    ``series``: [(fitted curve, residual = data − fit, used), …], one entry per independently measured
    curve; ``used`` (bool per point) = points that were fitted: the noise model comes from them, the
    synthetic data cover all points. ``centred``: names of derived maxima, whose ranges are shifted onto
    the best value (the largest of many noisy points is on average too large). ``k``: number of fitted parameters. ``refit([data, …], rng)`` fits one synthetic data set
    and returns (values in the order of ``names``, NaN = not defined for this fit; names of the
    parameters at a bound). Stops after ``max_seconds``, but not before :data:`MIN_FITS` fits."""
    full = [np.asarray(f, float) for f, _r, _u in series]
    used = [np.asarray(u, bool) for _f, _r, u in series]
    res = [np.asarray(r, float)[u] for (_f, r, _u), u in zip(series, used)]
    if any(len(r) < 10 for r in res):
        raise ValueError("Too few points for an error estimate.")
    values = np.asarray(values, float)
    # the window of the running rms must be much longer than the correlation, else it flattens it
    first = [correlation_length(ar_model(r / local_rms(r, 51))[0], max(len(r) // 2, 1)) for r in res]
    rms = [local_rms(r, max(len(r) // 16, 51, int(20 * l))) for r, l in zip(res, first)]
    models = [ar_model(r / w) for r, w in zip(res, rms)]
    Ls = [correlation_length(a, max(len(r) // 2, 1)) for r, (a, _e) in zip(res, models)]
    # the fit has absorbed part of the noise: k of the independent pieces
    indep = sum(len(r) / l for r, l in zip(res, Ls))
    scale = min(np.sqrt(indep / (indep - k)) if indep > k else 2.0, 2.0)
    size = [scale * np.interp(np.arange(len(f)), np.flatnonzero(u), w) for f, u, w in zip(full, used, rms)]
    seeds = np.random.SeedSequence(seed).spawn(n)
    t0 = time.perf_counter()

    def one(i):
        if i >= MIN_FITS and time.perf_counter() - t0 > max_seconds:
            return None
        rng = np.random.default_rng(seeds[i])
        data = [f + w * noise(len(f), a, e, rng) for f, w, (a, e) in zip(full, size, models)]
        try:
            v, bound = refit(data, rng)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return False
        return np.asarray(v, float), list(bound)

    if threads > 1:
        with ThreadPoolExecutor(threads) as pool:
            out = list(pool.map(one, range(n)))
    else:
        out = [one(i) for i in range(n)]
    good = [o for o in out if o]
    failed = sum(o is False for o in out)
    if len(good) < 20:
        raise ValueError(f"Only {len(good)} of {len(good) + failed} repeated fits worked: no error estimate.")
    S = np.array([g[0] for g in good])
    q = np.full((5, S.shape[1]), np.nan)
    have = np.isfinite(S).mean(0)
    for j in range(S.shape[1]):
        s = S[np.isfinite(S[:, j]), j]
        if len(s) >= 20:
            q[:, j] = np.percentile(s, [2.5, 16, 50, 84, 97.5])
            if names[j] in centred and np.isfinite(values[j]):
                q[:, j] += values[j] - q[2, j]
    bounds: dict = {}
    for _v, b in good:
        for nm in b:
            bounds[nm] = bounds.get(nm, 0) + 1 / len(good)
    return Boot(list(names), values, (q[3] - q[1]) / 2, q[1], q[3], q[0], q[4], len(good), failed, Ls,
                [len(r) for r in res], bounds,
                {nm: float(h) for nm, h, v in zip(names, have, values) if np.isfinite(v)}, S)
