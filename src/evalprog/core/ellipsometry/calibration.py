"""Temperature baseline from a calibration run on a bare substrate.

The substrate (e.g. double-side polished Al2O3) is heated and the normalised lock-in signals are
recorded versus the pyrometer temperature. Binning gives a baseline S_cal(T) which is divided out
of / subtracted from the film run. This part is model independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SIGNALS = ("I", "x_f", "y_f", "x_2f", "y_2f")


@dataclass
class Baseline:
    T: np.ndarray
    values: dict          # signal -> median per bin
    spread: dict          # signal -> MAD-based sigma per bin
    bin_width: float

    def at(self, signal: str, T) -> np.ndarray:
        """Baseline value at temperature(s) T (linear interpolation, clamped at the ends)."""
        return np.interp(np.asarray(T, float), self.T, self.values[signal])


def make_baseline(df: pd.DataFrame, bin_width: float = 10.0, t_min: float | None = None,
                  only_status=None) -> Baseline:
    d = df.dropna(subset=["T"])
    if only_status:
        d = d[d["status"].isin(only_status)]
    if t_min is not None:
        d = d[d["T"] >= t_min]
    if d.empty:
        raise ValueError("no points with a valid pyrometer temperature in the calibration")
    lo = np.floor(d["T"].min() / bin_width) * bin_width
    idx = ((d["T"] - lo) // bin_width).astype(int)
    g = d.groupby(idx)
    T = g["T"].median().to_numpy()
    vals, spread = {}, {}
    for s in SIGNALS:
        vals[s] = g[s].median().to_numpy()
        spread[s] = (1.4826 * g[s].apply(lambda x: np.median(np.abs(x - np.median(x))))).to_numpy()
    order = np.argsort(T)
    return Baseline(T[order], {k: v[order] for k, v in vals.items()},
                    {k: v[order] for k, v in spread.items()}, bin_width)
