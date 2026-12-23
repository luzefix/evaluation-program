"""Re' on top and Im' below (shared field axis) for the phase rotation: both y axes follow φ at once,
an x zoom made by the user is kept, the Im' panel always shows its zero line."""

from __future__ import annotations

import numpy as np


def reim_axes(fig, key):
    """Clear the figure and return (axis Re', axis Im', x limits the user had zoomed to or None)."""
    keep = None
    if fig.axes and getattr(fig, "_ep_reim", None) and fig._ep_reim[0] == key:
        cur = fig.axes[0].get_xlim()
        if not np.allclose(cur, fig._ep_reim[1]):
            keep = cur
    fig.clear()
    top, bottom = fig.subplots(2, 1, sharex=True)
    return top, bottom, keep


def reim_finish(fig, key, top, bottom, keep):
    """Set the x range (kept zoom) and scale each y axis to the data visible in it."""
    fig._ep_reim = (key, top.get_xlim())
    if keep is not None:
        top.set_xlim(keep)
    lo, hi = sorted(top.get_xlim())
    bottom.axhline(0, color="0.4", lw=0.9)
    for ax, with_zero in ((top, False), (bottom, True)):
        vals = [0.0] if with_zero else []
        for line in ax.get_lines():
            x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
            if x.size > 2 and x.size == y.size:          # data only, not the fit / zero lines
                vals.extend(y[(x >= lo) & (x <= hi) & np.isfinite(y)])
        if vals:
            a, b = float(np.min(vals)), float(np.max(vals))
            pad = 0.06 * (b - a) or abs(a) * 0.05 or 1e-12
            ax.set_ylim(a - pad, b + pad)
