"""Re' on top and Im' below (shared field axis) for the phase rotation: after every change both
panels are scaled to the curves again (a zoom lasts until the next change)."""

from __future__ import annotations

import numpy as np

from evalprog.core import hall_fit as hf

BRANCH_COLORS = {"down": "C0", "up": "C1"}


def reim_axes(fig):
    """Clear the figure and return (axis Re', axis Im')."""
    fig.clear()
    return fig.subplots(2, 1, sharex=True)


def reim_finish(top, bottom):
    """Scale each y axis to its curves."""
    for ax in (top, bottom):
        vals = []
        for line in ax.get_lines():
            y = np.asarray(line.get_ydata(), float)
            if y.size > 2:                               # data only, not the short fit lines
                vals.extend(y[np.isfinite(y)])
        if vals:
            a, b = float(np.min(vals)), float(np.max(vals))
            pad = 0.06 * (b - a) or abs(a) * 0.05 or 1e-12
            ax.set_ylim(a - pad, b + pad)


def plot_branches(res, cols, quantity: str, nhe: bool, phi: float, show: set, chosen: str, axes):
    """Re' (axes[0]) and Im' (axes[1]) of the antisymmetrised signal, down and up sweep in two colours
    (``show``: the branches to draw). The saturation lines and step values belong to the ``chosen`` branch,
    the one that is fitted / used for Auto φ. Returns (texts of the steps, unit)."""
    txt, unit = [], ""
    for br in ("down", "up"):
        for c, ax, nm in zip(cols, axes, ("Re'", "Im'")):
            try:
                H, y, unit = hf.branch_data(res, c, br, quantity, nhe, phi)
            except ValueError:
                continue
            if br in show:
                ax.plot(H, y, ".", ms=2.5, color=BRANCH_COLORS[br], label=f"{br} sweep")
            if br != chosen:
                continue
            st = hf.sat_step(H, y)
            if st is not None:
                A, (ap, bp, am, bm) = st
                lim = 0.6 * np.nanmax(np.abs(H))
                hp, hm = np.linspace(lim, np.nanmax(H), 2), np.linspace(np.nanmin(H), -lim, 2)
                ax.plot(hp, ap * hp + bp, "-", color="0.2", lw=0.8)
                ax.plot(hm, am * hm + bm, "-", color="0.2", lw=0.8)
                txt.append(f"{nm} step ({br}) {A:.4g}")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, markerscale=3)
    return txt, unit
