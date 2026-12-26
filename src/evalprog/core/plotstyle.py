"""Common plot style of all analysis tabs (scheme of the R(H) comparison).

Several curves are coloured by a parameter (colour map + colour bar) or by their
index, the legend shows values that are the same for all curves once on top
(legend title), a second signal can go on a right y-axis, curves can be shifted by
an offset. Everything is GUI-independent (matplotlib Figure API only).

A curve for :func:`plot_curves` is a dict::

    x, y         arrays
    p            value of the colour parameter (None: colour by index)
    parts        dict legend field -> text, e.g. {"file": "CIO9_01", "T": "10 K"}
    name         fallback legend text
    err          optional error bars (same length as y)
    der          optional (x, dy/dx) for the derivative panel below
    fit          optional (x, y) of a model curve, drawn dashed in the same colour
"""

from __future__ import annotations

import threading
import time

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure

try:
    from matplotlib import colormaps as _colormaps
    _VIRIDIS = _colormaps["viridis"]
except ImportError:  # older matplotlib
    from matplotlib import cm as _cm
    _colormaps = None
    _VIRIDIS = _cm.get_cmap("viridis")
# matplotlib is not thread-safe: background plotting (figure export) and GUI drawing are
# serialised. Re-entrant, because saving a figure draws it (see FontFigure.draw).
class _PlotLock:
    """Re-entrant lock for matplotlib (not thread safe). It remembers when the user interface needed
    it last: the background export of figures waits for a pause, so that a click does not have to
    wait for one figure after the other (:meth:`wait_for_pause`)."""

    def __init__(self):
        self._lock = threading.RLock()
        self.last_use = 0.0

    def touch(self):
        self.last_use = time.monotonic()

    def __enter__(self):
        self._lock.acquire()
        if threading.current_thread() is threading.main_thread():
            self.touch()
        return self

    def __exit__(self, *exc):
        if threading.current_thread() is threading.main_thread():
            self.touch()
        self._lock.release()

    def wait_for_pause(self, pause=0.5, hurry=None, limit=30.0):
        """Return when the lock was not used for ``pause`` s; at once if the event ``hurry`` is set."""
        end = time.monotonic() + limit
        while (now := time.monotonic()) < end:
            left = self.last_use + pause - now
            if left <= 0 or (hurry is not None and hurry.wait(min(left, 0.1))):
                return
            if hurry is None:
                time.sleep(min(left, 0.1))


MPL_LOCK = _PlotLock()

CMAP = ListedColormap(_VIRIDIS(np.linspace(0.0, 0.9, 256)))  # without the pale yellow

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "Spectral",
             "jet", "rainbow", "Blues", "Reds", "Greens", "tab10"]
LINESTYLES = {"solid": "-", "dashed": "--", "dotted": ":", "dash-dot": "-."}
MARKERS = {"none": "", "points": ".", "circles": "o", "squares": "s", "triangles": "^"}
# colour of the right-axis curves: as the left curves, one fixed colour (axis label and
# ticks in that colour too) or another colour map ("map: <name>")
RIGHT_COLORS = {"as left": None, "black": "black", "grey": "0.45", "red": "tab:red", "blue": "tab:blue",
                "green": "tab:green", "orange": "tab:orange", "purple": "tab:purple", "brown": "tab:brown",
                **{f"map: {m}": m for m in COLORMAPS}}
LEGEND_POSITIONS = {"auto": "best", "upper right": "upper right", "upper left": "upper left",
                    "lower right": "lower right", "lower left": "lower left", "center left": "center left",
                    "center right": "center right", "outside right": "outside", "off": None}

DEFAULT_STYLE = {"cmap": "viridis", "reverse": False, "lw": 1.3, "ls": "solid", "marker": "none", "ms": 3.0,
                 "same_updown": False, "lw_up": 1.3, "ls_up": "dashed",
                 "legend": "auto", "legend_size": 7.0, "legend_fields": ["param"], "legend_note": "",
                 "legend_common": True, "right_color": "as left", "right_reverse": False}

GRID_ALPHA = 0.3

# global plot presets (matplotlib rcParams), chosen in the Export group of every tab
PRESETS = {
    "screen": {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
               "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.linewidth": 1.5, "axes.linewidth": 0.8,
               "font.family": "sans-serif"},
    "paper": {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
              "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.0, "axes.linewidth": 0.6,
              "font.family": "sans-serif", "xtick.direction": "in", "ytick.direction": "in"},
    "talk": {"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14, "legend.fontsize": 12,
             "xtick.labelsize": 13, "ytick.labelsize": 13, "lines.linewidth": 2.2, "axes.linewidth": 1.2,
             "font.family": "sans-serif"},
}


def apply_preset(name: str):
    """Set the matplotlib defaults of a preset (affects all plots drawn afterwards)."""
    import matplotlib
    matplotlib.rcParams.update(PRESETS.get(name, PRESETS["screen"]))


# ------------------------------------------------------------------ global font sizes
# Font sizes (pt) chosen by the user for all plots of the program; None = as drawn (preset /
# the plot's own size). They are enforced on every draw of a FontFigure (all GUI plots and all
# saved figures), so they also override sizes that a plot function sets explicitly.
FONT_KEYS = {"label": "Axis labels", "tick": "Tick labels", "legend": "Legend", "title": "Titles"}
FONTS: dict = {k: None for k in FONT_KEYS}


def set_fonts(**sizes):
    """Set global font sizes, e.g. ``set_fonts(label=14, tick=12)``; 0 or None = automatic."""
    for k, v in sizes.items():
        if k not in FONT_KEYS:
            raise KeyError(f"unknown font key {k!r}")
        FONTS[k] = float(v) if v else None


def _set_size(t, size):
    """Font size of a Text; remembers the original size so that 'automatic' restores it."""
    if t is None:
        return
    # _ep_fs_set = size set here last; a different current size means the plot has set a new
    # size of its own since then (e.g. set_xlabel(..., fontsize=7)), which becomes the original
    if size:
        if not hasattr(t, "_ep_fs0") or t.get_fontsize() != getattr(t, "_ep_fs_set", None):
            t._ep_fs0 = t.get_fontsize()
        if t.get_fontsize() != size:
            t.set_fontsize(size)
        t._ep_fs_set = size
    elif hasattr(t, "_ep_fs0"):
        if t.get_fontsize() == getattr(t, "_ep_fs_set", None):
            t.set_fontsize(t._ep_fs0)
        del t._ep_fs0
        t.__dict__.pop("_ep_fs_set", None)


def _tick_size_set(axis, size) -> bool:
    """Do all (also future) ticks of ``axis`` have this label size already? Setting it again
    would rebuild every tick on every draw."""
    try:
        return all(kw.get("labelsize") == size for kw in (axis._major_tick_kw, axis._minor_tick_kw))
    except AttributeError:            # other matplotlib version
        return False


def _axes_of(fig):
    yield from fig.axes
    for sf in getattr(fig, "subfigs", []) or []:
        yield from _axes_of(sf)


def _legends_of(fig):
    for ax in _axes_of(fig):
        if ax.get_legend() is not None:
            yield ax.get_legend()
    yield from getattr(fig, "legends", []) or []
    for sf in getattr(fig, "subfigs", []) or []:
        yield from getattr(sf, "legends", []) or []


def apply_fonts(fig, fonts: dict | None = None):
    """Apply the global font sizes (:data:`FONTS`) to all axes, legends and titles of ``fig``."""
    f = FONTS if fonts is None else {**{k: None for k in FONT_KEYS}, **fonts}
    for ax in _axes_of(fig):
        axes = [a for a in (getattr(ax, n, None) for n in ("xaxis", "yaxis", "zaxis")) if a is not None]
        for a in axes:
            _set_size(a.label, f["label"])
            _set_size(a.get_offset_text(), f["tick"])
            # all ticks incl. future ones (zoom/pan create new tick objects)
            if f["tick"]:
                if not hasattr(a, "_ep_tick0"):
                    labels = a.get_ticklabels()
                    a._ep_tick0 = labels[0].get_fontsize() if labels else None
                if not _tick_size_set(a, f["tick"]):
                    a.set_tick_params(which="both", labelsize=f["tick"])
            elif hasattr(a, "_ep_tick0"):
                import matplotlib
                a.set_tick_params(which="both", labelsize=a._ep_tick0 or matplotlib.rcParams[
                    "ytick.labelsize" if a.axis_name == "y" else "xtick.labelsize"])
                del a._ep_tick0
        for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            _set_size(t, f["title"])
    for leg in _legends_of(fig):
        fit = getattr(leg, "_ep_fit", None)
        if f["legend"] and fit is not None and fit.get("fonts") == f["legend"] \
                and all(t.get_fontsize() == fit["set"].get(id(t)) for t in leg.get_texts()):
            continue                  # shrunk by fit_legends from exactly this size: keep it
        for t in leg.get_texts():
            _set_size(t, f["legend"])
        _set_size(leg.get_title(), f["legend"])
    figs = [fig] + list(getattr(fig, "subfigs", []) or [])
    for fg in figs:
        _set_size(getattr(fg, "_suptitle", None), f["title"])
        _set_size(getattr(fg, "_supxlabel", None), f["label"])
        _set_size(getattr(fg, "_supylabel", None), f["label"])


LEGEND_MAX_W, LEGEND_MAX_H = 0.34, 0.45     # largest share of the axes a legend may cover
LEGEND_MIN_SIZE = 4.5


def fit_legends(fig, renderer):
    """Keeps legends from eating the plot: a legend larger than a third of its axes (many curves,
    long names) is shrunk step by step down to 5 pt; if it still does not fit it is hidden and the
    plot says so. Legends that fit are left untouched. Runs before every draw (screen and file)."""
    for ax in _axes_of(fig):
        leg = ax.get_legend()
        if leg is None:
            continue
        texts = list(leg.get_texts()) + [leg.get_title()]
        base = getattr(leg, "_ep_fit", None)
        if base is None or any(abs(t.get_fontsize() - base["set"].get(id(t), -1)) > 1e-6 for t in texts[:-1]):
            # first time, or the size was changed from outside: new reference
            base = {"orig": {id(t): t.get_fontsize() for t in texts}, "set": {}}
            leg._ep_fit = base
        for t in texts:
            if id(t) in base["orig"]:
                t.set_fontsize(base["orig"][id(t)])
        ab = ax.get_window_extent(renderer)
        if ab.width <= 0 or ab.height <= 0:
            leg.set_visible(True)
            continue
        # same legend in axes of the same size: the result of the last draw still holds
        state = (round(ab.width), round(ab.height), renderer.points_to_pixels(1.0),
                 tuple((t.get_text(), base["orig"].get(id(t))) for t in texts))
        if base.get("state") == state:
            for t in texts:
                t.set_fontsize(base["fitted"][id(t)])
            leg.set_visible(base["visible"])
            continue
        leg.set_visible(True)
        scale = 1.0
        while True:
            lb = leg.get_window_extent(renderer)
            if lb.width <= LEGEND_MAX_W * ab.width and lb.height <= LEGEND_MAX_H * ab.height:
                break
            smallest = min(base["orig"][id(t)] * scale for t in texts)
            if smallest * 0.9 < LEGEND_MIN_SIZE:
                if lb.width <= 1.5 * LEGEND_MAX_W * ab.width and lb.height <= 1.5 * LEGEND_MAX_H * ab.height:
                    break            # small enough at the smallest size: keep it
                leg.set_visible(False)
                if not getattr(ax, "_ep_leg_note", None):
                    ax._ep_leg_note = ax.text(0.99, 0.99, f"legend hidden ({len(texts) - 1} entries)",
                                              transform=ax.transAxes, ha="right", va="top", fontsize=6,
                                              color="0.4")
                break
            scale *= 0.9
            for t in texts:
                t.set_fontsize(max(LEGEND_MIN_SIZE, base["orig"][id(t)] * scale))
        else:
            pass
        if leg.get_visible() and getattr(ax, "_ep_leg_note", None):
            ax._ep_leg_note.remove()
            ax._ep_leg_note = None
        base["set"] = {id(t): t.get_fontsize() for t in texts[:-1]}
        base.update(state=state, fitted={id(t): t.get_fontsize() for t in texts}, visible=leg.get_visible(),
                    fonts=FONTS["legend"])


class FontFigure(Figure):
    """matplotlib Figure that applies the global font sizes before every draw (screen and file)."""

    def draw(self, renderer):
        with MPL_LOCK:
            self._draw(renderer)

    def _draw(self, renderer):
        if any(FONTS.values()) or getattr(self, "_ep_fonts_on", False):
            apply_fonts(self)
            self._ep_fonts_on = any(FONTS.values())
        try:
            fit_legends(self, renderer)
        except Exception:        # never let the legend fit break a plot
            pass
        super().draw(renderer)


def get_cmap(name: str = "viridis", reverse: bool = False):
    """Colour map; 'viridis' without the pale yellow end (default)."""
    if name == "viridis":
        cm = CMAP
    else:
        try:
            cm = _colormaps[name]
        except (TypeError, KeyError):
            from matplotlib import cm as _cm
            cm = _cm.get_cmap(name)
    return cm.reversed() if reverse else cm


def style_of(style: dict | None) -> dict:
    return {**DEFAULT_STYLE, **(style or {})}


# ------------------------------------------------------------------ colours
def param_norm(ps):
    """Normalize for the colour parameter if at least two different finite values exist, else None."""
    ps = np.array([np.nan if p is None else p for p in ps], float)
    if np.isfinite(ps).sum() >= 2 and np.nanmax(ps) > np.nanmin(ps):
        return Normalize(np.nanmin(ps), np.nanmax(ps)), ps
    return None, ps


def color_for(k: int, n: int, cmap, norm=None, ps=None):
    """Colour of curve k of n: by parameter value (norm given and value finite) or by index."""
    if norm is not None and ps is not None and k < len(ps) and np.isfinite(ps[k]):
        return cmap(norm(ps[k]))
    return cmap(k / max(1, n - 1))


def right_colors(st: dict, n: int, cmap_left, norm=None, ps=None):
    """Colours of the right-axis curves and the fixed colour (None if per curve)."""
    rc = st["right_color"]
    fixed = None if rc.startswith("map: ") else RIGHT_COLORS.get(rc)
    cm = get_cmap(rc[5:], st["right_reverse"]) if rc.startswith("map: ") else cmap_left
    cols = [fixed if fixed is not None else color_for(k, n, cm, norm, ps) for k in range(n)]
    return cols, fixed


def style_right_axis(axr, ylabel: str, fixed):
    axr.set_ylabel(f"{ylabel}  (thin, right axis)")
    if fixed is not None:
        axr.yaxis.label.set_color(fixed)
        axr.tick_params(axis="y", colors=fixed)


def add_colorbar(fig, axes, norm, cmap, label: str):
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return fig.colorbar(sm, ax=axes, label=label, pad=0.01)


# ------------------------------------------------------------------ legend
def legend_from_parts(parts: list, fields, common_on_top: bool = True, fallback: list | None = None):
    """Legend entries from the field texts of each curve and the header line. With
    ``common_on_top`` a field with the same value for every curve is shown once in the
    header instead of in every entry. Returns (labels, header)."""
    common = {}
    if common_on_top and len(parts) > 1:
        for f in fields:
            vals = {p.get(f) for p in parts}
            if len(vals) == 1 and None not in vals:
                common[f] = vals.pop()
    fallback = fallback or [""] * len(parts)
    labels = [", ".join(v for f, v in p.items() if f in fields and f not in common) or fb
              for p, fb in zip(parts, fallback)]
    return labels, ", ".join(common[f] for f in fields if f in common)


def draw_legend(ax, n_curves: int, st: dict, head: str = ""):
    """Legend at the chosen position (auto: only up to 12 curves); with legend off the
    header (note + common values) stays as a text box."""
    size = float(st["legend_size"])
    pos = LEGEND_POSITIONS.get(st["legend"], "best")
    if pos is not None and (st["legend"] != "auto" or n_curves <= 12):
        kw = dict(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0) if pos == "outside" \
            else dict(loc=pos)
        handles, _ = ax.get_legend_handles_labels()
        if not handles:
            return None
        leg = ax.legend(fontsize=size, ncol=1 if n_curves <= 6 else 2, title=head or None,
                        title_fontsize=size, **kw)
        if head:
            leg.get_title().set_multialignment("left")
        return leg
    if head:
        ax.text(0.02, 0.98, head, transform=ax.transAxes, va="top", ha="left", fontsize=size,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    return None


def legend_head(st: dict, common: str) -> str:
    return "\n".join(t for t in (st["legend_note"], common) if t)


# ------------------------------------------------------------------ generic comparison plot
def shifted(y, k: int, offset: float, log: bool):
    """Offset per curve: added (linear axis) or a factor 10^(k·offset) (log axis)."""
    if not offset:
        return y
    return y * 10 ** (k * offset) if log else y + k * offset


def plot_curves(fig, curves: list, xlabel: str, ylabel: str, param_label: str = "",
                style: dict | None = None, offset: float = 0.0, right: dict | None = None,
                title: str = "", xlog: bool = False, ylog: bool = False, deriv_label: str | None = None,
                marks: list | None = None, errorbars: bool = False, zero_lines: bool = False,
                dep: dict | None = None):
    """Several curves in the scheme of the R(H) comparison.

    ``right``: dict curves, ylabel (second signal on a right y-axis, thin and semi-transparent).
    ``deriv_label``: if given and the curves have 'der', a derivative panel below.
    ``marks``: x positions drawn as dashed vertical lines. ``dep``: values vs. the colour
    parameter in a second plot on the right (see :func:`plot_dep`). Returns the main axes."""
    st = style_of(style)
    cmap = get_cmap(st["cmap"], st["reverse"])
    ls, lw = LINESTYLES.get(st["ls"], "-"), float(st["lw"])
    mk, ms = MARKERS.get(st.get("marker", "none"), ""), float(st.get("ms", 3.0))
    fig.clear()
    if title:
        fig.suptitle(title, fontsize=11)
    show_der = deriv_label is not None and any(c.get("der") is not None for c in curves)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1]) if dep else fig.add_gridspec(1, 1)
    if show_der:
        sub = gs[0].subgridspec(2, 1, height_ratios=[1.6, 1])
        ax = fig.add_subplot(sub[0])
        axd = fig.add_subplot(sub[1], sharex=ax)
    else:
        ax, axd = fig.add_subplot(gs[0]), None
    if dep:
        plot_dep(fig.add_subplot(gs[1]), dep)
    if not curves:
        ax.text(0.5, 0.5, "no curves", ha="center", va="center", color="0.55", transform=ax.transAxes)
        return ax
    norm, ps = param_norm([c.get("p") for c in curves])
    labels, common = legend_from_parts([c.get("parts", {}) for c in curves], st["legend_fields"],
                                       st["legend_common"], [c.get("name", "") for c in curves])
    n = len(curves)
    for k, c in enumerate(curves):
        color = color_for(k, n, cmap, norm, ps)
        y = shifted(np.asarray(c["y"], float), k, offset, ylog)
        if c.get("raw") is not None:          # unsmoothed data behind a smoothed curve: faint points
            rx, ry = c["raw"]
            ax.plot(rx, shifted(np.asarray(ry, float), k, offset, ylog), ".", color=color, ms=1.5, alpha=0.3)
        if errorbars and c.get("err") is not None:
            ax.errorbar(c["x"], y, yerr=c["err"], fmt=ls + (mk or ""), color=color, lw=lw, ms=ms,
                        capsize=0, elinewidth=0.6 * lw, label=labels[k])
        else:
            ax.plot(c["x"], y, ls, marker=mk or None, ms=ms, color=color, lw=lw, label=labels[k])
        if c.get("fit") is not None:          # model curve of this curve: dashed, same colour
            fx, fy = c["fit"]
            ax.plot(fx, shifted(np.asarray(fy, float), k, offset, ylog), "--", color=color, lw=0.8 * lw)
        if axd is not None and c.get("der") is not None:
            axd.plot(*c["der"], ls, color=color, lw=lw)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    off_txt = ""
    if offset:
        off_txt = f"  (× 10^{offset:g} per curve)" if ylog else f"  (+ offset {offset:g})"
    ax.set_ylabel(ylabel + off_txt)
    ax.grid(True, which="both" if (xlog or ylog) else "major", alpha=GRID_ALPHA)
    if zero_lines:
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
    if right and right.get("curves"):
        axr = ax.twinx()
        cols, fixed = right_colors(st, len(right["curves"]), cmap, norm, ps)
        for c, col in zip(right["curves"], cols):
            axr.plot(c["x"], c["y"], ls, color=col, lw=0.6 * lw, alpha=0.55)
        if right.get("log"):
            axr.set_yscale("log")
        style_right_axis(axr, right["ylabel"], fixed)
    for xm in marks or []:
        for a in (ax, axd) if axd is not None else (ax,):
            a.axvline(xm, color="C3", ls="--", lw=0.8, alpha=0.5, zorder=0)
    if axd is not None:
        axd.set_ylabel(deriv_label)
        axd.set_xlabel(xlabel)
        axd.grid(True, alpha=GRID_ALPHA)
    else:
        ax.set_xlabel(xlabel)
    if norm is not None:
        add_colorbar(fig, [ax] + ([axd] if axd is not None else []), norm, cmap, param_label)
    draw_legend(ax, n, st, legend_head(st, common))
    return ax


def curves_table(curves: list, xname: str, xunit: str, yname: str, yunit: str) -> list:
    """Origin columns (long name, unit, comment, values) of the shown curves: x, y pairs."""
    cols = []
    for c in curves:
        leg = c.get("name", "")
        cols += [(xname, xunit, leg, np.asarray(c["x"], float)), (yname, yunit, leg, np.asarray(c["y"], float))]
        if c.get("err") is not None:
            cols.append((f"Δ{yname}", yunit, leg, np.asarray(c["err"], float)))
    return cols


def plot_dep(ax, dep: dict):
    """Values vs. parameter (right plot of a comparison). ``dep``: x, y, xlabel, ylabel, title,
    optional fit = dict(x, y, label), xlog, ylog."""
    x, y = np.asarray(dep["x"], float), np.asarray(dep["y"], float)
    o = np.argsort(x)
    ax.plot(x[o], y[o], "o" if dep.get("fit") else "o-", color="C0", lw=1.2)
    if dep.get("fit"):
        f = dep["fit"]
        ax.plot(f["x"], f["y"], "-", color="C3", lw=1.2, label=f["label"])
        ax.legend(fontsize=7)
    if dep.get("xlog"):
        ax.set_xscale("log")
    if dep.get("ylog"):
        ax.set_yscale("log")
    ax.set_xlabel(dep["xlabel"])
    ax.set_ylabel(dep["ylabel"])
    ax.set_title(dep.get("title", ""), fontsize=9)
    ax.grid(True, which="both", alpha=GRID_ALPHA)


DEP_MODES = {"value at x0": "at", "maximum": "max", "minimum": "min", "x of maximum": "xmax",
             "x of minimum": "xmin"}


def dep_values(curves: list, mode: str, x0: float | None = None):
    """(parameter, value) per curve with a parameter: y at x0 (interpolated), max / min of y,
    or the x position of the max / min. Curves without parameter or data are skipped."""
    px, py = [], []
    for c in curves:
        if c.get("p") is None:
            continue
        x, y = np.asarray(c["x"], float), np.asarray(c["y"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        x, y = x[ok], y[ok]
        if mode == "at":
            o = np.argsort(x)
            if x0 is None or not (x[o][0] <= x0 <= x[o][-1]):
                continue
            v = float(np.interp(x0, x[o], y[o]))
        elif mode == "max":
            v = float(y.max())
        elif mode == "min":
            v = float(y.min())
        elif mode == "xmax":
            v = float(x[int(np.argmax(y))])
        else:
            v = float(x[int(np.argmin(y))])
        px.append(float(c["p"]))
        py.append(v)
    return np.array(px), np.array(py)
