"""Global plot font sizes (plotstyle.set_fonts / FontFigure), synthetic figures only."""

import io

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from evalprog.core import plotstyle as ps
from evalprog.core.export import save_canvas, save_figure


@pytest.fixture(autouse=True)
def _auto_fonts():
    ps.set_fonts(label=0, tick=0, legend=0, title=0)
    yield
    ps.set_fonts(label=0, tick=0, legend=0, title=0)


def _figure():
    fig = ps.FontFigure(figsize=(6, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    x = np.linspace(0, 10, 50)
    ax.plot(x, x ** 2, label="a")
    ax.set_xlabel("B (T)", fontsize=8)
    ax.set_ylabel("R (Ω)", fontsize=8)
    ax.set_title("title", fontsize=9)
    ax.legend(fontsize=7, title="T = 10 K", title_fontsize=7)
    axr = ax.twinx()
    axr.plot(x, -x, color="r")
    axr.set_ylabel("right", fontsize=8)
    fig.suptitle("sup", fontsize=10)
    return fig, ax, axr


def _draw(fig):
    fig.savefig(io.BytesIO(), format="png", dpi=50)


def _sizes(fig, ax, axr):
    leg = ax.get_legend()
    return {"xlabel": ax.xaxis.label.get_fontsize(), "ylabel": ax.yaxis.label.get_fontsize(),
            "rlabel": axr.yaxis.label.get_fontsize(),
            "xtick": {t.get_fontsize() for t in ax.get_xticklabels()},
            "rtick": {t.get_fontsize() for t in axr.get_yticklabels()},
            "title": ax.title.get_fontsize(), "sup": fig._suptitle.get_fontsize(),
            "legend": {t.get_fontsize() for t in leg.get_texts()}, "legtitle": leg.get_title().get_fontsize()}


def test_auto_keeps_plot_sizes():
    fig, ax, axr = _figure()
    _draw(fig)
    s = _sizes(fig, ax, axr)
    assert s["xlabel"] == 8 and s["title"] == 9 and s["legend"] == {7} and s["sup"] == 10


def test_fonts_override_and_restore():
    fig, ax, axr = _figure()
    _draw(fig)
    tick0 = _sizes(fig, ax, axr)["xtick"]
    ps.set_fonts(label=15, tick=13, legend=11, title=17)
    _draw(fig)
    s = _sizes(fig, ax, axr)
    assert s["xlabel"] == s["ylabel"] == s["rlabel"] == 15
    assert s["xtick"] == s["rtick"] == {13}
    assert s["legend"] == {11} and s["legtitle"] == 11
    assert s["title"] == s["sup"] == 17
    # ticks created later (zoom) get the size too
    ax.set_xlim(0, 3)
    _draw(fig)
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {13}
    # back to automatic: the plot's own sizes come back
    ps.set_fonts(label=0, tick=0, legend=0, title=0)
    _draw(fig)
    s = _sizes(fig, ax, axr)
    assert s["xlabel"] == 8 and s["rlabel"] == 8 and s["title"] == 9 and s["sup"] == 10
    assert s["legend"] == {7} and s["legtitle"] == 7
    assert s["xtick"] == tick0


def test_partial_fonts_only_touch_chosen_elements():
    fig, ax, axr = _figure()
    ps.set_fonts(label=20)
    _draw(fig)
    s = _sizes(fig, ax, axr)
    assert s["xlabel"] == 20 and s["title"] == 9 and s["legend"] == {7}


def test_unknown_key():
    with pytest.raises(KeyError):
        ps.set_fonts(axis=12)


def test_colorbar_axes():
    fig = ps.FontFigure(figsize=(4, 3), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    im = ax.imshow(np.arange(12.0).reshape(3, 4))
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("z", fontsize=6)
    ps.set_fonts(label=14, tick=12)
    _draw(fig)
    assert cb.ax.yaxis.label.get_fontsize() == 14
    assert {t.get_fontsize() for t in cb.ax.get_yticklabels()} == {12}


def test_saved_figures_use_fonts(tmp_path):
    ps.set_fonts(label=18)
    seen = {}

    def draw(fig):
        ax = fig.add_subplot()
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x", fontsize=7)
        seen["ax"] = ax

    save_figure(tmp_path / "a.png", 50, draw)
    assert (tmp_path / "a.png").exists()
    assert seen["ax"].xaxis.label.get_fontsize() == 18

    fig, ax, axr = _figure()
    save_canvas(fig, tmp_path / "b.png", 50)
    assert ax.xaxis.label.get_fontsize() == 18


def test_bigger_fonts_still_fit_in_export_size(tmp_path):
    """Large fonts must not break constrained layout (labels inside the figure)."""
    fig, ax, axr = _figure()
    ps.set_fonts(label=24, tick=20, legend=18, title=24)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in (ax.xaxis.label, ax.yaxis.label, axr.yaxis.label):
        bb = t.get_window_extent(r)
        assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1
