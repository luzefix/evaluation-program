"""Method help window: short texts with equations, rendered with matplotlib mathtext."""

from __future__ import annotations

import base64
import html
import io

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt

from .method_help_texts import HELP, PAGES

SCALE = 2          # render at 2x and show at half size: sharp on high-dpi screens


def equation_png(tex: str, color: str = "#000000") -> tuple[bytes, int]:
    """One equation as PNG bytes and its width in logical pixels."""
    fig = Figure()
    FigureCanvasAgg(fig)
    t = fig.text(0, 0, f"${tex}$", fontsize=12, color=color, math_fontfamily="cm")
    box = t.get_window_extent(fig.canvas.get_renderer())
    w, h = box.width / fig.dpi + 0.05, box.height / fig.dpi + 0.05
    fig.set_size_inches(w, h)
    t.set_position((0.02 / w, 0.025 / h))
    t.set_verticalalignment("bottom")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100 * SCALE, transparent=True)
    return buf.getvalue(), int(w * 100)


def equation_img(tex: str, color: str = "#000000") -> str:
    """One equation as an inline <img> (data URL)."""
    png, width = equation_png(tex, color)
    return f'<img src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}" width="{width}">'


def to_html(text: str, color: str = "#000000") -> str:
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().split("\n")
        heading = []
        while lines and lines[0].startswith("## "):
            heading.append(lines.pop(0)[3:])
        out += [f"<h3>{html.escape(h)}</h3>" for h in heading]
        if not lines:
            continue
        if lines[0] == "$$":
            out += [f'<p align="center">{equation_img(x, color)}</p>' for x in lines[1:] if x != "$$"]
        elif all(x.startswith("- ") for x in lines):
            out.append("<ul>" + "".join(f"<li>{html.escape(x[2:])}</li>" for x in lines) + "</ul>")
        else:
            out.append(f"<p>{html.escape(' '.join(lines))}</p>")
    return "".join(out)


def page_html(title: str, lang: str, color: str = "#000000") -> str:
    """Help of all methods of a page; '' if the page has none."""
    parts = []
    for key in PAGES.get(title, []):
        head, text = HELP[key][lang]
        parts.append(f"<h2>{html.escape(head)}</h2>{to_html(text, color)}")
    return "<hr>".join(parts)


def set_help(browser, title: str, lang: str, color: str = "#000000"):
    """Fill a QTextBrowser. The equation images are registered with their pixel ratio, so that they
    are sharp on normal and high-dpi screens (scaling by width= is not smoothed by Qt)."""
    import re

    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QImage, QTextDocument

    images = []

    def register(m):
        img = QImage.fromData(base64.b64decode(m.group(1)))
        ratio = max(browser.devicePixelRatioF(), 1.0)
        width = int(m.group(2))
        img = img.scaledToWidth(int(width * ratio), Qt.SmoothTransformation)
        img.setDevicePixelRatio(ratio)
        images.append(img)
        return f'<img src="eq{len(images) - 1}">'

    text = re.sub(r'<img src="data:image/png;base64,([^"]+)" width="(\d+)">', register,
                  page_html(title, lang, color))
    browser.clear()
    for i, img in enumerate(images):
        browser.document().addResource(QTextDocument.ImageResource, QUrl(f"eq{i}"), img)
    browser.setHtml(text)
