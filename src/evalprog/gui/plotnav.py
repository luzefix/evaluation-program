"""Mouse navigation for every matplotlib plot, as in the lock-in program:

* mouse wheel      zoom in / out around the cursor (Shift: x only, Ctrl: y only)
* drag             move the view (left button; middle or right button always)
* double-click     back to the full view

Plots in which the left button already does something (range selection, picking a fit
range, drawing an AFM profile, setting a marker) keep that: there the view moves with the
middle or right button. While the toolbar's zoom or pan tool is switched on, the toolbar
has the mouse. Every change goes into the toolbar's history, so ← / → / Home still work.
"""

from __future__ import annotations

import time

ZOOM_STEP = 1.2          # per wheel notch


class PlotNavigator:
    def __init__(self, canvas, toolbar):
        self.canvas = canvas
        self.toolbar = toolbar
        self._pan = None          # (button, [axes]) while dragging
        self._last_push = 0.0
        self._own = []
        for ev, fn in (("scroll_event", self._on_scroll), ("button_press_event", self._on_press),
                       ("motion_notify_event", self._on_motion), ("button_release_event", self._on_release)):
            self._own.append(fn)
            canvas.mpl_connect(ev, fn)

    # -------------------------------------------------------------- helpers
    def _toolbar_idle(self) -> bool:
        mode = getattr(self.toolbar, "mode", "")
        return getattr(mode, "name", "NONE") == "NONE" or str(mode) == ""

    def _left_is_taken(self) -> bool:
        """True if something else on this plot reacts to a left click (selectors, own handlers)."""
        fig = self.canvas.figure
        try:
            refs = list(self.canvas.callbacks.callbacks.get("button_press_event", {}).values())
        except Exception:
            return True
        for ref in refs:
            try:
                fn = ref()
            except TypeError:
                fn = ref
            if fn is None:
                continue
            owner = getattr(fn, "__self__", None)
            if owner is self or owner is fig or owner is self.toolbar:
                continue
            if fn in self._own:
                continue
            if owner is None and getattr(fn, "__module__", "").startswith("matplotlib."):
                continue          # matplotlib's own bookkeeping (key / mouse state)
            # an inactive selector (switched off by its tab) does not count
            if owner is not None and hasattr(owner, "get_active") and not owner.get_active():
                continue
            return True
        return False

    @staticmethod
    def _axes_at(event):
        fig = event.canvas.figure
        return [a for a in fig.get_axes()
                if a.get_navigate() and a.can_pan() and a.in_axes(event)]

    def _push(self, force=False):
        """Put the current view into the toolbar history (at most every 0.6 s while scrolling)."""
        now = time.monotonic()
        if force or now - self._last_push > 0.6:
            try:
                # the tab may have drawn new axes since the last push: start a fresh history
                cur = self.toolbar._nav_stack()
                if cur is None or set(cur) != set(self.canvas.figure.get_axes()):
                    self.toolbar.update()
                self.toolbar.push_current()
            except Exception:
                pass
        self._last_push = now

    # -------------------------------------------------------------- wheel zoom
    def _on_scroll(self, event):
        if not self._toolbar_idle() or event.x is None:
            return
        axes = self._axes_at(event)
        if not axes:
            return
        f = ZOOM_STEP ** (-event.step)          # up = zoom in
        key = (event.key or "").lower()
        zoom_x = "control" not in key and "ctrl" not in key
        zoom_y = "shift" not in key
        self._push()
        for ax in axes:
            inv = ax.transData.inverted()
            (x0, y0), (x1, y1) = ax.transData.transform([(ax.get_xlim()[0], ax.get_ylim()[0]),
                                                         (ax.get_xlim()[1], ax.get_ylim()[1])])
            cx, cy = event.x, event.y
            nx0, nx1 = (cx + (x0 - cx) * f, cx + (x1 - cx) * f) if zoom_x else (x0, x1)
            ny0, ny1 = (cy + (y0 - cy) * f, cy + (y1 - cy) * f) if zoom_y else (y0, y1)
            (dx0, dy0), (dx1, dy1) = inv.transform([(nx0, ny0), (nx1, ny1)])
            if zoom_x:
                ax.set_xlim(dx0, dx1)
            if zoom_y:
                ax.set_ylim(dy0, dy1)
        self.canvas.draw_idle()

    # -------------------------------------------------------------- drag to pan
    def _on_press(self, event):
        if not self._toolbar_idle() or event.x is None:
            return
        button = getattr(event.button, "value", event.button)
        if event.dblclick and (button == 2 or (button == 1 and not self._left_is_taken())):
            self._home()
            return
        if button not in (1, 2, 3) or (button == 1 and self._left_is_taken()):
            return
        axes = self._axes_at(event)
        if not axes:
            return
        self._push(force=True)
        for ax in axes:
            ax.start_pan(event.x, event.y, 1)     # 1 = matplotlib's "move" pan
        self._pan = (button, axes)
        self.canvas.setCursor(_cursor("closed"))

    def _on_motion(self, event):
        if self._pan is None or event.x is None:
            return
        for ax in self._pan[1]:
            ax.drag_pan(1, event.key, event.x, event.y)
        self.canvas.draw_idle()

    def _on_release(self, event):
        if self._pan is None:
            return
        for ax in self._pan[1]:
            try:
                ax.end_pan()
            except Exception:
                pass
        self._pan = None
        self.canvas.unsetCursor()
        try:
            self.toolbar.push_current()
        except Exception:
            pass

    def _home(self):
        try:
            self.toolbar.home()
        except Exception:
            for ax in self.canvas.figure.get_axes():
                ax.autoscale()
            self.canvas.draw_idle()


def _cursor(kind):
    from PySide6.QtCore import Qt
    return Qt.ClosedHandCursor if kind == "closed" else Qt.OpenHandCursor


HINT = ("Mouse wheel: zoom (Shift: x only, Ctrl: y only) · drag: move the view "
        "(middle / right button where the left one selects) · double-click: full view")
