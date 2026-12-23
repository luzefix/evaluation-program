"""Small renderings of the MAD system for the start page and the growth tab (from the Blender
model). A picture is read when its page is first shown, so it costs nothing before that."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel

FOLDER = Path(__file__).resolve().parent / "pictures"


class Picture(QLabel):
    """``name``.jpg at a fixed height (all renderings are 3:2)."""

    def __init__(self, name: str, height: int, tip: str = "", parent=None):
        super().__init__(parent)
        self.file = FOLDER / f"{name}.jpg"
        self._loaded = False
        self.setFixedSize(height * 3 // 2, height)
        self.setToolTip(tip)

    def showEvent(self, ev):
        if not self._loaded:
            self._loaded = True
            pix = QPixmap(str(self.file))
            if not pix.isNull():
                ratio = self.devicePixelRatioF()
                pix = pix.scaled(self.size() * ratio, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                pix.setDevicePixelRatio(ratio)
                self.setPixmap(pix)
        super().showEvent(ev)
