"""SEM image on the left, 3D view and sample holder on the right, settings in the middle.

LamellaWidget is used in three places: on its own (MainWindow), as a tab of the evaluation program, and in
the lock-in program (LamellaDialog, opened from "Kontaktierung")."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import core as C, labbook as LB
from .holders import HOLDERS

LAM_COL = (90, 130, 235)
KIND_COL = {"I1": (220, 38, 38), "I2": (220, 38, 38), "V": (22, 163, 74), "unused": (148, 163, 184)}
KIND_TEXT = {"I1": "current I1 (+)", "I2": "current I2 (−)", "V": "voltage", "unused": "not used"}
IMAGES = "SEM images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)"


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray(rgb.astype(np.uint8))
    fmt = QImage.Format_RGBA8888 if a.shape[2] == 4 else QImage.Format_RGB888
    return QPixmap.fromImage(QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy())


class ImageView(QGraphicsView):
    """Image with overlay. Mouse wheel zooms, right or middle button drags the image."""
    clicked = Signal(float, float)                # column, row
    line = Signal(float, float, float, float)
    rect = Signal(float, float, float, float, bool)      # two corners, Shift pressed

    def __init__(self):
        super().__init__()
        self._sc = QGraphicsScene(self)          # keep a reference
        self.setScene(self._sc)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#1e293b"))
        self.base = self.scene().addPixmap(QPixmap())
        self.over = self.scene().addPixmap(QPixmap())
        self.marks = []
        self.line_mode = self.rect_mode = False
        self._start = self._item = self._pan = None

    def set_image(self, data):
        g = (data * 255).astype(np.uint8)
        self.base.setPixmap(to_pixmap(np.dstack([g] * 3)))
        self.over.setPixmap(QPixmap())
        self.setSceneRect(self.base.boundingRect())
        self.clear_line()
        self.fit()

    def fit(self):
        self.fitInView(self.base.boundingRect(), Qt.KeepAspectRatio)

    def clear_line(self):
        if self._item is not None:
            self.scene().removeItem(self._item)
        self._item = None

    def set_marks(self, marks):
        """marks: [(column, row, text, color)]"""
        for it in self.marks:
            self.scene().removeItem(it)
        self.marks = []
        for x, y, text, col in marks:
            t = self.scene().addText(text, QFont("Segoe UI", 11, QFont.Bold))
            t.setDefaultTextColor(QColor("white")); t.setFlag(t.GraphicsItemFlag.ItemIgnoresTransformations)
            t.setHtml(f"<span style='background-color: rgb{tuple(col)}; color: white;'>&nbsp;{text}&nbsp;</span>")
            t.setPos(x, y)
            self.marks.append(t)

    def wheelEvent(self, ev):
        f = 1.2 if ev.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def mousePressEvent(self, ev):
        p = self.mapToScene(ev.position().toPoint())
        if ev.button() in (Qt.RightButton, Qt.MiddleButton):
            self._pan = ev.position()
        elif ev.button() == Qt.LeftButton and (self.line_mode or self.rect_mode):
            self.clear_line()
            self._start = p
            pen = QPen(QColor("#facc15"), 2); pen.setCosmetic(True)
            self._item = self.scene().addRect(QRectF(p, p), pen) if self.rect_mode else \
                self.scene().addLine(p.x(), p.y(), p.x(), p.y(), pen)
        elif ev.button() == Qt.LeftButton:
            self.clicked.emit(p.x(), p.y())

    def mouseMoveEvent(self, ev):
        if self._pan is not None:
            d = ev.position() - self._pan
            self._pan = ev.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - d.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - d.y()))
        elif self._start is not None:
            p = self.mapToScene(ev.position().toPoint())
            if self.rect_mode:
                self._item.setRect(QRectF(self._start, p).normalized())
            else:
                self._item.setLine(self._start.x(), self._start.y(), p.x(), p.y())

    def mouseReleaseEvent(self, ev):
        self._pan = None
        if self._start is not None and ev.button() == Qt.LeftButton:
            s, p = self._start, self.mapToScene(ev.position().toPoint())
            self._start = None
            if math.hypot(p.x() - s.x(), p.y() - s.y()) >= 2:
                if self.rect_mode:
                    self.clear_line()
                    self.rect.emit(s.x(), s.y(), p.x(), p.y(), bool(ev.modifiers() & Qt.ShiftModifier))
                else:
                    self.line.emit(s.x(), s.y(), p.x(), p.y())


class ThicknessDialog(QDialog):
    """Thickness from a tilted view or from an edge-on view (before the lamella is laid down)."""
    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowTitle("Measure thickness")
        self.resize(1000, 720)
        self.img = C.load_image(path)
        self.t_nm = 0.0
        self.len_px = 0.0
        v = QVBoxLayout(self)
        self.view = ImageView(); self.view.line_mode = True
        v.addWidget(self.view, 1)
        self.mode = QComboBox()
        self.mode.addItem("Lamella lies flat, sample tilted", "tilted")
        self.mode.addItem("Lamella seen exactly edge-on (before laying it down)", "edge")
        self.tilt = QDoubleSpinBox(); self.tilt.setRange(0, 90); self.tilt.setSuffix(" °"); self.tilt.setDecimals(1)
        self.tilt.setValue(abs(self.img.tilt_deg or 52.0))
        self.corr = QCheckBox("Tilt correction was on in the microscope")
        self.corr.setChecked(bool(self.img.tilt_corrected))
        self.px = QDoubleSpinBox(); self.px.setRange(0, 1e5); self.px.setDecimals(4); self.px.setSuffix(" nm/px")
        self.px.setValue(self.img.px_nm)
        f = QFormLayout()
        f.addRow("View", self.mode); f.addRow("Tilt", self.tilt); f.addRow("", self.corr); f.addRow("Pixel size", self.px)
        v.addLayout(f)
        self.res = QLabel(); self.res.setWordWrap(True)
        v.addWidget(self.res)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept); self.bb.rejected.connect(self.reject)
        v.addWidget(self.bb)
        self.view.line.connect(self._line)
        self.mode.currentIndexChanged.connect(self._update); self.corr.toggled.connect(self._update)
        self.tilt.valueChanged.connect(self._update); self.px.valueChanged.connect(self._update)
        self.view.set_image(self.img.data)
        self._update()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.view.fit()

    def _line(self, x0, y0, x1, y1):
        self.len_px = math.hypot(x1 - x0, y1 - y0)
        self._update()

    def _update(self, *_):
        tilted = self.mode.currentData() == "tilted"
        self.tilt.setEnabled(tilted); self.corr.setEnabled(tilted)
        self.t_nm = 0.0
        hint = ("Draw a line across the side face, from its upper to its lower edge, along the tilt direction "
                "(perpendicular to the tilt axis, usually vertical in the image)." if tilted
                else "Draw a line across the lamella, perpendicular to its faces.")
        if self.img.tilt_deg is None and tilted:
            hint += " The file contains no tilt: check the angle."
        try:
            if self.len_px and self.px.value() > 0:
                self.t_nm = C.thickness_nm(self.len_px, self.px.value(), self.mode.currentData(), self.tilt.value(),
                                           self.corr.isChecked())
                hint = f"<b>Thickness {self.t_nm:.0f} nm</b> (line {self.len_px:.1f} px). " + hint
            elif self.len_px:
                hint = "<b>Pixel size is missing.</b> " + hint
        except ValueError as ex:
            hint = f"<b>{ex}</b>"
        self.res.setText(hint)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(self.t_nm > 0)


class GreyRange(QWidget):
    """Histogram of the image with two handles for the darkest and brightest grey value of a region."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(84)
        self.setToolTip("Drag the two lines, or drag between them to move the whole range")
        self.lo, self.hi = 0.4, 0.6
        self.hist = np.zeros(128)
        self._drag = None

    def set_image(self, sm):
        h = np.histogram(sm, 128, (0, 1))[0].astype(float)
        self.hist = np.sqrt(h / max(h.max(), 1))          # square root: small regions stay visible
        self.update()

    def set_range(self, lo, hi):
        self.lo, self.hi = max(0.0, lo), min(1.0, hi)
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        w, h = self.width(), self.height() - 14
        p.fillRect(self.rect(), QColor("white"))
        for i, v in enumerate(self.hist):
            x0, x1 = int(i * w / 128), int((i + 1) * w / 128)
            on = self.lo <= (i + 0.5) / 128 <= self.hi
            p.fillRect(x0, int(h - v * h), x1 - x0, int(v * h) + 1, QColor("#0ea5e9" if on else "#cbd5e1"))
        for x in range(w):                                # the grey values themselves
            g = int(255 * x / w)
            p.fillRect(x, h, 1, 14, QColor(g, g, g))
        p.setPen(QPen(QColor("#dc2626"), 2))
        for v in (self.lo, self.hi):
            x = min(w - 1, max(1, int(v * w)))
            p.drawLine(x, 0, x, self.height())

    def mousePressEvent(self, ev):
        v = ev.position().x() / self.width()
        near = 8 / self.width()
        d = {"lo": abs(v - self.lo), "hi": abs(v - self.hi)}
        k = min(d, key=d.get)
        self._drag = (k if d[k] <= near or not self.lo < v < self.hi else "both", v, self.lo, self.hi)

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        k, v0, lo, hi = self._drag
        d = min(1.0, max(0.0, ev.position().x() / self.width())) - v0
        if k == "both":
            d = min(1 - hi, max(-lo, d))
            self.lo, self.hi = lo + d, hi + d
        elif k == "lo":
            self.lo = min(self.hi - 0.01, max(0.0, lo + d))
        else:
            self.hi = max(self.lo + 0.01, min(1.0, hi + d))
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, ev):
        self._drag = None


class View3D(QWidget):
    """Height-map view. Left drag rotates, wheel zooms, click picks."""
    picked = Signal(float, float)                 # column, row in the image

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 260)
        self.az, self.el, self.zoom, self.exag = 25.0, 40.0, 1.0, 1.0
        self.data = None
        self._pm = self._pick = self._press = None
        self._moved = False
        self._fine = QTimer(self); self._fine.setSingleShot(True); self._fine.setInterval(150)
        self._fine.timeout.connect(lambda: self.redraw(1))

    def set_model(self, height, rgb, step):
        """height in pixels of the reduced map; step = image pixels per map pixel."""
        self.data = (height, rgb, step)
        self.redraw(1)

    def redraw(self, coarse=1):
        if self.data is None:
            return
        h, rgb, _ = self.data
        size = (max(50, self.width() // coarse), max(50, self.height() // coarse))
        im, self._pick = C.render(h * self.exag, rgb, self.az, self.el, size, self.zoom)
        self._pm = to_pixmap(im)
        self.update()

    def resizeEvent(self, ev):
        self._fine.start()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(244, 244, 244))
        if self._pm is None:
            p.drawText(self.rect(), Qt.AlignCenter, "Mark the lamella to see the 3D model")
            return
        p.drawPixmap(self.rect(), self._pm)
        p.setPen(QColor("#64748b"))
        p.drawText(8, 18, f"thickness ×{self.exag:g} · drag = rotate · wheel = zoom · click = pick contact")

    def mousePressEvent(self, ev):
        self._press, self._moved = ev.position(), False

    def mouseMoveEvent(self, ev):
        if self._press is None:
            return
        d = ev.position() - self._press
        if not self._moved and abs(d.x()) + abs(d.y()) < 4:
            return
        self._moved, self._press = True, ev.position()
        self.az = (self.az - d.x() * 0.5) % 360
        self.el = min(89.0, max(8.0, self.el + d.y() * 0.4))
        self.redraw(2)
        self._fine.start()

    def mouseReleaseEvent(self, ev):
        if self._press is not None and not self._moved and self._pick is not None:
            H, W = self._pick.shape
            y, x = int(ev.position().y() * H / self.height()), int(ev.position().x() * W / self.width())
            i = self._pick[y, x] if 0 <= y < H and 0 <= x < W else -1
            if i >= 0:
                h, _, step = self.data
                self.picked.emit(float(i % h.shape[1] + 0.5) * step, float(i // h.shape[1] + 0.5) * step)
        self._press = None

    def wheelEvent(self, ev):
        self.zoom = min(12.0, max(0.4, self.zoom * (1.15 if ev.angleDelta().y() > 0 else 1 / 1.15)))
        self.redraw(2)
        self._fine.start()


class HolderView(QGraphicsView):
    """Sample holder with its pads; the lamella is drawn enlarged in the middle."""
    contact = Signal(int)
    pad = Signal(int)
    MM = 20.0

    def __init__(self):
        super().__init__()
        self._sc = QGraphicsScene(self)          # keep a reference
        self.setScene(self._sc)
        self.setRenderHint(QPainter.Antialiasing); self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("white"))
        self.pads, self.cpos = {}, {}

    def draw(self, holder, rgba, contacts, names, centers, rot, sel):
        sc, mm = self.scene(), self.MM
        sc.clear()
        self.pads, self.cpos = {}, {}
        if not holder:
            return
        bw, bh = holder.get("board", (23.0, 23.0))
        shape = sc.addRect if "board" in holder else sc.addEllipse
        shape(QRectF(-bw / 2 * mm, -bh / 2 * mm, bw * mm, bh * mm), QPen(QColor("#a16207"), 2), QBrush(QColor("#dcfce7")))
        aw, ah = holder["area"]
        sc.addRect(QRectF(-aw / 2 * mm, -ah / 2 * mm, aw * mm, ah * mm), QPen(QColor("#94a3b8"), 1, Qt.DashLine))
        used = {}
        for c in contacts:
            if c.pad is not None and names.get(c.label):
                used.setdefault(c.pad, []).append(names[c.label])
        for p, (x, y) in holder["pads"].items():
            self.pads[p] = QPointF(x * mm, -y * mm)
            col = "#e2e8f0" if p in holder.get("therm", []) else "#fde68a" if p in used else "white"
            sc.addRect(QRectF(x * mm - 13, -y * mm - 13, 26, 26), QPen(QColor("#334155"), 1.3), QBrush(QColor(col)))
            t = sc.addText(str(p), QFont("Segoe UI", 9, QFont.Bold)); b = t.boundingRect()
            t.setPos(x * mm - b.width() / 2, -y * mm - b.height() / 2)
            txt = ", ".join(used.get(p, [])) or ("Therm." if p in holder.get("therm", []) else holder.get("silk", {}).get(p, ""))
            if txt:
                r = math.hypot(x, y) or 1
                t = sc.addText(txt, QFont("Segoe UI", 8)); b = t.boundingRect()
                t.setDefaultTextColor(QColor("#b91c1c" if p in used else "#64748b"))
                t.setPos(x * mm + x / r * 28 - b.width() / 2, -y * mm - y / r * 28 - b.height() / 2)
        if rgba is not None:
            h, w = rgba.shape[:2]
            s = 0.92 * min(aw, ah) * mm / math.hypot(h, w)
            it = sc.addPixmap(to_pixmap(rgba))
            it.setTransformationMode(Qt.SmoothTransformation)
            it.setOffset(-w / 2, -h / 2); it.setScale(s); it.setRotation(-rot)
            for c in contacts:
                if c.label not in centers:
                    continue
                r, cc = centers[c.label]
                q = it.mapToScene(QPointF(cc - w / 2, r - h / 2))
                self.cpos[c.label] = q
                col = QColor(*KIND_COL[c.kind])
                if c.pad in self.pads and names.get(c.label):
                    ln = sc.addLine(q.x(), q.y(), self.pads[c.pad].x(), self.pads[c.pad].y(), QPen(col, 2)); ln.setZValue(1)
                pen = QPen(QColor("#f59e0b"), 4) if sel == c.label else QPen(QColor("#334155"), 1)
                d = sc.addEllipse(QRectF(q.x() - 7, q.y() - 7, 14, 14), pen, QBrush(col)); d.setZValue(2)
                if names.get(c.label):
                    t = sc.addText(names[c.label], QFont("Segoe UI", 9, QFont.Bold)); t.setPos(q.x() + 5, q.y() - 22); t.setZValue(3)
        self.fit()

    def fit(self):
        r = self.scene().itemsBoundingRect().adjusted(-8, -8, 8, 8)
        self.setSceneRect(r); self.fitInView(r, Qt.KeepAspectRatio)

    def resizeEvent(self, ev):
        super().resizeEvent(ev); self.fit()

    def mousePressEvent(self, ev):
        q = self.mapToScene(ev.position().toPoint())
        for sig, items, rad in ((self.contact, self.cpos, 12), (self.pad, self.pads, 18)):
            near = min(((math.hypot(p.x() - q.x(), p.y() - q.y()), k) for k, p in items.items()), default=None)
            if near and near[0] <= rad:
                sig.emit(near[1])
                return


class LamellaWidget(QWidget):
    """holders: sample holders of the calling program (default: the copy in holders.py).
    on_apply(wiring dict): if given, "Use this wiring" hands the result over instead of writing a file.
    labbook: labbook.LabBook of the calling program; without it the lab book buttons are not shown."""
    message = Signal(str)

    def __init__(self, parent=None, holders=None, on_apply=None, labbook=None):
        super().__init__(parent)
        self.settings = QSettings("evalprog", "lamella3d")
        self.on_apply = on_apply
        self.labbook = labbook
        self.img = None
        self.contacts: list[C.Contact] = []
        self.geo = C.Geometry()
        self._geo_key = None
        self.sel = None
        self.undo_stack = []
        self.last = None                          # (tool, seed, labels before) for the tolerance slider
        self._busy = False
        self.ranges = {}                          # "lamella" / "contact" -> chosen grey range
        self._drag_timer = QTimer(self); self._drag_timer.setSingleShot(True); self._drag_timer.setInterval(60)
        self._drag_timer.timeout.connect(self._range_apply)
        self.holders = HOLDERS if holders is None else holders
        self.lockin_dir = C.find_lockin(os.path.dirname(__file__))
        self._ui()
        self._enable()

    def start(self, name="", holder=None):
        """Sample name and holder of the calling program; they stay when an image is opened."""
        self.given_name = name
        self.name.setText(name)
        self.holder.setCurrentIndex(max(0, self.holder.findData(holder)))

    # --- window -------------------------------------------------------------------------------------
    def msg(self, text):
        self.status.setText(text)
        self.message.emit(text)

    def _ui(self):
        for key, cb in ((QKeySequence.Undo, self.undo), (QKeySequence.Save, self.save_project)):
            QShortcut(QKeySequence(key), self, cb, context=Qt.WidgetWithChildrenShortcut)
        panel = QWidget(); v = QVBoxLayout(panel)
        # 1 image
        g = QGroupBox("1 · SEM image (top view)"); f = QVBoxLayout(g)
        h = QHBoxLayout()
        for text, cb, tip in (("Open image…", self.open_image, "Untilted top view of the lamella"),
                              ("Open model…", self.open_project, "Saved model (.lam3d)"),
                              ("Save model…", self.save_project, "With the image, or small without it for the lab book")):
            b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(lambda _=False, cb=cb: cb()); h.addWidget(b)
        f.addLayout(h)
        if self.labbook:
            h = QHBoxLayout()
            b = QPushButton("Load from lab book…"); b.clicked.connect(lambda: LB.load_model(self, self.labbook))
            b.setToolTip("Model attached to the lab book entry of the sample"); h.addWidget(b)
            if self.labbook.save:
                b = QPushButton("Save to lab book…"); b.clicked.connect(lambda: LB.save_model(self, self.labbook))
                b.setToolTip("Attaches model and picture to the entry of the sample; the lock-in program can load it there")
                h.addWidget(b)
            f.addLayout(h)
        h = QHBoxLayout()
        self.px = QDoubleSpinBox(); self.px.setRange(0, 1e5); self.px.setDecimals(4); self.px.setSuffix(" nm/px")
        self.px.setSpecialValueText("unknown"); self.px.valueChanged.connect(self._px_changed)
        self.b_scale = QPushButton("From scale bar"); self.b_scale.setCheckable(True)
        self.b_scale.setToolTip("Draw a line along the scale bar in the image and enter its length")
        h.addWidget(QLabel("Pixel size")); h.addWidget(self.px, 1); h.addWidget(self.b_scale); f.addLayout(h)
        v.addWidget(g)
        # 2 regions
        g = QGroupBox("2 · Mark regions"); f = QVBoxLayout(g); self.g_reg = g
        h = QHBoxLayout(); self.tools = QButtonGroup(self)
        tips = {"Lamella": "Click on the lamella. Further clicks add more parts.",
                "New contact": "Each click creates one contact.",
                "Add to contact": "Adds the clicked area to the selected contact.",
                "Draw contact": "Drag a rectangle over a contact, for contacts with the same grey as the lamella. "
                                "With Shift it is added to the selected contact.",
                "Draw lamella": "Drag a rectangle that belongs to the lamella, for example across a measurement line "
                                "or text burned into the image.",
                "Remove line": "Draw along a straight measurement line in the image; it is replaced by its surroundings.",
                "Cut": "Draw a line that separates regions, for example a FIB cut that was not recognised.",
                "Erase": "Click on a region to remove it.",
                "Select": "Click on a contact to select it."}
        self.tool_names = list(tips)
        grid = [QHBoxLayout(), QHBoxLayout(), QHBoxLayout()]
        for i, (t, tip) in enumerate(tips.items()):
            b = QPushButton(t); b.setCheckable(True); b.setToolTip(tip); self.tools.addButton(b, i); grid[i // 3].addWidget(b)
        self.tools.button(0).setChecked(True)
        self.tools.idToggled.connect(lambda *_: self._mode())
        self.b_scale.toggled.connect(lambda *_: self._mode())
        for x in grid:
            f.addLayout(x)
        h = QHBoxLayout(); self.tol = QSlider(Qt.Horizontal); self.tol.setRange(1, 60); self.tol.setValue(12)
        self.l_tol = QLabel("12 %"); self.tol.setToolTip("Allowed grey value difference; also changes the last clicked area")
        self.tol.valueChanged.connect(self._tol_changed)
        h.addWidget(QLabel("Grey tolerance")); h.addWidget(self.tol, 1); h.addWidget(self.l_tol); f.addLayout(h)
        self.grey = GreyRange(); self.grey.changed.connect(self._range_changed); f.addWidget(self.grey)
        self.keep = QCheckBox("Use this grey range for every click")
        self.keep.setToolTip("Off: the range follows from the clicked spot and the tolerance.\n"
                             "On: you choose the range; it is kept separately for the lamella and the contacts.\n"
                             "Everything in the range is shown in cyan.")
        self.keep.toggled.connect(self._keep_toggled); f.addWidget(self.keep)
        v.addWidget(g)
        # 3 thickness
        g = QGroupBox("3 · Thickness"); h = QHBoxLayout(g); self.g_thick = g
        self.thick = QDoubleSpinBox(); self.thick.setRange(0, 1e6); self.thick.setDecimals(0); self.thick.setSuffix(" nm")
        self.thick.valueChanged.connect(lambda *_: self.refresh())
        b = QPushButton("Measure in image…"); b.clicked.connect(self.measure_thickness)
        b.setToolTip("Tilted view of the lamella, or edge-on view before it was laid down")
        h.addWidget(self.thick, 1); h.addWidget(b)
        v.addWidget(g)
        # 4 contacts
        g = QGroupBox("4 · Contacts and pads"); f = QVBoxLayout(g); self.g_con = g
        h = QHBoxLayout(); self.name = QLineEdit(); self.name.setPlaceholderText("Sample name")
        h.addWidget(QLabel("Sample")); h.addWidget(self.name, 1); f.addLayout(h)
        h = QHBoxLayout(); self.holder = QComboBox()
        for k, d in self.holders.items():
            self.holder.addItem(d["name"], k)
        self.holder.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.holder.setMinimumContentsLength(12)
        self.holder.currentIndexChanged.connect(self._holder_changed)
        self.rot = QDoubleSpinBox(); self.rot.setRange(-180, 180); self.rot.setDecimals(1); self.rot.setSuffix(" °")
        self.rot.setSingleStep(5); self.rot.setToolTip("Rotation of the SEM image on the holder, counter-clockwise from above")
        self.rot.valueChanged.connect(lambda *_: self.refresh())
        h.addWidget(self.holder, 1); h.addWidget(QLabel("Rotation")); h.addWidget(self.rot); f.addLayout(h)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(["Name", "Use as", "Pad"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(190); self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows); self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.cellClicked.connect(lambda r, _c: self.select(self.contacts[r].label))
        f.addWidget(self.table)
        f.addWidget(self._hint("Click a contact (image, 3D, holder or table), then its pad. The next contact follows by itself."))
        v.addWidget(g, 1)
        # 5 result
        g = QGroupBox("5 · Result"); f = QVBoxLayout(g); self.g_res = g
        self.res = QLabel(); self.res.setWordWrap(True); self.res.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addWidget(self.res)
        if self.on_apply:
            b = QPushButton("Use this wiring"); b.clicked.connect(self._apply)
            b.setToolTip("Fills the Kontaktierung tab. Nothing is applied until you check it and click Übernehmen there.")
            f.addWidget(b)
        b = QPushButton("Save for lock-in program…"); b.clicked.connect(lambda: self.export())
        b.setToolTip("Writes a wiring file. In the lock-in program: Kontaktierung → Laden …, check, Übernehmen.")
        f.addWidget(b); v.addWidget(g)

        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(panel); sa.setMinimumWidth(400)
        self.view = ImageView(); self.view.clicked.connect(self.click); self.view.line.connect(self._line)
        self.view.rect.connect(self._rect)
        self.v3d = View3D(); self.v3d.picked.connect(self._pick_xy)
        self.hview = HolderView(); self.hview.contact.connect(self.select); self.hview.pad.connect(self.assign_pad)
        w3 = QWidget(); l3 = QVBoxLayout(w3); l3.setContentsMargins(0, 0, 0, 0); l3.addWidget(self.v3d, 1)
        h = QHBoxLayout(); self.exag = QSlider(Qt.Horizontal); self.exag.setRange(1, 20)
        self.exag.setToolTip("Exaggerates the thickness in the 3D view only")
        self.exag.valueChanged.connect(self._exag)
        h.addWidget(QLabel("Exaggerate thickness")); h.addWidget(self.exag, 1); l3.addLayout(h)
        right = QSplitter(Qt.Vertical); right.addWidget(w3); right.addWidget(self.hview); right.setSizes([430, 430])
        sp = QSplitter(); sp.addWidget(self.view); sp.addWidget(sa); sp.addWidget(right); sp.setSizes([620, 410, 470])
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setStyleSheet("color: #64748b;")
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(sp, 1); lay.addWidget(self.status)

    @staticmethod
    def _hint(text):
        w = QLabel(text); w.setWordWrap(True); w.setStyleSheet("color: #64748b;")
        return w

    def _enable(self):
        for g in (self.g_reg, self.g_thick, self.g_con, self.g_res, self.b_scale):
            g.setEnabled(self.img is not None)

    def tool(self):
        return self.tool_names[self.tools.checkedId()]

    def _mode(self):
        self.view.clear_line()
        self.view.line_mode = self.b_scale.isChecked() or self.tool() in ("Cut", "Remove line")
        self.view.rect_mode = self.tool().startswith("Draw") and not self.b_scale.isChecked()
        if self.keep.isChecked() and self.tool() in ("Lamella", "New contact", "Add to contact"):
            if self.last and (self.last[0] == C.LAMELLA) != (self.tool() == "Lamella"):
                self.last = None                  # the handles must not change the other material any more
            if self._material() in self.ranges:
                self.grey.set_range(*self.ranges[self._material()])
            self.refresh()

    # --- files --------------------------------------------------------------------------------------
    def _dir(self):
        return self.settings.value("dir", "")

    def open_image(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open SEM image", self._dir(), IMAGES)
        if not path:
            return
        try:
            img = C.load_image(path)
        except Exception as ex:
            QMessageBox.warning(self, "Open SEM image", f"The image cannot be read: {ex}")
            return
        self.settings.setValue("dir", os.path.dirname(path))
        z = np.zeros(img.data.shape, np.uint8)
        self._set(img, z, z.astype(bool), [], {"name": getattr(self, "given_name", "") or os.path.splitext(os.path.basename(path))[0],
                                                "holder": self.holder.currentData()})
        t = img.tilt_deg
        if t is not None and abs(t) > 3 and not img.tilt_corrected:
            QMessageBox.information(self, "Tilted image", f"This image was taken at {t:.1f}° tilt without tilt correction. "
                                    "Lengths along the tilt direction are too short. Use an untilted image as top view.")

    def _set(self, img, labels, cuts, contacts, p):
        self.img, self.labels, self.cuts, self.contacts = img, labels, cuts, contacts
        self.sm = C.smooth(img.data)
        self.grey.set_image(self.sm)
        self.ranges = {}
        self.sel = self.last = None
        self.undo_stack = []
        self._busy = True
        self.px.setValue(img.px_nm); self.thick.setValue(p.get("thickness_nm", 0)); self.rot.setValue(p.get("rot", 0))
        self.name.setText(p.get("name", "")); self.holder.setCurrentIndex(max(0, self.holder.findData(p.get("holder"))))
        self._busy = False
        self.view.set_image(img.data)
        self._enable()
        self.refresh()

    def save_project(self, path=None, with_image=None):
        if self.img is None:
            return
        full, small = "Model with SEM image (*.lam3d)", "Model only, small, for the lab book (*.lam3d)"
        if not path:
            path, flt = QFileDialog.getSaveFileName(self, "Save model", os.path.join(self._dir(), self.name.text() + ".lam3d"),
                                                    f"{full};;{small}")
            with_image = flt != small
        if path:
            C.save_project(path, self.img, self.labels, self.cuts, self.contacts,
                           {"thickness_nm": self.thick.value(), "rot": self.rot.value(), "name": self.name.text(),
                            "holder": self.holder.currentData()}, with_image is not False)
            self.msg(f"Saved: {path} ({os.path.getsize(path) / 1000:.0f} kB)")

    def open_project(self, p=None):
        if not p:
            p, _ = QFileDialog.getOpenFileName(self, "Open model", self._dir(), "Lamella model (*.lam3d)")
        if p:
            try:
                self._set(*C.load_project(p))
            except Exception as ex:
                QMessageBox.warning(self, "Open model", f"The file cannot be read: {ex}")

    def wiring(self):
        """Result in the format of the lock-in program, None (with a message) if I1/I2 are missing."""
        if len([n for n in self.geo.names.values() if n in ("I1", "I2")]) < 2 or not self.geo.total_um:
            QMessageBox.information(self, "Save for lock-in program", "\n".join(self.geo.warnings) or "No contacts yet.")
            return None
        return C.wiring_dict(self.name.text().strip(), self.geo, self.contacts, self.thick.value(),
                             self.holder.currentData() or "puck", self.rot.value())

    def _apply(self):
        d = self.wiring()
        if d:
            self.on_apply(d)

    def export(self, path=None):
        """Wiring file for the lock-in program. Nothing is sent to an instrument."""
        d = self.wiring()
        if d is None:
            return
        name = d["samples"][0]["name"]
        if not path:
            folder = os.path.join(self.lockin_dir, "wirings") if self.lockin_dir else self._dir()
            safe = "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in name) or "lamella"
            path, _ = QFileDialog.getSaveFileName(self, "Save for lock-in program", os.path.join(folder, safe + "_SEM.yaml"),
                                                  "Wiring (*.yaml)")
        if not path:
            return
        C.write_wiring(path, d, os.path.basename(self.img.path))
        self.msg(f"Saved: {path}. In the lock-in program: Kontaktierung → Laden …, check, Übernehmen.")

    # --- regions ------------------------------------------------------------------------------------
    def _push(self):
        self.undo_stack = self.undo_stack[-19:] + [(self.labels.copy(), self.cuts.copy(),
                                                   [C.Contact(**vars(c)) for c in self.contacts], self.sel,
                                                   self.img.data)]

    def undo(self):
        if self.undo_stack:
            self.labels, self.cuts, self.contacts, self.sel, data = self.undo_stack.pop()
            self._set_data(data)
            self.last = None
            self.refresh()

    def _set_data(self, data):
        if data is not self.img.data:
            self.img.data, self.sm = data, C.smooth(data)
            g = (data * 255).astype(np.uint8)
            self.view.base.setPixmap(to_pixmap(np.dstack([g] * 3)))
            self.grey.set_image(self.sm)

    def click(self, x, y):
        if self.img is None:
            return
        r, c = int(y), int(x)
        if not (0 <= r < self.labels.shape[0] and 0 <= c < self.labels.shape[1]):
            return
        tool, lab = self.tool(), int(self.labels[r, c])
        if tool == "Select" or (lab > C.LAMELLA and tool in ("Lamella", "New contact")):
            self.select(lab)
        elif tool == "Erase":
            if lab:
                self._push()
                self.labels[self.labels == lab] = 0
                self.contacts = [k for k in self.contacts if k.label != lab]
                self.sel = None if self.sel == lab else self.sel
                self.last = None
                self.refresh()
        elif tool == "Add to contact" and self.sel is None:
            self.msg("Select a contact first.")
        else:
            if lab:
                self.msg("This area is already marked. Erase it first.")
                return
            target = {"Lamella": C.LAMELLA, "Add to contact": self.sel}.get(tool)
            if target is None:
                target = self._free_label()
                if target is None:
                    return
            if self.keep.isChecked():
                if not self.grey.lo <= self.sm[r, c] <= self.grey.hi:
                    self.msg(f"This spot (grey {self.sm[r, c] * 100:.0f} %) is outside the chosen "
                                                 "range.")
                    return
                self.ranges[self._material()] = (self.grey.lo, self.grey.hi)
            else:
                self._range_from_seed((r, c))
            self._push()
            if tool == "New contact":
                self._add_contact(target)
            self.last = (target, (r, c), self.labels.copy())
            self._regrow()

    def _free_label(self):
        return next((i for i in range(2, 256) if i not in {k.label for k in self.contacts}), None)

    def _add_contact(self, label):
        used = {k.kind for k in self.contacts}
        self.contacts.append(C.Contact(label, "I1" if "I1" not in used else "I2" if "I2" not in used else "V"))
        self.sel = label

    def _rect(self, x0, y0, x1, y1, shift):
        """A contact lies on top of the lamella and replaces it; lamella only fills what is not marked yet."""
        if self.img is None:
            return
        h, w = self.labels.shape
        sl = (slice(max(0, int(min(y0, y1))), min(h, int(max(y0, y1)) + 1)),
              slice(max(0, int(min(x0, x1))), min(w, int(max(x0, x1)) + 1)))
        part = self.labels[sl]                    # a view: assignments change self.labels
        if not part.size:
            return
        self._push()
        self.last = None
        if self.tool() == "Draw lamella":
            part[part == 0] = C.LAMELLA
            self.cuts[sl] = False
        else:
            label = self.sel if shift and self.sel else self._free_label()
            if label is None:
                return
            if label != self.sel or not shift:
                self._add_contact(label)
            part[part <= C.LAMELLA] = label
        self.refresh()

    def _regrow(self):
        target, seed, before = self.last
        m = C.grow(self.sm, seed, self.grey.lo, self.grey.hi, (before != 0) | self.cuts)
        self.labels = before.copy()
        self.labels[m] = target
        self.refresh()

    def _tol_changed(self, v):
        self.l_tol.setText(f"{v} %")
        if self.last:
            self._range_from_seed(self.last[1])
            self._regrow()

    def _material(self):
        return "lamella" if self.tool() == "Lamella" else "contact"

    def _range_from_seed(self, seed):
        g, t = C.grey_at(self.sm, seed), self.tol.value() / 100
        self.grey.set_range(g - t, g + t)

    def _keep_toggled(self, on):
        self.tol.setEnabled(not on)
        if on:
            self.ranges[self._material()] = (self.grey.lo, self.grey.hi)
        self.refresh()

    def _range_changed(self):
        if self.img is not None and not self._drag_timer.isActive():
            self._drag_timer.start()

    def _range_apply(self):
        """Handles moved: the last clicked area follows."""
        if self.keep.isChecked():
            self.ranges[self._material()] = (self.grey.lo, self.grey.hi)
        self._regrow() if self.last else self.refresh()

    def _line(self, x0, y0, x1, y1):
        n = math.hypot(x1 - x0, y1 - y0)
        if self.b_scale.isChecked():
            um, ok = QInputDialog.getDouble(self, "Scale", "Length of the line in µm:", 5.0, 0.0001, 1e5, 4)
            self.b_scale.setChecked(False)
            if ok:
                self.px.setValue(um * 1000 / n)
            return
        self._push()
        if self.tool() == "Remove line":
            self.view.clear_line()
            self._set_data(C.remove_line(self.img.data, (x0, y0), (x1, y1)))
            self.last = None
            self.refresh()
            return
        t = np.linspace(0, 1, int(n * 2) + 2)
        r, c = np.rint(y0 + (y1 - y0) * t).astype(int), np.rint(x0 + (x1 - x0) * t).astype(int)
        for dr in (0, 1):
            for dc in (0, 1):
                rr, cc = r + dr, c + dc
                ok = (rr >= 0) & (cc >= 0) & (rr < self.cuts.shape[0]) & (cc < self.cuts.shape[1])
                self.cuts[rr[ok], cc[ok]] = True
        self.view.clear_line()
        self.labels[self.cuts] = 0
        if self.last:
            self.last[2][self.cuts] = 0
        self._regrow() if self.last else self.refresh()

    def _px_changed(self, v):
        if self.img is not None and not self._busy:
            self.img.px_nm = v
            self.refresh()

    def measure_thickness(self):
        p, _ = QFileDialog.getOpenFileName(self, "Tilted or edge-on image", self._dir(), IMAGES)
        if not p:
            return
        try:
            dlg = ThicknessDialog(self, p)
        except Exception as ex:
            QMessageBox.warning(self, "Measure thickness", f"The image cannot be read: {ex}")
            return
        if dlg.exec() == QDialog.Accepted:
            self.thick.setValue(dlg.t_nm)

    # --- contacts -----------------------------------------------------------------------------------
    def _pick_xy(self, x, y):
        r, c = int(y), int(x)
        if 0 <= r < self.labels.shape[0] and 0 <= c < self.labels.shape[1]:
            self.select(int(self.labels[r, c]))

    def select(self, label):
        self.sel = label if any(c.label == label for c in self.contacts) else None
        self.refresh()

    def set_kind(self, label, kind):
        """I1 and I2 exist once: the previous one becomes a voltage contact."""
        self._push()
        for c in self.contacts:
            if c.label == label:
                c.kind = kind
            elif kind in ("I1", "I2") and c.kind == kind:
                c.kind = "V"
        self.refresh()

    def assign_pad(self, pad):
        cur = next((c for c in self.contacts if c.label == self.sel), None)
        if cur is None:
            self.msg("Select a contact first, then its pad.")
            return
        self._push()
        for c in self.contacts:                   # one contact per pad: swap
            if c is not cur and c.pad == pad:
                c.pad = cur.pad
        cur.pad = pad
        i = self.contacts.index(cur)
        nxt = [c for c in self.contacts[i + 1:] + self.contacts[:i] if c.pad is None and c.kind != "unused"]
        self.sel = nxt[0].label if nxt else None
        self.refresh()

    def _holder_changed(self, *_):
        if self._busy:
            return
        pads = self.holders.get(self.holder.currentData(), {}).get("pads", {})
        for c in self.contacts:
            if c.pad not in pads:
                c.pad = None
        self.refresh()

    def _fill_table(self):
        pads = self.holders.get(self.holder.currentData(), {}).get("pads", {})
        key = ([c.label for c in self.contacts], sorted(pads))
        if key != getattr(self, "_table_key", None):       # rebuild only if contacts or pads changed
            self._table_key = key
            for r in range(self.table.rowCount()):
                for col in (1, 2):
                    if self.table.cellWidget(r, col):
                        self.table.cellWidget(r, col).hide()
            self.table.setRowCount(0)
            self.table.setRowCount(len(self.contacts))
            for r, c in enumerate(self.contacts):
                k = QComboBox()
                for kind in C.KINDS:
                    k.addItem(KIND_TEXT[kind], kind)
                k.activated.connect(lambda _i, w=k, l=c.label: self.set_kind(l, w.currentData()))
                p = QComboBox(); p.addItem("–", None)
                for n in sorted(pads):
                    p.addItem(str(n), n)
                p.activated.connect(lambda _i, w=p, l=c.label: self._pad_combo(l, w.currentData()))
                self.table.setCellWidget(r, 1, k); self.table.setCellWidget(r, 2, p)
        for r, c in enumerate(self.contacts):
            self.table.setItem(r, 0, QTableWidgetItem(self.geo.names.get(c.label, f"({c.label - 1})")))
            k, p = self.table.cellWidget(r, 1), self.table.cellWidget(r, 2)
            k.setCurrentIndex(k.findData(c.kind)); p.setCurrentIndex(max(0, p.findData(c.pad)))
        row = next((r for r, c in enumerate(self.contacts) if c.label == self.sel), -1)
        self.table.selectRow(row) if row >= 0 else self.table.clearSelection()

    def _pad_combo(self, label, pad):
        self.sel = label
        if pad is None:
            self._push()
            next(c for c in self.contacts if c.label == label).pad = None
            self.refresh()
        else:
            self.assign_pad(pad)

    # --- display ------------------------------------------------------------------------------------
    def _exag(self, v):
        self.v3d.exag = float(v); self.v3d.redraw(1)

    def _colors(self):
        lut = np.zeros((256, 3), np.uint8)
        lut[C.LAMELLA] = LAM_COL
        for c in self.contacts:
            lut[c.label] = KIND_COL[c.kind]
        if self.sel:
            lut[self.sel] = (245, 158, 11)
        return lut[self.labels]

    def refresh(self):
        if self.img is None or self._busy:
            return
        key = (hash(self.labels.tobytes()), tuple((c.label, c.kind) for c in self.contacts), self.img.px_nm)
        if key != self._geo_key:                  # not again for every pad click
            self._geo_key, self.geo = key, C.analyse(self.labels, self.contacts, self.img.px_nm)
        g = self.geo
        rgb, on = self._colors(), self.labels > 0
        over = np.dstack([rgb, np.where(on, 110, 0).astype(np.uint8)])
        if self.keep.isChecked():                 # preview of everything in the chosen range
            over[(self.sm >= self.grey.lo) & (self.sm <= self.grey.hi) & ~on] = (34, 211, 238, 120)
        over[self.cuts] = (250, 204, 21, 255)
        self.view.over.setPixmap(to_pixmap(over))
        centers = {}
        for c in self.contacts:
            r, cc = np.nonzero(self.labels == c.label)
            if len(r):
                centers[c.label] = (r.mean(), cc.mean())
        self.view.set_marks([(centers[c.label][1], centers[c.label][0], g.names.get(c.label, f"({c.label - 1})"),
                              KIND_COL[c.kind]) for c in self.contacts if c.label in centers])
        self._fill_table()
        self._model(rgb)
        holder = self.holders.get(self.holder.currentData(), {})
        crop = None
        if on.any():                              # only the marked part, so it fills the sample area
            rr, cc = np.nonzero(on.any(axis=1))[0], np.nonzero(on.any(axis=0))[0]
            sl = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
            crop = np.dstack([rgb, np.where(on, 255, 0).astype(np.uint8)])[sl]
            centers = {k: (r - rr[0], c - cc[0]) for k, (r, c) in centers.items()}
        self.hview.draw(holder, crop, self.contacts, g.names, centers, self.rot.value(), self.sel)
        self._result(holder)

    def _model(self, rgb):
        """Height map: lamella = thickness, contacts drawn 15 % higher (their real height is unknown)."""
        if not (self.labels == C.LAMELLA).any():
            self.v3d.data = self.v3d._pm = None; self.v3d.update()
            return
        step = max(1, math.ceil(max(self.labels.shape) / 700))
        lab = self.labels[::step, ::step]
        px = self.img.px_nm
        t = self.thick.value() / px if px > 0 and self.thick.value() > 0 else 0.0
        h = np.where(lab == C.LAMELLA, t, np.where(lab > 0, 1.15 * t, 0.0)) / step
        gray = self.img.data[::step, ::step, None] * 255
        col = np.where(lab[..., None] > 0, 0.55 * gray + 0.45 * rgb[::step, ::step], 0.6 * gray + 60)
        self.v3d.set_model(h.astype(np.float32), np.clip(col, 0, 255).astype(np.uint8), step)

    def _result(self, holder):
        g, t = self.geo, self.thick.value()
        lines = []
        if g.width_um:
            lines.append(f"Channel width w = <b>{g.width_um:.3g} µm</b> (± {g.width_spread_um:.2g} µm)")
        if t:
            lines.append(f"Thickness t = <b>{t:.0f} nm</b>")
        for i, d in enumerate(g.spacings_um):
            if d:
                lines.append(f"Voltage contacts {i + 1}–{i + 2}: <b>{d:.3g} µm</b> along the channel")
        if g.total_um:
            lines.append(f"I1–I2: <b>{g.total_um:.3g} µm</b>")
        warn = list(g.warnings) + ([] if t else ["Thickness is missing."]) + \
            (C.pad_problems(g, self.contacts, holder) if g.names and holder else [])
        self.res.setText("<br>".join(lines + [f"<span style='color:#b45309'>⚠ {w}</span>" for w in warn]))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lamella 3D")
        self.resize(1500, 900)
        self.setCentralWidget(LamellaWidget(self))


class LamellaDialog(QDialog):
    """For the lock-in program: accepted with the wiring in .result_wiring."""
    def __init__(self, parent=None, holders=None, labbook=None):
        super().__init__(parent)
        self.setWindowTitle("Lamella 3D")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1400, 860)
        self.result_wiring = None
        self.widget = LamellaWidget(self, holders, self._done, labbook)
        for b in self.widget.findChildren(QPushButton):       # Enter in a field must not press a button
            b.setAutoDefault(False)
        lay = QVBoxLayout(self); lay.setContentsMargins(6, 6, 6, 6); lay.addWidget(self.widget)

    def _done(self, wiring):
        self.result_wiring = wiring
        self.accept()


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.centralWidget().open_image(sys.argv[1])
    sys.exit(app.exec())
