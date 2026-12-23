"""Shared phase bar of the page 'Hall, MR & Inductance': which sweep and signal, and one big
slider for the phase φ (Z' = Z·e^(−iφ)) that every method of the page uses.

The slider covers a window around the current φ whose width is chosen with 'Range'
(±180° … ±2°), so a drag over the full width of the page can be as fine as 0.001° per
step.  Spin box, ◀ ▶ buttons and the arrow keys change φ by the chosen 'Step'.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from evalprog.core import harmonics as hh

from .widgets import combo, spin

RANGES = {"±180°": 180.0, "±45°": 45.0, "±10°": 10.0, "±2°": 2.0}
STEPS = {"1°": 1.0, "0.1°": 0.1, "0.01°": 0.01}
TICKS = 4000            # slider positions over the whole window


class PhaseBar(QWidget):
    """Emits ``changed(phi, live)``: ``live`` while the slider is dragged (cheap redraw only)."""

    changed = Signal(float, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lo, self._span = -180.0, 360.0       # window of the slider [lo, lo + span]
        self.cb_sweep = combo([])           # not shown: the lists of the tab choose the sweep
        self.cb_sig = combo([c for c in hh.VOLTAGE_COLS if c not in hh.MAG_COLS], hh.ROT_R)
        self.cb_sig.setToolTip("'In-phase (R)': lock-in program files, voltage in the phase of the current "
                               "(R = Re(V/I)); Re/Im are the raw lock-in components. φ is kept per sweep and "
                               "per harmonic.")

        self.sp_phi = spin(0.0, -180, 180, 3, 0.1, " °")
        self.sp_phi.setKeyboardTracking(False)
        self.sp_phi.setToolTip("Rotate the complex signal: Z' = Z·e^(−iφ), i.e. Re' = Re·cosφ + Im·sinφ, "
                               "Im' = Im·cosφ − Re·sinφ. Needs a Re/Im or in-phase/quadrature signal. "
                               "0 = no rotation. φ and φ+180° differ by the sign of the whole signal (AHE).")
        self.sl = QSlider(Qt.Horizontal)
        self.sl.setRange(0, TICKS)
        self.sl.setMinimumHeight(34)
        self.sl.setSingleStep(1)
        self.sl.setPageStep(20)
        self.sl.setStyleSheet("QSlider::groove:horizontal{height:8px;border-radius:4px;background:palette(mid);}"
                              "QSlider::sub-page:horizontal{border-radius:4px;background:palette(highlight);}"
                              "QSlider::handle:horizontal{width:20px;margin:-9px 0;border-radius:10px;"
                              "background:palette(button);border:2px solid palette(highlight);}")
        self.sl.setToolTip("Drag: Re'/Im' follow live. The window of the slider is set by 'Range' – choose a "
                           "small range for fine adjustment. Arrow keys: one tick.")
        self.cb_range = combo(list(RANGES), "±180°")
        self.cb_range.setToolTip("Window of the slider around the current φ (slider resolution = window/4000)")
        self.cb_step = combo(list(STEPS), "0.1°")
        self.cb_step.setToolTip("Step of the buttons ◀ ▶ and of the arrow keys / wheel in the φ field")
        b_dn, b_up = QPushButton("◀"), QPushButton("▶")
        for b, sgn in ((b_dn, -1), (b_up, 1)):
            b.setFixedWidth(30)
            b.setAutoRepeat(True)
            b.clicked.connect(lambda _=False, s=sgn: self.nudge(s))
        self.btn_auto = QPushButton("Auto φ")
        self.btn_flip = QPushButton("+180°")
        self.btn_flip.setToolTip("Turn φ by 180° (flips the sign of the whole signal, incl. the AHE).")
        self.btn_flip.clicked.connect(self.flip)
        self.btn_zero = QPushButton("φ = 0")
        self.btn_zero.clicked.connect(lambda: self.set_value(0.0))
        self.lb_info = QLabel("")
        self.lb_info.setWordWrap(True)

        self.sl.valueChanged.connect(self._slider_moved)
        self.sl.sliderReleased.connect(lambda: self.changed.emit(self.value(), False))
        self.sp_phi.valueChanged.connect(self._spin_changed)
        self.cb_range.currentIndexChanged.connect(lambda *_: self._recentre())
        self.cb_step.currentIndexChanged.connect(self._on_step)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        for w in ("Signal", self.cb_sig):          # the sweep is chosen in the lists (cb_sweep only holds it)
            top.addWidget(QLabel(w) if isinstance(w, str) else w)
        top.addStretch(1)
        top.addWidget(QLabel("Range"))
        top.addWidget(self.cb_range)
        top.addWidget(QLabel("Step"))
        top.addWidget(self.cb_step)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        lb = QLabel("<b>1  Phase φ</b>")
        row.addWidget(lb)
        row.addWidget(b_dn)
        row.addWidget(self.sl, 1)
        row.addWidget(b_up)
        row.addWidget(self.sp_phi)
        row.addWidget(self.btn_auto)
        row.addWidget(self.btn_flip)
        row.addWidget(self.btn_zero)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addLayout(top)
        v.addLayout(row)
        v.addWidget(self.lb_info)
        self._on_step()
        self._recentre()

    # ------------------------------------------------------------ value
    def value(self) -> float:
        return round(self.sp_phi.value(), 3)

    def set_value(self, phi: float, emit: bool = True):
        """Set φ (clamped to ±180°); ``emit=False`` only shows it (no ``changed``)."""
        phi = max(-180.0, min(180.0, float(phi)))
        if not emit:
            self.sp_phi.blockSignals(True)
        self.sp_phi.setValue(phi)
        if not emit:
            self.sp_phi.blockSignals(False)
            self._place(phi)
            self._place_slider(phi)

    def nudge(self, sign: int):
        self.set_value(self.sp_phi.value() + sign * STEPS[self.cb_step.currentText()])

    def flip(self):
        p = self.sp_phi.value() + 180.0
        self.set_value(p - 360.0 if p > 180 else p)

    def set_info(self, text: str):
        self.lb_info.setText(text)

    # ------------------------------------------------------------ slider window
    def _on_step(self, *_):
        self.sp_phi.setSingleStep(STEPS[self.cb_step.currentText()])

    def _recentre(self):
        half = RANGES[self.cb_range.currentText()]
        self._span = min(360.0, 2 * half)
        phi = self.sp_phi.value()
        self._lo = max(-180.0, min(phi - self._span / 2, 180.0 - self._span))
        self._place_slider(phi)

    def _place(self, phi):
        if not self._lo <= phi <= self._lo + self._span:          # jumped out of the window
            self._lo = max(-180.0, min(phi - self._span / 2, 180.0 - self._span))

    def _place_slider(self, phi):
        self.sl.blockSignals(True)
        self.sl.setValue(int(round((phi - self._lo) / self._span * TICKS)))
        self.sl.blockSignals(False)

    def _slider_moved(self, t):
        phi = round(self._lo + t / TICKS * self._span, 3)
        self.sp_phi.blockSignals(True)
        self.sp_phi.setValue(phi)
        self.sp_phi.blockSignals(False)
        self.changed.emit(self.value(), self.sl.isSliderDown())

    def _spin_changed(self, phi):
        self._place(phi)
        self._place_slider(phi)
        self.changed.emit(self.value(), False)
