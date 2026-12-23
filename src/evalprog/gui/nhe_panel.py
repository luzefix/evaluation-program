"""Step 'Hall − NHE': fit and subtract the ordinary (normal) Hall term R₀·B of the selected sweep
(the anomalous saturation A stays in the signal)."""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from evalprog.core import harmonics as hh

from .widgets import PlotWidget, combo, hbox, info_label, show_error, spin


class NHEPanel(QWidget):
    def __init__(self, tab, bar, parent=None):
        super().__init__(parent)
        self.tab, self.bar = tab, bar
        self.cb_model = combo(hh.HALL_MODELS.values())
        self.sp_bmin = spin(5.0, 0, 100, 2, 0.5, " T")
        self.cb_q = combo(hh.HALL_QUANT.values(), hh.HALL_QUANT["rho"])
        b1, b2 = QPushButton("Fit && subtract"), QPushButton("Remove fit")
        b1.clicked.connect(self.on_fit)
        b2.clicked.connect(self.on_clear)
        self.plot = PlotWidget()
        v = QVBoxLayout(self)
        v.addWidget(hbox("Model", self.cb_model, "Fit for |B| ≥", self.sp_bmin, "Quantity", self.cb_q, b1, b2))
        v.addWidget(info_label("Fit to the antisymmetric part at high field with the phase of step 1 applied; only "
                               "R₀·B is subtracted (the anomalous saturation A stays in the signal)."))
        v.addWidget(self.plot, 1)

    def _res(self):
        return self.tab._sweep_by_label(self.bar.cb_sweep.currentText())

    def on_fit(self):
        res = self._res()
        if res is None:
            show_error(self, "Hall − NHE", ValueError("Choose a measurement in the list first."))
            return
        col = self.bar.cb_sig.currentText()
        if f"{col}_antisym" not in res.vloop.columns:
            col = hh.RE1
        model = next((k for k, v in hh.HALL_MODELS.items() if v == self.cb_model.currentText()), "sat")
        quantity = next((k for k, v in hh.HALL_QUANT.items() if v == self.cb_q.currentText()), "rho")
        try:
            items, unit = hh.run_hall([res], col, self.sp_bmin.value(), model, quantity,
                                      self.tab.sp_t.value() or None, self.tab.sp_dpi.value(), self.tab.log)
        except ValueError as e:
            show_error(self, "Hall − NHE", e)
            return
        if items:
            with hh.MPL_LOCK:
                hh.plot_hall(self.plot.figure, items, unit, self.sp_bmin.value(), col)
            self.plot.draw()
        self.tab.refresh_lists()

    def on_clear(self):
        res = self._res()
        if res is not None:
            res.hall.clear()
            self.tab.log(f"Hall − NHE: fit of {res.path.name} removed.")

    def state(self, res) -> dict:
        return {"signal": self.bar.cb_sig.currentText(), "model": self.cb_model.currentText(),
                "bmin_T": self.sp_bmin.value(), "quantity": self.cb_q.currentText(),
                "fit": {str(k): _plain(v) for k, v in (res.hall or {}).items()}}


def _plain(v):
    try:
        import dataclasses
        if dataclasses.is_dataclass(v):
            return {k: float(x) if isinstance(x, (int, float)) else str(x) for k, x in dataclasses.asdict(v).items()
                    if not isinstance(x, (list, dict))}
    except Exception:
        pass
    return str(v)
