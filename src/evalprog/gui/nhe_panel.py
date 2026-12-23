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
        self.cb_q.currentIndexChanged.connect(self.redraw)
        self.plot = PlotWidget()
        v = QVBoxLayout(self)
        v.addWidget(hbox("Model", self.cb_model, "Fit for |B| ≥", self.sp_bmin, "Quantity", self.cb_q, b1, b2))
        v.addWidget(info_label("Fit to the antisymmetric part at high field with the phase of step 1 applied; only "
                               "R₀·B is subtracted (the anomalous saturation A stays in the signal)."))
        v.addWidget(self.plot, 1)

    def _res(self):
        return self.tab._sweep_by_label(self.bar.cb_sweep.currentText())

    def _col(self, res) -> str:
        col = self.bar.cb_sig.currentText()
        return col if f"{col}_antisym" in res.vloop.columns else hh.RE1

    def _quantity(self) -> str:
        return next((k for k, v in hh.HALL_QUANT.items() if v == self.cb_q.currentText()), "rho")

    def redraw(self, *_):
        """Selected measurement in its phase φ: the signal, and minus R₀·B once it is fitted."""
        res, fig = self._res(), self.plot.figure
        with hh.MPL_LOCK:
            try:
                if res is None:
                    raise ValueError("Choose a measurement in the left column.")
                col = self._col(res)
                c, unit, _q = hh.hall_item(res, col, self._quantity())
                bmin = res.hall[col]["bmin_T"] if col in res.hall else self.sp_bmin.value()
                hh.plot_hall(fig, [(res, c)], unit, bmin, col)
            except (ValueError, KeyError) as e:
                fig.clear()
                fig.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
        self.plot.draw()

    def on_fit(self):
        res = self._res()
        if res is None:
            show_error(self, "Hall − NHE", ValueError("Choose a measurement in the list first."))
            return
        model = next((k for k, v in hh.HALL_MODELS.items() if v == self.cb_model.currentText()), "sat")
        try:
            hh.run_hall([res], self._col(res), self.sp_bmin.value(), model, self._quantity(),
                        self.tab.sp_t.value() or None, self.tab.sp_dpi.value(), self.tab.log)
        except ValueError as e:
            show_error(self, "Hall − NHE", e)
            return
        self.tab.refresh_lists()
        self.redraw()

    def on_clear(self):
        res = self._res()
        if res is not None:
            res.hall.clear()
            self.tab.log(f"Hall − NHE: fit of {res.path.name} removed.")
            self.redraw()

    def state(self, res) -> dict:
        return {"signal": self._col(res), "model": self.cb_model.currentText(),
                "bmin_T": self.sp_bmin.value(), "quantity": self.cb_q.currentText(),
                "fit": {str(k): hh.rotated_hall_fit(res, k) for k in res.hall or {}}}

    def restore(self, res, st: dict):
        """Settings and fit of the applied step (analysed file) of a measurement."""
        for cb, k in ((self.cb_model, "model"), (self.cb_q, "quantity")):
            if cb.findText(str(st.get(k))) >= 0:
                cb.setCurrentText(st[k])
        self.sp_bmin.setValue(float(st.get("bmin_T") or self.sp_bmin.value()))
        if res.hall or not st.get("fit"):
            return
        col = st.get("signal")
        if f"{col}_antisym" not in res.vloop.columns:
            col = hh.RE1
        model = next((k for k, v in hh.HALL_MODELS.items() if v == st.get("model")), "sat")
        try:
            res.hall[col] = hh.fit_normal_hall(res, col, self.sp_bmin.value(), model)
        except ValueError as e:
            self.tab.log(f"Hall − NHE: stored fit of {res.path.name} not possible: {e}")
