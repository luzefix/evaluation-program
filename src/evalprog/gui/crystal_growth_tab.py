"""Crystal growth tab: entry mask for crystal growers (muffle, mirror furnace, tube furnace, flux, ...).

Pick the furnace, enter starting materials (from the elabFTW inventory), crucible, atmosphere and the
temperature program (live T(t) plot); save the run in the sample database and push it to the lab book.
The furnaces and their fields are defined in :mod:`evalprog.core.crystal_growth` (``FURNACES``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from PySide6.QtCore import QDate, QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDateEdit, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSplitter, QStackedWidget, QTableWidget,
                               QVBoxLayout, QWidget)

from evalprog.core import crystal_growth as cg
from evalprog.db import bookings as B
from evalprog.db import crystal_growth as dbg
from evalprog.db import resources as R

from .widgets import PlotWidget, combo, group, hbox, info_label, scroll_panel, settings, show_error

PRESSURE_UNITS = ["mbar", "bar", "Pa", "Torr"]
RATE_UNITS = {"K/h": 1.0, "K/min": 60.0}
SEG_COLS = ["Typ", "Ziel (°C)", "Rate", "Dauer (h)", "Ende bei t (h)", "Notiz"]
SEG_KINDS = {"Rampe": "ramp", "Halten": "dwell"}


def _spin(lo=0.0, hi=1e7, dec=3, suffix="", step=None):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setKeyboardTracking(False)
    s.setGroupSeparatorShown(False)
    if suffix:
        s.setSuffix(" " + suffix)
    if step:
        s.setSingleStep(step)
    return s


class _Extra:
    """Widget of one furnace-specific field with getter and setter."""

    def __init__(self, f: cg.Field):
        self.f = f
        if f.kind == "bool":
            self.w = QCheckBox()
            self.w.setChecked(bool(f.default))
        elif f.kind == "float":
            self.w = _spin(-1e6, 1e6, 3, f.unit)
            self.w.setValue(float(f.default or 0))
        elif f.kind == "choice":
            self.w = combo(f.choices, str(f.default) if f.default else None, editable=True)
        else:
            self.w = QLineEdit()
            self.w.setPlaceholderText(f.tip)
        if f.tip:
            self.w.setToolTip(f.tip)

    def get(self):
        w = self.w
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QDoubleSpinBox):
            return w.value()
        if isinstance(w, QComboBox):
            return w.currentText()
        return w.text()

    def set(self, v):
        w = self.w
        if v is None:
            v = self.f.default
        if isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, QDoubleSpinBox):
            w.setValue(float(v or 0))
        elif isinstance(w, QComboBox):
            w.setCurrentText(str(v or ""))
        else:
            w.setText(str(v or ""))

    def connect(self, slot):
        w = self.w
        sig = (w.toggled if isinstance(w, QCheckBox) else w.valueChanged if isinstance(w, QDoubleSpinBox)
               else w.currentTextChanged if isinstance(w, QComboBox) else w.textChanged)
        sig.connect(lambda *_: slot())


class PushDialog(QDialog):
    """What the push will do, to confirm before anything is written to elabFTW."""

    def __init__(self, p: dbg.Plan, g: cg.Growth, parent=None):
        super().__init__(parent)
        self.setWindowTitle("An eLabFTW pushen")
        self.resize(560, 360)
        lay = QVBoxLayout(self)
        lines = ["Ins Laborbuch wird geschrieben:", ""]
        lines.append(f"• Eintrag: {'neuer Eintrag ' + repr(g.sample) if p.new_entry else 'bestehender Eintrag #' + str(p.entry.get('id'))}"
                     f" (Block „{dbg.HEADING}“, Übersicht; Text von Hand bleibt unverändert)")
        lines.append(f"• Abbildungen: {p.figures} Temperaturprogramm, {p.photos} Foto(s)")
        lines.append(f"• Ressourcen werden verlinkt: {sum(1 for m in g.materials if m.item_id)}")
        lines.append("")
        self.chk_book = QCheckBox("Massen im Inventar abbuchen")
        self.chk_book.setChecked(bool(p.bookings))
        self.chk_book.setEnabled(bool(p.bookings))
        lay.addWidget(info_label("\n".join(lines)))
        lay.addWidget(self.chk_book)
        for m, it in p.bookings:
            lay.addWidget(QLabel(f"    {it.title}: −{m.mass_mg:g} mg (Bestand {_stock_text(it)})"))
        for m in p.unmatched:
            lay.addWidget(QLabel(f"    {m.name}: nicht im Inventar gefunden, wird nicht abgebucht"))
        lay.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Pushen")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


def _stock_text(it) -> str:
    q = it.quantity
    return "?" if q is None else f"{q:.4g} {it.unit}"


class CrystalGrowthTab(QWidget):
    def __init__(self, parent=None, db=None):
        super().__init__(parent)
        self._db = db                         # callable -> Database (None: current_db)
        self.client_factory = B.writer        # tests replace it
        self.stock: list = []
        self._busy = False
        self._extra: dict[str, dict[str, _Extra]] = {}
        self._elab: dict = {}
        self._rate_fac = 1.0                  # K/h per unit shown in the rate column
        self._build()
        self._load_stock()
        self.on_furnace(self.furnace_key())
        self.add_segment("ramp", 1000.0, 200.0)
        self.add_segment("dwell", hours=10.0)
        self.add_segment("ramp", cg.ROOM_T, 100.0)

    # ------------------------------------------------------------------ build
    def _build(self):
        panel, lay = scroll_panel(470)
        # 1 sample and furnace
        self.ed_sample = QLineEdit()
        self.ed_sample.setPlaceholderText("z. B. HoAgGe_C12")
        self.ed_date = QDateEdit(QDate.currentDate())
        self.ed_date.setCalendarPopup(True)
        self.ed_date.setDisplayFormat("yyyy-MM-dd")
        self.ed_grower = QLineEdit(str(settings().value("crystal/grower", "") or ""))
        self.ed_target = QLineEdit()
        self.ed_target.setPlaceholderText("Ziel-Phase / Zusammensetzung, z. B. HoAgGe")
        lay.addWidget(group("1  Probe", [("Sample-ID", self.ed_sample), ("Datum", self.ed_date),
                                         ("Züchter", self.ed_grower), ("Ziel", self.ed_target)]))
        pills = QWidget()
        pl = QHBoxLayout(pills)
        pl.setContentsMargins(0, 0, 0, 0)
        self.furnace_group = QButtonGroup(self)
        self.furnace_buttons: dict[str, QPushButton] = {}
        for i, (k, f) in enumerate(cg.FURNACES.items()):
            b = QPushButton(f.label)
            b.setCheckable(True)
            b.setToolTip(f.hint)
            self.furnace_group.addButton(b, i)
            self.furnace_buttons[k] = b
            pl.addWidget(b)
            b.clicked.connect(lambda _=False, key=k: self.on_furnace(key))
        pl.addStretch(1)
        self.furnace_buttons["muffle"].setChecked(True)
        self.lbl_hint = info_label()
        box = group("2  Ofen")
        box.layout().addRow(pills)
        box.layout().addRow(self.lbl_hint)
        lay.addWidget(box)
        # 3 materials
        self.tbl_mat = QTableWidget(0, 6)
        self.tbl_mat.setHorizontalHeaderLabels(["Rolle", "Stoff", "Masse", "Einheit", "Abbuchen", "Bestand"])
        self.tbl_mat.verticalHeader().setVisible(False)
        self.tbl_mat.setMinimumHeight(150)
        hh = self.tbl_mat.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (0, 2, 3, 4, 5):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        b_add = QPushButton("+ Stoff")
        b_add.clicked.connect(lambda: self.add_material())
        b_del = QPushButton("− Stoff")
        b_del.clicked.connect(self.remove_material)
        self.b_stock = QPushButton("Inventar neu laden")
        self.b_stock.clicked.connect(self.reload_stock)
        self.lbl_stock = info_label()
        self.lbl_flux = info_label()
        box = group("3  Ausgangsstoffe")
        box.layout().addRow(self.tbl_mat)
        box.layout().addRow(hbox(b_add, b_del, self.b_stock))
        box.layout().addRow(self.lbl_flux)
        box.layout().addRow(self.lbl_stock)
        lay.addWidget(box)
        # 4 crucible
        self.cb_cru = combo(cg.CRUCIBLE_MATERIALS, editable=True)
        self.cb_cru.setCurrentText("Al2O3")
        self.ed_cru_size = QLineEdit()
        self.ed_cru_size.setPlaceholderText("z. B. 30 mL, Ø 20 × 40 mm")
        self.ed_cru_note = QLineEdit()
        self.grp_cru = group("4  Tiegel", [("Material", self.cb_cru), ("Größe", self.ed_cru_size),
                                           ("Bemerkung", self.ed_cru_note)])
        lay.addWidget(self.grp_cru)
        # 5 atmosphere
        self.cb_gas = combo(cg.GASES, editable=True)
        self.cb_gas.setCurrentText("Ar")
        self.sp_flow = _spin(0, 1e5, 1, "sccm")
        self.sp_p = _spin(0, 1e7, 3)
        self.cb_pu = combo(PRESSURE_UNITS)
        self.cb_pu.currentTextChanged.connect(lambda t: self.sp_p.setSuffix(" " + t))
        self.sp_p.setSuffix(" mbar")
        self.grp_atm = group("5  Atmosphäre")
        self.lbl_air = QLabel("Luft (Muffelofen)")
        self.pbox = hbox(self.sp_p, self.cb_pu)
        fl = self.grp_atm.layout()
        fl.addRow(self.lbl_air)
        fl.addRow("Gas", self.cb_gas)
        fl.addRow("Gasfluss", self.sp_flow)
        fl.addRow("Druck", self.pbox)
        lay.addWidget(self.grp_atm)
        # 6 furnace specific
        self.stack = QStackedWidget()
        self.page_idx = {}
        for k, f in cg.FURNACES.items():
            w = group(f"6  {f.label}: Parameter")
            self._extra[k] = {}
            for fd in f.fields:
                x = _Extra(fd)
                x.connect(self._changed)
                self._extra[k][fd.key] = x
                w.layout().addRow(fd.label + (f" ({fd.unit})" if fd.unit and fd.kind != "float" else ""), x.w)
            self.page_idx[k] = self.stack.addWidget(w)
        lay.addWidget(self.stack)
        # 7 outcome
        self.cb_out = combo(cg.OUTCOMES)
        self.ed_result = QLineEdit()
        self.ed_result.setPlaceholderText("Größe, Ausbeute, Phase, Qualität …")
        self.ed_notes = QPlainTextEdit()
        self.ed_notes.setFixedHeight(80)
        self.ed_notes.setPlaceholderText("Notizen: Beobachtungen, Probleme, Besonderheiten")
        self.lst_photos = QListWidget()
        self.lst_photos.setViewMode(QListWidget.IconMode)
        self.lst_photos.setIconSize(QSize(88, 88))
        self.lst_photos.setResizeMode(QListWidget.Adjust)
        self.lst_photos.setFixedHeight(120)
        self.lst_photos.setToolTip("Doppelklick: Beschriftung ändern")
        self.lst_photos.itemDoubleClicked.connect(self._caption)
        b_ph = QPushButton("+ Foto …")
        b_ph.clicked.connect(self.add_photos)
        b_phd = QPushButton("− Foto")
        b_phd.clicked.connect(lambda: [self.lst_photos.takeItem(self.lst_photos.row(i))
                                       for i in self.lst_photos.selectedItems()])
        lay.addWidget(group("7  Ergebnis", [("Ergebnis", self.cb_out), ("Details", self.ed_result),
                                           ("Notizen", self.ed_notes), self.lst_photos, hbox(b_ph, b_phd)]))
        lay.addStretch(1)
        # right: program, plot, actions
        self.tbl_seg = QTableWidget(0, len(SEG_COLS))
        self.tbl_seg.setHorizontalHeaderLabels(SEG_COLS)
        self.tbl_seg.verticalHeader().setVisible(True)
        self.tbl_seg.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.tbl_seg.horizontalHeader()
        hh.setSectionResizeMode(5, QHeaderView.Stretch)
        self.cb_rate = combo(RATE_UNITS)
        self.cb_rate.currentTextChanged.connect(self._rate_unit_changed)
        self.b_add_ramp = QPushButton("+ Rampe")
        self.b_add_ramp.clicked.connect(lambda: self.add_segment("ramp", self._last_T(), 100.0))
        self.b_add_dwell = QPushButton("+ Halten")
        self.b_add_dwell.clicked.connect(lambda: self.add_segment("dwell", hours=1.0))
        b_up = QPushButton("↑")
        b_up.clicked.connect(lambda: self.move_segment(-1))
        b_dn = QPushButton("↓")
        b_dn.clicked.connect(lambda: self.move_segment(1))
        b_rm = QPushButton("− Segment")
        b_rm.clicked.connect(self.remove_segment)
        self.grp_prog = group("Temperaturprogramm (Start bei 25 °C)")
        self.grp_prog.layout().addRow(hbox("Rate in", self.cb_rate, self.b_add_ramp, self.b_add_dwell, b_up, b_dn, b_rm))
        self.grp_prog.layout().addRow(self.tbl_seg)
        self.lbl_prog = info_label()
        self.grp_prog.layout().addRow(self.lbl_prog)
        self.plot = PlotWidget(figsize=(6, 4))
        self.ax = self.plot.figure.add_subplot(111)
        self.lbl_status = info_label()
        self.b_save = QPushButton("Speichern (Proben-DB)")
        self.b_save.clicked.connect(self.on_save)
        self.b_push = QPushButton("An eLab pushen …")
        self.b_push.setDefault(True)
        self.b_push.clicked.connect(self.on_push)
        b_load = QPushButton("Laden …")
        b_load.clicked.connect(self.on_load)
        b_new = QPushButton("Neu")
        b_new.clicked.connect(self.on_new)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.grp_prog, 2)
        rl.addWidget(self.plot, 3)
        rl.addWidget(self.lbl_status)
        rl.addWidget(hbox(b_new, b_load, self.b_save, self.b_push))
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(panel)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        top = QVBoxLayout(self)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(sp, 1)
        from .db_widgets import NavBar
        self.nav = NavBar(self, lambda: self.ed_sample.text().strip())
        top.addWidget(self.nav.to_bar())
        for w in (self.ed_sample, self.ed_notes):
            (w.textChanged).connect(self._changed)
        self.sp_p.valueChanged.connect(self._changed)

    # ----------------------------------------------------------------- helpers
    def database(self):
        if self._db is not None:
            return self._db()
        from .db_widgets import current_db
        return current_db()

    def furnace_key(self) -> str:
        for k, b in self.furnace_buttons.items():
            if b.isChecked():
                return k
        return "other"

    def spec(self) -> cg.Furnace:
        return cg.FURNACES[self.furnace_key()]

    def _changed(self):
        self._update_flux()
        self._refresh_plot()

    def on_furnace(self, key: str):
        """Show only the fields of this furnace."""
        f = cg.FURNACES[key]
        self.furnace_buttons[key].setChecked(True)
        self.lbl_hint.setText(f.hint)
        self.stack.setCurrentIndex(self.page_idx[key])
        self.stack.setVisible(bool(f.fields))
        self.grp_cru.setVisible(f.crucible)
        air = f.atmosphere == "air"
        fl = self.grp_atm.layout()
        fl.setRowVisible(self.lbl_air, air)
        fl.setRowVisible(self.cb_gas, not air)
        fl.setRowVisible(self.sp_flow, f.atmosphere == "flow")
        fl.setRowVisible(self.pbox, not air)
        self.grp_prog.setVisible(f.program)
        self.plot.setVisible(f.program)
        self.lbl_flux.setVisible(f.flux)
        self._update_flux()
        self._refresh_plot()

    # --------------------------------------------------------------- materials
    def _load_stock(self):
        stock, fetched = [], ""
        try:
            stock, fetched = R.load_from_db(self.database())
        except Exception:
            pass
        local, lf = R.load_cache()
        if local and lf > fetched:
            stock, fetched = local, lf
        self.stock = stock
        self.chem = sorted([s for s in stock if s.kind == "chemical"], key=lambda s: s.title.lower())
        self.lbl_stock.setText(f"Inventar: {len(self.chem)} Chemikalien (Stand {fetched[:16] or '—'})" if stock
                               else "Inventar nicht geladen (Tab Resources oder „Inventar neu laden“); "
                                    "Stoffe können trotzdem von Hand eingetragen werden.")

    def reload_stock(self):
        from .common import run_async

        def fetch():
            return R.refresh()

        def done(stock):
            self.stock = stock
            self._load_stock()
        run_async(self, fetch, done, buttons=[self.b_stock])

    def _item_text(self, it) -> str:
        return f"{it.title}  (#{it.id})"

    def _item_by_text(self, text: str):
        text = (text or "").strip()
        for it in self.stock:
            if text in (self._item_text(it), it.title):
                return it
        return R.match_chemical(text, self.stock) if self.stock else None

    def add_material(self, m: cg.Material | None = None):
        m = m or cg.Material(role="Flux" if self.spec().flux and self.tbl_mat.rowCount() == 1 else "Edukt")
        t = self.tbl_mat
        t.blockSignals(True)
        r = t.rowCount()
        t.insertRow(r)
        role = combo(cg.ROLES)
        role.setCurrentText(m.role)
        name = QComboBox()
        name.setEditable(True)
        name.addItems([self._item_text(s) for s in self.chem])
        name.setCurrentIndex(-1)
        name.setCurrentText(self._text_of(m))
        name.completer().setFilterMode(Qt.MatchContains)
        name.completer().setCaseSensitivity(Qt.CaseInsensitive)
        mass = _spin(0, 1e7, 4)
        unit = combo(["g", "mg"])
        if m.mass_mg and m.mass_mg < 1000:
            unit.setCurrentText("mg")
            mass.setValue(m.mass_mg)
        else:
            mass.setValue(m.mass_mg / 1000.0)
        book = QCheckBox()
        book.setChecked(m.book)
        lab = QLabel("")
        for c, w in enumerate((role, name, mass, unit, book, lab)):
            t.setCellWidget(r, c, w)
        role.currentTextChanged.connect(lambda *_: self._changed())
        name.currentTextChanged.connect(lambda *_: (self._stock_cell(self._mat_row(name)), self._changed()))
        mass.valueChanged.connect(lambda *_: self._changed())
        unit.currentTextChanged.connect(lambda *_: self._changed())
        t.blockSignals(False)
        self._stock_cell(r)
        self._changed()

    def _text_of(self, m: cg.Material) -> str:
        it = next((s for s in self.stock if s.id == m.item_id), None) if m.item_id else None
        return self._item_text(it) if it else m.name

    def _mat_row(self, w) -> int:
        for r in range(self.tbl_mat.rowCount()):
            if self.tbl_mat.cellWidget(r, 1) is w:
                return r
        return -1

    def _stock_cell(self, r: int):
        """The stock column of row ``r``."""
        t = self.tbl_mat
        if not 0 <= r < t.rowCount():
            return
        it = self._item_by_text(t.cellWidget(r, 1).currentText())
        t.cellWidget(r, 5).setText(f"{_stock_text(it)}" if it else "—")
        t.cellWidget(r, 4).setEnabled(it is not None)

    def remove_material(self):
        r = self.tbl_mat.currentRow()
        if r < 0:
            r = self.tbl_mat.rowCount() - 1
        if r >= 0:
            self.tbl_mat.removeRow(r)
            self._changed()

    def materials(self) -> list[cg.Material]:
        out = []
        for r in range(self.tbl_mat.rowCount()):
            text = self.tbl_mat.cellWidget(r, 1).currentText().strip()
            it = self._item_by_text(text)
            mass = self.tbl_mat.cellWidget(r, 2).value() * (1000.0 if self.tbl_mat.cellWidget(r, 3).currentText() == "g"
                                                            else 1.0)
            out.append(cg.Material(role=self.tbl_mat.cellWidget(r, 0).currentText(),
                                   name=it.title if it else text, item_id=it.id if it else None,
                                   mass_mg=mass, book=self.tbl_mat.cellWidget(r, 4).isChecked() and it is not None))
        return out

    def _update_flux(self):
        fr = cg.Growth(materials=self.materials()).flux_ratio()
        self.lbl_flux.setText(f"Flux : Edukt = {fr:.3g} : 1 (Masse)" if fr else "Flux : Edukt = — (Rolle „Flux“ wählen)")

    # ----------------------------------------------------------------- program
    def _last_T(self) -> float:
        return cg.program_points(self.segments())[1][-1]

    def _rate_factor(self) -> float:
        return self._rate_fac

    def add_segment(self, kind="ramp", target=None, rate=100.0, hours=1.0, note=""):
        seg = cg.Segment(kind, float(self._last_T() if target is None else target), float(rate), float(hours), note)
        self._insert_segment(self.tbl_seg.rowCount(), seg)
        self._recalc_all()

    def _insert_segment(self, r: int, s: cg.Segment):
        t = self.tbl_seg
        t.blockSignals(True)
        t.insertRow(r)
        kind = combo(list(SEG_KINDS))
        kind.setCurrentText("Rampe" if s.kind == "ramp" else "Halten")
        target = _spin(-273, 3500, 1)
        target.setValue(s.target)
        rate = _spin(0, 1e6, 4)
        rate.setValue(s.rate / self._rate_factor())
        hours = _spin(0, 1e5, 3)
        hours.setValue(s.hours)
        end = QLabel("")
        note = QLineEdit(s.note)
        for c, w in enumerate((kind, target, rate, hours, end, note)):
            t.setCellWidget(r, c, w)
        kind.currentTextChanged.connect(lambda *_: self._seg_changed("kind", kind))
        target.valueChanged.connect(lambda *_: self._seg_changed("target", target))
        rate.valueChanged.connect(lambda *_: self._seg_changed("rate", rate))
        hours.valueChanged.connect(lambda *_: self._seg_changed("hours", hours))
        note.textChanged.connect(lambda *_: self._changed())
        t.blockSignals(False)

    def _row_of(self, w) -> int:
        for r in range(self.tbl_seg.rowCount()):
            for c in range(self.tbl_seg.columnCount()):
                if self.tbl_seg.cellWidget(r, c) is w:
                    return r
        return -1

    def _seg_changed(self, what: str, w):
        r = self._row_of(w)
        if r < 0:
            return
        T0 = cg.program_points(self.segments()[:r])[1][-1]
        ramp = SEG_KINDS[self.tbl_seg.cellWidget(r, 0).currentText()] == "ramp"
        tw, rw, hw = (self.tbl_seg.cellWidget(r, c) for c in (1, 2, 3))
        for x in (tw, rw, hw):
            x.blockSignals(True)
        if ramp and what in ("target", "rate", "kind") and rw.value() > 0:
            hw.setValue(abs(tw.value() - T0) / (rw.value() * self._rate_factor()))
        elif ramp and what == "hours" and hw.value() > 0:
            rw.setValue(abs(tw.value() - T0) / hw.value() / self._rate_factor())
        for x in (tw, rw, hw):
            x.blockSignals(False)
        self._recalc_all()

    def _rate_unit_changed(self, _):
        segs = self.segments()                      # read with the old unit
        self._rate_fac = RATE_UNITS[self.cb_rate.currentText()]
        self._set_segments(segs)

    def _recalc_all(self):
        """Enable the cells that matter, show the end time of every segment, redraw."""
        segs = self.segments()
        rows = cg.program_rows(segs)
        for r, row in enumerate(rows):
            ramp = segs[r].kind == "ramp"
            self.tbl_seg.cellWidget(r, 1).setEnabled(ramp)
            self.tbl_seg.cellWidget(r, 2).setEnabled(ramp)
            self.tbl_seg.cellWidget(r, 3).setEnabled(True)
            if ramp:
                hw = self.tbl_seg.cellWidget(r, 3)
                hw.blockSignals(True)
                hw.setValue(row['hours'])
                hw.blockSignals(False)
            self.tbl_seg.cellWidget(r, 4).setText(f"{row['t0'] + row['hours']:.4g}  ({row['T1']:g} °C)")
        self._refresh_plot()

    def segments(self) -> list[cg.Segment]:
        out = []
        t = self.tbl_seg
        for r in range(t.rowCount()):
            kind = SEG_KINDS[t.cellWidget(r, 0).currentText()]
            out.append(cg.Segment(kind, t.cellWidget(r, 1).value(), t.cellWidget(r, 2).value() * self._rate_factor(),
                                  t.cellWidget(r, 3).value(), t.cellWidget(r, 5).text()))
        return out

    def _set_segments(self, segs):
        self.tbl_seg.setRowCount(0)
        for s in segs:
            self._insert_segment(self.tbl_seg.rowCount(), s)
        self._recalc_all()

    def remove_segment(self):
        r = self.tbl_seg.currentRow()
        if r < 0:
            r = self.tbl_seg.rowCount() - 1
        if r >= 0:
            segs = self.segments()
            del segs[r]
            self._set_segments(segs)

    def move_segment(self, d: int):
        r = self.tbl_seg.currentRow()
        segs = self.segments()
        if r < 0 or not 0 <= r + d < len(segs):
            return
        segs[r], segs[r + d] = segs[r + d], segs[r]
        self._set_segments(segs)
        self.tbl_seg.selectRow(r + d)

    def _refresh_plot(self):
        ax = self.ax
        ax.clear()
        segs = self.segments()
        if self.spec().program and segs:
            t, T = cg.program_points(segs)
            ax.plot(t, T, "-o", color="#c0392b", ms=4)
            self.lbl_prog.setText(f"T_max = {max(T):g} °C ({max(T) + 273.15:g} K), Dauer {t[-1]:.4g} h "
                                  f"({t[-1] / 24:.3g} d)" + "".join(f"\n⚠ {p}" for p in cg.program_problems(segs)))
        ax.set_xlabel("t (h)")
        ax.set_ylabel("T (°C)")
        ax.grid(alpha=.3)
        self.plot.draw()

    # ------------------------------------------------------------------ photos
    def add_photos(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Fotos", str(settings().value("crystal/photo_dir", "") or ""),
                                                "Bilder (*.png *.jpg *.jpeg *.svg)")
        for f in files:
            self._add_photo(f, "")
        if files:
            settings().setValue("crystal/photo_dir", str(Path(files[0]).parent))

    def _add_photo(self, path: str, caption: str):
        it = QListWidgetItem(QIcon(path), caption or Path(path).name)
        it.setData(Qt.UserRole, {"path": path, "caption": caption})
        it.setToolTip(path)
        self.lst_photos.addItem(it)

    def _caption(self, it):
        d = dict(it.data(Qt.UserRole))
        text, ok = QInputDialog.getText(self, "Beschriftung", "Text im Laborbuch:", text=d.get("caption", ""))
        if ok:
            d["caption"] = text
            it.setData(Qt.UserRole, d)
            it.setText(text or Path(d["path"]).name)

    def photos(self) -> list[dict]:
        return [dict(self.lst_photos.item(i).data(Qt.UserRole)) for i in range(self.lst_photos.count())]

    # ------------------------------------------------------------ growth <-> mask
    def growth(self) -> cg.Growth:
        key = self.furnace_key()
        f = cg.FURNACES[key]
        return cg.Growth(
            sample=self.ed_sample.text().strip(), furnace=key, date=self.ed_date.date().toString("yyyy-MM-dd"),
            grower=self.ed_grower.text().strip(), target=self.ed_target.text().strip(),
            materials=self.materials(),
            crucible_material=self.cb_cru.currentText() if f.crucible else "",
            crucible_size=self.ed_cru_size.text().strip() if f.crucible else "",
            crucible_note=self.ed_cru_note.text().strip() if f.crucible else "",
            gas=("Luft" if f.atmosphere == "air" else self.cb_gas.currentText()),
            flow=self.sp_flow.value() if f.atmosphere == "flow" else 0.0,
            pressure=self.sp_p.value() if f.atmosphere != "air" else 0.0, pressure_unit=self.cb_pu.currentText(),
            segments=self.segments() if f.program else [],
            extra={k: x.get() for k, x in self._extra[key].items()},
            outcome=self.cb_out.currentText(), result=self.ed_result.text().strip(),
            notes=self.ed_notes.toPlainText().strip(), photos=self.photos(), elab=dict(self._elab))

    def set_growth(self, g: cg.Growth):
        self._elab = dict(g.elab)
        self.ed_sample.setText(g.sample)
        if g.date:
            self.ed_date.setDate(QDate.fromString(g.date, "yyyy-MM-dd"))
        self.ed_grower.setText(g.grower)
        self.ed_target.setText(g.target)
        self.on_furnace(g.furnace if g.furnace in cg.FURNACES else "other")
        self.tbl_mat.setRowCount(0)
        for m in g.materials:
            self.add_material(m)
        self.cb_cru.setCurrentText(g.crucible_material)
        self.ed_cru_size.setText(g.crucible_size)
        self.ed_cru_note.setText(g.crucible_note)
        if g.gas and g.gas != "Luft":
            self.cb_gas.setCurrentText(g.gas)
        self.sp_flow.setValue(g.flow)
        self.cb_pu.setCurrentText(g.pressure_unit or "mbar")
        self.sp_p.setValue(g.pressure)
        self._set_segments(g.segments)
        for k, x in self._extra[g.furnace if g.furnace in cg.FURNACES else "other"].items():
            x.set(g.extra.get(k))
        self.cb_out.setCurrentText(g.outcome)
        self.ed_result.setText(g.result)
        self.ed_notes.setPlainText(g.notes)
        self.lst_photos.clear()
        for p in g.photos:
            self._add_photo(p.get("path", ""), p.get("caption", ""))
        self._changed()

    # ---------------------------------------------------------------- actions
    def on_new(self):
        g = cg.Growth(furnace=self.furnace_key(), date=date.today().isoformat(), grower=self.ed_grower.text())
        g.segments = [cg.Segment("ramp", 1000.0, 200.0), cg.Segment("dwell", hours=10.0),
                      cg.Segment("ramp", cg.ROOM_T, 100.0)]
        self.set_growth(g)
        self.lbl_status.setText("")

    def _check(self) -> cg.Growth | None:
        g = self.growth()
        probs = g.problems()
        if probs:
            QMessageBox.information(self, "Kristallzucht", "Bitte noch ergänzen:\n• " + "\n• ".join(probs))
            return None
        return g

    def on_save(self, silent=False) -> bool:
        g = self._check()
        if g is None:
            return False
        try:
            db = self.database()
            if db.readonly:
                raise RuntimeError("Die Proben-Datenbank ist hier nur lesbar (Laufwerk nicht erreichbar?).")
            dbg.save(db, g)
            settings().setValue("crystal/grower", g.grower)
        except Exception as exc:
            show_error(self, "Kristallzucht", exc)
            return False
        if not silent:
            self.lbl_status.setText(f"Gespeichert: {g.sample} (Probe „{dbg.SAMPLE_TYPE}“ in der Datenbank)")
        return True

    def on_load(self):
        try:
            names = dbg.saved_names(self.database())
        except Exception as exc:
            show_error(self, "Kristallzucht", exc)
            return
        if not names:
            QMessageBox.information(self, "Kristallzucht", "Noch keine gespeicherten Züchtungen.")
            return
        name, ok = QInputDialog.getItem(self, "Züchtung laden", "Probe:", names, 0, False)
        if ok:
            g = dbg.load(self.database(), name)
            if g is not None:
                self.set_growth(g)
                self.lbl_status.setText(f"Geladen: {name}")

    def on_push(self):
        if self._busy:
            return
        g = self._check()
        if g is None:
            return
        dbg.match_stock(g, self.stock)
        s = self.database().get_sample(g.sample) if g.sample else None
        if not g.elab.get("id") and s and s.get("elab_id"):
            g.elab = {"kind": s.get("elab_kind") or "experiments", "id": int(s["elab_id"])}
        p = dbg.plan(g, self.stock)
        dlg = PushDialog(p, g, self)
        if not dlg.exec():
            return
        from .common import run_async
        try:
            client = self.client_factory()
        except Exception as exc:
            show_error(self, "elabFTW", exc)
            return
        book = dlg.chk_book.isChecked()
        stock = list(self.stock)

        def push():
            return dbg.push(client, g, stock, do_book=book)

        def done(res):
            self._elab = dict(g.elab)
            msg = f'Im Laborbuch: <a href="{res.link}">{res.link}</a>'
            if res.booked:
                msg += f"<br>Abgebucht: {len(res.booked)} Stoff(e)"
            msg += "".join(f"<br>⚠ {w}" for w in res.warnings)
            self.lbl_status.setText(msg)
            self.lbl_status.setOpenExternalLinks(True)
            self.lbl_status.setTextFormat(Qt.RichText)
            self.on_save(silent=True)
        run_async(self, push, done, buttons=[self.b_push])
