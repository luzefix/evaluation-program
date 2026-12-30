"""Tab "MAD growth": enter the growth data of a thin film and write it into its lab book entry.

The fields are the growth table of the elabFTW template 'MAD Sample', read from the template (new
sample) or from the sample's entry (existing one), so a changed template shows up here without a
code change. A new sample becomes an entry from the template; only entered cells are written.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from datetime import date, datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QPlainTextEdit, QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from evalprog import errlog
from evalprog.db import elab, elab_users
from evalprog.db import growth_import as G
from evalprog.db import labbook_config as lcfg
from evalprog.db import precursors as P
from evalprog.db import resources as R
from evalprog.materials import USER_DIR

from . import growth_booking
from .common import run_waiting
from .pictures import Picture
from .precursor_dialog import GrowthGridMixin, _num_text
from .widgets import hbox, info_label, show_error

LAYERS = [("L2 ", "layer 2"), ("L3 ", "layer 3"), ("cap ", "capping layer")]
# not taken over from another sample: these belong to one deposition only. Masses would also be
# subtracted from the inventory a second time.
NOT_COPIED = ("mass", "Sample Nr", "Substrate Nr")


DATE_SHOWN = "%d.%m.%Y"
MAIN_CSS = ("QPushButton { background: #2f8ac6; color: white; border: none; border-radius: 5px; font-weight: bold;"
            " font-size: 11pt; padding: 6px 18px; } QPushButton:hover { background: #2678ae; }"
            " QPushButton:disabled { background: #b7c4cd; color: #eef2f5; }")
NEEDED_CSS = "border: 1px solid #d99a00; border-radius: 3px; padding: 2px;"


FILM_CACHE = USER_DIR / "mad_films_cache.json"
FILM_CACHE_VERSION = 1        # raise it when _film_row reads entries differently


FILM_CHECK_MS = 5 * 60 * 1000  # compare the list of entries with the lab book while the tab is shown
FILM_PAUSE_S = 60             # not again within this time when the tab is opened
FILM_FULL_S = 4 * 3600        # read every entry again, also those that say they are unchanged


def _read_film_cache(source: str) -> tuple[dict, float]:
    """({entry id: {modified_at, row}}, time of the last full read) from the lab book at ``source``."""
    try:
        d = json.loads(FILM_CACHE.read_text(encoding="utf-8"))
        if (d["version"], d["source"]) == (FILM_CACHE_VERSION, source):
            return d["films"], float(d.get("full") or 0)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}, 0.0


def _write_film_cache(source: str, films: dict, full: float):
    try:
        FILM_CACHE.write_text(json.dumps({"version": FILM_CACHE_VERSION, "source": source, "films": films,
                                          "full": full}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass                  # only slower next time


def _film(eid: int, title: str, day: str, params: dict, substrate: str) -> dict:
    """One line of the film list."""
    def mass(v):
        try:
            return _num_text(float(v))         # the database keeps text
        except ValueError:
            return str(v)
    precs = [f"{v} {mass(params[k + ' m'])} mg" if params.get(k + " m") is not None else f"{v} (no mass)"
             for k, v in params.items() if re.fullmatch(r"(L\d |cap )?Prec\d+", k)]
    return {"id": int(eid), "sample": title, "date": str(day or "")[:10],
            "material": " / ".join(str(params[k]) for k in ("Material", "L2 Material", "L3 Material", "cap Material")
                                   if params.get(k)),
            "substrate": substrate, "precursors": ", ".join(precs)}


def films_of_db(db) -> dict:
    """The films the sample database already has from the lab book, like the film cache."""
    params: dict[int, dict] = {}
    with db.lock:
        for r in db.con.execute("SELECT p.sample_id, p.key, p.value FROM sample_params p JOIN samples s "
                                "ON s.id = p.sample_id WHERE s.elab_id IS NOT NULL"):
            params.setdefault(r["sample_id"], {})[r["key"]] = r["value"]
        samples = db.con.execute("SELECT id, elab_id, elab_modified FROM samples WHERE elab_id IS NOT NULL "
                                 "AND COALESCE(elab_kind, 'experiments') = 'experiments'").fetchall()
    out = {}
    for s in samples:
        p = params.get(s["id"]) or {}
        if p.get("elab: title") and lcfg.is_thin_film(p.get("elab: category")):
            out[str(s["elab_id"])] = {"modified_at": s["elab_modified"], "row": _film(
                s["elab_id"], p["elab: title"], p.get("elab: date"), p, str(p.get("Substrate") or ""))}
    return out


def _sorted_films(films: dict) -> list[dict]:
    return sorted((k["row"] for k in films.values()), key=lambda f: (f["date"], f["id"]), reverse=True)


def parse_date(text: str) -> date | None:
    """231226 (day, month, year), 23122026, 23.12.26, 23.12.2026 or 2026-12-23; None if it is no date."""
    t = text.strip()
    if m := re.fullmatch(r"(\d{4})-(\d\d?)-(\d\d?)", t):
        y, mo, d = m.groups()
    elif m := re.fullmatch(r"(\d\d)(\d\d)(\d\d|\d{4})", t) or re.fullmatch(r"(\d\d?)[./](\d\d?)[./](\d\d|\d{4})", t):
        d, mo, y = m.groups()
    else:
        return None
    try:
        return date(int(y) + (2000 if len(y) == 2 else 0), int(mo), int(d))
    except ValueError:
        return None


class MADGrowthTab(GrowthGridMixin, QWidget):
    def __init__(self, parent=None, db=None):
        super().__init__(parent)
        self._db = db                          # callable -> Database (None: current_db)
        self.client_factory = elab_users.client_for
        self.eid: int | None = None            # None: a new sample
        self.entity = None
        self.body = ""                         # template or entry text the grid was built from
        self.grid: list[list[P.Cell]] = []
        self._editors: list = []
        self._nmiss = 0
        self.resources, _ = P.load_cache()
        self._build()

    # ---------------------------------------------------------------- build
    def _build(self):
        self.cb_user = QComboBox()
        self.users = elab_users.Users()
        self._fill_users()
        self.cb_user.setToolTip("Writing needs a Read/Write API key (users: Planner tab → Users …)")
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText("sample name = title of the entry, e.g. CIO38_STO(001)")
        self.ed_title.returnPressed.connect(self.on_open)
        self.ed_date = QLineEdit(date.today().strftime(DATE_SHOWN))
        self.ed_date.setFixedSize(170, 40)
        self.ed_date.setAlignment(Qt.AlignCenter)
        self.ed_date.setPlaceholderText("TTMMJJ")
        self.ed_date.setToolTip("Growth date: 231226, 23.12.26 or 23.12.2026")
        self.ed_date.editingFinished.connect(self._tidy_date)
        self.ed_date.textChanged.connect(lambda _t: self._mark_date())
        self.lbl_today = QLabel("")
        self.lbl_today.setStyleSheet("color: #c77700; font-weight: bold;")

        self.cb_substrate = QComboBox()
        self.cb_substrate.setMinimumWidth(260)

        def button(text, slot, tip):
            b = QPushButton(text)
            b.clicked.connect(lambda: slot())
            b.setToolTip(tip)
            return b

        b_new = button("New sample", self.on_new, "Empty form from the lab book template")
        b_open = button("Open existing …", self.on_open, "Load the entry of the sample named above")
        self.b_copy = button("Copy from sample …", self.on_copy,
                             "Fill the empty fields with the values of another sample (without weighed masses, "
                             "sample and substrate number)")
        b_res = button("Update chemicals list", self.on_refresh_resources, "Read the chemicals from elabFTW")
        self.layer_boxes = {}
        for pre, name in LAYERS:
            c = QCheckBox(name)
            c.toggled.connect(lambda _on: self._show_layers())
            self.layer_boxes[pre] = c
        self.chk_all = QCheckBox("all resources (not only precursors)")
        self.chk_all.toggled.connect(lambda _on: self._rebuild())
        self.chk_over = QCheckBox("allow changing filled values")
        self.chk_over.toggled.connect(self._allow_changes)
        self.b_save = button("Create entry in the lab book …", self.on_save, "Asks before anything is written")

        self.lbl = info_label("Press 'New sample' to enter a growth, or type a sample name and press "
                              "'Open existing …' to complete one.")
        self.lbl.setOpenExternalLinks(True)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.NoFrame)
        self.cards: dict[str, QGroupBox] = {}        # layer prefix -> its block
        self.syringes: dict[str, QComboBox] = {}     # layer prefix -> syringe 1-4
        self.ed_comment: QPlainTextEdit | None = None
        self.ed_reps: QLineEdit | None = None        # stacking of a heterostructure

        form = QFormLayout()
        form.addRow("elabFTW user", self.cb_user)
        form.addRow("Sample", self.ed_title)
        form.addRow("Substrate", hbox(self.cb_substrate))
        buttons = QHBoxLayout()
        for w in (b_open, self.b_copy, b_res):
            buttons.addWidget(w)
        buttons.addStretch(1)
        opts = QHBoxLayout()
        for w in (*self.layer_boxes.values(), self.chk_all, self.chk_over):
            opts.addWidget(w)
        opts.addStretch(1)
        main = QHBoxLayout()                 # the two main actions, large and above the form
        for b in (b_new, self.b_save):
            b.setMinimumSize(240, 40)
            b.setStyleSheet(MAIN_CSS)
        day = QLabel("<b>Growth date</b>")
        for w in (b_new, day, self.ed_date, self.lbl_today, self.b_save):   # the date right before 'Create'
            main.addWidget(w)
        main.setSpacing(12)
        self._mark_date()
        main.addStretch(1)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()                  # form and buttons, the spray at the substrate beside them
        left = QVBoxLayout()
        for part in (form, buttons, opts, main):
            left.addLayout(part)
        top.addLayout(left, 1)
        top.addWidget(Picture("mad_spray", 170, "Spraying onto the substrate"), 0, Qt.AlignTop)
        lay.addLayout(top)
        lay.addWidget(self.lbl)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.area)
        split.addWidget(self._build_list(button))
        split.setSizes([500, 320])
        split.setChildrenCollapsible(False)
        lay.addWidget(split, 1)
        self.b_save.setEnabled(False)
        self.b_copy.setEnabled(False)

    def _build_list(self, button) -> QWidget:
        """The grown films: copy one into a new sample, or open it."""
        self.films: list[dict] = []
        self._films_job = None
        self._films_again = False
        self._films_checked = 0.0              # time.monotonic() of the last comparison with the lab book
        self._films_timer = QTimer(self)
        self._films_timer.setInterval(FILM_CHECK_MS)
        self._films_timer.timeout.connect(self._check_films)
        self._films_timer.start()
        self.ed_filter = QLineEdit()
        self.ed_filter.setPlaceholderText("search: sample, material, substrate, precursor …")
        self.ed_filter.textChanged.connect(lambda _t: self._filter_films())
        self.tbl_films = QTableWidget(0, 5)
        self.tbl_films.setHorizontalHeaderLabels(["Sample", "Date", "Material", "Substrate", "Precursors"])
        self.tbl_films.verticalHeader().setVisible(False)
        self.tbl_films.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_films.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_films.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_films.setAlternatingRowColors(True)
        hh = self.tbl_films.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_films.itemDoubleClicked.connect(lambda _i: self.on_open_film())
        self.lbl_films = info_label("")
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Grown thin films</b>"))
        head.addWidget(self.ed_filter, 1)
        for w in (button("Copy to new sample", self.on_copy_film, "New sample with the values of the marked film "
                         "(without weighed masses, sample and substrate number)"),
                  button("Open", self.on_open_film, "Complete the entry of the marked film (also double click)"),
                  button("Refresh list", self.load_films, "Look for new and changed entries in the lab book")):
            head.addWidget(w)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.addLayout(head)
        lay.addWidget(self.tbl_films, 1)
        lay.addWidget(self.lbl_films)
        return box

    def known_films(self, source: str) -> dict:
        """Films known without asking the lab book: from the cache and from the sample database."""
        films = dict(_read_film_cache(source)[0])
        try:
            for key, f in films_of_db(self.database()).items():
                if key not in films or str(f["modified_at"] or "") > str(films[key]["modified_at"] or ""):
                    films[key] = f
        except Exception as exc:  # noqa: BLE001 – only slower without it
            errlog.log.warning("film list: sample database not read (%s)", exc)
        return films

    def read_films(self, client, known: dict | None = None, full: bool = False) -> list[dict]:
        """Thin-film entries of the lab book, newest first. The lab book is asked for its list of
        entries; only new ones and those with another change date than in ``known`` are read
        (``full``: all of them), several at once."""
        from concurrent.futures import ThreadPoolExecutor
        films = [e for e in client.entities("experiments") if lcfg.is_thin_film(e.get("category_title"))]
        source = str((getattr(client, "cfg", None) or {}).get("url") or "")
        cached, last_full = _read_film_cache(source)
        old = {} if full else cached if known is None else known
        new = [e for e in films if not e.get("modified_at") or
               old.get(str(e["id"]), {}).get("modified_at") != e["modified_at"]]
        with ThreadPoolExecutor(4) as pool:
            rows = dict(zip((str(e["id"]) for e in new), pool.map(lambda e: self._film_row(client, e), new)))
        keep = {str(e["id"]): {"modified_at": e.get("modified_at"),
                               "row": rows.get(str(e["id"])) or old[str(e["id"])]["row"]} for e in films}
        if source and (full or keep != cached):
            _write_film_cache(source, keep, time.time() if full else last_full)
        return _sorted_films(keep)

    @staticmethod
    def _film_row(client, e: dict) -> dict:
        """One line of the film list (reads the entry if the list came without its text)."""
        body = e.get("body") or client._get(f"experiments/{int(e['id'])}").get("body") or ""
        return _film(e["id"], elab._clean(e.get("title") or ""), e.get("date"), elab.parse_body(body)[0],
                     P.substrate_of(body)[1])

    def _check_films(self):
        """While the tab is shown, or when it is opened: anything new in the lab book?"""
        if self.isVisible() and self.cb_user.currentText() and not os.environ.get("EVALPROG_NO_SYNC"):
            self.load_films()

    def load_films(self):
        """Show the known films at once and compare them with the lab book in the background. Every
        few hours all entries are read again afterwards."""
        if self._films_job is not None:
            self._films_again = True        # something was written meanwhile: read once more afterwards
            return
        self._films_again = False
        try:
            c = self.client()
        except Exception as exc:
            self.lbl_films.setText(str(exc))
            return
        source = str((getattr(c, "cfg", None) or {}).get("url") or "")
        known = self.known_films(source)
        if not self.films:
            self._set_films(_sorted_films(known))

        def then(films, err, full=False):
            self._films_job = None
            if err is not None:
                self.lbl_films.setText(f"Lab book not reached: {err}")
                return
            self._films_checked = time.monotonic()
            self.lbl_films.setText(f"Compared with the lab book at {datetime.now():%H:%M}")
            self._set_films(films)
            if self._films_again:
                self.load_films()
            elif not full and time.time() - _read_film_cache(source)[1] > FILM_FULL_S:
                self._films_job = growth_booking._Job(lambda: self.read_films(c, full=True),
                                                      lambda f, e: then(f, e, True))

        self.lbl_films.setText("Looking for new entries in the lab book …")
        self._films_job = growth_booking._Job(lambda: self.read_films(c, known), then)

    def _set_films(self, films: list[dict]):
        if films != self.films:             # else keep the table as it is (marked row, scroll position)
            self.films = films
            self._filter_films()

    def _filter_films(self):
        words = self.ed_filter.text().lower().split()
        keys = ("sample", "date", "material", "substrate", "precursors")
        rows = [f for f in self.films if all(w in " ".join(f[k] for k in keys).lower() for w in words)]
        marked = self.tbl_films.item(self.tbl_films.currentRow(), 0)
        marked = marked.data(Qt.UserRole) if marked is not None else None
        scroll = self.tbl_films.verticalScrollBar().value()
        self.tbl_films.setCurrentCell(-1, -1)
        self.tbl_films.setRowCount(len(rows))
        for i, f in enumerate(rows):
            for j, k in enumerate(keys):
                day = parse_date(f[k]) if k == "date" else None
                item = QTableWidgetItem(day.strftime(DATE_SHOWN) if day else f[k])
                item.setData(Qt.UserRole, f["id"])
                item.setToolTip(f[k])
                self.tbl_films.setItem(i, j, item)
            if f["id"] == marked:           # the same film stays marked, also when new ones came above it
                self.tbl_films.setCurrentCell(i, 0)
        self.tbl_films.verticalScrollBar().setValue(scroll)

    def _marked_film(self) -> tuple[int, str] | None:
        row = self.tbl_films.currentRow()
        if row < 0 or self.tbl_films.item(row, 0) is None:
            QMessageBox.information(self, "MAD growth", "Mark a film in the list first.")
            return None
        item = self.tbl_films.item(row, 0)
        return int(item.data(Qt.UserRole)), item.text()

    def on_open_film(self):
        if (film := self._marked_film()) is None or not self._discard_ok():
            return
        try:
            c = self.client()
            if not self.resources:
                self._load_resources(c)
            self._open(c, film[0])
        except Exception as exc:
            show_error(self, "Open entry", exc)

    def on_copy_film(self):
        if (film := self._marked_film()) is None:
            return
        if not self.on_new():
            return
        try:
            self._copy_from(self.client(), film[0], film[1])
        except Exception as exc:
            show_error(self, "Copy from sample", exc)

    def _fill_users(self):
        current = self.cb_user.currentText()
        self.users = elab_users.Users()
        names = self.users.names()
        self.cb_user.clear()
        self.cb_user.addItems(names)
        pick = current or self.users.last
        if pick in names:
            self.cb_user.setCurrentText(pick)

    def showEvent(self, event):
        self._fill_users()            # a user may have been added in another tab
        super().showEvent(event)
        if not self._films_checked or time.monotonic() - self._films_checked > FILM_PAUSE_S:
            self._check_films()

    def database(self):
        if self._db is not None:
            return self._db()
        from .db_widgets import current_db
        return current_db()

    def client(self) -> elab.Client:
        user = self.cb_user.currentText()
        if not user:
            raise RuntimeError("No elabFTW user with an API key (Planner tab → Users …, or Connection …).")
        return self.client_factory(user)

    # ----------------------------------------------------------------- grid
    def on_refresh_resources(self, quiet: bool = False):
        try:
            c = self.client()
            self.resources = run_waiting(self, lambda: P.fetch_resources(c))
            P.save_cache(self.resources)
        except Exception as exc:
            if not quiet:
                show_error(self, "Update chemicals list", exc)
        r = self.cb_substrate.currentData()
        sid, title = P.substrate_of(self.body)
        self._fill_substrates(r.id if r else sid, title)
        self._rebuild()

    def _typed(self) -> dict:
        """What is in the editors now: (row, col) -> {field: text, 'chem': text}."""
        out = {}
        for c, fields, combo in self._editors:
            vals = {k: ed.text() for k, ed in fields.items() if ed.isEnabled()}
            if combo is not None and combo.isEnabled():
                vals["chem"] = combo.currentText()
            out[(c.row, c.col)] = vals
        return out

    def _put(self, typed: dict, only_empty: bool = False, empties: bool = False) -> int:
        """``empties``: also take over emptied fields (what was typed, not the values of another sample)."""
        n = 0
        for c, fields, combo in self._editors:
            for k, text in typed.get((c.row, c.col), {}).items():
                if not text:
                    if empties and k == "chem" and combo is not None and combo.isEnabled():
                        combo.setCurrentIndex(0)
                    elif empties and k in fields and fields[k].isEnabled():
                        fields[k].clear()
                    continue
                if k == "chem":
                    if combo is not None and combo.isEnabled() and not (only_empty and combo.currentText()):
                        i = combo.findText(text)
                        if i >= 0:
                            combo.setCurrentIndex(i)
                        else:
                            combo.setEditText(text)
                        n += 1
                elif k in fields and fields[k].isEnabled() and not (only_empty and fields[k].text()):
                    fields[k].setText(text)
                    n += 1
        return n

    def _rebuild(self, keep: bool = True):
        """Blocks: one per layer (material, precursors, deposition), then process and sample numbers."""
        typed = self._typed() if keep else {}
        syringes, comment = self._notes() if keep and self.ed_comment is not None else P.notes_of(self.body)
        reps = self.ed_reps.text() if keep and self.ed_reps is not None else P.reps_of(self.body)
        self._editors, self._nmiss, self.cards, self.syringes = [], 0, {}, {}
        cells = [c for row in self.grid for c in row if c.kind != "text"]
        for cell in cells:
            box = self.layer_boxes.get(cell.layer)
            cell.used = box is None or box.isChecked()
        choices = self._choices()
        page = QWidget()
        columns = QHBoxLayout(page)
        columns.setContentsMargins(0, 0, 0, 0)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left, 3)
        columns.addLayout(right, 2)
        columns.addStretch(1)

        def card(title, column):
            box = QGroupBox(title)
            box.setMaximumWidth(620)
            grid = QGridLayout(box)
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(8)
            grid.setColumnStretch(1, 1)
            column.addWidget(box)
            return box, grid

        def number(grid, cell, key, label):
            row = grid.rowCount()
            ed = self._field(cell, key, "", numeric=cell.kind != "kv")
            ed.setMaximumWidth(140)
            grid.addWidget(QLabel(label), row, 0)
            unit = QWidget()                        # field with its unit right behind it
            line = QHBoxLayout(unit)
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(ed)
            line.addWidget(QLabel("sps" if key == "sps" else cell.unit))
            line.addStretch(1)
            grid.addWidget(unit, row, 1)
            return ed

        for pre, name in [("", "Layer 1")] + [(p, n.capitalize()) for p, n in LAYERS]:
            own = [c for c in cells if c.layer == pre and (c.kind in ("prec", "dep", "solvent")
                                                           or (c.kind == "kv" and c.label.lower() == "material"))]
            if not own:
                continue
            box, grid = card(name, left)
            self.cards[pre] = box
            for cell in own:
                if cell.kind == "kv":
                    row = grid.rowCount()
                    ed = self._field(cell, "value", "e.g. CaIrO3", numeric=False)
                    grid.addWidget(QLabel("Material"), row, 0)
                    grid.addWidget(ed, row, 1, 1, 3)
                    self._editors.append((cell, {"value": ed}, None))
                elif cell.kind == "prec":
                    row = grid.rowCount()
                    combo = self._chem_combo(cell, choices)
                    mass = self._field(cell, "mass", "mass")
                    mass.setMaximumWidth(90)
                    grid.addWidget(QLabel(cell.label.replace("Prec", "Precursor ")), row, 0)
                    grid.addWidget(combo, row, 1)
                    grid.addWidget(mass, row, 2)
                    grid.addWidget(QLabel("mg"), row, 3)
                    self._editors.append((cell, {"mass": mass}, combo))
                elif cell.kind == "dep":
                    fields = {"volume": number(grid, cell, "volume", "Deposited volume"),
                              "sps": number(grid, cell, "sps", "Speed")}
                    self._editors.append((cell, fields, None))
                else:
                    label = f"Solvent ({cell.values.get('chem') or ''})"
                    self._editors.append((cell, {"volume": number(grid, cell, "volume", label)}, None))
            row = grid.rowCount()
            syr = QComboBox()
            syr.addItems(["", "1", "2", "3", "4"])
            syr.setMaximumWidth(140)
            syr.setCurrentText(str(syringes.get(pre, "")))
            grid.addWidget(QLabel("Syringe"), row, 0)
            grid.addWidget(syr, row, 1, Qt.AlignLeft)
            self.syringes[pre] = syr

        # repetitions: only shown for a heterostructure (more than one layer ticked)
        self.card_reps, grid = card("Repetitions (heterostructure)", left)
        self.ed_reps = QLineEdit(reps)
        self.ed_reps.setPlaceholderText("e.g. Layer 1 + (Layer 2 + Layer 3) x5")
        self.ed_reps.textChanged.connect(lambda _t: self._update_reps())
        self.sp_reps = QSpinBox()
        self.sp_reps.setRange(1, 999)
        self.sp_reps.setKeyboardTracking(False)
        self.sp_reps.setToolTip("Writes the stacking of the ticked layers: everything above layer 1 repeated")
        self.sp_reps.valueChanged.connect(self._compose_reps)
        self.lbl_reps = info_label("")
        grid.addWidget(QLabel("Stacking"), 0, 0)
        grid.addWidget(self.ed_reps, 0, 1, 1, 2)
        grid.addWidget(QLabel("Repeat"), 1, 0)
        grid.addWidget(self.sp_reps, 1, 1, Qt.AlignLeft)
        grid.addWidget(self.lbl_reps, 2, 0, 1, 3)
        for cell, fields, _combo in self._editors:
            if cell.kind == "dep":
                fields["volume"].textChanged.connect(lambda _t: self._update_reps())

        process = [c for c in cells if c.kind == "eq"]
        numbers = [c for c in cells if c.kind == "kv" and c.label.lower() != "material"]
        for title, group in (("Deposition", process), ("Numbers", numbers)):
            if not group:
                continue
            _box, grid = card(title, right)
            for cell in group:
                label = f"{cell.layer}{cell.label}".replace("_", " ")
                self._editors.append((cell, {"value": number(grid, cell, "value", label)}, None))
        self.ed_comment = QPlainTextEdit(comment)
        self.ed_comment.setPlaceholderText("Comment, written below the growth table in the lab book")
        self.ed_comment.setFixedHeight(90)
        _box, grid = card("Comment", right)
        grid.addWidget(self.ed_comment, 0, 0, 1, 3)
        left.addStretch(1)
        right.addStretch(1)
        self.area.setWidget(page)                  # deletes the old blocks
        self._put(typed, empties=True)
        self._show_layers()

    def _notes(self) -> tuple[dict, str]:
        """Syringes and comment as entered."""
        return ({pre: int(c.currentText()) for pre, c in self.syringes.items() if c.currentText()},
                self.ed_comment.toPlainText().strip())

    def _new_notes(self) -> tuple[dict, str] | None:
        """:meth:`_notes` if they differ from the entry (or template); layers that are not ticked stay as
        they are there."""
        if self.ed_comment is None:
            return None
        old = P.notes_of(self.body)
        syringes, comment = self._notes()
        ticked = self._ticked()
        syringes = {**{p: n for p, n in old[0].items() if p not in ticked},
                    **{p: n for p, n in syringes.items() if p in ticked}}
        return None if (syringes, comment) == old else (syringes, comment)

    def edits(self) -> list[P.Edit]:
        """What was entered, without the hidden blocks of layers that are not ticked."""
        ticked, every = self._ticked(), self._editors
        self._editors = [e for e in every if e[0].layer in ticked or e[0].kind == "eq"]
        try:
            return super().edits()
        finally:
            self._editors = every

    def _show_layers(self):
        for pre, card in self.cards.items():
            box = self.layer_boxes.get(pre)
            card.setVisible(box is None or box.isChecked())
        self.card_reps.setVisible(self._hetero())
        self._update_reps()

    def _ticked(self) -> list[str]:
        return [""] + [p for p, b in self.layer_boxes.items() if b.isChecked()]

    def _hetero(self) -> bool:
        return len(self._ticked()) > 1 and P._reps_cell(self.body) is not None

    def _compose_reps(self, times: int):
        """'Layer 1 + (Layer 2 + Layer 3) x5' from the ticked layers; the capping layer comes last."""
        ticked = self._ticked()
        inner = [P.SYRINGE_LAYERS[p] for p in ticked if p not in ("", "cap ")]
        parts = ["Layer 1"]
        if len(inner) == 1:
            parts.append(f"{inner[0]} x{times}")
        elif inner:
            parts.append(f"({' + '.join(inner)}) x{times}")
        else:                                        # only layer 1 and the cap
            parts = [f"Layer 1 x{times}"]
        if "cap " in ticked:
            parts.append(P.SYRINGE_LAYERS["cap "])
        self.ed_reps.setText(" + ".join(parts))

    def _new_reps(self) -> str | None:
        """The stacking if it differs from the entry; None without heterostructure."""
        if self.ed_reps is None or not self._hetero() or self.ed_reps.text().strip() == P.reps_of(self.body):
            return None
        return self.ed_reps.text().strip()

    def _update_reps(self):
        """Total volume per layer according to the stacking, and what does not fit."""
        if self.ed_reps is None:
            return
        text = self.ed_reps.text().strip()
        counts = P.layer_counts(text) if text else {}
        if counts is None:
            self.lbl_reps.setText("Written as typed; no totals (use 'Layer 2', '+', brackets and 'x5').")
            return
        volumes = {c.layer: f["volume"].text().strip() for c, f, _ in self._editors if c.kind == "dep"}
        lines = []
        for pre, n in counts.items():
            name = P.SYRINGE_LAYERS[pre]
            if pre not in self._ticked():
                lines.append(f"⚠ {name} is in the stacking but not ticked")
                continue
            try:
                v = float(volumes.get(pre, "").replace(",", "."))
            except ValueError:
                lines.append(f"{name}: {n} ×")
                continue
            lines.append(f"{name}: {n} × {_num_text(v)} µl = {_num_text(n * v)} µl")
        lines += [f"⚠ {P.SYRINGE_LAYERS[p]} is ticked but not in the stacking"
                  for p in self._ticked() if counts and p not in counts]
        self.lbl_reps.setText("\n".join(lines) or "Deposited volumes are per repetition.")

    def _allow_changes(self, on: bool):
        self._rebuild()
        self.cb_substrate.setEnabled(on or self.eid is None or not P.substrate_of(self.body)[1])

    # only what every growth needs is marked; the rest is asked for before writing
    def _field(self, cell, key, placeholder, numeric=True):
        ed = super()._field(cell, key, placeholder, numeric)
        if self.eid is None:                       # template defaults are editable
            ed.setEnabled(cell.editable)
        needed = key == "mass" and cell.label == "Prec1" or cell.label.lower() == "material"
        ed.setStyleSheet(NEEDED_CSS if needed and not ed.text() and cell.used else "")
        return ed

    def _chem_combo(self, cell, choices):
        cb = super()._chem_combo(cell, choices)
        if self.eid is None:
            cb.setEnabled(cell.editable)
        needed = cell.label == "Prec1" and cell.used and not cb.currentText()
        cb.setStyleSheet(NEEDED_CSS if needed else "")
        return cb

    def _fill_substrates(self, pick: int | None = None, title: str = ""):
        """Substrates of the inventory, with the one of the entry (or template) selected."""
        subs = sorted((r for r in self.resources if r.category in R.SUBSTRATE_CATEGORIES),
                      key=lambda r: r.title.lower())
        self.cb_substrate.clear()
        for r in subs:
            self.cb_substrate.addItem(r.title, r)
        i = next((k for k, r in enumerate(subs) if r.id == pick), -1)
        if i < 0:       # not (or no longer) in the list: shown, but not written
            self.cb_substrate.insertItem(0, title or "(not given)", None)
            i = 0
        self.cb_substrate.setCurrentIndex(i)

    def _new_substrate(self) -> P.Resource | None:
        """The chosen substrate if it differs from the one in the entry."""
        r = self.cb_substrate.currentData()
        if r is None or not self.cb_substrate.isEnabled() or r.id == P.substrate_of(self.body)[0]:
            return None
        return r

    def _show(self, body: str):
        self.body = body
        self.grid = P.growth_table(body)
        used = {r[0].layer for r in self.grid if r and any(
            c.kind == "kv" and c.label.lower() == "material" and (c.values or {}).get("value") for c in r)}
        for pre, box in self.layer_boxes.items():
            box.blockSignals(True)
            box.setChecked(pre in used)
            box.setEnabled(any(r and r[0].layer == pre for r in self.grid))
            box.blockSignals(False)
        self._rebuild(keep=False)
        new = self.eid is None
        sid, title = P.substrate_of(body)
        self._fill_substrates(sid, title)
        self.cb_substrate.setEnabled(new or not title or self.chk_over.isChecked())
        self.chk_over.setEnabled(not new)
        self.ed_date.setEnabled(new)
        self._mark_date()
        self.b_save.setText("Create entry in the lab book …" if new else "Write changes to the lab book …")
        self.b_save.setEnabled(bool(self.grid))
        self.b_copy.setEnabled(bool(self.grid))

    # -------------------------------------------------------------- actions
    def _has_input(self) -> bool:
        try:
            return bool(self.grid and (self.edits() or self._new_substrate() or self._new_notes()
                                       or self._new_reps() is not None))
        except ValueError:
            return True

    def _discard_ok(self) -> bool:
        return not self._has_input() or QMessageBox.question(
            self, "MAD growth", "Discard what you have entered and not written yet?") == QMessageBox.Yes

    def on_new(self) -> bool:
        if not self._discard_ok():
            return False
        try:
            c = self.client()
            body = run_waiting(self, lambda: G.template(c)[1])
        except Exception as exc:
            show_error(self, "Read the template", exc)
            return False
        self.eid, self.entity = None, None
        if not self.resources:
            self._load_resources(c)
        self.ed_title.clear()
        self.ed_date.setText(date.today().strftime(DATE_SHOWN))     # not the date of the entry open before
        self._show(body)
        self.lbl.setText("New sample. Only the fields you fill in are written into a new entry from the "
                         "template; the rest stays as in the template.")
        self.ed_title.setFocus()
        return True

    def _load_resources(self, client):
        try:
            self.resources = run_waiting(self, lambda: P.fetch_resources(client))
            P.save_cache(self.resources)
        except Exception:     # the chemicals can be read later with the button
            pass

    def _pick_entry(self, client, name: str, title: str):
        """Id of the entry of ``name``: asks if there are several. None: nothing found or cancelled."""
        found = run_waiting(self, lambda: G.find_entries(client, name))
        if not found:
            QMessageBox.information(self, title, f"No entry of '{name}' found in elabFTW.")
            return None
        if len(found) == 1:
            return found[0].id
        labels = [t.label for t in found]
        choice, ok = QInputDialog.getItem(self, title, "Entry", labels, 0, False)
        return found[labels.index(choice)].id if ok else None

    def on_open(self):
        name = self.ed_title.text().strip()
        if not name:
            QMessageBox.information(self, "Open entry", "Type the sample name first.")
            return
        if not self._discard_ok():
            return
        try:
            c = self.client()
            eid = self._pick_entry(c, name, "Open entry")
            if eid is None:
                return
            if not self.resources:
                self._load_resources(c)
            self._open(c, eid)
        except Exception as exc:
            show_error(self, "Open entry", exc)

    def _open(self, client, eid: int):
        ent = run_waiting(self, lambda: client._get(f"experiments/{int(eid)}"))
        self.eid, self.entity = int(eid), ent
        title = elab._clean(ent.get("title") or "")
        self.ed_title.setText(title)
        if day := parse_date(str(ent.get("date") or "")[:10]):
            self.ed_date.setText(day.strftime(DATE_SHOWN))
        self._show(ent.get("body") or "")
        cfg = elab.load_config()
        link = elab.entry_link(cfg, "experiments", self.eid) if cfg.get("url") else ""
        msg = ("empty fields can be filled in." if self.grid
               else "This entry has no growth table (template 'MAD Sample').")
        self.lbl.setText(f"Existing entry <b>#{self.eid} {html.escape(title)}</b> "
                         + (f"(<a href='{link}'>open in elabFTW</a>)" if link else "") + f": {msg}")

    def on_copy(self):
        name, ok = QInputDialog.getText(self, "Copy from sample", "Sample name (e.g. CIO37)")
        if not ok or not name.strip():
            return
        try:
            c = self.client()
            eid = self._pick_entry(c, name.strip(), "Copy from sample")
            if eid is not None:
                self._copy_from(c, eid, name.strip())
        except Exception as exc:
            show_error(self, "Copy from sample", exc)

    def _copy_from(self, c, eid: int, name: str):
        source_body = c._get(f"experiments/{int(eid)}").get("body") or ""
        source = P.growth_table(source_body)
        by_key, used = {}, set()
        # usually a link to the batch, which the table does not count as a value
        batch = next((c.text.split(":", 1)[1].strip() for r in source for c in r
                      if re.match(r"batch\s*:", c.text, re.I)), "")
        for row in source:
            for cell in row:
                by_key[(cell.layer, cell.kind, cell.label)] = cell.values or {}
                if cell.kind == "kv" and cell.label.lower() == "material" and (cell.values or {}).get("value"):
                    used.add(cell.layer)
        for pre, box in self.layer_boxes.items():
            if pre in used and box.isEnabled():
                box.setChecked(True)
        self._rebuild()
        entry, lost = name, []                 # lost: said below: what the new entry has no place for
        k = next((k for k in range(self.cb_substrate.count()) if self.cb_substrate.itemData(k) is not None
                  and self.cb_substrate.itemData(k).id == P.substrate_of(source_body)[0]), -1)
        if k >= 0 and self.cb_substrate.isEnabled():
            self.cb_substrate.setCurrentIndex(k)
        elif (sub := P.substrate_of(source_body)[1]) and sub != P.substrate_of(self.body)[1]:
            lost.append(f"substrate {sub} (not in the inventory list)")
        values, have = {}, set()
        for row in self.grid:
            for cell in row:
                if cell.layer in self.layer_boxes and cell.layer not in used:
                    continue
                if cell.label in NOT_COPIED:
                    continue
                have.add((cell.layer, cell.kind, cell.label))
                src = dict(by_key.get((cell.layer, cell.kind, cell.label), {}))
                if cell.kind == "kv" and cell.label.lower() == "batch" and not src.get("value"):
                    src["value"] = batch
                if cell.kind == "prec" and src.get("chem"):
                    res = self._chemical(src)
                    if res is None:
                        lost.append(f"{cell.layer}{cell.label} '{src['chem']}' (not in the chemicals list)")
                    src["chem"] = res.title if res else ""
                values[(cell.row, cell.col)] = {k: _num_text(v) for k, v in src.items()
                                                if k != "chem_id" and k not in NOT_COPIED}
        for pre, name in P.SYRINGE_LAYERS.items():      # filled in, but without a material: not a used layer
            if pre and pre not in used and any(
                    c.layer == pre and c.kind in ("prec", "dep") and any(v not in (None, "") for v in c.values.values())
                    for row in source for c in row):
                lost.append(f"{name} (has no material in {entry})")
        # deposition values of further layers: the template has one block of them, so they go to the comment
        extra: dict[str, list] = {}
        for row in source:
            for cell in row:
                v = (cell.values or {}).get("value")
                if cell.kind == "eq" and v is not None and (cell.layer, "eq", cell.label) not in have:
                    extra.setdefault(cell.layer, []).append(f"{cell.label} = {_num_text(v)} {cell.unit}".strip())
        moved = [f"{P.SYRINGE_LAYERS.get(p, p.strip() or 'Layer 1')}: " + ", ".join(v) for p, v in extra.items()]
        if moved:
            text = self.ed_comment.toPlainText().rstrip()
            self.ed_comment.setPlainText("\n".join(([text] if text else []) + [m for m in moved if m not in text]))
        for pre, number in P.notes_of(source_body)[0].items():
            if pre in self.syringes and (self.eid is None or not self.syringes[pre].currentText()):
                self.syringes[pre].setCurrentText(str(number))
        if (stacking := P.reps_of(source_body)) and (self.eid is None or not self.ed_reps.text()):
            self.ed_reps.setText(stacking)
        # in a new sample the template defaults give way to the other sample's values
        n = self._put(values, only_empty=self.eid is not None)
        msg = (f"{n} field(s) taken over from {html.escape(name)}. Weighed masses, sample and "
               "substrate number are not copied. Check the values before writing.")
        if moved:
            msg += "<br><b>Written into the comment</b> (no field for it): " + html.escape("; ".join(moved))
        if lost:
            msg += "<br><b>⚠ Not taken over:</b> " + html.escape("; ".join(lost))
        self.lbl.setText(msg)

    def _chemical(self, cell_values: dict) -> P.Resource | None:
        """The resource of a precursor cell: by its link, else by name (older entries have other spellings)."""
        by_id = next((r for r in self.resources if r.id == cell_values.get("chem_id")), None)
        return by_id or G.match_chemical(cell_values["chem"], P.chemicals(self.resources))

    def _mark_date(self):
        """A new sample with today's date is pointed out: old growths need their own date."""
        today = self.eid is None and parse_date(self.ed_date.text()) == date.today()
        self.lbl_today.setText("today: correct?" if today else "")
        self.ed_date.setStyleSheet("font-size: 13pt; font-weight: bold; border-radius: 5px; border: 2px solid "
                                   + ("#e08a00; background: #fff4e0; color: black;" if today else "#2f8ac6;"))

    def _date_text(self) -> str:
        day = parse_date(self.ed_date.text())
        return day.strftime(DATE_SHOWN) + (" (today)" if day == date.today() else "")

    def _tidy_date(self):
        if day := parse_date(self.ed_date.text()):
            self.ed_date.setText(day.strftime(DATE_SHOWN))

    def missing(self) -> list[str]:
        """Material, precursors and weighed masses that are not there, per shown layer."""
        out = []
        for pre, card in self.cards.items():
            box = self.layer_boxes.get(pre)
            if box is not None and not box.isChecked():
                continue
            name, any_prec = card.title(), False
            for cell, fields, combo in self._editors:
                if cell.layer != pre:
                    continue
                if cell.kind == "kv" and cell.label.lower() == "material" and not fields["value"].text().strip():
                    out.append(f"{name}: material")
                if cell.kind != "prec":
                    continue
                chem, mass = combo.currentText().strip(), fields["mass"].text().strip()
                any_prec = any_prec or bool(chem or mass)
                if chem and not mass:
                    out.append(f"{name}: mass of {chem.split('  (#')[0]}")
                elif mass and not chem:
                    out.append(f"{name}: precursor for {cell.label} ({mass} mg)")
            if not any_prec:
                out.append(f"{name}: no precursor chosen")
            if any(c.kind == "dep" and c.layer == pre and not f["volume"].text().strip()
                   for c, f, _ in self._editors):
                out.append(f"{name}: deposition volume")
        if self._hetero() and not self.ed_reps.text().strip():
            out.append("Heterostructure: repetitions (stacking order)")
        elif self._hetero():
            counts = P.layer_counts(self.ed_reps.text().strip()) or {}
            out += [f"{P.SYRINGE_LAYERS[p]}: in the stacking, but not ticked" for p in counts
                    if p not in self._ticked()]
        return out

    def _missing_ok(self) -> bool:
        miss = self.missing()
        return not miss or QMessageBox.warning(
            self, "Something is missing", "Not filled in:\n\n" + "\n".join("• " + m for m in miss)
            + "\n\nContinue anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def on_save(self):
        title = self.ed_title.text().strip()
        try:
            edits = self.edits()
            if self.eid is None and parse_date(self.ed_date.text()) is None:
                raise ValueError(f"'{self.ed_date.text()}' is not a date. Write it as 231226 or 23.12.2026.")
            if not self._missing_ok():
                return
            c = self.client()
            if self.eid is None:
                self._create(c, title, edits)
            else:
                self._change(c, edits)
        except Exception as exc:
            show_error(self, "MAD growth", exc)

    def _create(self, c: elab.Client, title: str, edits: list):
        if not title or not G.sample_of(title):
            raise ValueError("Enter the sample name (such as CIO38) as title of the entry.")
        sample = G.sample_of(title)
        same = [t for t in run_waiting(self, lambda: G.find_entries(c, title)) if G.sample_of(t.title) == sample]
        if same:
            raise RuntimeError(f"There is already an entry of {sample}: {same[0].label}. Use 'Open existing …'.")
        tid, body = run_waiting(self, lambda: G.template(c))
        if body != self.body:
            raise RuntimeError("The template was changed in elabFTW meanwhile. Use 'Copy from sample …' or "
                               "note your values, then press 'New sample'.")
        changes = P.apply_edits(body, edits, overwrite=True)[1] if edits else []   # fails before anything exists
        substrate = self._new_substrate()
        chosen = self.cb_substrate.currentData()
        default_id = P.substrate_of(body)[0]
        if substrate is not None:
            P.set_substrate(body, substrate)
            changes.append(f"Substrate: {substrate.title}")
        notes, reps = self._new_notes(), self._new_reps()
        if reps:
            changes.append(f"Repetitions: {reps}")
        if notes is not None:
            changes += [f"Syringe {P.SYRINGE_LAYERS[k]}: {v}" for k, v in notes[0].items()]
            if notes[1]:
                changes.append(f"Comment: {notes[1]}")
        text = "\n".join("• " + ch for ch in changes) or "(no values, the empty template)"
        if QMessageBox.question(self, "Create entry",
                                f"Create the lab book entry '{title}' with these values?\n\n"
                                f"GROWTH DATE: {self._date_text()}\n\n{text}\n\n"
                                "Nothing is subtracted from the stock without asking you next.") \
                != QMessageBox.Yes:
            return
        day = parse_date(self.ed_date.text()).isoformat()

        def create():
            category = (c.get_json(f"experiments_templates/{tid}") or {}).get("category")
            return int(c.create_experiment(title, template=tid, category=category, date=day))
        eid = run_waiting(self, create)
        warn = []
        try:
            if edits or substrate is not None or notes is not None or reps:
                res = run_waiting(self, lambda: P.write(c, "experiments", eid, edits=edits, overwrite=True,
                                                        substrate=substrate, notes=notes, reps=reps))
                warn += res.link_errors or []
            if substrate is not None and default_id:      # drop the link the template brought along
                try:
                    c._request("DELETE", f"experiments/{eid}/items_links/{default_id}")
                except Exception:
                    pass
        except Exception as exc:
            warn.append(f"the values were NOT written ({exc}). Entry #{eid} exists: the form is kept, press "
                        "'Open existing …' only after noting your values.")
            self._done(eid, sample, warn, c, reload=False)
            return
        self._done(eid, sample, warn, c)

    def _change(self, c: elab.Client, edits: list):
        over = self.chk_over.isChecked()
        substrate, notes, reps = self._new_substrate(), self._new_notes(), self._new_reps()
        pre = run_waiting(self, lambda: P.write(c, "experiments", self.eid, edits=edits, dry_run=True,
                                                overwrite=over, substrate=substrate, notes=notes, reps=reps)) \
            if edits or substrate is not None or notes is not None or reps is not None else None
        if pre is None or not pre.changes:
            QMessageBox.information(self, "MAD growth", "Nothing to change.")
            return
        sample = G.sample_of(elab._clean((self.entity or {}).get("title") or ""))
        text = "\n".join("• " + ch for ch in pre.changes)
        if QMessageBox.question(self, "Write to elabFTW",
                                f"Write into the entry of {sample or self.eid}?\n\n{text}") != QMessageBox.Yes:
            return
        known = (self.entity or {}).get("modified_at")
        res = run_waiting(self, lambda: P.write(c, "experiments", self.eid, edits=edits, overwrite=over,
                                                substrate=substrate, notes=notes, reps=reps, expected_modified=known))
        self._done(self.eid, sample, res.link_errors or [], c, created=False)

    def _done(self, eid: int, sample: str, warn: list, c, created: bool = True, reload: bool = True):
        self.users.last = self.cb_user.currentText()
        info = [f"Entry #{eid} {'created' if created else 'changed'}."]
        try:
            entity = run_waiting(self, lambda: c._get(f"experiments/{int(eid)}"))
            info.append(self._update_db(entity, sample))
        except Exception as exc:
            info.append(f"Database not updated ({exc}); the next sync takes the values over.")
        if warn:
            info.append("Please check: " + "; ".join(warn))
        if reload:
            try:
                self._open(c, eid)
            except Exception as exc:
                info.append(f"The entry could not be read again ({exc}).")
        QMessageBox.information(self, "MAD growth", "\n\n".join(i for i in info if i))
        growth_booking.check(self, force=True, quiet=True)      # the question about the stock
        if self.films or self._films_job is not None:
            self.load_films()

    def _update_db(self, entity: dict, sample: str) -> str:
        db = self.database()
        if db.readonly:
            return "The database is read-only right now; the next sync takes the values over."
        entry = elab.entry_from_entity(entity, "experiments")
        if entry is None or entry.sample != sample:
            return "The database is updated by the next sync."
        elab.apply_entry(db, entry, force=True)
        from .db_widgets import BUS
        BUS.changed.emit()
        return f"Database updated ({sample})."
