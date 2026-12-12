"""Column picker of the Database tab: tick the columns to show, grouped, with search and order.

The choice is saved in the user's settings (per Windows user, separately for the
'per measurement' and 'per sample' view). Columns that appear later (new results, new
columns of a newer program version) are shown if they are shown by default.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QPushButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from evalprog.db.overview import chosen_columns, column_group

from .widgets import settings

GROUP_ORDER = ["Sample", "Structure / characterization", "Synthesis (key parameters)", "Results:",
               "Details:", "Synthesis (all parameters)", "elabFTW entry", "Files and dates", "Other"]


def _group_rank(g: str) -> int:
    for i, p in enumerate(GROUP_ORDER):
        if g == p or (p.endswith(":") and g.startswith(p)):
            return i
    return len(GROUP_ORDER)


def _as_list(v):
    if v is None or v == "":
        return None
    return [v] if isinstance(v, str) else list(v)


def load_choice(key: str) -> tuple[list | None, list | None]:
    s = settings()
    return _as_list(s.value(key, None)), _as_list(s.value(key + "_known", None))


def save_choice(key: str, visible: list | None, known: list | None = None):
    s = settings()
    if visible is None:
        s.remove(key)
        s.remove(key + "_known")
    else:
        s.setValue(key, list(visible) or [""])        # an empty list would not be stored
        s.setValue(key + "_known", list(known or []))


def visible_columns(key: str, default: list, available: list) -> list:
    saved, known = load_choice(key)
    if saved is not None:
        saved = [c for c in saved if c]
    return chosen_columns(default, available, saved, known)


class ColumnPicker(QDialog):
    """Left: all columns in groups with ticks (a group tick switches the whole group),
    search field. Right: the ticked columns in display order (drag to reorder)."""

    def __init__(self, all_cols, visible, attrs: dict, default=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Columns to show")
        self.resize(820, 640)
        self.all_cols = list(all_cols)
        self.default = [c for c in (default or []) if c in self.all_cols]
        self.reset = False
        self._busy = False

        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("search columns, e.g. Tc, space, XRD c")
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.textChanged.connect(self._filter)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemChanged.connect(self._on_item_changed)
        groups: dict[str, QTreeWidgetItem] = {}
        for c in sorted(self.all_cols, key=lambda c: (_group_rank(column_group(c, attrs)),
                                                       column_group(c, attrs), self.all_cols.index(c))):
            g = column_group(c, attrs)
            if g not in groups:
                gi = QTreeWidgetItem([g])
                gi.setFlags(gi.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
                self.tree.addTopLevelItem(gi)
                groups[g] = gi
            it = QTreeWidgetItem([str(c)])
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsAutoTristate)
            it.setData(0, Qt.UserRole, c)
            groups[g].addChild(it)
        self.groups = groups

        self.lw = QListWidget()
        self.lw.setDragDropMode(QAbstractItemView.InternalMove)
        self._set_checked(visible)

        b_none = QPushButton("Untick all")
        b_none.clicked.connect(lambda: self._set_checked([]))
        b_def = QPushButton("Default")
        b_def.setToolTip("Tick the columns shown by default (the 'Show' checkboxes then apply again)")
        b_def.clicked.connect(self._reset)
        b_all = QPushButton("Tick all")
        b_all.clicked.connect(lambda: self._set_checked(self.all_cols))
        b_exp = QPushButton("Expand / collapse")
        b_exp.clicked.connect(self._toggle_expand)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("Tick the columns to show (a group tick switches the whole group):"))
        lv.addWidget(self.ed_search)
        lv.addWidget(self.tree)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Shown, in this order (drag to reorder):"))
        rv.addWidget(self.lw)
        h = QHBoxLayout()
        h.addWidget(left, 3)
        h.addWidget(right, 2)
        btns = QHBoxLayout()
        for b in (b_none, b_all, b_def, b_exp):
            btns.addWidget(b)
        btns.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addLayout(h)
        v.addLayout(btns)
        v.addWidget(QLabel("Saved for your user; columns that appear later are shown if they are shown "
                           "by default."))
        v.addWidget(bb)

    # ----------------------------------------------------------------
    def _leaves(self):
        for gi in self.groups.values():
            for j in range(gi.childCount()):
                yield gi.child(j)

    def _set_checked(self, cols):
        cols = [c for c in cols if c in self.all_cols]
        want = set(cols)
        self._busy = True
        self.tree.blockSignals(True)
        for it in self._leaves():
            it.setCheckState(0, Qt.Checked if it.data(0, Qt.UserRole) in want else Qt.Unchecked)
        self.tree.blockSignals(False)
        self._busy = False
        self.lw.clear()
        for c in cols:
            self.lw.addItem(QListWidgetItem(str(c)))
        for gi in self.groups.values():
            gi.setExpanded(any(gi.child(j).checkState(0) == Qt.Checked for j in range(gi.childCount())))

    def _on_item_changed(self, item, _col):
        if self._busy or item.parent() is None:
            return                             # group items: Qt sets their children itself
        c = item.data(0, Qt.UserRole)
        shown = [self.lw.item(i).text() for i in range(self.lw.count())]
        if item.checkState(0) == Qt.Checked and str(c) not in shown:
            self.lw.addItem(QListWidgetItem(str(c)))
        elif item.checkState(0) != Qt.Checked and str(c) in shown:
            self.lw.takeItem(shown.index(str(c)))

    def _filter(self, text):
        terms = text.lower().split()
        for gi in self.groups.values():
            n = 0
            for j in range(gi.childCount()):
                it = gi.child(j)
                ok = all(t in it.text(0).lower() or t in gi.text(0).lower() for t in terms)
                it.setHidden(not ok)
                n += ok
            gi.setHidden(n == 0)
            if terms:
                gi.setExpanded(n > 0)

    def _toggle_expand(self):
        expand = not any(gi.isExpanded() for gi in self.groups.values())
        for gi in self.groups.values():
            gi.setExpanded(expand)

    def _reset(self):
        self.reset = True
        self.accept()

    def columns(self) -> list:
        return [self.lw.item(i).text() for i in range(self.lw.count())]
