"""Workspace dialog: name, workspace (thin films / crystals / both) and the methods to show.

Shown at the first start and from 'Settings > Workspace and methods …'. The methods are
preselected by the workspace and can be changed; methods that are not ticked stay reachable
from the 'Methods' menu."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit,
                               QRadioButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QHBoxLayout)

from evalprog import profile, registry


def needed() -> bool:
    """Ask at start? Never in tests / smoke runs, and only while no profile was saved."""
    if os.environ.get("EVALPROG_SMOKE") or os.environ.get("EVALPROG_NO_SETUP") or os.environ.get("EVALPROG_DB"):
        return False
    return not profile.exists()


class WorkspaceDialog(QDialog):
    def __init__(self, current: profile.Profile, first: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Workspace" if not first else "Welcome – choose your workspace")
        self.resize(520, 640)
        v = QVBoxLayout(self)
        if first:
            v.addWidget(QLabel("Choose what you work on. The program then shows only the matching methods; "
                               "all others stay available in the <b>Methods</b> menu. "
                               "You can change this later under Settings."))
            v.itemAt(0).widget().setWordWrap(True)
        form = QFormLayout()
        self.ed_name = QLineEdit(current.name)
        self.ed_name.setPlaceholderText("your name (optional)")
        form.addRow("Name", self.ed_name)
        v.addLayout(form)

        row = QHBoxLayout()
        self.group = QButtonGroup(self)
        self.radios = {}
        for key, label in profile.WORKSPACES.items():
            r = QRadioButton(label)
            self.radios[key] = r
            self.group.addButton(r)
            row.addWidget(r)
        self.radios.get(current.workspace, self.radios["both"]).setChecked(True)
        v.addLayout(row)

        v.addWidget(QLabel("Methods (preselected by the workspace, change as you like):"))
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self._items = {}
        by_group = {}
        for m in registry.METHODS:
            g = by_group.get(m.group)
            if g is None:
                g = QTreeWidgetItem(self.tree, [m.group])
                g.setFlags(g.flags() | Qt.ItemIsUserTristate | Qt.ItemIsUserCheckable)
                by_group[m.group] = g
            it = QTreeWidgetItem(g, [f"{m.title}   ({', '.join(m.page_names)})" if m.pages else m.title])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            self._items[m.key] = it
        self.tree.expandAll()
        v.addWidget(self.tree, 1)
        self._set_methods(current.visible())
        for r in self.radios.values():
            r.toggled.connect(self._on_workspace)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def workspace(self) -> str:
        return next((k for k, r in self.radios.items() if r.isChecked()), "both")

    def _set_methods(self, keys):
        keys = set(keys)
        for k, it in self._items.items():
            it.setCheckState(0, Qt.Checked if k in keys else Qt.Unchecked)

    def _on_workspace(self, checked):
        if checked:
            self._set_methods(registry.default_methods(self.workspace()))

    def result_profile(self) -> profile.Profile:
        keys = [k for k, it in self._items.items() if it.checkState(0) == Qt.Checked]
        return profile.Profile(self.ed_name.text().strip(), self.workspace(), keys,
                               [m.key for m in registry.METHODS])


def run_workspace(window, first: bool = False):
    """Open the dialog and apply the result (saved per user). Cancel at the first start keeps all methods."""
    cur = profile.current()
    if first and not profile.exists():
        cur = profile.Profile.for_workspace("both")
    dlg = WorkspaceDialog(cur, first, window)
    if dlg.exec():
        p = dlg.result_profile()
    elif first:
        p = profile.Profile.for_workspace("both", cur.name)
    else:
        return
    profile.save(p)
    window.apply_profile(p)
