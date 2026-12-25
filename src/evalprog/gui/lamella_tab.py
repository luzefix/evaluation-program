"""Lamella 3D tab. The code is the shared package evalprog.lamella3d (master: folder lamella3d next to the
repository, copied with its sync.py), which the lock-in program uses as well."""

from __future__ import annotations

from evalprog.lamella3d.gui import LamellaWidget
from evalprog.lamella3d.labbook import LabBook


def _client():
    from evalprog.db import elab
    cfg = elab.load_config()
    if not elab.is_configured(cfg):
        raise RuntimeError("elabFTW is not set up (Database tab).")
    return elab.Client(cfg)


def _entry(name: str):
    """Lab book entry of a sample of the database, None if there is none."""
    from .db_widgets import current_db, known_sample
    known = known_sample(name)
    s = (current_db().get_sample(known) or {}) if known else {}
    return (s.get("elab_kind") or "experiments", int(s["elab_id"])) if s.get("elab_id") else None


class LamellaTab(LamellaWidget):
    def __init__(self, parent=None):
        super().__init__(parent, labbook=LabBook(_client, _entry))
