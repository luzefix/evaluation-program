"""Registry of the evaluation methods (tabs of the main window).

One line per method; the main window, sidebar, start page and the workspace dialog are all
built from this list. To add a tab, append one ``Method(...)`` line (and, if the tab needs
wiring after it is created, a ``_build_<key>`` method in ``gui/app.py``).

``scope`` says which workspace a method belongs to by default: ``film`` (thin films),
``crystal`` (single crystals / bulk) or ``both``. Nothing here imports Qt or a tab module:
``module``/``cls`` are imported lazily the first time the tab is shown.
"""

from __future__ import annotations

from dataclasses import dataclass

GROUPS = ["Structure", "Transport", "Magnetism", "Lab"]       # order of the sidebar sections
SCOPES = ("film", "crystal", "both")


@dataclass(frozen=True)
class Method:
    key: str            # attribute of the main window that holds the tab (window.<key>)
    title: str          # tab title
    group: str          # sidebar section, one of GROUPS
    scope: str          # 'film' | 'crystal' | 'both'
    module: str         # module in evalprog.gui (imported on first use)
    cls: str            # class in that module
    pages: tuple = ()   # sidebar entries of this tab (default: the title)
    attrs: tuple = ()   # further window attributes this tab provides (default: just the key)

    @property
    def page_names(self) -> tuple:
        return self.pages or (self.title,)

    @property
    def attr_names(self) -> tuple:
        return (self.key,) + tuple(a for a in self.attrs if a != self.key)


METHODS: list[Method] = [
    # ---- Structure
    Method("xrd", "XRD", "Structure", "film", "xrd_tab", "XRDTab", attrs=("rocking", "xrd_tabs")),
    Method("xrr", "XRR", "Structure", "film", "xrr_tab", "XRRTab"),
    Method("rsm", "RSM", "Structure", "film", "rsm_tab", "RSMTab"),
    Method("afm", "AFM", "Structure", "film", "afm_tab", "AFMTab"),
    Method("ellipsometry", "Ellipsometry", "Structure", "film", "ellipsometry_tab", "EllipsometryTab"),
    Method("tem", "TEM", "Structure", "both", "tem_tab", "TEMTab"),
    Method("ebsd", "EBSD", "Structure", "both", "ebsd_tab", "EBSDTab"),
    Method("lamella", "Lamella 3D", "Structure", "both", "lamella_tab", "LamellaTab"),
    # ---- Transport
    Method("rt", "R(T)", "Transport", "both", "rt_tab", "RTTab"),
    Method("harmonics", "R(H) / Harmonics", "Transport", "film", "harmonics_tab", "HarmonicsTab",
           pages=("R(H)", "Induction", "Higher harmonics")),
    Method("iv", "IV", "Transport", "both", "iv_tab", "IVTab"),
    Method("noise", "Noise", "Transport", "both", "noise_tab", "NoiseTab"),
    Method("relaxation", "Relaxation", "Transport", "both", "relaxation_tab", "RelaxationTab"),
    Method("fsweep", "f-Sweep", "Transport", "both", "fsweep_tab", "FreqSweepTab"),
    # ---- Magnetism
    Method("mpms", "MPMS", "Magnetism", "crystal", "mpms_tab", "MPMSTab"),
    Method("heatcap", "Heat capacity", "Magnetism", "crystal", "heatcap_tab", "HeatCapacityTab"),
    Method("phase", "Phase diagram", "Magnetism", "both", "phase_tab", "PhaseDiagramTab"),
    # ---- Lab
    Method("madgrowth", "MAD growth", "Lab", "film", "mad_growth_tab", "MADGrowthTab"),
    Method("database", "Database", "Lab", "both", "db_tab", "DatabaseTab"),
    Method("explore", "Sample explorer", "Lab", "both", "explore_tab", "SampleExplorerTab"),
    Method("plan", "Planer", "Lab", "both", "plan_tab", "PlanTab"),
    Method("todos", "To-dos", "Lab", "both", "todo_tab", "TodoTab"),
    Method("resources", "Resources", "Lab", "both", "resources_tab", "ResourcesTab"),
    Method("crystal", "Crystal growth", "Lab", "crystal", "crystal_growth_tab", "CrystalGrowthTab"),
]

BY_KEY = {m.key: m for m in METHODS}


def sections() -> list[tuple[str, list[str]]]:
    """Sidebar sections (heading, page names) in registry order."""
    heads = list(GROUPS) + [m.group for m in METHODS if m.group not in GROUPS]
    out = []
    for h in dict.fromkeys(heads):
        pages = [p for m in METHODS if m.group == h for p in m.page_names]
        if pages:
            out.append((h, pages))
    return out


def attr_owner() -> dict[str, str]:
    """window attribute name -> key of the method that provides it."""
    return {a: m.key for m in METHODS for a in m.attr_names}


def default_methods(workspace: str) -> list[str]:
    """Method keys preselected for a workspace: 'films', 'crystals' or 'both'."""
    want = {"films": ("film", "both"), "crystals": ("crystal", "both")}.get(workspace, SCOPES)
    return [m.key for m in METHODS if m.scope in want]
