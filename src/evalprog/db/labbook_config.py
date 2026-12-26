"""What goes into a lab book (elabFTW) entry, per measurement type.

Edit this file to change which parameters and results appear in the lab book.
Everything else (layout, order, number format) is the same for all tabs and lives
in :mod:`evalprog.db.labbook` (layout as in ``LABBOOK_STYLE.md``).

``SECTIONS``: fixed headings (h3) inside the section "Auswertung" (and the "Messtag" blocks), see LABBOOK_STYLE.md 2.3.
Never rename a heading: the program finds existing sections by it.

``TECHNIQUES``: one entry per technique name used by the tabs (``Measurement.technique``):

* ``section``: key in ``SECTIONS``.
* ``params``: measurement parameters, shown as a short list ``name = value unit``.
  Each item is ``(name, source, unit)``. ``source`` is looked up first among the results,
  then among the settings of the measurement; several sources separated by ``|`` are tried
  in turn. A pair of numbers (e.g. a range) is shown as ``a – b``. Units A, V, Hz, Ω, m, s
  get an SI prefix automatically (``1e-5 A`` -> ``10 µA``). Keep this list short (≤ 6).
  Only what differs between measurements of this kind: whatever is (nearly) always the same
  (X-ray wavelength, fit method, ...) is left out here and so appears under the settings in "Details".
* ``results``: result keys that go into the lab book, in this order. Those in ``KEY_RESULTS`` are
  always visible, the others are in "Details". A trailing ``*``
  matches all keys starting with the text (``"Tc*"``: Tc_onset, Tc_mid, ...). Text results
  (not numbers) are only shown when listed without ``*``.
* ``heading`` (optional): name of a parameter shown next to the day in a thin-film entry.
* ``hide`` (optional): result keys never shown, even if a ``*`` pattern matches them.
"""

from __future__ import annotations

SECTIONS = {
    "rh": "R(H) kontinuierlich",
    "rh_step": "R(H) stepwise",
    "rt": "R(T) kontinuierlich",
    "rt_step": "R(T) stepwise",
    "rphi": "R(φ)",
    "relax": "Relaxation",
    "rf_step": "R(f) Frequenzscan",
    "fscan": "Frequenzscan (Sweeper)",        # written by the lock-in program
    "noise": "Rauschanalyse",
    "iv": "IV-Kennlinien",
    "noise_tc": "Rauschanalyse Zeitkonstante",
    "xrd": "XRD 2θ-ω",
    "xrc": "Rocking curve",
    "xrf": "Laue fringes / superlattice",
    "rsm": "RSM",
    "xrr": "XRR",
    "afm": "AFM",
    "tem": "TEM",
    "ebsd": "EBSD",
    "mpms": "MPMS",
    "hc": "Wärmekapazität",
    "ellipso": "Ellipsometrie",
    "wiring": "Kontaktierung",
    "cmp": "Vergleiche",
    "other": "Weitere Messungen",
}

TECHNIQUES = {
    # ------------------------------------------------------------- transport
    "R(H)": {
        "section": "rh",
        "params": [("T", "T", "K"), ("I", "I", "A"), ("f", "f", "Hz"), ("Winkel", "angle", "°"),
                   ("B_max", "B_max", "T"), ("Geometrie", "geometry", "")],
        "results": ["R_H", "n", "Type", "dRxy/dB", "drhoxy/dB", "MR", "R(0)",         # normal Hall effect, MR
                    "R0", "A1", "Hc1", "w1", "A2", "Hc2", "w2",          # Hall fit (AHE/THE)
                    "n1*", "μ1*", "n2*", "μ2*", "α", "l_φ", "B_φ*",    # two-band, HLN
                    "phi", "C parallel",                                 # inductance
                    "dT_2w max"],                                        # heating
    },
    "R(H) stepwise": {               # R(H) evaluated with the bin-average (stepwise) method: same content
        "section": "rh_step",
        "params": [("T", "T", "K"), ("I", "I", "A"), ("f", "f", "Hz"), ("Winkel", "angle", "°"),
                   ("B_max", "B_max", "T"), ("Geometrie", "geometry", "")],
        "results": ["R_H", "n", "Type", "dRxy/dB", "drhoxy/dB", "R0", "A1", "Hc1", "w1", "A2", "Hc2", "w2",
                    "n1*", "μ1*", "n2*", "μ2*", "α", "l_φ", "B_φ*", "phi", "C parallel", "dT_2w max"],
    },
    "R(T)": {
        "section": "rt",
        "params": [("I", "I|I_A", "A"), ("f", "f_Hz", "Hz"), ("B", "B|B_T", "T"), ("T", "T_range_K", "K"),
                   ("Kanal", "channel", "")],
        "results": ["Tc_onset", "Tc_mid", "Tc_zero", "dTc", "T_MI*", "T_Rmin*", "hysteresis", "RRR*",
                    "rho(300 K)", "fit:*", "T_n", "fitseries:model", "fitseries:T_range", "fitseries:*"],
        "hide": ["fit:T_min", "fit:T_max", "fit:R2"],
    },
    "R(φ)": {                        # angle scan (rotator): AMR / planar Hall effect
        "section": "rphi",
        "params": [("T", "T", "K"), ("B", "B", "T"), ("I", "I", "A"), ("f", "f", "Hz"), ("Geometrie", "geometry", "")],
        "results": ["AMR", "PHE amplitude", "R(φ) mean", "R max", "R min", "A2φ", "φ2", "A1φ", "φ1", "A4φ", "φ4"],
    },
    "Relaxation": {
        "section": "relax",
        "params": [("T", "T", "K"), ("H", "H", "T"), ("f", "f", "Hz"), ("I", "I", "µA"),
                   ("Fitmodell", "model_name", "")],
        "results": ["tau*", "beta", "tau_mean", "alpha", "S", "S_rel"],
    },
    "f-Scan": {
        "section": "rf_step",
        "params": [("T", "T", "K"), ("H", "H", "T"), ("I", "I", "µA"), ("Fitmodell", "model_name", "")],
        "results": ["fc", "tau", "f_peak", "f0", "Q", "gamma", "alpha", "n"],
    },
    "IV": {
        "section": "iv",
        "params": [("T", "T", "K"), ("H", "H", "T"), ("V_crit", "V_crit_uV", "µV"), ("Spannung", "voltage_column", "")],
        "results": ["R", "Ic_plus", "Ic_minus", "dIc", "eta", "n_plus", "n_minus"],
    },
    "Noise": {
        "section": "noise",
        "params": [("Kanal", "channel", ""), ("Band", "band_Hz", "Hz"), ("Segment", "segment_s", "s")],
        "results": ["alpha", "A_1Hz", "W", "P_band", "rms"],
    },
    # ------------------------------------------------------------- structure
    "XRD": {
        "section": "xrd",
        "params": [("Substrat", "substrate", "")],
        "results": ["c", "eps_zz", "zero shift Z"],
    },
    "XRC": {
        "section": "xrc",
        "params": [("2θ", "2theta", "°")],
        "results": ["FWHM_arcsec", "omega0", "FWHM_arcsec diffuse", "ratio sharp/total"],
    },
    "XRF": {                         # Laue fringes / superlattice (sub-tab of the XRD tab)
        "section": "xrf",
        "params": [("Substrat", "substrate", "")],
        "results": ["thickness (Laue*", "unit cells*", "c (Laue fit)", "N (Laue fit)", "sigma_N*",
                    "SL period*", "SL0 2theta", "c mean*", "d_A*", "d_B*", "f_B/f_A*", "thickness (SL*"],
    },
    "RSM": {
        "section": "rsm",
        "params": [("Substrat", "substrate", ""), ("Reflex", "hkl_substrate", ""), ("Richtung", "direction", "")],
        "results": ["a_ip", "c", "eps_xx", "eps_zz", "relaxation"],
    },
    "XRR": {
        "section": "xrr",
        "params": [],
        "results": ["thickness", "roughness", "density", "total thickness", "Kiessig thickness"],
    },
    "AFM": {
        "section": "afm",
        "params": [("Kanal", "channel", ""), ("Bildbreite", "width_nm", "nm")],
        "heading": "Bildbreite",         # tells several images of one film apart (Sq depends on it)
        # step analysis: height histogram, line profile (staircase fit), lines drawn along step edges
        "results": ["Sq", "Sa", "Step height*", "Step 1→2*", "Step 2→3*", "Step 3→4*", "Mean |step|*",
                    "Line step*", "Mean terrace width*", "Terrace width*", "Miscut angle",
                    "pits: density", "islands: density"],
    },
    "TEM": {
        "section": "tem",
        "params": [("Detektor", "detector", ""), ("Pixelgröße", "pixel size", "nm"),
                   ("Hochspannung", "high tension kV", "kV")],
        "results": ["thickness", "unit cells", "repeat_perp", "repeat_par", "strain_perp", "strain_par",
                    "interface width*", "interfaces"],
    },
    "Ellipsometry": {
        "section": "ellipso",
        "params": [("λ", "wavelength_nm", "nm"), ("Winkel", "angle_deg", "°"), ("Modus", "mode", "")],
        "results": ["thickness", "total thickness", "n", "k", "A", "roughness", "growth rate",
                    "chi2 (reduced)"],
    },
    "EBSD": {
        "section": "ebsd",
        "params": [("Schrittweite", "step size", "µm"), ("Phase", "phase", ""),
                   ("Korngrenzen ab", "threshold_deg", "°")],
        "results": ["grains", "ECD mean", "ECD median", "ECD area-weighted", "aspect ratio mean", "GOS mean",
                    "KAM mean", "low-angle boundaries", "fraction Σ*", "texture max*", "indexed fraction"],
    },
    # ------------------------------------------------------------- magnetism
    "MPMS": {
        "section": "mpms",
        "params": [("Messart", "measurement", ""), ("Größe", "quantity", ""), ("Untergrund", "background", "")],
        "results": ["Ms*", "Mr*", "Hc*", "H_EB*", "Tc*", "T_irr*", "theta_CW", "mu_eff"],
    },
    "Heat capacity": {
        "section": "hc",
        "params": [("Feld", "field_T", "T"), ("Normierung", "unit", ""), ("Untergrund", "background_model", "")],
        "results": ["gamma", "beta", "theta_D", "N_EF", "T_peak", "T_step", "Tc_jump", "dC", "dC/(gamma Tc)",
                    "dS_mag*", "Schottky_*"],
    },
}

# ----------------------------------------------------------------- thin films
# A thin-film sample entry (eLab category below, made from the template below) is not split into
# measurement days: every characterisation method has a fixed place in the characterisation table
# of the template (left cell = method, right cell = "Overview:" + accordion "Detailed Information").
# An export of such a method into a thin-film entry goes there: the figure under "Overview:",
# parameters and results in an accordion inside "Detailed Information".
# Everything else (R(H), noise, relaxation, MPMS, ... and any export into a measurement entry)
# is sorted by measurement day as above.
THIN_FILM = {
    "category": "Thin Film Growth",
    "template": "MAD Sample",            # template title in eLab (used for new thin-film entries)
    # technique -> text of the left cell of its row in the characterisation table
    "slots": {
        "XRD": "XRD",
        "XRC": "XRD",                    # rocking curve: same place as the 2θ-ω scan
        "XRF": "XRD",                    # Laue fringes / superlattice: also in the XRD row (own export)
        "RSM": "RSM",
        "AFM": "Atomic Force Microscope",
        "TEM": "TEM",
        "R(T)": "R(T)",
        "Ellipsometry": "Ellipsometry",
        "XRR": "XRR",
    },
    # results written into the summary table of the template ("Parameter | d | R | c | a | RRR"),
    # only into empty cells: technique -> [(result key, column)] or [(result key, column, unit)]
    # (with a unit, only results in that unit: e.g. AFM Sq of a height image, not of a phase image)
    "summary": {
        "XRD": [("c", "c")],
        "RSM": [("a_ip", "a"), ("c", "c")],
        "R(T)": [("RRR*", "RRR")],
        "XRR": [("total thickness", "d", "nm")],      # sum of the film layers = film thickness
        "AFM": [("Sq", "R", "nm")],                   # RMS roughness of the height image
        "TEM": [("thickness", "d", "nm")],            # film thickness from the cross-section image
        "Ellipsometry": [("total thickness", "d", "nm")],   # layer-model thickness (sum of the films)
    },
}

# ----------------------------------------------------------------- key results
# The few main results of a technique, shown
# * in the visible part of every lab book row (all other results are in its "Details"),
# * as a label in the plot sent to the lab book (only the main plot is sent, no zoom/residual panels),
# * in a thin-film entry: in the left cell of the method's row, under the method name.
# Same pattern rules as "results" above.
KEY_RESULTS = {
    "XRD": ["c", "eps_zz"],
    "XRC": ["FWHM_arcsec"],
    "XRF": ["thickness (Laue fit)", "thickness (Laue fringes)", "SL period (fit)", "SL period (satellites)"],
    "RSM": ["a_ip", "c", "relaxation"],
    "XRR": ["thickness", "roughness"],
    "AFM": ["Sq", "Step height*", "Mean |step|*", "Line step*", "Mean terrace width*", "Miscut angle"],
    "TEM": ["thickness", "repeat_perp", "strain_perp"],
    "Ellipsometry": ["total thickness", "n", "k", "growth rate"],
    "EBSD": ["ECD mean", "ECD median", "grains"],
    "R(T)": ["Tc_mid", "Tc_zero", "Tc_onset", "T_MI*", "T_feature1", "RRR*", "rho(300 K)", "T_n"],
    "R(H)": ["R_H", "n", "dRxy/dB", "drhoxy/dB", "MR", "Hc1", "Hc2"],
    "R(H) stepwise": ["R_H", "n", "dRxy/dB", "drhoxy/dB", "Hc1", "Hc2"],
    "R(φ)": ["AMR", "PHE amplitude", "φ2"],
    "MPMS": ["Ms*", "Hc*", "Tc (inflection)", "theta_CW", "mu_eff", "H_EB*"],
    "Heat capacity": ["gamma", "theta_D", "Tc_jump", "T_peak"],
    "Noise": ["alpha", "A_1Hz"],
    "IV": ["Ic_plus", "Ic_minus", "eta"],
    "Relaxation": ["tau*", "beta"],
    "f-Scan": ["fc", "tau", "Q"],
}

# result key -> name shown in the lab book
NAMES = {"FWHM_arcsec": "FWHM", "FWHM_arcsec diffuse": "FWHM diffuse", "omega0": "ω0", "eps_zz": "ε_zz",
         "eps_xx": "ε_xx", "rho(300 K)": "ρ(300 K)", "drhoxy/dB": "dρ_xy/dB"}

# shown for a technique that is not listed above
DEFAULT = {"section": "other", "params": [], "results": []}


def technique(name: str) -> dict:
    return TECHNIQUES.get(name, DEFAULT)


def thin_film_slot(name: str) -> str | None:
    """Left-cell text of the fixed place of a technique in a thin-film entry, or None."""
    return THIN_FILM["slots"].get(name)


def is_thin_film(category: str | None) -> bool:
    return (category or "").strip().lower() == THIN_FILM["category"].lower()
