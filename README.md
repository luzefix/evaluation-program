# Evaluation Program

Desktop application (Qt / PySide6) for evaluating thin-film measurements:
growth and structural characterisation (XRD, RSM) and low-temperature transport.
All analysis code lives in `evalprog.core` and can be used from scripts or
notebooks without the GUI.

| Tab | Status |
| --- | --- |
| XRD (symmetric 2θ-ω) | substrate database, automatic substrate peak fit, zero-shift and sample-height correction, film peaks, out-of-plane strain |
| RSM | 2D pseudo-Voigt fits, substrate-based Δ2θ/Δω correction, in-/out-of-plane lattice, strain, relaxation |
| R(T) | QD ETO / Resistivity option / Zurich lock-in (LabVIEW and Python lock-in program .h5/.csv) files, T_c analysis, magnetic kinks, MIT, RRR, ρ and R_sheet |
| R(H) / Harmonics | Zurich lock-in field sweeps (LabVIEW or Python lock-in program .h5/.csv) with 1f/2f/3f: symmetrisation, R(T), heating from 3f, normal Hall subtraction, R_H and n, multi-channel AHE/THE tanh decomposition, emergent inductance (phase / capacitance correction), series comparisons with power-law fits |
| Noise | lock-in noise time series (HDF5/CSV, any size, streamed): Welch PSD with errors, lock-in filter correction, 1/f^α fit, integrated noise, lines, drift, spectrogram, comparison with references (ratio, χ² test) |
| AFM | Bruker NanoScope `.spm` / ASCII matrices: scar removal, plane / polynomial / terrace levelling, line alignment, roughness, terrace levels and step heights, profiles, PSD, pits / islands |
| Rocking curve (XRD sub-tab) | ω scans (`.xrdml`, two-column): Gauss / Lorentz / pseudo-Voigt / split pseudo-Voigt, optional broad diffuse component, FWHM in arcsec |
| XRR | Parratt + Névot–Croce, layer model from formula + density, local / global fit, Kiessig thickness, SLD profile |
| Relaxation, f-Sweep | lock-in signal vs. time after a step / vs. frequency, fits (exponentials, power laws, RC, Debye, Cole–Cole, resonator …) |
| MPMS | M(T), M(H) |
| Phase diagram | H–T diagram from the transitions saved in the database |
| Ellipsometry | in-situ polarisation-modulation log, calibration baseline, Ψ/Δ |
| Database, Planer | sample database, chair-drive archive, elabFTW labbook, measurement plan per sample |
| Resources | substrates, precursors and consumables from the elabFTW inventory: storage place, quantity, estimated rest, low-stock marks |
| TEM | Gatan `.dm3` / `.dm4` cross sections (STEM / TEM images, EDS / EELS maps, spectrum images): scale bar, profile across the interfaces, film thickness and interface width (erf fit), lattice repeats ⊥ / ∥ per layer and strain relative to the substrate, FFT |
| EBSD | EDAX `.ang`, Oxford `.ctf` / `.h5oina` orientation maps: IPF colour maps (x / y / z), phase and quality maps, grain segmentation with size statistics (ECD, aspect ratio, GOS), KAM, misorientation distribution (Σ3 twins for cubic), pole figures |

## Installation

Python ≥ 3.10.

```bash
git clone <repo-url> evaluation-program
cd evaluation-program
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
evalprog            # or: python -m evalprog   or: python run.py
```

In Spyder run `run.py` with "Execute in an external system terminal" (or set the
graphics backend to Qt).

### Installer for colleagues

Download `EvaluationProgram-<version>-setup.exe` from the
[releases](https://github.com/luzefix/evaluation-program/releases) and run it (no admin rights
needed). On the first start the program asks where the database and the archive folder are
(*File → Setup*). *Help → Check for updates* tells you when a newer version is out.

To publish a release: set `__version__` in `src/evalprog/__init__.py`, commit, then
`git tag v<version>` and `git push --tags`; the *Release* workflow builds the installer.

### Stand-alone app

```bash
pip install pyinstaller
pyinstaller evaluation_program.spec
```

The app is created in `dist/EvaluationProgram/` (Windows `EvaluationProgram.exe`,
macOS `EvaluationProgram.app`). Build on the operating system you want to run it on.

## Everyday workflow

* **Drag & drop** files onto the window: they go into the visible page. *File → Save / Open
  session* stores the file lists of all pages.
* **Evaluation menu** (acts on the visible page):
  * *Save settings as preset … / Apply preset*: all controls of the page under a name
    (e.g. "STO (001) Empyrean", "Hall 2 K"). Presets are JSON files in
    `~/.evaluation_program/presets/` and can be copied to colleagues.
  * *Batch evaluation …*: choose files or a folder and a preset; every file is loaded and
    evaluated, the results of all files end up in one table (CSV export) and, if ticked, in
    the database. XRD fits the substrate peaks of every scan.
  * *Watch folder for new files …*: files that the measurement program writes into a folder
    are loaded as soon as they stop growing.
* **Exports** (CSV and PNG) contain the program version, the git commit and the settings of
  the page (`# Program:` / `# Settings:` lines, PNG text chunks), so a figure can be traced
  back to how it was made.
* **Problems**: a file that cannot be read gives a message with the file name and the likely
  cause; details go to the error log (*Help → Open error log*,
  `~/.evaluation_program/evalprog.log`). Freezes are in the performance log, crashes in
  `crash.log`.
* **F1** shows the help section of the visible page. Pages with fits also have a tab
  **Methods and equations** (German or English).
* **View → Language / Sprache** switches the interface between English and German (after a
  restart). New labels: add a line to `src/evalprog/i18n/de.py`.

## XRD

1. **Load scan**: `.xy` (two columns, as converted from `.xrdml`) or `.xrdml` directly.
2. **Substrate**: choose substrate and orientation, *Find & fit substrate peaks*.
   All allowed substrate reflections inside the scan range are located (± search
   window around the calculated position) and the strongest ones (up to *Max. peaks*)
   are fitted with a pseudo-Voigt (Kα1 only, optionally asymmetric) on a linear background.
   Kα2 is never fitted: the hybrid monochromator removes it, although the files still name it. Poisson weights
   (1/√I) are used. An extra peak (film peak, shoulder) inside the window is added
   automatically when it improves the fit (BIC).
3. **Correction**: Δ2θ = Z + D·cos θ.
   * 1 peak → zero shift Z only;
   * ≥ 2 peaks → Z and the sample-displacement term D. The sample height is
     s = −D·R/2 (R = goniometer radius, 240 mm for the Empyrean).
   The corrected axis is used for everything afterwards and can be saved as `.xy`.
4. **Film peaks**: drag a range in the upper plot, set phase and (h k l), *Fit selected
   range*. Substrate peaks inside the range are fitted simultaneously. The table gives
   the corrected position, d and the out-of-plane lattice parameter; several reflections
   of one phase are combined (weighted mean) and compared with the bulk value.

## RSM

1. **Load** `.xrdml` area scans or the PANalytical CSV export (`[Scan points]` block).
2. **Substrate reference**: substrate, orientation, in-plane direction and (h k l)
   of the measured substrate reflection (pseudocubic for perovskites, e.g. STO (1 0 3);
   NdGaO3 (110)o uses pseudocubic indices with the [1-10]o or [001]o in-plane spacing).
   *Find substrate peak & correct offset* fits the substrate peak and shifts 2θ and ω
   so that it sits at the calculated position. A rectangle drawn around the
   substrate can be used instead (*Use current ROI*).
3. **Film peak**: drag a rectangle, set phase and (h k l) in the film cell, *Fit ROI*.
   The fit is a rotated 2D pseudo-Voigt with a plane background:
   * weighting *poisson* (default) or *log* (emphasises tails). *none* reproduces the
     old unweighted fit, which is why its RMS was dominated by the peak top;
   * the fitted substrate peak can be subtracted first, so a large ROI does not pull
     the film peak towards the substrate;
   * *robust loss* reduces the influence of streaks / detector artefacts.
4. **Results**: a_ip = 2π√(h²+k²)/|Qx|, c = 2πl/Qz, strains against the bulk
   values, relaxation R = (a_ip − a_sub)/(a_bulk − a_sub), the unstrained lattice
   parameter from the Poisson ratio a_r = (c·a0/c0 + k·a_ip)/(1 + k), k = 2ν/(1−ν),
   and the effective Poisson ratio ν_eff = ε_zz/(ε_zz − 2ε_xx). Selecting a row shows
   Qx and Qz line cuts through the peak (data and fit).

## R(T)

* **Files**: QD MultiVu `.dat` (ETO channels, Resistivity option bridges), LabVIEW
  lock-in files (instrument header with `I=`; each demodulator voltage → R = V/I) and
  any delimited table with a header line. Several files/channels can be overlaid.
* **Branch**: cooling / warming are separated automatically (time order).
* **Quantity**: R, ρ (bar: ρ = R·w·t/L; van der Pauw: ρ = π t/ln2 · R · f), R_sheet,
  R/R(300 K).
* **Superconducting**: normal-state line fitted above the transition;
  T_c,onset (90 %), T_c,mid (50 %), T_c,zero (1 %), onset from the tangent at T_mid,
  ΔT_c (90–10 %), all thresholds adjustable.
* **Magnetic / kinks**: most prominent extrema of dR/dT and d²R/dT² (Savitzky–Golay,
  window adjustable), resistance minima/maxima.
* **Metal–insulator**: T_MI from the extremum of d ln R/dT for both branches and the
  hysteresis width; resistance minimum.
* Click into the plot to add a manual marker. Results are collected in a table and
  can be exported; curves are exported with Origin-style long-name/unit header lines.

## R(H) / Harmonics

Port of the stand-alone higher-harmonics program (same algorithms, English UI).
Files are classified automatically as field sweeps or R(T) curves.

* **Evaluation**: loop split into down/up sweep, resampled on a symmetric field grid,
  sym(B) = [S_down(B) + S_up(−B)]/2, antisym(B) = [S_down(B) − S_up(−B)]/2; output in V or ρ.
  A measurement restarted within one file is detected (last section / each / all).
* **R(T)**: R = ReZ1f/I from R(T) files or imported tables, smoothed dR/dT.
* **R(φ)**: angle scans (rotator, field and temperature constant) are detected automatically; Fourier fit y = c₀ + Σ Aₙ cos(n(φ − φₙ)) (n = 2: AMR/planar Hall effect, optionally 1 and 4), AMR = 2·A₂/c₀, binned curve, polar view, CSV/PNG export; saved to the database and lab book as technique R(φ).
* **Heating (3f)**: ΔT₂ω = 2|V₃f|/(I|dR/dT|) with an automatically matched R(T) curve.
* **Hall**: fit R₀·B (+ A·sgn B) for |B| ≥ B_min, subtract R₀·B, R_H and n.
* **MR & Phase** (sidebar *R(H)*, next to *Hall*): the basic methods for everybody. Choose the
  measurement in the list on the left; the phase of the lock-in signal (Z' = Z·e^(−iφ)) is an optional
  step (default φ = 0). Then MR / two-band / HLN / Kohler.
* **Induction** (own sidebar page): preview → 1 Phase → 2 MR inductance → 3 Hall − NHE →
  4 Hall AHE + THE → Comparison. Two lists on the left: *Measurement files* and *Analyzed files*.
  *Apply this step* writes the step to the analysed file of the measurement (folder `analyzed` next
  to the raw data, JSON; raw data stay unchanged); only measurements with an applied phase are
  listed under *Analyzed files* and can be used in steps 2–4. Applying the phase again with another
  value marks the later steps of that measurement outdated (⚠). A phase moved with the slider but not
  applied is reset when you leave the step. The phase slider has a window *Range* (±180° … ±2°), ◀ ▶,
  arrow keys and *Step*. Phase criteria: Hall – the linear high-field slope is real; MR – Im Z = 0
  around zero field (|µ0H| < H₀), the inductance is then ΔL relative to zero field.
* **Hall fit (AHE/THE)**: one branch (up or down) of the antisymmetrised signal is fitted with
  y = R₀·H + Σ Aᵢ·tanh((H − Hcᵢ)/wᵢ) (1-5 anomalous Hall channels, multistart bounded least
  squares). Excluded field windows (typed as `lo, hi; lo, hi` in T or dragged in the plot) leave the
  THE region out of the fit; the residual ρxy^unc = data − fit is shown over the whole range.
  Stages run in sequence, each warm-started from the previous one (a new channel starts at the
  largest residual); *tight* bounds the previous channels around their old values (A ± tight·|A|,
  w within a factor 1 + tight, Hc ± tight·max(w, 0.02·Hmax)), *Bounds* sets absolute limits
  (`1:Hc=0.1,0.5; 2:w=0.01,0.3; R0=-1,1`; A in the shown unit, Hc/w in T). Table: N, RMS, AIC,
  BIC, AICc, condition number and warnings (correlation > 0.95, parameters at a bound,
  sign-reversed channels). AIC/BIC are only comparable between stages with the same fit range.
  Data, fits, channels and residuals of all stages + comparison table → `output/`.
  (Port of the stand-alone `hall_tool.py`, using evalprog's own reading and symmetrisation.)
* **Inductance**: Z = (ReZ + i·ImZ 1st harmonic)/I, corrected by a parallel capacitance C and a
  phase φ: Z_c = [1/Z − iωC]⁻¹·exp(−iφ); R = Re Z_c, L = Im Z_c/ω. φ comes from the phase bar, C has its own slider; φ from a
  purely resistive reference field range ('Auto φ' in the bar). The correction is applied to the raw up/down sweeps
  and then symmetrised (raw / sym / antisym shown). At one frequency φ and C are not independent.
  (Port of the stand-alone `induction_tool.py`.)
* **Comparison**: any set of sweeps or an automatically selected series (only T, I, f or
  angle varies), normalisation (÷Iⁿ, MR, ÷S(0)), value at B₀ or maximum vs. parameter,
  log-log power-law fit.

All results go to `<measurement folder>/output/` (CSV with Origin header lines) and
`output/figures/`.

## Robust fit errors

*Robust errors* (R(H) → Hall fit, MR / two-band, XRR) replaces the covariance errors by those of up to 200
repeated fits to synthetic data (residual bootstrap with an autoregressive noise model,
`core/boot.py`). Covariance errors assume independent residuals of equal size and a linear model; points on
an interpolated field grid are correlated, which makes them too small, typically by a factor of 2–4. The log lists
error, 68 % range and the old covariance error; database, lab book and CSV then get the new errors. Also
given: errors of the THE hump (with an excluded window, including the extrapolation of the tanh model)
and of the total XRR thickness with the correlation of the layers. Not included: a wrong model, other
minima (fringe order), geometry, phase. XRR errors at only a few counts come out rather too large.

## Rocking curve

Sub-tab of XRD. Reads ω scans from `.xrdml` (one curve per scan line) or two-column files
(ω, intensity). Profiles: Gaussian, Lorentzian, pseudo-Voigt (η free) and split pseudo-Voigt
(left / right FWHM); optionally a second broad component (sharp coherent peak on a diffuse
background, typical for epitaxial films) with common or free centre; background none /
constant / linear. Errors from the covariance (scaled with χ²_red), derived quantities
(integrated intensity, intensity ratio, FWHM in arcsec) by error propagation. *Fit all*
fits every loaded curve with the same model.

## XRR

Parratt recursion with Névot–Croce roughness. Layers are given by chemical formula and mass
density (f1, f2 from the Henke tables, so anomalous dispersion and absorption are included);
Kα1 and Kα2 are summed. Every parameter has a *fit* tick and min / max; the fit range is set
with the spin boxes or by dragging in the plot; local or global (differential evolution)
fit. *Kiessig* estimates the thickness from the fringe spacing as a start value. The SLD
profile and a comparison of several scans are in the sub-tabs.

## AFM

* **Files**: Bruker / Veeco NanoScope (`.spm`, `.000` …, all channels; height in nm
  from Z scale × Zsens) and Gwyddion-style ASCII matrices.
* **Corrections** (in this order, each can be switched off):
  1. background + line alignment, then **scar removal**: streaks 1–3 lines wide that
     differ from the lines above *and* below by > n·σ (σ = robust line-to-line noise),
     at least *min. length* pixels long, are replaced by interpolation along the slow axis;
  2. **background**: plane, polynomial (2nd/3rd order, for piezo bow) or
     *terraces (facet level)*: the plane whose slope is the mean local gradient after
     rejecting step edges, so terraces of a vicinal surface become horizontal (a
     least-squares plane tilts them by the miscut). Last, the median tilt of the single
     terraces is removed, so terraces merged across an undetected step do not tilt the rest;
  3. **line alignment**: median per line (rough films, particles) or *median of
     differences* (terraces, large features: aligns each line to the previous one);
     mean / linear / quadratic per line;
  4. pits and particles (> n·σ) are masked and the fits of 2 and 3 repeated without them;
  5. optional spike removal (median filter), optional smoothing (Gaussian σ or median
     window in nm; reduces noise for step heights, lowers Sq), zero level.
  With *terraces* + *median of differences* the final line offsets and the terrace
  slope are fitted jointly (z = c_terrace + r_line + a·x, edges excluded), so the line
  offsets do not drift like a pure line-to-line alignment does on noisy images.
  *Terrace bow order* (2 or 3, default 2; 0 = off) adds a 2D polynomial to that fit
  (piezo bow / sample bending). Its curvature is measured inside the terraces, with
  one free offset per terrace, so the staircase itself is kept. If the step edges are
  not resolved (one terrace region covers more than half of the image) the bow is
  skipped and the log says so.
* **Step heights of substrates** (e.g. BOE-terminated SrTiO3):
  * *profile line* mode: drag across the steps; *profile width* averages along the step
    edges (dashed band). **Profile ⟂ steps (auto)** sets the line through the image
    centre perpendicular to the step edges (structure tensor of the step-edge
    gradients) and the width to 0.4 × terrace width (terrace width = reference
    step / mean slope), narrow enough that meandering edges are not smeared.
    The profile is fitted with a staircase h = a + b·s + Σ H_k·Θ(s − e_k) (edge zones
    excluded, residual tilt b free); fitted steps below min. step/2 and pits/islands
    (two opposite edges returning to the same level) are dropped. Result: every step
    height ± error, mean |step| ± std/√N, terrace width and miscut angle;
  * *region* mode: drag a rectangle over a few clean terraces; the height histogram of
    the region is fitted with one Gaussian per level, the level spacing gives the step
    heights and a linear fit L = L0 + n·d over all levels gives one step height ± error
    (n from the reference step, e.g. 0.3905 nm). Works also for meandering steps.
* **Analysis**: Sq, Sa, Sz, Ssk, Sku (whole image and without masked features),
  correlation length (ACF = 1/e), height histogram with automatic level detection
  and step heights in units of a reference step (e.g. 0.3905 nm for SrTiO3),
  line profiles (drag a line, adjustable averaging width), 1D PSD along both axes,
  pits / islands relative to a local reference level (count, density, area fraction,
  size, depth, volume).
* **Export**: corrected image as ASCII matrix (opens in Gwyddion), profile, results
  and feature tables as CSV, figures as PNG, into `<data folder>/output/`.

## Files of the Python lock-in program

R(T) and R(H)/Harmonics also read the files written by the Python lock-in program
(Zurich Instruments MFLI + PPMS): `.h5` (group `data`, configuration as attributes)
or its `.csv` copy (same columns; if the `.h5` file with the same name is next to it,
its configuration is used). The format is detected automatically; LabVIEW files are
read as before.

* Columns in SI units: `time` (unix s), `T_K`, `H_T` (converted to Oe: × 10⁴),
  `angle_deg`, `f_Hz`, `<DEV>_d<k>_x/_y` (demodulators), `<DEV>_R<n>_x`,
  `<DEV>_rho<n>_x` (resistance in Ω / resistivity in Ω m computed by the program).
* Harmonics: per lock-in, the 1st–3rd harmonic voltages are the demodulators listed in
  the configuration (`voltage_demods`, default 0, 1, 2), the current is the current
  demodulator (`current_demod` or `current_from`, default `d3` of the first lock-in);
  the median measured current is used as I. Each lock-in becomes its own
  measurement (`<file>_<DEV>_<role>`, e.g. `_DEV30985_xx`, `_DEV7669_xy`); a change of
  the excitation current by > 5 % starts a new section.
* Stepwise sequences: rows with `phase` 0 (idle) and 2 (settling) are skipped, ramp (1)
  and averaging (3) rows are used.
* R(T): the computed `R1…R3` (Ω) and `rho1…rho3` (Ω m) of every lock-in are channels.

## Relaxation and f-Sweep

Both pages read the files of the Python lock-in program (and LabVIEW harmonics files) in the
background, one entry per lock-in / segment. Choose harmonic, V or Z = V/I and X / Y / R / θ,
then a model:

* **Relaxation** (signal vs. time after a field / temperature step): exponential, stretched
  exponential, double exponential, power laws, logarithmic.
* **f-Sweep** (signal vs. reference frequency; sweeper scans `*_Fscan_*.csv`, stepwise R(f)):
  RC low / high pass, Debye, Cole–Cole, Havriliak–Negami, resonator, Lorentz, power law.
  Complex models are fitted to the shown quantity or to X and Y together.

Parameters can be fixed; errors are 1σ from the covariance, derived quantities (⟨τ⟩, Q …)
by error propagation; quality χ²_red, R², AIC, BIC. Ticked entries are fitted together
(*Fit all*); *Fit results* plots each parameter against T, H or f.

## IV

Current-voltage curves of the IV program (Keithley 2611A + PPMS). Load the `.h5` files (single or collection
files, files or whole folders, drag & drop); a CSV copy has no set points and settings and is only used
together with the `.h5` next to it. Kinds: `iv`, `dc_nr`, `ic`, `rt`, `rectify`.

* **Curves**: V(I), log-log and dV/dI per branch, coloured by T or µ0H, compliance points marked.
* **Ic(T, H)**: Ic± (and Ir±) from |V| ≥ V_crit on the outward branch, linearly interpolated, uncertainty ≥ half
  the local current step; optional n from V ∝ Iⁿ.
* **Diode**: ΔIc = Ic+ − |Ic−|, η = ΔIc/(Ic+ + |Ic−|), ΔIc_anti, η_anti, η_sym; η is also shown for 0.25 … 4 × V_crit.
  Warnings: sign change of η with V_crit (offset even in I), η(H = 0) or η_sym ≠ 0 (remanent field, trapped
  vortices; reported, not corrected), Ir < Ic (Joule heating), compliance, aborted branches.
* **Symmetry**: V_oe, V_oo, V_ee, V_eo and γ = V_eo/(V_oe·I·|H|) from the ±I and ±H partners (fields without
  partner are listed). γ is only meaningful in the roughly linear range, not around Ic.
* `rt` runs can be sent to the R(T) tab; `rectify` runs give V_dc(I).

Without the GUI: `evalprog.core.iv.io.load_paths(...)` and `evalprog.core.iv.analysis`.

## Noise

Noise spectra of lock-in time series (tab *Noise*), e.g. a measurement at a fixed field
compared with references (high field, excitation off).

* **Files**: HDF5 files of the Python lock-in program with `kind = noise_spectrum`
  (one group per demodulator `DEV…_d<k>` with `t`, `x`, `y`; label, reference flag,
  conditions T/B/f/I and lock-in settings as attributes) or CSV time series (time
  column + `<name>_x`/`<name>_y`). Up to three files are compared; the first is the
  measurement, the reference is chosen in the list (files marked `reference = 1` are
  pre-selected).
* **Large files**: the data are read in blocks of 2^20 samples and analysed as they
  arrive; only the running sums of the periodograms are kept (≈ 100–200 MB RAM
  independent of the file size, ≈ 100 MB/s of uncompressed data). The computation runs
  in a background thread with progress bar and *Cancel*; *Use only first … M samples*
  limits a first look.
* **PSD**: Welch, Hann window, 50 % overlap, segment length in seconds (rounded to
  2^n samples), mean or linear trend removed per segment, one-sided in V²/Hz
  (optionally normalised S/⟨v⟩² = S_R/R²). Error per FFT bin S/√K_eff
  (K segments, K_eff = K/(1 + 2ρ²), ρ = 0.167 for Hann/50 %). Time gaps (> 1.5 dt)
  restart the segmentation (no interpolation); gaps and dt jitter are reported.
* **Lock-in filter**: the PSD of X(t) at f is the sample noise at f_ref ± f behind the
  demodulator low-pass |H|² = [1 + (2πfτ)²]^(−n). The −3 dB bandwidth is drawn as a
  dotted line; optionally the PSD is divided by |H|² where the attenuation is < 20 dB.
* **Evaluation in a band f₁…f₂**: fit S = A/f^α + W (A = 1/f part at 1 Hz; pure power
  law if W cannot be separated), integrated noise ∫S df ± error and rms, narrow lines
  (n·50 Hz and |f_ref − n·50 Hz| are labelled), block mean versus time (drift, jumps),
  spectrogram (PSD per segment, log frequency bins).
* **Comparison**: ratio measurement / reference on log bins with error band,
  χ² of the difference (p-value for "same spectrum") and Δ∫S df in units of σ.
* **Export** to `<data folder>/output/`: PSD (FFT bins and log-binned), drift,
  results table and ratios as CSV with Origin header lines; PNG of the spectra and
  spectrograms.

## Phase diagram

H–T diagram of one or several samples from the results saved in the database; nothing is
evaluated on this page. A temperature result (Tc, T_MI, T_C …) is drawn at the field of its
measurement (R(T) without a stored field at 0 T), a field result (Hall-fit Hc, coercive field
…) at its temperature. Series are grouped as *technique · key*; tick the ones that belong to
the diagram. Manual points can be added for features without a stored result. *Save* writes
CSV + PNG.

## Sample explorer

Searches all samples of the database and plots one quantity against another, e.g. Tc against
thickness, strain or growth temperature. Nothing is evaluated or written on this page. Filters
are combined with *and* (*Tc mid (K) > 5* and *Thickness (nm) < 20*); a sample without the value
does not meet the filter, and the line above the plot says how many were left out for that reason.

The first quantities of the lists combine several methods, the table shows the source of every value:
thickness = XRR total, else lab book, XRR Kiessig, XRD Laue, TEM (often a single layer), typed in;
ε_zz and c = XRD, else RSM. Within a method the latest saved measurement counts. Tc is only taken at
|µ0H| ≤ 0.01 T or without a stored field. Bilayers have no combined c or strain (use the columns per
phase), and strain values above 10 % are left out. Open symbols: value from the lab book or typed in.

*Which parameter next?* lists every growth and structure parameter with the number of samples that
have y as well, the samples where y is still to be measured, the range covered, how many different
values were used and Spearman's rank correlation (a hint, not a proof). Double-click plots the row.

## Ellipsometry

In-situ polarisation-modulation log of the growth chamber (tab-separated, decimal comma
allowed): DC intensity, 1f / 2f lock-in signals, pyrometer temperature, status. Load the
film run and a calibration run (baseline); several runs can be compared against time or
temperature, optionally relative to the start (Ψ − Ψ0, Δ − Δ0).

**Growth data → lab book.** PyraMAD writes sample, precursors with masses, syringe assignment and the
planned layer sequence as comment lines into the header of the file. The button imports them into the
elabFTW entry of the sample, or into a new one from the template *MAD Sample*, so the deposition PC
needs no network. Empty cells of the growth table are filled (filled ones only with *overwrite*), and a
block *Synthese (PyraMAD)* below the table holds solutions, syringes and layer sequence; a second import
replaces that block. A preview shows everything before it is written. The *Dep* cell gets the planned
total volume of a layer, but stays empty for layers that alternate with others (superlattice). The
sequence is the plan at the start of the ellipsometry, not a record of the deposition.

## EBSD

* **Files**: orientation maps exported from the EBSD software: EDAX `.ang`, Oxford `.ctf` and
  `.h5oina` (HDF5 files of OIM Analysis: export `.ang` there). Euler angles are read as Bunge
  angles; square grids only. Background and caveats: `docs/EBSD_Grundlagen.md`.
* **Data quality**: points that are not indexed are ignored; EDAX files also by the confidence
  index (CI, default ≥ 0.1), Oxford files by the mean angular deviation (MAD, default ≤ 1.5°).
* **Maps**: IPF colours along sample x / y / z with colour key, phase, CI / MAD, image quality,
  grains (random colours), grain size, KAM (local misorientation) and GOS (grain orientation
  spread); optional grain boundaries and scale bar.
* **Grains**: neighbouring points with a misorientation below the boundary threshold (default 5°)
  are one grain. Grain size = equivalent circle diameter (ECD); grains smaller than the minimum
  number of points and grains cut by the map edge are left out of the statistics. Number- and
  area-weighted mean, median, aspect ratio, GOS. *Save grain table* writes one row per grain with
  mean orientation.
* **Misorientation**: angle distribution of all boundary segments against the distribution of
  random crystals, fraction of low-angle (< 15°) boundaries; for cubic phases the fraction of
  coincidence boundaries Σ3 / 5 / 7 / 9 / 11 (Brandon criterion), i.e. annealing twins.
* **Pole figures**: any plane families (default by crystal system), equal-area projection,
  density in multiples of a random distribution (mrd) from area-weighted grain means or all
  points. The maximum (mrd) is a measure of the texture strength and goes into the results.
* **Database**: grain statistics, texture maxima and the grain-size and misorientation
  distributions are saved with the measurement.

## Lamella 3D

3D model of a FIB lamella from an SEM image. Open an untilted top view, click the lamella and the contacts (or draw
contacts as rectangles), enter the thickness or measure it in a tilted or edge-on image, choose I1 and I2 and connect
the contacts with the pads of the sample holder.

* **Channel width and contact distances** are calculated from the current flow in the marked shape, so voltage contacts
  at the end of arms or meanders count where their arm leaves the channel (uniform thickness, isotropic resistivity).
* The image must show the side that faces up on the holder; a mirrored image swaps the Hall sign.
* **Save model…**: `.lam3d` with the image, or a small one without it for the lab book.
* **Save to lab book…** attaches the model and a picture of the 3D view to the elabFTW entry of the sample (its text is
  not changed). On the measurement computer: *Kontaktierung → Aus SEM-Bild … → Load from lab book…*.
* **Save for lock-in program…**: wiring file for *Kontaktierung → Laden …*. The lock-in program has the same window
  under *Kontaktierung → Aus SEM-Bild …*.
* The code in `src/evalprog/lamella3d` is a copy shared with the lock-in program; do not edit it here.

## TEM

* **Files**: Gatan DigitalMicrograph `.dm3` / `.dm4` (read without extra packages). Every
  data set of a file can be chosen (e.g. survey image, HAADF image and spectrum image of an
  SI file); spectrum images are shown summed over the energy, single spectra in the
  *Spectrum* tab. Pixel size, high tension, magnification, detector and date come from the
  file.
* **Profile across the interfaces**: the direction of the interface normal is found from the
  intensity gradient of the strongly smoothed image and then aligned to the lattice planes
  (the reflection in the power spectrum closest to that direction), or set by hand. Every
  pixel is projected onto the normal and averaged in bins, so slightly tilted interfaces
  need no rotation of the image. Drag a rectangle in the image to use only that region.
* **Interfaces**: the profile is smoothed over exactly one lattice repeat (removes the
  atomic contrast), steps larger than *min. step* (% of the detrended intensity range) are
  located and fitted with an error function on a linear background (slow intensity changes
  from the lamella thickness do not count as steps). Width 10–90 % = 2.563 σ, corrected for
  the smoothing; a width below one repeat is only an upper limit. Steps between two
  segments without lattice (protective layer, glue) are merged.
* **Layers** are the segments between the interfaces: thickness, *lattice contrast*
  (strongest reflection / background in the power spectrum of the layer; crystalline above
  the threshold), repeat ⊥ (profile along the lattice-plane normal) and ∥ (profile along the
  interface, restricted to the layer). The other layers are searched at the same harmonic as
  the reference segment (default: the end segment with the clearest lattice, normally the
  substrate), so *repeat / reference* is the strain of the film relative to the substrate and
  does not depend on the pixel calibration. The lower plot shows these ratios per layer and
  the local plane spacing (two neighbouring spacings averaged).
* **Calibration**: choose the substrate (or type the known repeats): the image may show only
  c/2 or c/4 of the cell, the harmonic is found automatically, and all lengths are scaled to
  the substrate lattice; the thickness is then also given in unit cells.
* **Export / database**: results and profile (CSV), image / profile / FFT figures (PNG);
  the database keeps thickness, repeats, strains and interface widths of the film layer.

From a script:

```python
from evalprog.core.tem import load_dm
from evalprog.core.tem import analysis

im = load_dm("Rutu_LCB_0076.dm4").main_image()
img, pixel_nm = analysis.image_2d(im)
res = analysis.evaluate(img, pixel_nm, analysis.Settings(roi=None))
for row in res.rows():
    print(row)
```

## Materials database

Built-in tables: `src/evalprog/materials/data/substrates.json` and `films.json`.

Substrates: SrTiO3 (001)/(110)/(111), LaAlO3 (001)pc, LSAT (001), MgO (001),
NdGaO3 (110)o/(001)o, DyScO3 (110)o, GdScO3 (110)o, SrLaAlO4 (001).
Films: SrIrO3, SrRuO3, CaIrO3, NdNiO3, La2CuO4, La1.85Sr0.15CuO4.

The values are room-temperature literature values; Poisson ratios are typical
numbers and should be checked for the respective system. To add or change entries
without touching the code, use *Materials → Open user materials folder* and put
entries with the same structure into `~/.evaluation_program/substrates.json` or
`films.json`, then *Materials → Reload materials*.

## Using the analysis without the GUI

```python
from evalprog import materials
from evalprog.core.xrd.io import load_scan
from evalprog.core.xrd.substrate import find_and_fit

scan = load_scan("sample.xy")
res = find_and_fit(scan.two_theta, scan.intensity, materials.get_substrate("SrTiO3", "(001)"))
print(res.correction.describe())
two_theta_corrected = res.correction.apply(scan.two_theta)
```

## Development

```bash
pip install -e .[dev]
pytest
```

Tests use synthetic data (`tests/synth.py`) and run in CI on every push.

Real measurement files are not put into the (public) repository. To check that real files
still load, keep a local folder with one sub-folder per page (`xrd`, `rsm`, `xrr`, `rocking`,
`rt`, `harmonics`, `lockin`, `noise`, `afm`, `ellipsometry`) and run

```powershell
$env:EVALPROG_REALDATA = "C:\path\to\realdata"; python -m pytest tests/test_realdata.py -v
```

A file named `bad_*` must fail with a readable error instead.

## Roadmap

* TEM: EDS / EELS quantification of spectrum images, atom-column positions (2D Gaussian fits)
* GenX integration for XRR (run GenX fits / read `.hgx` results)
* eLabFTW: upload results and figures to experiments via the REST API
* Python control of the Zurich Instruments lock-ins (zhinst)

## Database

Every analysis page has a **Database** box: the sample name is
guessed from the file name (element initials + number, e.g. `CIO9`; known sample names
are preferred) and can be corrected before *Save to database*. Results, the raw-file
path, the settings and the curves (scan, R(T), profile) are stored in a local SQLite file
(`~/.evaluation_program/evalprog.sqlite`, changeable in the Database tab).
Samples have a type (thin film, bulk crystal, lamella, ...); film fields are optional.
An evaluation is stored **only when *Save to database* is pressed**, never by moving a slider
or changing a parameter. *Save automatically after each evaluation / export* can be switched on
per method (off by default). Re-evaluating and saving a file replaces its entry, and every
file exported from a tab (CSV, corrected scan, figures, R(H) output) is recorded with
its path. The R(H) tab stores one entry per field sweep (sym/antisym of all signals,
Hall and heating results).

Each saved evaluation holds its results, the evaluated curves and the **analysis steps** with
their parameters (background, normal Hall subtraction, geometry, fits, ...). In the lists and
drop-down menus of every method a measurement is marked: green check = saved, orange pencil =
changed since it was saved, grey ring = saved by an older version without analysis steps. The
tool tip lists the steps.

**Comparison → *Use evaluated data (saved in the database)*** shows exactly the saved evaluated
curves, nothing is evaluated again, so the files need not be loaded. Loaded files without a saved
evaluation are listed as *not saved yet*. If the compared curves went through different steps, a
warning names the difference. Heat capacity, IV, TEM and EBSD have a Comparison of saved
evaluations only.

The **Database** tab lists one row per measurement with every result and synthesis
parameter (`syn: ...`) as a column: sort by clicking a header, filter by technique,
sample type, text or any parameter (`T_Dep > 720`), overlay curves of selected rows
(normalised, waterfall) and plot any two quantities against each other (e.g. c vs T_Dep).
By default only the important columns are shown: sample, material, substrate, the key
synthesis parameters (T_Dep, T_Shutter, deposition volume, ...) and the main results,
named `<technique> <quantity> (unit)` - e.g. `XRD c mean (Å)` is the corrected lattice
parameter averaged over all film peaks, `RSM a_ip (Å)` the in-plane lattice parameter
(averaged over the reflections if several were fitted). *details* adds single peaks,
fit quality and file info, *Columns ...* chooses and orders the columns (saved).

*Append plot to elabFTW entry ...* (in every analysis tab) uploads the current figure and
a table of the main results to the end of the main text of an elabFTW entry (the
sample's entry is preselected). This needs an API key with write access.

*Open selected in analysis tab* loads the raw files of the selected rows back into
XRD / RSM / R(T) / R(H) / AFM with one click; *Evaluated files* lists and opens all
recorded output files.

### Archive on the chair drive

*Archive to chair drive* (in every analysis tab) writes the evaluated data below the archive
folder (default `G:\LUS` if it exists, otherwise asked once; changeable in the *Database* tab →
*Archive of evaluated data*):

```
<archive>/<series>/<sample>/<method>/<raw file>_results.csv     results + settings
                                     <raw file>_curves.csv      curves (x/y)
                                     <raw file>_figure.png      current figure
<archive>/<series>/<series>_overview.csv  (+ .xlsx with openpyxl)  one row per sample
```

The *series* is the letter part of the sample name (`CIO27` → `CIO`), changeable per sample
(*Edit sample*). Nothing is overwritten: evaluating the same file again stores `..._v2`, `..._v3`
(unless the results are identical). The overview file lists all samples of the series with
the key synthesis parameters and the main results. If the sample is linked to an elabFTW
entry, the storage location is written as the first paragraph of its main text and kept
up to date. *Move database to the archive drive …* copies the database to a shared folder and
uses it from there (one person at a time: do not save from two computers simultaneously).

### elabFTW

Synthesis parameters are read from elabFTW (REST API v2, read-only). Put
`{"url": "https://elab.example.org", "api_key": "..."}` into
`~/.evaluation_program/elabftw.json` or `%APPDATA%\evalprog\elabftw.json`
(or use *Connection ...* in the Database tab). Experiments of the category
*Thin Film Growth* are matched to samples by their title (`CIO38_STO(001)`); the
parameter table of the template (precursors and masses, deposition volume, T_Dep,
T_Shutter, air flow, ...) is parsed into parameters. The program checks once a day
(at start and hourly while open). For a scheduled sync without the GUI:

```
python -m evalprog.db.elab --if-due
schtasks /Create /SC DAILY /ST 07:00 /TN evalprog-elab /TR "pythonw -m evalprog.db.elab --if-due"
```

`pip install elabapi-python` uses the official client; without it plain HTTPS requests are made.

## Resources

The **Resources** tab (sidebar → Lab) lists the substrates and precursors (elabFTW categories
*Substrate*, *Chemicals* and *Consumables*, or all inventory) from the elabFTW inventory: storage place, quantity and
unit of every container, CAS number and status, laid out like the Database tab (controls on the left).
elabFTW stays the source; the inventory read from it is kept in the sample database, i.e. on the chair
drive when the database is shared (write lock, backups and offline copy as for the samples), and in
`~/.evaluation_program/elab_inventory.json`. It is read at program start and with *Reload from elabFTW*.

**Automatic booking.** Every growth entry dated on or after **14.12.2026** is subtracted in elabFTW once:
the weighed precursor masses (`Prec1 m`, `L2 Prec2 m`, …, chemical matched by name; a precursor is
booked once its mass is entered) and one substrate (the linked substrate, else material substrate +
orientation). The smallest (opened) container is used first. Each booking leaves a comment
`[evalprog booking SAMPLE/SLOT] …` on the resource; the comments are read again before booking, so a
growth is never subtracted twice, whichever PC books it. Older growths are not counted. Booking runs
after the inventory is read and whenever the sample database changes (elabFTW sync); it can be
switched off with the check box, and *Book growths now* shows the list first. The key used is the one
of the last user picked in the program (Planer → Users), else the sync key.

**By hand:** *Terminate / transfer substrates …* moves pieces from one substrate to another (e.g. 10 ×
STO (001) → STO (001) BOE terminated, with a note such as the batch); *Book a use …* subtracts an
amount; *New delivery …* adds a new container in a storage place. Every change asks first and leaves
a comment on the resource.

**AFM cantilever changed.** The buttons *SSS changed (−1)* and *PPP changed (−1)* subtract one piece
from the resource whose name contains SSS or PPP (several matches: picked once, then remembered),
after a Yes. The comment `[evalprog booking AFM/cantilever SSS DATE TIME] …` has the form of a growth
booking, so *Cancel a booking …* gives a wrong press back. If there is no such resource yet, the
program offers to create one (category Consumables) with a container in a storage place and the
current count; a resource without a container in pieces gets one the same way.

*Not booked yet* / *Est. left* show what is still waiting to be booked. Rows turn orange when the
estimate is below 20 % or below a small limit (3 substrates, 1 g, 0.2 L), red at zero or below. The
lower table lists every growth that used the selected resource and whether it is booked. Double-click
opens the resource in elabFTW.

## To-dos

The **To-dos** tab (sidebar → Lab) is a to-do and problem list that lives entirely in elabFTW, so the
lab book stays the one place for it; the program keeps no list of its own.

* A to-do or problem of a sample, a measurement or a device is a **step** of that elabFTW entry
  (sample entry, measurement entry, or the device in the resources). It shows in the entry and on
  elabFTW's own to-do page, with deadline and the time it was finished.
* Things that belong to no entry go to your **personal elabFTW to-do list**. That list has no
  "done" state: marking one done removes it there.
* A problem is a step whose text starts with `Problem:`. When it is closed, the solution is added to
  its text (`… — Solution: new O-ring`). The date in brackets is when it was written.

*New to-do …* / *New problem …* ask for the text, the entry (sample entries from the database, or
*Search* elabFTW for a measurement or a device) and an optional deadline. *Done / solved …*,
*Reopen*, *Edit text …* and *Deadline …* change the step in elabFTW, double-click opens the entry.
*My entries* lists open steps in your own entries, *Whole team* those of the team. Finished steps are
listed for entries that still have open steps or that were written from this tab (remembered in
`~/.evaluation_program/elab_todos.json`). Writing needs a Read/Write API key (users: Planer tab →
Users …). The measurement plan (Planer) stays separate: it lives in the extra fields of the samples.

## Start with a double-click (Windows)

Double-click `EvalProg.bat` (starts without a console window, uses the `pythonw` on the PATH that has
PySide6 installed). `create_shortcut.ps1` (right-click → Run with PowerShell) puts a shortcut on the desktop.
If the program does not open, start it once with `python run.py` in a terminal to see the error.
