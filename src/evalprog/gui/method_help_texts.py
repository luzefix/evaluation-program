r"""Short method help in English and German.

Format per text: paragraphs separated by blank lines; ``## `` heading; ``- `` list item;
a paragraph ``$$ ... $$`` (one equation per line) is rendered with matplotlib mathtext
(no \text, \begin or cases there). The equations describe what the code in ``core`` does;
change them together with the code.
"""

from __future__ import annotations

# key -> {"en": (title, text), "de": (title, text)}
HELP: dict = {}

HELP["rh"] = {
"de": ("Hall-Effekt und Magnetowiderstand", r"""
## (Anti-)Symmetrisierung
Mit Hysterese werden die beiden Feldrichtungen über Kreuz verrechnet (Onsager):

$$
S^{sym}_{down}(B)=\frac{1}{2}\,[S_{down}(B)+S_{up}(-B)]
S^{anti}_{down}(B)=\frac{1}{2}\,[S_{down}(B)-S_{up}(-B)]
$$

Für den Up-Zweig gilt sym_up(B) = sym_down(−B) und anti_up(B) = −anti_down(−B).

## Normaler Hall-Effekt
Fit an den antisymmetrischen Anteil für |B| ≥ B_min, wahlweise mit oder ohne Sättigungsterm A (anomaler Hall-Effekt):

$$
V_{xy}(B)=a\,B+A\,\mathrm{sgn}(B)
R_H=t\,\frac{dR_{xy}}{dB}\qquad n=\frac{1}{e\,|R_H|}
$$

- n ist eine Einband-Dichte; bei mehreren Ladungsträgersorten ist sie nicht aussagekräftig.
- R_H > 0 heißt Löcher. Das Vorzeichen hängt von der Kontaktbelegung ab.

## Phasendrehung
Ein Signal Z = X + iY (gleiche Harmonische) kann vor dem Fit gedreht werden:

$$
Z'=Z\,e^{-i\varphi}
$$

„Auto“ wählt φ so, dass die lineare Steigung bei hohen Feldern rein reell ist. Das ist eine Annahme, keine Messung.
"""),
"en": ("Hall effect and magnetoresistance", r"""
## (Anti-)symmetrisation
With hysteresis the two sweep directions are combined crosswise (Onsager):

$$
S^{sym}_{down}(B)=\frac{1}{2}\,[S_{down}(B)+S_{up}(-B)]
S^{anti}_{down}(B)=\frac{1}{2}\,[S_{down}(B)-S_{up}(-B)]
$$

For the up branch sym_up(B) = sym_down(−B) and anti_up(B) = −anti_down(−B).

## Normal Hall effect
Fit to the antisymmetric part for |B| ≥ B_min, with or without the saturation term A (anomalous Hall effect):

$$
V_{xy}(B)=a\,B+A\,\mathrm{sgn}(B)
R_H=t\,\frac{dR_{xy}}{dB}\qquad n=\frac{1}{e\,|R_H|}
$$

- n is a single-band density; with several carrier types it has no direct meaning.
- R_H > 0 means holes. The sign depends on the contact orientation.

## Phase rotation
A signal Z = X + iY (same harmonic) can be rotated before the fit:

$$
Z'=Z\,e^{-i\varphi}
$$

"Auto" chooses φ such that the linear high-field slope is purely real. This is an assumption, not a measurement.
""")}

HELP["ahe_the"] = {
"de": ("Anomaler und topologischer Hall-Effekt", r"""
Ein Zweig des antisymmetrisierten Signals wird mit n tanh-Kanälen beschrieben:

$$
y(H)=R_0 H+\sum_{i=1}^{n} A_i\,\tanh\frac{H-H_{c,i}}{w_i}
\rho_{xy}^{unc}(H)=y_{Daten}(H)-y_{Fit}(H)
$$

R₀H ist der normale Hall-Effekt, jeder tanh-Term ein AHE-Kanal. Ein ausgeschlossenes Feldfenster wird nicht gefittet; dort ist der Rest die Abweichung vom extrapolierten Modell (möglicher THE-Buckel).

- 2 bis 3 Kanäle sind stark korreliert. Zwei AHE-Kanäle mit entgegengesetztem Vorzeichen können einen THE-Buckel vortäuschen.
- AIC/BIC sind nur bei gleichem Fitbereich vergleichbar.
"""),
"en": ("Anomalous and topological Hall effect", r"""
One branch of the antisymmetrised signal is described by n tanh channels:

$$
y(H)=R_0 H+\sum_{i=1}^{n} A_i\,\tanh\frac{H-H_{c,i}}{w_i}
\rho_{xy}^{unc}(H)=y_{data}(H)-y_{fit}(H)
$$

R₀H is the ordinary Hall effect, each tanh term one AHE channel. An excluded field window is not fitted; there the residual is the deviation from the extrapolated model (possible THE hump).

- 2 to 3 channels are strongly correlated. Two AHE channels of opposite sign can mimic a THE hump.
- AIC/BIC are only comparable for the same fit range.
""")}

HELP["twoband"] = {
"de": ("Zweiband-Modell, HLN, Kohler", r"""
## Zweiband (Drude)
s_i = +1 für Löcher, −1 für Elektronen. ρ_xx (symmetrisiert) und ρ_xy (antisymmetrisiert) werden gemeinsam gefittet:

$$
\sigma_{xx}=\sum_i \frac{n_i e\mu_i}{1+\mu_i^2B^2}\qquad \sigma_{xy}=\sum_i s_i\frac{n_i e\mu_i^2 B}{1+\mu_i^2B^2}
\rho_{xx}=\frac{\sigma_{xx}}{\sigma_{xx}^2+\sigma_{xy}^2}\qquad \rho_{xy}=\frac{\sigma_{xy}}{\sigma_{xx}^2+\sigma_{xy}^2}
$$

Feldunabhängige n und μ, isotrope Bänder. Der Fit hat lokale Minima; kleine μB machen n und μ stark korreliert.

## Schwache (Anti-)Lokalisierung (Hikami–Larkin–Nagaoka)
$$
\Delta\sigma(B)=\frac{e^2}{2\pi^2\hbar}\,(\alpha\,[\psi(\frac{1}{2}+\frac{B_\varphi}{B})-\ln\frac{B_\varphi}{B}]+\beta B^2)
B_\varphi=\frac{\hbar}{4e\,l_\varphi^2}
$$

Δσ ist die Schichtleitfähigkeit t/ρ_xx(B) − t/ρ_xx(0). α = −1/2 entspricht einem Kanal mit Antilokalisierung. ψ ist die Digamma-Funktion; gilt für Senkrechtfeld in 2D.

## Kohler-Auftragung
$$
\frac{\rho(B)-\rho(0)}{\rho(0)}=F(\frac{B}{\rho(0)})
$$

Fallen Kurven verschiedener Temperaturen nicht zusammen, gilt die Kohler-Regel nicht (z. B. mehrere Streuzeiten).
"""),
"en": ("Two-band model, HLN, Kohler", r"""
## Two-band (Drude)
s_i = +1 for holes, −1 for electrons. ρ_xx (symmetrised) and ρ_xy (antisymmetrised) are fitted together:

$$
\sigma_{xx}=\sum_i \frac{n_i e\mu_i}{1+\mu_i^2B^2}\qquad \sigma_{xy}=\sum_i s_i\frac{n_i e\mu_i^2 B}{1+\mu_i^2B^2}
\rho_{xx}=\frac{\sigma_{xx}}{\sigma_{xx}^2+\sigma_{xy}^2}\qquad \rho_{xy}=\frac{\sigma_{xy}}{\sigma_{xx}^2+\sigma_{xy}^2}
$$

Field-independent n and μ, isotropic bands. The fit has local minima; for small μB, n and μ are strongly correlated.

## Weak (anti-)localisation (Hikami–Larkin–Nagaoka)
$$
\Delta\sigma(B)=\frac{e^2}{2\pi^2\hbar}\,(\alpha\,[\psi(\frac{1}{2}+\frac{B_\varphi}{B})-\ln\frac{B_\varphi}{B}]+\beta B^2)
B_\varphi=\frac{\hbar}{4e\,l_\varphi^2}
$$

Δσ is the sheet conductance t/ρ_xx(B) − t/ρ_xx(0). α = −1/2 corresponds to one channel with antilocalisation. ψ is the digamma function; valid for a perpendicular field in 2D.

## Kohler plot
$$
\frac{\rho(B)-\rho(0)}{\rho(0)}=F(\frac{B}{\rho(0)})
$$

If curves at different temperatures do not collapse, Kohler's rule does not hold (e.g. several scattering times).
""")}

HELP["harmonics"] = {
"de": ("Höhere Harmonische und Heizung", r"""
Bei Wechselstrom I(t) mit Frequenz ω erzeugt ein stromabhängiger Widerstand Signale bei 2ω und 3ω. |Z| und Phase werden aus Re und Im gleicher Art gebildet (roh, sym, anti), nie durch Symmetrisieren von |Z|.

## Heizung aus der 3. Harmonischen
$$
\Delta T_{2\omega}(B)=\frac{2\,|V_{3\omega}^{sym}(B)|}{I\,|dR/dT|}
$$

dR/dT stammt aus einem passenden R(T) (gleiche Kontakte, gleicher Winkel, kleinstes Feld). ΔT_2ω ist die mit 2ω schwingende Temperaturamplitude.

- Setzt voraus, dass das 3ω-Signal rein thermisch ist.
- Unbrauchbar, wo dR/dT ≈ 0 ist.
"""),
"en": ("Higher harmonics and heating", r"""
For an ac current I(t) with frequency ω a current-dependent resistance produces signals at 2ω and 3ω. |Z| and phase are formed from Re and Im of the same kind (raw, sym, anti), never by symmetrising |Z|.

## Heating from the 3rd harmonic
$$
\Delta T_{2\omega}(B)=\frac{2\,|V_{3\omega}^{sym}(B)|}{I\,|dR/dT|}
$$

dR/dT is taken from a matching R(T) (same contacts, same angle, smallest field). ΔT_2ω is the temperature amplitude oscillating at 2ω.

- Assumes that the 3ω signal is purely thermal.
- Not usable where dR/dT ≈ 0.
""")}

HELP["induction"] = {
"de": ("Induktivität (emergente Induktion)", r"""
Impedanz aus der 1. Harmonischen, korrigiert um eine parallele Kapazität C und eine Phase φ:

$$
Z=\frac{X+iY}{I}\qquad Z_c=[\frac{1}{Z}-i\omega C]^{-1}e^{-i\varphi}
R=\mathrm{Re}\,Z_c\qquad L=\frac{\mathrm{Im}\,Z_c}{\omega}
$$

Positives Im Z_c ist induktiv. Die Korrektur wirkt auf die rohen Zweige vor der (Anti-)Symmetrisierung, weil sie in Z nicht linear ist.

- Echte Verkabelung hat auch serielle L/R und eine frequenzabhängige Phase. Bei nur einer Frequenz sind φ und C nicht unabhängig; dafür eine Frequenzserie messen.
"""),
"en": ("Inductance (emergent induction)", r"""
Impedance from the 1st harmonic, corrected for a parallel capacitance C and a phase φ:

$$
Z=\frac{X+iY}{I}\qquad Z_c=[\frac{1}{Z}-i\omega C]^{-1}e^{-i\varphi}
R=\mathrm{Re}\,Z_c\qquad L=\frac{\mathrm{Im}\,Z_c}{\omega}
$$

Positive Im Z_c is inductive. The correction acts on the raw branches before the (anti-)symmetrisation because it is not linear in Z.

- Real wiring also has series L/R and a frequency-dependent phase. At a single frequency φ and C are not independent; measure a frequency series to fix them.
""")}

HELP["rt"] = {
"de": ("R(T): Tc, RRR, Modelle", r"""
## Supraleitender Übergang
Der Normalzustand R_n(T) ist eine Gerade oberhalb des Übergangs. Die Temperaturen sind Kreuzungen mit Bruchteilen davon (Standard: onset 0,9, mid 0,5, low 0,1, zero 0,01):

$$
R(T_x)=x\,R_n(T_x)\qquad \Delta T_c=T_{onset}-T_{low}
\mathrm{RRR}=\frac{R(300\,\mathrm{K})}{R(T_{low,n})}
$$

Bei Supraleitern steht im Nenner R knapp oberhalb des Übergangs (Beginn der Normalzustandsgeraden).

## Modelle
$$
\rho=\rho_0+A\,T^n
\rho=\rho_0+A\,(\frac{T}{\Theta_D})^n\int_0^{\Theta_D/T}\frac{x^n\,dx}{(e^x-1)(1-e^{-x})}
\rho=\rho_0\,e^{E_a/k_BT}\qquad \rho=\rho_0\,e^{(T_0/T)^p}
$$

p = 1/4 (Mott 3D), 1/3 (Mott 2D), 1/2 (Efros–Shklovskii). Fehler sind 1σ aus der Kovarianz eines ungewichteten Fits.

## Geometrie
$$
\rho=R\,\frac{w\,t}{L}\qquad e^{-\pi R_A/R_s}+e^{-\pi R_B/R_s}=1\qquad \rho=R_s\,t
$$

Links Hallbar, rechts van der Pauw.
"""),
"en": ("R(T): Tc, RRR, models", r"""
## Superconducting transition
The normal state R_n(T) is a straight line above the transition. The temperatures are crossings with fractions of it (default: onset 0.9, mid 0.5, low 0.1, zero 0.01):

$$
R(T_x)=x\,R_n(T_x)\qquad \Delta T_c=T_{onset}-T_{low}
\mathrm{RRR}=\frac{R(300\,\mathrm{K})}{R(T_{low,n})}
$$

For superconductors the denominator is R just above the transition (start of the normal-state line).

## Models
$$
\rho=\rho_0+A\,T^n
\rho=\rho_0+A\,(\frac{T}{\Theta_D})^n\int_0^{\Theta_D/T}\frac{x^n\,dx}{(e^x-1)(1-e^{-x})}
\rho=\rho_0\,e^{E_a/k_BT}\qquad \rho=\rho_0\,e^{(T_0/T)^p}
$$

p = 1/4 (Mott 3D), 1/3 (Mott 2D), 1/2 (Efros–Shklovskii). Errors are 1σ from the covariance of an unweighted fit.

## Geometry
$$
\rho=R\,\frac{w\,t}{L}\qquad e^{-\pi R_A/R_s}+e^{-\pi R_B/R_s}=1\qquad \rho=R_s\,t
$$

Left: Hall bar; right: van der Pauw.
""")}

HELP["xrd"] = {
"de": ("XRD: Gitterparameter und Schichtdicke", r"""
$$
\lambda=2d\,\sin\theta\qquad c=l\,d_{00l}\qquad \varepsilon_{zz}=\frac{c-c_{bulk}}{c_{bulk}}
\frac{\delta c}{c}=\cot\theta\;\delta\theta
$$

## Laue-Oszillationen
Aufeinanderfolgende Extrema n um einen Filmreflex liegen äquidistant:

$$
\frac{2\sin\theta_n}{\lambda}=\frac{n}{t}+const
$$

t ist die kohärent streuende Dicke und kann kleiner als die Gesamtdicke sein. Die Modellfits sind kinematisch (bis etwa 100 nm bei Oxiden), ohne Absorption und Brechung.
"""),
"en": ("XRD: lattice parameters and thickness", r"""
$$
\lambda=2d\,\sin\theta\qquad c=l\,d_{00l}\qquad \varepsilon_{zz}=\frac{c-c_{bulk}}{c_{bulk}}
\frac{\delta c}{c}=\cot\theta\;\delta\theta
$$

## Laue fringes
Consecutive extrema n around a film reflection are equally spaced:

$$
\frac{2\sin\theta_n}{\lambda}=\frac{n}{t}+const
$$

t is the coherently scattering thickness and can be smaller than the total thickness. The model fits are kinematic (up to about 100 nm for oxides), without absorption and refraction.
""")}

HELP["rsm"] = {
"de": ("RSM: Verspannung und Relaxation", r"""
$$
q_x=\frac{2\pi}{\lambda}[\cos\omega-\cos(2\theta-\omega)]\qquad q_z=\frac{2\pi}{\lambda}[\sin\omega+\sin(2\theta-\omega)]
a=\frac{2\pi\sqrt{h^2+k^2}}{|q_x|}\qquad c=\frac{2\pi\,|l|}{|q_z|}
R=\frac{a-a_{sub}}{a_{bulk}-a_{sub}}
$$

R = 0 ist voll verspannt, R = 1 relaxiert. Zusätzlich wird der unverspannte Parameter a_r aus elastischer biaxialer Verspannung bestimmt (Poissonzahl ν):

$$
a_r=\frac{c\,a_{bulk}/c_{bulk}+k\,a}{1+k}\qquad k=\frac{2\nu}{1-\nu}
$$

a_r weicht von a_bulk ab, wenn die Stöchiometrie (z. B. Sauerstoff) das Zellvolumen ändert.
"""),
"en": ("RSM: strain and relaxation", r"""
$$
q_x=\frac{2\pi}{\lambda}[\cos\omega-\cos(2\theta-\omega)]\qquad q_z=\frac{2\pi}{\lambda}[\sin\omega+\sin(2\theta-\omega)]
a=\frac{2\pi\sqrt{h^2+k^2}}{|q_x|}\qquad c=\frac{2\pi\,|l|}{|q_z|}
R=\frac{a-a_{sub}}{a_{bulk}-a_{sub}}
$$

R = 0 is fully strained, R = 1 relaxed. In addition the unstrained parameter a_r follows from elastic biaxial strain (Poisson ratio ν):

$$
a_r=\frac{c\,a_{bulk}/c_{bulk}+k\,a}{1+k}\qquad k=\frac{2\nu}{1-\nu}
$$

a_r differs from a_bulk if the stoichiometry (e.g. oxygen) changes the cell volume.
""")}

HELP["xrr"] = {
"de": ("Röntgenreflektometrie (XRR)", r"""
Parratt-Rekursion von unten (Substrat) nach oben, mit Névot–Croce-Rauigkeit σ_j:

$$
k_j=\sqrt{k_0^2-4\pi\,\rho_j}\qquad k_0=\frac{2\pi}{\lambda}\sin\theta
r_j=\frac{k_j-k_{j+1}}{k_j+k_{j+1}}\,e^{-2k_jk_{j+1}\sigma_j^2}
X_j=\frac{r_j+X_{j+1}e^{2ik_{j+1}d_{j+1}}}{1+r_jX_{j+1}e^{2ik_{j+1}d_{j+1}}}\qquad R=|X_0|^2
$$

ρ_j ist die komplexe Streulängendichte aus Summenformel und Massendichte (Henke-Tabellen). Gefittet wird log₁₀ der Intensität, mit Footprint, Untergrund, Auflösung und Kα1/Kα2.

## Dicke aus Kiessig-Oszillationen
Fouriertransformation über k = √(q² − q_c²); der Abstand der Oszillationen ist Δk = 2π/D.

- Dichte, Rauigkeit und Dicke dünner Zwischenschichten sind korreliert.
"""),
"en": ("X-ray reflectivity (XRR)", r"""
Parratt recursion from the substrate upwards, with Névot–Croce roughness σ_j:

$$
k_j=\sqrt{k_0^2-4\pi\,\rho_j}\qquad k_0=\frac{2\pi}{\lambda}\sin\theta
r_j=\frac{k_j-k_{j+1}}{k_j+k_{j+1}}\,e^{-2k_jk_{j+1}\sigma_j^2}
X_j=\frac{r_j+X_{j+1}e^{2ik_{j+1}d_{j+1}}}{1+r_jX_{j+1}e^{2ik_{j+1}d_{j+1}}}\qquad R=|X_0|^2
$$

ρ_j is the complex scattering length density from chemical formula and mass density (Henke tables). The fit is to log₁₀ of the intensity, including footprint, background, resolution and Kα1/Kα2.

## Thickness from Kiessig fringes
Fourier transform over k = √(q² − q_c²); the fringe spacing is Δk = 2π/D.

- Density, roughness and thickness of thin interlayers are correlated.
""")}

HELP["curie_weiss"] = {
"de": ("Magnetisierung: Curie–Weiss und Ordnungstemperatur", r"""
$$
\chi(T)=\frac{M}{H}=\frac{C}{T-\theta}+\chi_0
\mu_{eff}=\sqrt{8C}\;\mu_B
$$

μ_eff = √(8C) gilt für C in emu K mol⁻¹ Oe⁻¹ (bezogen auf eine Formeleinheit). Der Fit gewichtet relativ (jeder Punkt mit 1/|χ|).

- Nur im paramagnetischen Bereich deutlich oberhalb der Ordnung fitten; θ und χ₀ hängen stark vom Bereich ab.

Ordnungstemperatur: Wendepunkt (steilste Steigung von M(T)), Schnitt der Tangente mit M = 0, Bifurkation von ZFC und FC (Differenz > 1 % von FC) und ZFC-Maximum.
"""),
"en": ("Magnetisation: Curie–Weiss and ordering temperature", r"""
$$
\chi(T)=\frac{M}{H}=\frac{C}{T-\theta}+\chi_0
\mu_{eff}=\sqrt{8C}\;\mu_B
$$

μ_eff = √(8C) holds for C in emu K mol⁻¹ Oe⁻¹ (per formula unit). The fit uses relative weights (each point with 1/|χ|).

- Fit only in the paramagnetic range well above the ordering; θ and χ₀ depend strongly on the range.

Ordering temperature: inflection point (steepest slope of M(T)), intersection of the tangent with M = 0, bifurcation of ZFC and FC (difference > 1 % of FC) and the ZFC maximum.
""")}

HELP["heatcap"] = {
"de": ("Wärmekapazität", r"""
$$
\frac{C}{T}=\gamma+\beta T^2+\delta T^4+\frac{A}{T^3}
\Theta_D=(\frac{12\pi^4\,n\,R}{5\beta})^{1/3}
N(E_F)=\frac{3\gamma}{\pi^2k_B^2N_A}
S(T)=\int\frac{C}{T}\,dT
$$

δ und A/T³ (Kernbeitrag) sind optional. n ist die Zahl der Atome je Formeleinheit; C muss molar sein, damit Θ_D und N(E_F) stimmen.
"""),
"en": ("Heat capacity", r"""
$$
\frac{C}{T}=\gamma+\beta T^2+\delta T^4+\frac{A}{T^3}
\Theta_D=(\frac{12\pi^4\,n\,R}{5\beta})^{1/3}
N(E_F)=\frac{3\gamma}{\pi^2k_B^2N_A}
S(T)=\int\frac{C}{T}\,dT
$$

δ and A/T³ (nuclear term) are optional. n is the number of atoms per formula unit; C must be molar for Θ_D and N(E_F) to be meaningful.
""")}

HELP["edx"] = {
"de": ("EDX-Quantifizierung (Cliff–Lorimer)", r"""
Untergrund mit SNIP, Linien als Gaußkurven mit Detektorauflösung, gemeinsam gefittet. Aus den Nettointensitäten I_i:

$$
w_i=\frac{k_iI_i}{\sum_j k_jI_j}\qquad at_i=\frac{w_i/M_i}{\sum_j w_j/M_j}
$$

M_i ist die Atommasse.

- Alle k = 1 bedeutet unkalibriert: die Zusammensetzung ist dann nur ein erster Anhaltspunkt.
- Dünnfilmnäherung: keine Absorptions- oder Fluoreszenzkorrektur.
"""),
"en": ("EDX quantification (Cliff–Lorimer)", r"""
SNIP background, lines as Gaussians with the detector resolution, fitted together. From the net intensities I_i:

$$
w_i=\frac{k_iI_i}{\sum_j k_jI_j}\qquad at_i=\frac{w_i/M_i}{\sum_j w_j/M_j}
$$

M_i is the atomic mass.

- All k = 1 means uncalibrated: the composition is then only a first guess.
- Thin-film approximation: no absorption or fluorescence correction.
""")}

HELP["eels"] = {
"de": ("EELS: Dicke und Quantifizierung", r"""
## Dicke (Log-Ratio)
$$
\frac{t}{\lambda}=\ln\frac{I_{tot}}{I_0}
$$

λ wird eingegeben oder nach Malis geschätzt (E₀ in kV, β in mrad, E_m in eV, λ in nm):

$$
\lambda=\frac{106\,F\,E_0}{E_m\,\ln(2\beta E_0/E_m)}\qquad F=\frac{1+E_0/1022}{(1+E_0/511)^2}
E_m=7.6\,Z_{eff}^{0.36}
$$

## Kernverluste
Untergrund A·E^(−r) vor der Kante, dann

$$
n_i\propto\kappa_i\,\frac{I_i(\beta,\Delta)}{\sigma_i(\beta,\Delta)}
$$

Die eingebauten Querschnitte σ sind grobe Dipol-Modelle (±30–50 %). Für belastbare Zahlen σ vorgeben oder κ an einer Referenz (z. B. Substrat) kalibrieren.
"""),
"en": ("EELS: thickness and quantification", r"""
## Thickness (log-ratio)
$$
\frac{t}{\lambda}=\ln\frac{I_{tot}}{I_0}
$$

λ is entered or estimated after Malis (E₀ in kV, β in mrad, E_m in eV, λ in nm):

$$
\lambda=\frac{106\,F\,E_0}{E_m\,\ln(2\beta E_0/E_m)}\qquad F=\frac{1+E_0/1022}{(1+E_0/511)^2}
E_m=7.6\,Z_{eff}^{0.36}
$$

## Core loss
Background A·E^(−r) before the edge, then

$$
n_i\propto\kappa_i\,\frac{I_i(\beta,\Delta)}{\sigma_i(\beta,\Delta)}
$$

The built-in cross sections σ are rough dipole models (±30–50 %). For quotable numbers enter σ or calibrate κ on a reference (e.g. the substrate).
""")}

HELP["noise"] = {
"de": ("Rauschspektren", r"""
Welch-Verfahren: Hann-Fenster w, 50 % Überlapp, einseitige Leistungsdichte

$$
S(f)=\frac{2\,|FFT(w\,v)|^2}{f_s\,\sum w^2}
|H(f)|^2=[1+(2\pi f\tau)^2]^{-n}\qquad \frac{S_R}{R^2}=\frac{S_X}{X^2}
$$

S bei f ist das Rauschen der Probe bei f_ref ± f, gefiltert durch den Lock-in-Tiefpass (Zeitkonstante τ, Ordnung n). Die optionale Korrektur teilt durch |H|², solange die Dämpfung unter 20 dB liegt. Netzstörungen erscheinen bei |f_ref − m·50 Hz|.
"""),
"en": ("Noise spectra", r"""
Welch method: Hann window w, 50 % overlap, one-sided power spectral density

$$
S(f)=\frac{2\,|FFT(w\,v)|^2}{f_s\,\sum w^2}
|H(f)|^2=[1+(2\pi f\tau)^2]^{-n}\qquad \frac{S_R}{R^2}=\frac{S_X}{X^2}
$$

S at f is the sample noise at f_ref ± f, filtered by the lock-in low-pass (time constant τ, order n). The optional correction divides by |H|² where the attenuation is below 20 dB. Mains interference appears at |f_ref − m·50 Hz|.
""")}

HELP["errors"] = {
"de": ("Robuste Fehler", r"""
Die Kovarianz (JᵀJ)⁻¹s² setzt unabhängige, gleich große Residuen voraus und ist bei korrelierten Residuen zu klein. „Robuste Fehler“ wiederholt stattdessen den Fit:

- Residuen durch ihre lokale Größe teilen und ein AR(p)-Modell anpassen,
- neues Rauschen mit gleicher Größe und Korrelation erzeugen,
- „Fit + neues Rauschen“ erneut fitten.

Angegeben sind der 68-%-Bereich (16.–84. Perzentil) und der 95-%-Bereich; der Fehler ist die halbe Breite des 68-%-Bereichs. Nicht enthalten: andere Minima, falsches Modell, systematische Eingabefehler.
"""),
"en": ("Robust errors", r"""
The covariance (JᵀJ)⁻¹s² assumes independent residuals of equal size and is too small for correlated residuals. "Robust errors" repeats the fit instead:

- divide the residuals by their local size and fit an AR(p) model,
- generate new noise with the same size and correlation,
- fit "fit + new noise" again.

Given are the 68 % range (16th–84th percentile) and the 95 % range; the error is half the width of the 68 % range. Not included: other minima, a wrong model, systematic input errors.
""")}

# page or sub-tab title (the English key used by the program) -> help keys, in this order
PAGES = {
    "R(H)": ["rh", "ahe_the", "twoband", "errors"],
    "R(H) / Harmonics": ["rh", "ahe_the", "twoband", "harmonics", "induction", "errors"],
    "Induction": ["induction"],
    "Higher harmonics": ["harmonics"],
    "R(T)": ["rt"],
    "XRD": ["xrd"],
    "2θ-ω scan": ["xrd"],
    "RSM": ["rsm"],
    "XRR": ["xrr", "errors"],
    "MPMS": ["curie_weiss"],
    "Heat capacity": ["heatcap"],
    "TEM": ["edx", "eels"],
    "Noise": ["noise"],
}
