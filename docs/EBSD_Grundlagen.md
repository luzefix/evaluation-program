# EBSD in Kürze – was das Programm rechnet und warum

Kurzer Lernleitfaden zum EBSD-Tab. Der Code steht in `src/evalprog/core/ebsd/` (ohne GUI nutzbar),
die Oberfläche in `src/evalprog/gui/ebsd_tab.py`.

## 1. Was EBSD misst

Ein fokussierter Elektronenstrahl trifft die um ca. 70° gekippte Probe. Die rückgestreuten
Elektronen bilden auf einem Schirm ein **Kikuchi-Muster** (Bänder = Netzebenen). Die Software
indiziert das Muster und liefert pro Messpunkt eine **Kristallorientierung** und die **Phase**. Der
Strahl rastert die Fläche ab (Schrittweite z. B. 0,5 µm) → eine **Orientierungskarte**. Aus ihr
folgen Körner, Korngrenzen, Textur, Verspannung.

Was in der Datei pro Punkt steht: Euler-Winkel, x/y, Phase, ein Gütemaß:

* **CI** (confidence index, EDAX, 0–1, hoch = gut; < 0,1 gilt als unsicher)
* **MAD** (mean angular deviation, Oxford, in °, klein = gut; > 1,5° gilt als unsicher)
* **IQ / BC** (image quality / band contrast): Schärfe des Musters. Korngrenzen, Kratzer und
  Verspannung machen es dunkler – deshalb sieht die IQ-Karte wie ein Schliffbild aus.

## 2. Orientierung und Euler-Winkel

Eine Orientierung ist eine **Drehung g**, die das Probenkoordinatensystem (x, y, z; z = Probennormale)
ins Kristallkoordinatensystem überführt: `v_Kristall = g · v_Probe`.

Drei **Bunge-Euler-Winkel** (φ1, Φ, φ2) legen g fest: erst um z drehen (φ1), dann um die neue x-Achse
(Φ), dann um die neue z-Achse (φ2). Wertebereich φ1, φ2 ∈ [0, 360°), Φ ∈ [0, 180°].
(EDAX `.ang`: Bogenmaß, Oxford `.ctf`: Grad, `.h5oina`: Bogenmaß – der Reader rechnet alles in rad.)

Euler-Winkel sind nur eine Koordinatendarstellung: bei Φ ≈ 0 sind φ1 und φ2 nicht eindeutig
(„Gimbal Lock“), deshalb rechnet das Programm intern mit **3×3-Rotationsmatrizen**, nie mit
Euler-Winkeln. Eine Euler-**Karte** (die Winkel direkt als RGB) ist farblich schwer zu lesen; die
IPF-Karte ist fast immer die bessere Wahl.

## 3. Kristallsymmetrie

Ein kubischer Kristall sieht nach 24 Drehungen (4-zählig um die Würfelkanten usw.) gleich aus.
Daher beschreiben `g` und `S·g` (S = Symmetrieoperation) **denselben** Kristall. Alles, was Winkel
zwischen Kristallen vergleicht, muss über diese gleichwertigen Orientierungen minimieren.
Gezählt wird nur die **Laue-Klasse** (Punktgruppe + Inversion, weil ein Beugungsbild immer
zentrosymmetrisch ist):

| Kristallsystem | Laue-Klasse | Drehungen |
|---|---|---|
| kubisch | m-3m (m-3) | 24 (12) |
| hexagonal | 6/mmm (6/m) | 12 (6) |
| trigonal | -3m (-3) | 6 (3) |
| tetragonal | 4/mmm (4/m) | 8 (4) |
| orthorhombisch / monoklin / triklin | mmm / 2/m / -1 | 4 / 2 / 1 |

Die Klasse kommt aus der Datei (`Symmetry` im `.ang`, Laue-Gruppe im `.ctf`/`.h5oina`).

## 4. IPF – Inverse Polfigur-Karte

Frage: *Welche Kristallrichtung zeigt entlang einer festen Probenrichtung?* Für die Probenrichtung d
(z. B. z = Normale) ist das `h = g · d`. Alle symmetrieäquivalenten h sind dieselbe Farbe, darum wird
h in einen kleinen **Grunddreieck-Sektor** gefaltet. Kubisch: Dreieck [001] – [011] – [111],
Ecken **rot / grün / blau**. Beispiele:

* Kornfarbe rot in IPF-Z: Körner mit (001) parallel zur Oberfläche (z. B. epitaktisch auf STO(001)).
* IPF-X, -Y, -Z getrennt anschauen: nur alle drei zusammen legen die Orientierung fest.
  Eine Fasertextur zeigt in einer Richtung eine Farbe und in den beiden anderen zufällige Farben.

Das Programm benutzt das einfache, übliche Farbschema (Beträge der sortierten Komponenten); es ist
nicht die „optimierte“ Nolze-Hielscher-Palette, daher können Farben leicht von OIM / AZtec abweichen.

## 5. Misorientierung

Winkel (und Achse) der Drehung zwischen zwei Kristallen A und B: `Δg = g_B · g_A⁻¹`. Wegen der
Symmetrie nimmt man über alle äquivalenten Δg die **kleinste** Drehung (Disorientierung). Für
kubische Kristalle ist der größte mögliche Winkel 62,8°.

* **< 2° (je nach Gerät)**: Rauschen der Indizierung. Das Programm zählt darunter keine Korngrenze.
* **2–15°**: Kleinwinkelkorngrenze (Versetzungswände, Subkörner).
* **> 15°**: Großwinkelkorngrenze.
* **Verteilung der Grenzwinkel** verglichen mit **zufälligen Kristallen** (Mackenzie-Verteilung,
  bei kubisch Maximum um 45°). Weicht die Messung stark ab (z. B. viel mehr bei 60°), gibt es eine
  Vorzugsbeziehung zwischen Körnern – typisch: **Zwillinge**.
* **CSL-Grenzen** (kubisch): Σ3 = 60° um <111> (Zwillingskorngrenze), Σ5, Σ7, Σ9, Σ11. Zulässige
  Abweichung nach **Brandon**: 15° / √Σ. Der Anteil Σ3 ist ein übliches Maß für Glühzwillinge.

## 6. Polfiguren

Die Polfigur zeigt, wo die Normalen einer Netzebenenschar {hkl} aller Körner im Probenkoordinatensystem
liegen (Projektion der oberen Halbkugel, Mittelpunkt = Probennormale z). Man trägt **alle**
symmetrieäquivalenten Normalen ein (bei {111} kubisch: 4 Ebenen × ±). Die Dichte wird in **mrd**
(multiples of a random distribution) angegeben: 1 = zufällig, 10 = zehnmal häufiger als zufällig.

* Eine Spitze in der Mitte von {001}: (001)-Fasertextur.
* Ringe: Fasertextur um eine andere Achse.
* Gleichmäßig ≈ 1 mrd: keine Textur.

Das Programm benutzt flächentreue (Lambert/Schmidt-)Projektion, damit „gleiche Fläche = gleiche
Anzahl“ gilt, und glättet mit einem Gauß-Filter (einstellbar). Standardmäßig werden **Kornmittel mit
Flächengewichtung** verwendet, nicht alle Pixel: sonst bestimmen wenige große Körner die Textur nur
über ihre Pixelzahl, und viele kleine Körner zählen unterschiedlich je nach Schrittweite.

## 7. Körner

1. Nur gültige Punkte (indiziert, Güte-Grenze).
2. Zwei **benachbarte** Punkte (4er-Nachbarschaft) gehören zum gleichen Korn, wenn ihre
   Misorientierung unter der **Korngrenzen-Schwelle** liegt (Standard 5°; 15° für „echte“ Körner).
3. Zusammenhängende Gebiete = Körner (Graph-Komponenten, `scipy.sparse.csgraph`).

Kenngrößen:

* **Fläche → ECD** (equivalent circle diameter): Durchmesser eines Kreises gleicher Fläche
  (`2·√(A/π)`). Mittelwert **zahlengewichtet** und **flächengewichtet** (letzterer ist größer, weil große
  Körner stärker zählen).
* **Seitenverhältnis** und Lage der langen Achse aus den Flächenmomenten (Ellipse gleicher Momente).
* **GOS** (grain orientation spread): mittlere Misorientierung der Punkte zur mittleren
  Kornorientierung – Maß für Verspannung/Verbiegung innerhalb des Korns.
* **KAM** (kernel average misorientation): Misorientierung zu den Nachbarpunkten (nur < 5°,
  1. Nachbarn) – zeigt Versetzungsdichte / lokale Verzerrung als Karte. Hängt von der Schrittweite ab!
* **Filter**: Körner mit zu wenigen Punkten (Standard 5) sind meist Fehlindizierung. Körner am
  Kartenrand sind angeschnitten und liefern zu kleine Durchmesser, deshalb standardmäßig ausgeschlossen.

Praxistipp: Schrittweite so wählen, dass ein Korn aus **≥ 10 Punkten** besteht, sonst ist die Statistik
unterschätzt.

## 8. Annahmen und Grenzen dieser Implementierung

* Eingabe: **geordnete Orientierungskarten** (`.ang`, `.ctf`, `.h5oina`) auf einem quadratischen
  Raster. Hexagonale `.ang`-Raster werden als Zeilen gleicher Länge gelesen (Halbschritt-Versatz
  ignoriert). OIM-HDF5 (`.h5`): nicht gelesen, bitte als `.ang` exportieren. Ohne Pattern-Daten
  keine Neuindizierung, kein Dictionary-Indexing (dafür wären **kikuchipy / pyebsdindex** da).
* **Eigene leichte Implementierung statt `orix`**: das Programm braucht nur Rotationsmatrizen,
  Symmetrieminimierung, einen Farbschlüssel und Dichten. Das sind wenige hundert Zeilen numpy/scipy;
  `orix` zieht dagegen numba, dask, diffsims … nach, was den PyInstaller-Installer deutlich
  vergrößert und fehleranfälliger macht. Lohnt sich `orix`, wenn man ODF, Orientierungsfamilien
  auf der Fundamentalzone, Fundamentalzonen-Achsenverteilungen oder Simulationen braucht. Die
  Konvention (Matrix = Probe → Kristall) ist dieselbe, ein Umstieg bleibt leicht.
* **Kristall-Koordinatensystem bei hexagonal/trigonal**: EDAX legt x ∥ a, Oxford x ∥ a*
  (30° Unterschied). IPF-Farben und Polfiguren hexagonaler Karten können daher gegenüber der
  Hersteller-Software um 30° gedreht erscheinen. Bei kubischen Kristallen gibt es das Problem nicht.
* **Probenkoordinatensystem**: EDAX und Oxford definieren x/y teils unterschiedlich (180°-Drehung um x).
  IPF-Z ist davon unabhängig; IPF-X/-Y und die Orientierung der Polfiguren können gespiegelt
  erscheinen. Für die Farbwahl ist der Unterschied für zentrosymmetrische Laue-Klassen
  unerheblich, die Karten selbst bleiben unverändert.
* Der IPF-Farbschlüssel für niedrigsymmetrische Klassen ist eine verallgemeinerte Form (Polarwinkel
  + gefalteter Azimut), nicht die Standardpalette der Hersteller.
* Kein Schätzfehler: die Tabelle gibt keine Unsicherheiten an; die Grenzwerte (Schwelle, Mindestpunkte)
  bestimmen die Zahlen. Immer die Schwelle variieren und den Einfluss prüfen.

## 9. Typischer Ablauf

1. Karte laden, Tab *Quality*: Güte-Histogramm ansehen, Grenze (CI/MAD) sinnvoll setzen.
2. *Map → IPF colour*, Richtung z, dann x und y; Korngrenzen an.
3. Schwelle auf 5° (Subkörner) bzw. 15° (Körner) stellen, Grain-Karte prüfen: sind echte Körner
   zerteilt oder zusammengefasst?
4. *Grain size*: Verteilung (ECD), Mittel- und Medianwert in die Ergebnistabelle.
5. *Misorientation*: Kleinwinkelanteil, Σ3.
6. *Pole figures*: Textur, mrd-Maximum.
7. *Save to database*: Kennzahlen + Verteilungen gehen mit in die Datenbank / elabFTW.

## 10. Weiterlesen

* Engler & Randle, *Introduction to Texture Analysis* – Standardwerk, Euler-Winkel, Polfiguren, Misorientierung.
* Bachmann/Hielscher/Schaeben, MTEX-Dokumentation (mtex-toolbox.github.io) – sehr gute Erklärungen
  der Konventionen und Symmetrien.
* Nolze & Hielscher (2016), *Orientations – perfectly colored*, J. Appl. Cryst. 49, 1786 – IPF-Farben.
* Brandon (1966), *The structure of high-angle grain boundaries*, Acta Metall. 14, 1479 – CSL-Kriterium.
