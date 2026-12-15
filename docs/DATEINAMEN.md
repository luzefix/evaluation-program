# Dateinamen: so werden Probe, Substrat und Lamelle immer erkannt

Stand: Vorschlag, 2026-12-14. Grundlage ist `db/naming.py` (`guess_sample`) und die Erkennung
von MP-Aufgaben in `db/labbook.py`.

## Wie evalprog heute rät

1. Bekannte Probennamen aus der Datenbank werden zuerst gesucht, im Dateinamen und in den
   letzten drei Ordnernamen. Der längste Treffer gewinnt.
2. Sonst gilt das Muster **Großbuchstaben (2–10) + Nummer (1–4 Ziffern) + optional ein
   Kleinbuchstabe**, z. B. `CIO9`, `CIO9b`, `LSCO12`. Der erste passende Token gewinnt.
3. Messart-Wörter (XRD, RSM, AFM, RT, RH, TEM, XRR, Noise, Run …) werden übersprungen.
4. Die MP-Aufgabe wird an `MP7` / `MP007` / `MP-007` im Dateinamen erkannt.
5. Der Probentyp (Dünnfilm, Substrat, Lamelle, Kristall) kommt **nicht** aus dem Dateinamen,
   sondern aus dem Probeneintrag in der Datenbank (`sample_type`).

Folgerung: Der Dateiname muss nur den **eindeutigen Probennamen** zuverlässig enthalten. Typ
und Substrat stehen im Probeneintrag. Damit neue, noch unbekannte Proben trotzdem gefunden
werden, sollten die Namen dem Muster folgen.

## Regeln für den Probennamen

| Probe | Schema | Beispiel |
|---|---|---|
| Dünnfilm | Material-Kürzel in Großbuchstaben + laufende Nummer | `CIO9` |
| Stück eines Films | Probe + Kleinbuchstabe | `CIO9b` |
| Unbeschichtetes Substrat | `SUB` + Substratkürzel + Nummer | `SUBSTO3`, `SUBLSAT12` |
| Lamelle | `LAM` + Kürzel der Mutterprobe + Nummer der Lamelle | `LAMHAG13` (Lamelle 13 aus Kristall HAG) |
| Volumenkristall | Kürzel in Großbuchstaben + Nummer, **ohne** Bindestrich | `HAG3` (HoAgGe, Kristall 3) |

Wichtig:
- Keine Bindestriche und Unterstriche **innerhalb** des Probennamens.
- Buchstaben und Nummer **ohne Trennzeichen** (`CIO9`, nicht `CIO_9` oder `CIO-9`).
- Höchstens 4 Ziffern. Namen wie `HoAgGe_Lamella13` werden nicht erkannt, weil Kleinbuchstaben
  im Kürzel nicht zum Muster passen. Besser `LAMHAG13`. Auch `HAG3L13` wird nicht erkannt, weil
  nach der Nummer nur ein einzelner Kleinbuchstabe folgen darf.
- Der Probenname steht **direkt nach Datum/Uhrzeit** und vor allem anderen. Dann gewinnt er
  als erster Token.
- Den Probennamen genau so in der Datenbank anlegen, wie er im Dateinamen steht.

## Allgemeines Schema

```
[YYYYMMDD[_HHMMSS]_]<Probe>[_MP007][_<Messart>][_<Parameter>…][_<Gerät>].<ext>
```

Parameter in dieser Reihenfolge und mit Einheit im Token: `10K`, `9T`, `40uA`, `317Hz`, `45deg`.
Tokens aus nur einem Buchstaben plus Zahl (`T10`, `B9`) sind unkritisch. Tokens mit zwei oder
mehr Großbuchstaben plus Ziffern (`MP7`, `DEV3`) könnten als Probe gelesen werden, wenn sie vor
dem Probennamen stehen. Deshalb Probe immer an die erste Stelle.

## Pro Messmethode

Die Messart steht als eigenes Wort, wie in der Stopwort-Liste. Darunter ein Beispiel.

| Methode | Messart-Token | Beispiel |
|---|---|---|
| XRD 2θ-ω | `XRD` | `CIO9_XRD_002.xrdml` |
| Rocking curve | `XRC` | `CIO9_XRC_002.xrdml` |
| RSM | `RSM` | `CIO9_RSM_103.xrdml` |
| XRR | `XRR` | `CIO9_XRR.xrdml` |
| AFM | `AFM` | `CIO9_AFM_5um.ibw` |
| TEM / EDX / EELS | `TEM`, `EDX`, `EELS` | `LAMHAG13_TEM_001.dm4` |
| EBSD | `EBSD` | `HAG3_EBSD_map1.ang` |
| R(T) | `RT` | `20261214_CIO9_RT_9T.txt` |
| R(H) kontinuierlich | `RH` | `20261214_CIO9_RH_10K_40uA.txt` |
| R(H) stepwise | `RHstep` | `20261214_CIO9_RHstep_10K.txt` |
| R(φ) | `Rphi` | `20261214_CIO9_Rphi_10K_9T.txt` |
| Relaxation / f-Scan | `Relax`, `Fscan` | `20261214_HAG3_Fscan_5K.csv` |
| Rauschen | `Noise` | `20261214_CIO9_Noise_10K.csv` |
| MPMS | `MPMS` | `HAG3_MPMS_ZFC_100Oe.dat` |
| Wärmekapazität | `HC` | `HAG3_HC_0T.dat` |
| Ellipsometrie | `Ellips` | `CIO9_Ellips_70deg.dat` |

Ordner: Wenn möglich pro Probe einen Ordner mit dem Probennamen. Er wird bei der Erkennung als
Fallback genutzt (die letzten drei Ordnernamen).

## Kleine Anpassungen im Programm, die dazu passen (noch nicht umgesetzt)

- `STOPWORDS` in `db/naming.py` um `MP`, `DEV`, `RPHI`, `RHSTEP`, `EELS`, `EBSD`, `HC`, `ELLIPS`,
  `FSCAN`, `RELAX` erweitern.
- Typ aus dem Namenspräfix raten (`SUB…` = Substrat, `LAM…` = Lamelle), wenn die Probe noch
  nicht in der Datenbank ist.
- Eine Kopfzeile `sample=<Name>` in Messdateien bevorzugt lesen, falls vorhanden.

---

## Notiz für das Lockinprogramm (zum Weiterleiten)

> evalprog erkennt die Probe aus dem Dateinamen. Bitte beim Anlegen der Dateinamen:
>
> 1. Schema `YYYYMMDD_HHMMSS_<Probe>_<MP007>_<Messart>_<Parameter>_<Gerät>.csv`. Der
>    Probenname kommt direkt nach Datum und Uhrzeit.
> 2. Probenname genau wie im Feld `sample` der `sample.yaml` und in der Datenbank. Muster:
>    Großbuchstaben + Nummer ohne Trennzeichen (`CIO9`, `CIO9b`, `SUBSTO3`, `LAMCIO9`,
>    `HAG3`). Keine Mischschreibung wie `HoAgGe_Lamella13`.
> 3. Messart als festes Wort: `RT`, `RH`, `RHstep`, `Rphi`, `Relax`, `Fscan`, `Noise`.
> 4. MP-Aufgabe als `MP007` (drei Ziffern), wenn die Messung aus dem Messplan kommt.
> 5. Zusätzlich bitte in die Dateikopfzeile `sample=<Name>` und `sample_type=film|substrate|lamella|crystal`
>    schreiben. evalprog kann dann den Namen und den Typ unabhängig vom Dateinamen lesen.
>    (Das Lesen dieser Kopfzeile muss in evalprog noch eingebaut werden.)
