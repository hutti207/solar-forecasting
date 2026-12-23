---
title: "Solar Power Forecasting – Report zu Aufgabe 1 bis 4"
subtitle: "DMML 1, Semesterprojekt WS 26/27"
author: "Ivan Pedzin, Jannik Jekauc, Maximilian Hutter"
date: "23.12.2026"
lang: de
---

# Aufgabe 1: Energiedaten

## 1.1 Anzahl der Datenpunkte

| Datensatz | Zeitraum | Datenpunkte |
|---|---|---|
| Training | 21.09.2020 – 31.12.2023 | 28 728 |
| Testset 1 | 01.01.2024 – 19.05.2024 | 3 354 |
| Testset 2 | 03.08.2024 – 22.11.2024 | 2 447 |

## 1.2 Tagesverlauf

Wir haben unsere Geburtstage genommen: 14.08.2022, 22.01.2022 und 29.12.2022.

![Tagesverlauf der Stromerzeugung an drei Tagen](report_bilder/1_2_tagesverlauf.png){width=100%}

- Alle Kurven haben die Form einer Glocke: nachts 0, mittags das Maximum (um ca. 11 Uhr).
- Im Sommer wird von etwa 5 bis 19 Uhr Strom erzeugt, das Maximum liegt bei rund 1 400 MWh.
- Im Winter nur von etwa 8 bis 16 Uhr, mit Maxima von 820 MWh (22.01.) und 560 MWh (29.12.).
- Die zwei Wintertage sind fast gleich lang, unterscheiden sich aber deutlich, also gibt es neben der Jahreszeit noch andere Faktoren.

## 1.3 Gesamtverlauf

![Stromerzeugung im Trainingszeitraum, dick: Tagesmaximum über 30 Tage gemittelt](report_bilder/1_3_gesamtverlauf.png){width=100%}

- Man sieht ein klares Jahresmuster: im Sommer viel, im Winter wenig Strom. 
- Von Tag zu Tag schwankt die Erzeugung stark, wahrscheinlich je nachdem ob es sonnig oder bewölkt ist.
- Fast die Hälfte aller Stunden hat den Wert 0, das sind die Nachtstunden.

# Aufgabe 2: Zusammenhang zwischen Wetter und Label

**Zusammenführen:** In den Wettervorhersagen gibt es pro Stunde eine Zeile für ICON und eine für GFS. Mit `pivot` machen wir daraus eine Zeile mit eigenen Spalten pro Wettermodell, z. B. `SolarDownwardRadiation_ICON` und `SolarDownwardRadiation_GFS`. Danach berechnen wir für die Energiedaten `valid_time = dtm − ref_datetime` in Stunden und verbinden beide Tabellen mit `merge` über `ref_datetime` und `valid_time`. So nehmen wir nur Vorhersagen, die 24 Stunden vorher schon da waren. Für die Plots nutzen wir den Mittelwert aus ICON und GFS.

## 2.1 Plots

Wir nehmen nur Stunden mit `Solar_MWh > 0`, weil die vielen Nachtstunden mit 0 den Zusammenhang sonst überdecken.

![Einstrahlung und Stromerzeugung](report_bilder/2_1_einstrahlung.png){width=100%}

![Temperatur und Stromerzeugung](report_bilder/2_1_temperatur.png){width=100%}

![Bewölkung und Stromerzeugung](report_bilder/2_1_bewoelkung.png){width=100%}

![Korrelationsmatrix (nur Stunden mit Erzeugung)](report_bilder/2_2_korrelation.png){width=60%}

## 2.2 Welche Attribute haben einen starken Zusammenhang?

- **Einstrahlung** (`SolarDownwardRadiation`): sehr starker, fast linearer Zusammenhang (Korrelation 0,92). Das ist das wichtigste Attribut.
- **Temperatur**: mittlerer positiver Zusammenhang (0,37). Vor allem, weil es im Sommer wärmer ist und gleichzeitig mehr Sonne scheint.
- **Bewölkung** (`CloudCover`): nur schwacher negativer Zusammenhang (−0,24). Auch bei voller Bewölkung wird noch Strom erzeugt.

# Aufgabe 3: Vorverarbeitung

**Fehlende Werte**

| Was fehlt | Wie oft | Was wir machen |
|---|---|---|
| Label `Solar_MWh` (Training) | 43 Stunden | Zeilen löschen, ohne Label kann man nicht trainieren |
| nur ein Wettermodell | Training bis zu 449, Testset 2 bis zu 492 Stunden | mit dem Wert des anderen Modells füllen (`fillna`) |
| beide Wettermodelle | nur Testset 2, 42 Stunden | `SimpleImputer` mit Median in der Pipeline |

Vor allem in Testset 2 fehlen viele GFS-Werte. Durch das Auffüllen mit ICON geht trotzdem keine Stunde verloren. Den Median nehmen wir, weil die Einstrahlung wegen der vielen Nullwerte nachts sehr schief verteilt ist.

**Ausreißer**

- Die Einstrahlung hat in den Vorhersagen leicht negative Werte (bis −2 W/m²). Das ist physikalisch nicht möglich, deshalb setzen wir sie mit `clip(lower=0)` auf 0.
- Am 18. und 19.07.2022 liegt die Temperatur über 35 °C. Das ist kein Fehler, an diesen Tagen gab es in Großbritannien eine Rekordhitze. Wir lassen die Werte deshalb drin.
- Sonst haben wir mit `describe()` keine auffälligen Werte gefunden, die Bewölkung liegt z. B. immer zwischen 0 und 1.
- Auch unsere Vorhersagen begrenzen wir mit `clip(min=0)`, weil negative Stromerzeugung nicht möglich ist.

**Skalierung**

Alles läuft über scikit-learn-Pipelines (`ColumnTransformer`, `Pipeline`). Median und Skalierung werden dadurch nur auf den Trainingsdaten gelernt.

Für Ridge: Lücken mit dem Median füllen und mit `StandardScaler` skalieren, weil die Regularisierung sonst Features mit großen Werten anders bestraft als Features mit kleinen. Die Einstrahlung erweitern wir mit `PolynomialFeatures(degree=2)`, damit das lineare Modell auch einen gekrümmten Zusammenhang lernen kann.

Bei Entscheidungsbaum und Gradient Boosting füllen wir nur Lücken, weil Bäume an Schwellenwerten teilen und eine Skalierung daran nichts ändert.


**Validierung**

Wir teilen zeitlich: 2020 bis 2022 zum Trainieren, 2023 zum Testen. Bei einer zufälligen Aufteilung wären Stunden vom selben Tag in Training und Test, und das Ergebnis sähe zu gut aus. Für die Kreuzvalidierung nutzen wir deshalb `TimeSeriesSplit` mit 4 Folds, dabei wird immer auf einem späteren Zeitraum geprüft.

# Aufgabe 4: Neue Features

Alle neuen Features werden durch  die Funktion `neue_features()` erzeugt, die für Training und Testsets gleich angewendet wird. Danach hat das Modell 37 Features.

1. **ICON und GFS getrennt:** Das Modell bekommt beide Vorhersagen statt nur den Mittelwert und kann selbst lernen, welchem Wettermodell es mehr vertraut.
2. **Tages- und Jahreszeit mit Sinus und Cosinus** (`stunde_sin`, `stunde_cos`, `tag_im_jahr_sin`, `tag_im_jahr_cos`): So liegen 23 Uhr und 0 Uhr bzw. 31.12. und 01.01. nebeneinander.
3. **`einstrahlung_mal_kapazitaet`:** Einstrahlung mal installierte maximale Kapazität. Bei gleicher Sonne erzeugen größere Anlagen mehr Strom.
4. **Einstrahlung kombiniert mit anderen Attributen** (`rad_x_temp`, `rad_x_cloud`, `rad_x_stunde_sin`, `rad_x_stunde_cos`, `rad_x_tag_cos`): Die gleiche Einstrahlung bedeutet je nach Tageszeit, Jahreszeit und Wetter etwas anderes.
5. **Nachbarstunden:** Einstrahlung und Bewölkung beider Wettermodelle 1 und 2 Stunden davor und danach (`_davor`, `_danach`, `_davor2`, `_danach2`). Sie kommen aus derselben Vorhersage (gleiches `ref_datetime`) und sind also auch 24 Stunden vorher bekannt. Daran sieht das Modell, ob es aufklart oder zuzieht.
