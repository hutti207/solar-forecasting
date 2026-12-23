# Solar Power Forecasting

Semesterprojekt in Data Mining & Grundlagen Maschinelles Lernen 1 (WS 26/27)

**Team:** Ivan Pedzin, Jannik Jekauc, Maximilian Hutter

Wir sagen die stündliche Solarstromerzeugung in Großbritannien 24 Stunden im Voraus vorher. Grundlage sind Wettervorhersagen der Modelle ICON und GFS.

## Dateien

| Datei | Inhalt |
|---|---|
| `projekt.ipynb` | Code zu allen Aufgaben, mit Ausgaben |
| `report.pdf` | Report zu Aufgabe 1 bis 4 (Quelle: `report.md`, Bilder in `report_bilder/`) |
| `test1_pred.parquet`, `test2_pred.parquet` | Vorhersagen für die beiden Testsets (nicht im Repo, entstehen beim Ausführen) |
| `requirements.txt` | verwendete Pakete mit Versionen |

## Ausführen

Benötigt wird Python 3.12.

1. Pakete installieren:
   ```bash
   pip install -r requirements.txt
   ```
2. Die Projektdaten sind nicht enthalten. Diese vier Dateien in den Ordner `daten_parquet/` neben das Notebook legen:
   - `energy_train.parquet`
   - `energy_test1.parquet`
   - `energy_test2.parquet`
   - `forecasts.parquet`
3. `projekt.ipynb` öffnen und alle Zellen von oben nach unten ausführen. Am Ende werden die beiden Vorhersagedateien gespeichert.

## Ergebnisse

Trainiert auf 2020 bis 2022, getestet auf 2023. Die Hyperparameter sind mit `GridSearchCV` und `TimeSeriesSplit` gesucht.

| Modell | RMSE Kreuzvalidierung | RMSE 2023 |
|---|---|---|
| Ridge | 97,7 | 127,1 |
| Entscheidungsbaum | 104,7 | 115,6 |
| **Gradient Boosting** | **94,8** | **107,6** |

Für die Abgabe nutzen wir Gradient Boosting (`HistGradientBoostingRegressor`), trainiert auf allen Trainingsdaten.
