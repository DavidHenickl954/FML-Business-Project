# Vorschläge für Änderungen in `src/` (nicht im Repo umgesetzt)

Diese Dateien sind **Vorschläge**. Im Repo wurde nichts geändert. Bitte erst lesen und verstehen, dann selbst in VS Code übernehmen.

| Datei hier | Was sie ist |
|---|---|
| `fl.py` | komplette überarbeitete Fassung von `src/fl.py` (3 kleine Ergänzungen + 1 Fehlerkorrektur) |
| `fl.py.diff` | nur die Unterschiede zur aktuellen `src/fl.py` (Zeilen mit `+` sind neu) |
| `preprocessing.py` | komplette Fassung von `src/preprocessing.py` mit 1 neuer Zeile |
| `preprocessing.py.diff` | nur der Unterschied |

---

## 1. `src/fl.py`: fertiges FL-Modell zurückgeben (nötig für Notebook 08)

### Problem
`run_fedavg` gibt bisher nur die **Kennzahlen** je Runde zurück (Accuracy, AUC, …), aber nicht das **Modell selbst**, also die gelernten Gewichte.
In Notebook 08 wollen wir das gemeinsame FL-Modell aber auf den Testdaten **jeder einzelnen Bank** prüfen und die Fairness je Geschlecht messen.
Dafür brauchen wir die Gewichte nach der letzten Runde.

### Lösung (3 Stellen, zusammen 7 Zeilen)

**Stelle 1** – direkt unter dem Block `metrics_history = {...}` in `run_fedavg`:

```python
    # NEU: hier merken wir uns die Gewichte des globalen Modells
    # nach der letzten Runde (wird in evaluate_fn befuellt)
    final_parameters = {}
```
Ein leeres Dictionary (Nachschlage-Tabelle), in das wir später die Gewichte legen.

**Stelle 2** – in der inneren Funktion `evaluate_fn`, direkt nach `model.classes_ = np.array([0, 1])`:

```python
        # NEU: aktuelle globale Gewichte sichern (die letzte Runde ueberschreibt die vorherigen)
        final_parameters["coef"] = parameters[0].copy()
        final_parameters["intercept"] = parameters[1].copy()
```
`evaluate_fn` wird von Flower **nach jeder Runde** mit den aktuellen gemittelten Gewichten aufgerufen (`parameters[0]` = Gewichte je Merkmal, `parameters[1]` = Achsenabschnitt).
Wir legen eine Kopie (`.copy()`) davon ins Dictionary. Weil jede Runde den Eintrag überschreibt, steht am Ende das Modell nach der **letzten** Runde drin.

**Stelle 3** – ganz am Ende von `run_fedavg`, vor `return history`:

```python
    # NEU: fertiges globales Modell zurueckgeben
    history.final_parameters = final_parameters
```
Damit hängt das Ergebnis am `history`-Objekt, das die Notebooks ohnehin bekommen.

### Was ändert sich für die bestehenden Notebooks?
Nichts. Notebooks 03, 04, 06 benutzen nur `history.metrics_distributed`, das bleibt gleich. Es kommt nur ein neues Feld dazu.
Notebook 08 bricht mit einer verständlichen Fehlermeldung ab, falls die Ergänzung fehlt.

### So wird es in Notebook 08 benutzt
```python
fl_model = get_model()
fl_model.partial_fit(X_train[:2], y_train[:2], classes=np.array([0, 1]))  # technisch nötig: Modell "initialisieren"
fl_model.coef_ = history.final_parameters["coef"]
fl_model.intercept_ = history.final_parameters["intercept"]
```

---

## 1b. `src/fl.py`: Fehler bei `fraction_fit` korrigieren (betrifft Notebook 06)

### Problem
In `run_fedavg` wird die FedAvg-Strategie so angelegt:
```python
        fraction_fit=fraction_fit,
        min_fit_clients=len(clients),
```
Flower berechnet die Zahl der Clients je Runde als **das Größere** von `Anteil × Anzahl Clients` und `min_fit_clients`:
bei 10 Clients und `fraction_fit=0.5` also `max(5, 10) = 10`. Es trainieren immer **alle** Clients, egal welcher Anteil eingestellt ist.
Darum waren in `results/hyperparameter_study.csv` (DH_work) die Zeilen für Anteil 0,5 und 1,0 bis auf die letzte Nachkommastelle identisch (0.8394559897…).
Der Versuch „Client-Anteil“ in Notebook 06 hat also bisher nichts gemessen.

### Lösung (1 Zeile)
```python
        min_fit_clients=max(1, int(len(clients) * fraction_fit)),
```
Jetzt ist das Minimum genau der gewünschte Anteil (bei 0,5 und 10 Clients: 5), mindestens aber 1. Bei `fraction_fit=1.0` (Standard in allen anderen Notebooks) ändert sich nichts.

---

## 2. `src/preprocessing.py`: fehlender Import (V7)

### Problem
Die Funktion `log_transform` benutzt `np.log1p(...)`, aber `numpy` wird oben in der Datei nicht importiert.
Sobald jemand `log_transform` aufruft, kommt der Fehler `NameError: name 'np' is not defined`.
(Aktuell ruft kein Notebook diese Funktion auf, deshalb fällt es noch nicht auf.)

### Lösung
Ganz oben in `src/preprocessing.py` eine Zeile ergänzen:
```python
import numpy as np
```

---

## 3. `requirements.txt` (Hinweis, keine Datei hier)

Die aktuelle `requirements.txt` in DH_work enthält schon `flwr[simulation]==1.46.0`. Damit Notebooks in VS Code laufen, fehlt nur noch:
```
ipykernel
```
(`ipykernel` verbindet VS Code mit der Python-Umgebung, damit Notebook-Zellen ausgeführt werden können.)
Getestet wurde alles mit Python 3.12 und genau den Versionen aus der `requirements.txt` (flwr 1.46.0, pandas 3.0.4, scikit-learn 1.9.1, numpy 2.5.0).
