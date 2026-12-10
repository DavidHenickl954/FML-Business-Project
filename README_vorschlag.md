# FML Business Project – Federated Learning PoC für die Pilot-Bank

Vorhersage „income > 50K“ (finanzielle Gesundheit) auf den Daten von Bank A, B und C,
mit Federated Learning (Flower, FedAvg) im Vergleich zu lokalem und zentralem Training.

## Installation (Python 3.12)

```bash
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```
In VS Code im Notebook rechts oben den Kernel `.venv` auswählen.

## Ausführen

Notebooks in dieser Reihenfolge mit „Run All“ starten:

| Nr. | Notebook | Inhalt | Laufzeit ca. |
|---|---|---|---|
| 01 | Data Understanding | Datenqualität, Unterschiede zwischen den Banken | < 1 Min. |
| 02 | Centralized Baseline | LR, Random Forest, Gradient Boosting zentral | 1–3 Min. |
| 03 | FL IID | FedAvg mit 2–20 gleich verteilten Clients | 2 Min. |
| 04 | FL Non-IID | FedAvg mit extrem ungleichen Clients | 2 Min. |
| 05 | Privacy & Security | Bedrohungsmodell, DSGVO, Risiken | < 1 Min. |
| 06 | Hyperparameter | lokale Epochen, Client-Anteil, Runden | 3 Min. |
| 08 | FL Real Banks | Bank A/B/C als Clients, kleine Bank, Fairness | 2 Min. |
| 07 | Final Recommendation | Zusammenfassung und Empfehlung | < 1 Min. |

Ergebnisse landen in `results/`.

## Ordner

```
data/       Rohdaten der drei Banken (CSV)
src/        wiederverwendbarer Code (Vorverarbeitung, FL, Fairness, Erklärbarkeit)
notebooks/  Analyse Schritt für Schritt (01–08)
results/    Ergebnis-Tabellen (CSV)
```

## Wichtigste Ergebnisse
- FL mit Bank A/B/C erreicht dieselbe Qualität wie ein zentrales Modell (AUC ca. 0,89–0,90 je Bank), ohne dass Kundendaten die Bank verlassen.
- Eine kleine Bank (500 Kunden) profitiert deutlich von FL.
- Fairness-Lücke: hohe Einkommen von Frauen werden seltener erkannt als von Männern (Bank A: Recall 0,59 vs. 0,76).
