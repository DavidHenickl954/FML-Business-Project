# Changelog: überarbeitete Notebooks (Stand 10.12.2026)

**Grundlage:** Branch `DH_work` (letzter Commit `dc67176`), Status-Doc mit den Vorschlägen V1–V9.
**Im Repo wurde nichts geändert.** Alles hier sind Vorschläge zum Übernehmen in VS Code.

**Getestet:** Alle 8 Notebooks wurden in einer Kopie des Repos mit „Run All“ von oben bis unten ausgeführt (Python 3.12, Pakete genau laut `requirements.txt`: flwr 1.46.0, pandas 3.0.4, scikit-learn 1.9.1, numpy 2.5.0), mit den Dateien aus `src_aenderungen/`. Laufzeit insgesamt ca. 10 Minuten auf 4 Prozessorkernen. Die Notebooks enthalten die Ausgaben dieses Laufs, man kann also alle Ergebnisse und Diagramme schon ansehen, ohne etwas auszuführen.

## Was in diesem Paket liegt

| Ordner/Datei | Inhalt |
|---|---|
| `notebooks/01 … 08` | überarbeitete Notebooks, jede Code-Zelle mit deutscher Erklärung davor |
| `src_aenderungen/` | Vorschläge für `src/fl.py` und `src/preprocessing.py` mit `ERKLAERUNG.md` und `.diff`-Dateien |
| `results_beispiel/` | die CSV-Tabellen, die der Testlauf erzeugt hat (zum Vergleichen) |
| `README_vorschlag.md` | Vorschlag für eine README im Repo (V9) |
| `CHANGELOG.md` | diese Datei |

## So übernimmst du es (Vorschlag)

1. Erst `src_aenderungen/ERKLAERUNG.md` lesen und die zwei Dateien nach `src/` übernehmen (oder die markierten Zeilen per Hand einfügen). **Ohne die `fl.py`-Änderung läuft Notebook 08 nicht** und der Client-Anteil-Versuch in 06 misst nichts.
2. Die Notebooks nach `notebooks/` kopieren (die alten werden ersetzt; im Git-Verlauf bleiben sie erhalten).
3. In VS Code ausführen, Reihenfolge: **01 → 02 → 03 → 04 → 05 → 06 → 08 → 07** (07 als Letztes, es liest die Ergebnisse aller anderen).

## Was in *allen* Notebooks gleich geändert wurde

| Änderung | Warum |
|---|---|
| Vor jeder Code-Zelle eine Markdown-Zelle auf Deutsch: was passiert, warum, Fachbegriffe erklärt | Nachvollziehbarkeit; „readable code“ zählt bei der Bewertung |
| Eine einzige Setup-Zelle (`PROJECT_ROOT`, `DATA_DIR`, `RESULTS_DIR`) statt zwei; Imports immer als `from src.… import` | vorher zwei Schreibweisen gemischt (`from dataset import` und `from src.dataset import`), fehleranfällig |
| Pfade über `DATA_DIR / "BankA.csv"` statt `"../data/BankA.csv"` | an einer Stelle änderbar, funktioniert unabhängig vom Betriebssystem |
| **V4:** Spalte `institute` (Bankname) wird nicht mehr als Merkmal benutzt (02, 03, 04, 06) | Bankname ist keine Eigenschaft des Kunden; in echtem FL hat jede Bank nur einen Wert |
| **Neu:** Duplikate über Bankgrenzen hinweg entfernen, bevor Training/Test geteilt wird (02, 03, 04, 06) | Nach Weglassen von `institute` waren 59.213 Zeilen bankübergreifend identisch und hätten in Training *und* Test landen können (Datenleck) |
| `select_dtypes(include=["object", "string"])` | ab pandas 3 sind Textspalten vom Typ `str`; die alte Form erzeugt eine Warnung und funktioniert bald nicht mehr |
| `OneHotEncoder(sparse_output=False)` statt extra `.toarray()`-Zelle (03, 04, 06) | gleiches Ergebnis, eine Zelle weniger |
| Neben Accuracy immer auch F1 und AUC | nur ca. 26 % verdienen über 50K; Accuracy allein ist irreführend (immer „unter 50K“ ergibt schon 74 %) |
| y-Achsen bei Balkendiagrammen nicht mehr knapp abgeschnitten | abgeschnittene Achsen lassen kleine Unterschiede groß aussehen |
| Flower-Logausgaben leiser (`logging … ERROR`) | Ergebnisse bleiben übersichtlich |
| Viele fast gleiche Zellen (z. B. „Run 2/5/10/20 Clients“) durch kurze Schleifen ersetzt | kürzer, weniger Kopierfehler, gleiche Ergebnisse |

## Notebook für Notebook

### 01 Data Understanding
- **Neu:** Tabelle zur Datenqualität der Rohdaten (Duplikate je Bank: A 24 %, B 31 %, C 18 %; „?“-Werte je Spalte).
- Diagramme je Bank nebeneinander und mit Banknamen im Titel (vorher drei gleich betitelte Einzelbilder).
- Beruf: Anteil über 50K je Beruf statt schwer lesbarer gemischter Zählbalken; dazu Tabelle je Bank.
- Korrelationsmatrix enthält jetzt die Zielvariable (0/1) und Zahlenwerte.
- Heatmap der Bank-Mittelwerte: Farbe standardisiert (vorher war nur `capital-gain` sichtbar).
- Fairness-Merkmale: zeigt zusätzlich die Verteilung von Geschlecht und Herkunft je Bank.
- Zusammenfassung als Tabelle plus Text „Erkenntnisse für die Präsentation“; auskommentierte Zelle entfernt.

### 02 Centralized Baseline
- **V4** und bankübergreifende Duplikate (siehe oben).
- **V5:** Auswertung je Bank nur noch auf den **Testdaten** dieser Bank (vorher inkl. Trainingsdaten → zu gute Werte). Dafür wird der Bankname beim Split mitgeteilt.
- **Neu:** Majority-Baseline (immer „unter 50K“) als Untergrenze.
- **Neu:** Histogram Gradient Boosting als stärkstes zentrales Vergleichsmodell (AUC 0,915 vs. LR 0,893). Zeigt ehrlich, was die einfache, FL-taugliche LR „kostet“.
- Random Forest: 100 Bäume mit `min_samples_leaf=10` statt 300 unbegrenzte Bäume. Trainingszeit **16,5 Min. → 1,5 Min.**, AUC **0,858 → 0,909** (vorher Overfitting: die Bäume haben sich die Trainingsdaten gemerkt).
- `n_jobs=-1` bei LogisticRegression entfernt (wirkungslos, erzeugt Warnung).
- Feature Importance über die vorhandene Funktion `src/explainability.py` (vorher ungenutzt), mit Lesehilfe (Vorsicht bei kleinen Ländergruppen; `gender_Female` negativ → Fairness).
- Konfusionsmatrix wird nicht mehr in die CSV geschrieben (war dort unlesbar).
- **Neu gespeichert:** `results/centralized_per_bank.csv`.

### 03 FL IID
- **V4**, Duplikate, F1/AUC zusätzlich.
- **V6:** Vergleich mit dem zentralen Modell über den Namen `"Logistic Regression"` statt über Zeile `[1]` (das war Random Forest; FL wurde mit dem schwächeren Modell verglichen).
- Ergebnis: FL verliert gegenüber zentraler LR nur 0,001 AUC (0,892 vs. 0,893), unabhängig von 2–20 Clients.
- Lernkurven aller Client-Zahlen in einem Diagramm (AUC).
- Kommunikationsaufwand jetzt auch in Kilobyte (108 Parameter je Modell, 10 Clients × 10 Runden ≈ 170 KB insgesamt).
- `iid_results.csv` enthält jetzt alle Kennzahlen.

### 04 FL Non-IID
- **V4**, Duplikate, F1/AUC zusätzlich.
- Unbenutzte Variable `age_feature` entfernt.
- **Neu:** Hilfsfunktion `describe_clients` zeigt je Client Anzahl, Anteil über 50K und Durchschnittsalter. So sieht man, *wie* ungleich die Aufteilung ist.
- **Neu:** Kontrolle von `label_skew_partition`: Sie nutzt alle Zeilen, aber rund 106.000 davon bei zwei Clients. Für einen Robustheitstest in Ordnung, wird im Notebook erklärt.
- Lernkurven für Accuracy und AUC.
- Ergebnis: Auch extreme Non-IID-Aufteilungen verlieren höchstens 0,001 AUC gegenüber IID.

### 05 Privacy & Security
- Klar als **Einschätzungen des Teams** gekennzeichnet (keine Messungen).
- Privacy-Score FL 5 → 4 (ohne Secure Aggregation/DP bleiben Restrisiken; „5“ widersprach dem eigenen Abschnitt „Verbleibendes Risiko“). Neue Spalte „FL + SecAgg + DP“ = 5.
- „Cross-bank collaboration: Excellent“ → „Good“ (nicht übertreiben).
- Kommunikationsaufwand mit Kilobyte und mit 3 Clients (unser realer Fall); `feature_count` 105 → 107 (gemessen).
- Bedrohungsmodell um „Unfair model (bias)“ ergänzt; FedProx aus der Privacy-Technik-Liste in eigene Kategorie verschoben (es ist keine Datenschutz-Technik).
- DSGVO-Tabelle mit Begründung je Zeile und Art. 22 (Transparenz).
- Architektur als Grafik statt schwer lesbarer Text-Skizze.
- Reifegrad-Score um „Fairness“ (2/5) ergänzt; Kosten-Nutzen um „Governance between banks“.

### 06 Hyperparameter Study
- **V4**, Duplikate, F1/AUC zusätzlich; Versuche über eine Funktion `run_experiment` statt kopierter Zellen.
- **Fehler gefunden:** Der Versuch „Client-Anteil 0,5“ hat nie etwas verändert, weil `src/fl.py` immer alle Clients erzwang (`min_fit_clients=len(clients)`). Die alten Ergebnisse für 0,5 und 1,0 waren deshalb identisch. Korrektur in `src_aenderungen/fl.py` (Punkt 1b in der ERKLAERUNG).
- **Neu:** Konvergenz je Runde als Tabelle und Diagramm. Schon nach Runde 1 ist die AUC bei 0,891, danach nur noch minimale Verbesserungen.
- Abschnitt Kommunikation korrigiert: Kommunikation hängt von Runden ab, Epochen kosten nur lokale Rechenzeit.
- Schlusstext: Behauptung „50 % Teilnahme kann die Generalisierung verbessern“ entfernt (nicht gemessen).

### 07 Final Recommendation
- Lädt jetzt auch die Ergebnisse aus 08 (echte Banken, Fairness, kleine Bank); verständliche Fehlermeldung, wenn eine Datei fehlt.
- **Fairer Vergleich:** FL wird mit der zentralen LR verglichen; das beste zentrale Modell (Gradient Boosting) wird separat gezeigt. Vorher „bestes Modell nach Accuracy“.
- **Fehler korrigiert:** „Bestes Non-IID“ konnte die IID-Zeile sein (die steht in `noniid_results.csv` mit drin). Jetzt wird IID ausgeschlossen und der **schlechteste** Non-IID-Fall gezeigt (ehrlicher).
- IID-Wert fest mit 10 Clients statt „bester“ (bei fast gleichen Werten wäre das Zufall).
- Kosten-Nutzen-Tabelle repariert (vorher gemischte Spalten → leere Felder/NaN).
- Risikoregister: Fairness-Risiko neu, Non-IID-Drift „High“ → „Low“ (durch 04/08 widerlegt).
- Scorecard mit Fairness; Empfehlungstext vollständig (der alte endete mitten im Satz „should be enhanced with:“).
- Foliengliederung an den Fahrplan angepasst (9 Folien).

### 08 FL mit echten Banken (neu, V3 + V8)
- Client = echte Bank A, B, C; jede Bank teilt **ihre eigenen** Daten 80/20.
- Drei Szenarien je Test-Bank: lokal, zentral, FedAvg. **Ergebnis:** alle praktisch gleich (AUC 0,889 / 0,885 / 0,900). FL ist gleich gut wie zentral, ohne Datenaustausch.
- **Neu: kleine Bank.** Bank C mit nur 500 Kunden (`simulate_small_bank` aus `src/experiments.py`, vorher ungenutzt), Mittel aus 3 Stichproben: allein AUC 0,877, mit FL 0,899 (Niveau der großen Banken). Das ist der eigentliche Business Case für FL.
- **Fairness (V8)** mit `src/fairness.py` (vorher ungenutzt): Recall Frauen vs. Männer: Bank A 0,59 vs. 0,755, B 0,41 vs. 0,53, C 0,39 vs. 0,49. Dazu Herkunft. Mit Vorschlägen für nächste Schritte.
- Erklärbarkeit des FL-Modells (wichtigste Gewichte) für die Model Card.
- Bewusste Vereinfachungen werden im Notebook genannt (gemeinsame Vorverarbeitung, Simulation auf einem Rechner).
- **Neu gespeichert:** `real_banks_comparison.csv`, `fairness_fl_real_banks.csv`, `small_bank_experiment.csv`.

## Offene Punkte, die nicht im Paket gelöst sind
- **V1:** `ipykernel` in `requirements.txt` ergänzen (für VS Code).
- **V2:** `.gitignore`: `results/` durch `results/*` und `!results/*.csv` ersetzen, damit die Ergebnis-Tabellen im Repo bleiben.
- **V9:** README, siehe `README_vorschlag.md`.
- `src/fedprox.py` ist weiterhin ungenutzt (FedProx wird in 04/07 nur als mögliche Maßnahme erwähnt).
