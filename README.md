# FML Business Project – Federated Learning PoC for the Pilot Bank

> **Note:** The submitted version of this project is on branch **`Final`**. The `main` branch contains an earlier state and is not part of the submission.

Prediction of "income > 50K" (financial health) on the data of Bank A, B and C,
using Federated Learning (Flower, FedAvg) compared with local and centralized training.

## Installation (Python 3.12)

```bash
git clone https://github.com/DavidHenickl954/FML-Business-Project.git
cd FML-Business-Project
git checkout Final

# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```
In VS Code, select the `.venv` kernel in the top right corner of the notebook.

## How to run

Run the notebooks in this order using "Run All":

| No. | Notebook | Content | Approx. runtime |
|---|---|---|---|
| 01 | Data Understanding | Data quality, differences between the banks | < 1 min |
| 02 | Centralized Baseline | LR, Random Forest, Gradient Boosting (centralized) | 1–3 min |
| 03 | FL IID | FedAvg with 2–20 equally distributed clients | 2 min |
| 04 | FL Non-IID | FedAvg with highly unequal clients | 2 min |
| 05 | Privacy & Security | Threat model, GDPR, risks | < 1 min |
| 06 | Hyperparameters | Local epochs, client fraction, rounds | 3 min |
| 07 | FL Real Banks | Bank A/B/C as clients, small bank, fairness | 2 min |
| 08 | Final Recommendation | Summary and recommendation | < 1 min |

Results are saved to `results/`.

## Folder structure

```
data/       Raw data of the three banks (CSV)
src/        Reusable code (preprocessing, FL, fairness, explainability)
notebooks/  Step-by-step analysis (01–08)
results/    Result tables (CSV)
```

## Key results
- FL with Bank A/B/C reaches the same quality as a centralized model (AUC approx. 0.89–0.90 per bank), without customer data leaving the bank.
- A small bank (500 customers) benefits clearly from FL.
- Fairness gap: high incomes of women are recognized less often than those of men (Bank A: recall 0.59 vs. 0.76).
