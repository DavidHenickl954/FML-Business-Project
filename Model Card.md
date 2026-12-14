# Model Card

# Federated Income Prediction Model for Collaborative Banking

**Model Version:** 1.0  
**Date:** 13.12.2026  
**Project:** Federated Machine Learning PoC for Banking Collaboration  
**Author:** Henickl David  
**Framework:** Flower 1.46 (FedAvg), scikit-learn  
**Institution:** FH St. Pölten  
**Code / results:** branch `Final`, notebooks 01–08, `results/*.csv`

---

# 1. Model Overview

## Purpose

The model predicts whether a customer belongs to the income class:

- `<=50K`
- `>50K`

The project evaluates whether multiple banks can collaboratively train a high-quality predictive model using Federated Learning (FL) while keeping customer records local.

---

## Intended Use

The model is intended for:

- Customer segmentation
- Marketing campaign targeting
- Product recommendation
- Customer portfolio analysis
- Federated Learning proof-of-concept evaluation

---

## Out-of-Scope Use

The model is **not** intended for:

- Automated credit approval
- Loan rejection decisions
- Insurance decisions
- Employment screening
- Fully automated customer decision making

Human oversight is required for any operational deployment.

---

# 2. Data

## Data Source

Synthetic data generated with a GAN (Generative Adversarial Network) on the basis of the Adult Census Income dataset, provided as a synthetic banking scenario.

The dataset was provided already split into three cooperating banks:

| Bank | Raw records | After removing duplicates | Share income >50K |
|------|------------:|--------------------------:|------------------:|
| Bank A | 226,456 | 172,227 | 35.8 % |
| Bank B | 402,923 | 277,678 | 23.1 % |
| Bank C | 170,620 | 140,525 | 18.3 % |
| **Total** | **799,999** | **590,430** | **25.7 %** |

The banks differ mainly in education level (Bank A: mostly academics, Bank C: mostly lower education), so the data is **not** identically distributed across banks (non-IID).

---

## Target Variable

| Value | Meaning |
|---------|----------|
| 0 | Income ≤ 50K |
| 1 | Income > 50K |

---

## Features

13 input features. The column `institute` (bank name) is **removed** before training, so the model cannot simply learn "which bank" a customer belongs to.

### Demographic

- age
- gender
- race
- marital-status
- relationship

### Educational

- education
- educational-num

### Employment

- occupation
- workclass
- hours-per-week

### Financial

- capital-gain
- capital-loss

### Geographic

- native-country

---

## Data Cleaning

The following preprocessing steps were applied:

### Duplicate Removal

Exact duplicates were removed to prevent data leakage between training and test sets:

- 209,569 duplicates within the banks (A: 54,229, B: 125,245, C: 30,095)
- additionally 59,213 duplicates across banks for the pooled experiments (notebooks 02–06), leaving 531,217 customers

### Missing Values

Unknown entries (`?`) in workclass, occupation and native-country were replaced with:

```text
Unknown
```

### Feature Encoding

Categorical features were transformed using:

```python
OneHotEncoder
```

### Scaling

Numerical features were standardized using:

```python
StandardScaler
```

After encoding, the model works with 107 numeric input columns.

### Train/Test Split

80 % training, 20 % test, stratified by income, `random_state=42`. In the real-bank setup (notebook 07) each bank is split separately, so every bank keeps its own test set.

---

# 3. Federated Learning Setup

## Federated Algorithm

```text
FedAvg
(Federated Averaging)
```

---

## Framework

```text
Flower 1.46 (simulation mode)
```

---

## Client Structure

| Client | Training customers | Test customers | Description |
|----------|-----------:|-----------:|-----------|
| Bank A | 137,781 | 34,446 | Medium-sized bank, highest income share (35.8 %) |
| Bank B | 222,142 | 55,536 | Largest bank (≈ 47 % of all customers) |
| Bank C | 112,420 | 28,105 | Smallest bank, lowest income share (18.3 %) |

Additional experiments included:

- IID client partitioning (2, 5, 10, 20 clients)
- Age-based non-IID partitioning (10 clients)
- Label-skew non-IID partitioning (10 clients)
- Small-bank scenario (Bank C with only 500 customers)

---

## Local Training

| Parameter | Value |
|------------|---------|
| Local Epochs | 1 |
| Learning Rate | 0.01 (constant) |
| Rounds | 10 |
| Aggregation | FedAvg |

---

# 4. Model Architecture

## Base Model

Logistic Regression implemented through:

```python
SGDClassifier(
    loss="log_loss"
)
```

---

## Output

Probability:

```text
P(income > 50K)
```

Classification threshold:

```text
0.5
```

Output classes:

| Value | Meaning |
|---------|----------|
| 0 | <=50K |
| 1 | >50K |

---

# 5. Evaluation Metrics

The following metrics were used:

## Accuracy

Measures total proportion of correct predictions.

---

## Balanced Accuracy

Accounts for class imbalance.

---

## Precision

Measures reliability of positive predictions.

---

## Recall

Measures ability to identify customers earning more than 50K.

---

## F1-Score

Balances Precision and Recall.

---

## ROC-AUC

Measures ranking quality independent of classification threshold.

---

# 6. Results

Reference point: a naive model that always predicts `<=50K` reaches 74.1 % accuracy but finds no high-income customer at all (Recall 0, ROC-AUC 0.500).

## Centralized Logistic Regression

All data pooled in one place (notebook 02, 106,244 test customers).

| Metric | Value |
|---------|---------|
| Accuracy | 0.839 |
| Balanced Accuracy | 0.758 |
| Precision | 0.735 |
| Recall | 0.590 |
| F1 | 0.654 |
| ROC-AUC | 0.893 |

For comparison, the best centralized model (Gradient Boosting) reached ROC-AUC 0.915 and F1 0.699. It cannot be trained with FedAvg in its current form, but each bank can train it on its own data (see the real-bank comparison below).

---

## Federated Learning (IID)

10 clients with equally distributed data, same test set as above (notebook 03).

| Metric | Value |
|---------|---------|
| Accuracy | 0.838 |
| Balanced Accuracy | 0.751 |
| Precision | 0.746* |
| Recall | 0.570* |
| F1 | 0.646 |
| ROC-AUC | 0.892 |

\* Derived from the stored Accuracy, Balanced Accuracy and the known test class shares (cross-checked against the stored F1).

With 2, 5, 10 and 20 clients ROC-AUC stays at 0.892 (differences below 0.001): the number of clients has practically no effect.

### Non-IID partitioning (notebook 04)

| Scenario | Accuracy | Balanced Accuracy | F1 | ROC-AUC |
|----------|---------:|------------------:|---:|--------:|
| IID | 0.838 | 0.751 | 0.646 | 0.892 |
| Age Non-IID | 0.831 | 0.779 | 0.673 | 0.891 |
| Label Non-IID | 0.837 | 0.728 | 0.615 | 0.892 |

---

## Federated Learning (Real Banks)

Bank A, B and C as the three FL clients, each evaluated on its own test set (notebook 07).

| Metric | Bank A | Bank B | Bank C | Mean |
|---------|-------:|-------:|-------:|-----:|
| Accuracy | 0.812 | 0.840 | 0.870 | 0.841 |
| Balanced Accuracy | 0.792* | 0.722* | 0.715* | 0.743* |
| Precision | 0.747* | 0.719* | 0.724* | 0.730* |
| Recall | 0.720 | 0.504 | 0.470 | 0.565 |
| F1 | 0.733 | 0.593 | 0.570 | 0.632 |
| ROC-AUC | 0.889 | 0.885 | 0.900 | 0.891 |

\* Derived from the stored Accuracy, Recall and F1 per bank.

Comparison on the same test sets (ROC-AUC):

| Training | Bank A | Bank B | Bank C |
|----------|-------:|-------:|-------:|
| Local (own bank only) | 0.889 | 0.886 | 0.900 |
| Centralized (all data pooled) | 0.889 | 0.886 | 0.900 |
| Federated (FedAvg) | 0.889 | 0.885 | 0.900 |
| Local gradient boosting (own bank only) | 0.909 | 0.909 | 0.920 |

Gradient boosting trained by each bank on its own data is about 0.02 ROC-AUC better than the federated logistic regression (mean 0.912 vs. 0.891; F1 0.681 vs. 0.632), without any exchange of data or models. Federated boosting was not tested.

---

## Small-Bank Scenario

Bank C reduced to only 500 customers, evaluated on Bank C's test set, 3 random repetitions (notebook 07).

| Training | Accuracy | Recall | F1 | ROC-AUC |
|----------|---------:|-------:|---:|--------:|
| Local, 500 customers only | 0.858 | 0.465 | 0.543 | 0.877 (0.870–0.883) |
| Federated with Bank A and B | 0.870 | 0.454 | 0.561 | 0.899 |
| Bank A's local model handed over (no FL) | 0.870 | 0.468 | 0.568 | 0.900 |

FedAvg weights clients by size, so the small bank contributes about 0.1 % to the global model. A model trained by Bank A alone works equally well for the small bank. Recall at the 0.5 threshold does not improve through FL; the gain is in ranking quality (ROC-AUC).

---

## Main Finding

Federated Learning achieved performance practically identical to centralized training (ROC-AUC 0.891 vs. 0.893) while keeping customer records local. Non-IID data (age, label skew, real banks) reduced ROC-AUC by at most 0.002.

For banks of the size of A, B and C, a model trained on the bank's own data is already as good as the federated model, and local gradient boosting is about 0.02 ROC-AUC better. A **small bank** with only 500 customers improves from about 0.877 to 0.899 by joining the federation, but reaches the same level (0.900) with a model handed over by a large bank. In this data the federated model is therefore not the most accurate option; its advantages are explainability, one jointly owned model and data standard, and a usable model for small partners without any bank handing over data.

---

# 7. Fairness Assessment

## Sensitive Attributes Evaluated

- gender
- race

---

## Metrics Used

### Group Recall

Measures recall separately for each demographic group.

### Equal Opportunity Difference

Difference in recall between groups.

### Positive Prediction Rate

Proportion classified as income >50K.

---

## Observed Issue

The model identified high-income customers more reliably in some demographic groups than others.

Federated model, real banks, gender (notebook 07):

| Bank | Recall Men | Recall Women | Gap (Equal Opportunity Difference) | Predicted >50K Men | Predicted >50K Women |
|------|----------:|-------------:|------:|------:|------:|
| Bank A | 75.5 % | 59.0 % | 16.5 pp | 44.0 % | 16.8 % |
| Bank B | 52.8 % | 40.6 % | 12.2 pp | 22.1 % | 6.7 % |
| Bank C | 48.6 % | 39.3 % | 9.3 pp | 15.8 % | 4.6 % |

(pp = percentage points)

Race shows a similar pattern, e.g. Bank A: Recall White 72.7 % vs. Black 60.2 %.

```text
Recall(Men) > Recall(Women)
```

The fairness gap was measured on the federated model. Because local, centralized and federated models perform almost identically, a similar gap is expected for all of them; it originates from the data, not from FL.

---

## Recommended Follow-Up

- Retrain without gender
- Retrain without race
- Examine proxy variables (e.g. relationship "Wife"/"Husband" carries gender information)
- Introduce fairness monitoring during deployment

---

# 8. Explainability

## Explainability Method

The model provides feature-level explanations through logistic regression coefficients.

---

## Most Influential Features

Largest coefficients of the federated model (notebook 07):

| Feature | Weight | Effect on P(>50K) |
|---------|-------:|-------------------|
| capital-gain | +2.87 | increases |
| marital-status = Married-civ-spouse | +1.43 | increases |
| marital-status = Married-AF-spouse | +0.85 | increases |
| occupation = Priv-house-serv | −0.85 | decreases |
| relationship = Own-child | −0.82 | decreases |
| relationship = Wife | +0.81 | increases |
| marital-status = Never-married | −0.81 | decreases |
| occupation = Exec-managerial | +0.75 | increases |

Several native-country values also have large weights (e.g. France +0.83, Columbia −0.77); these are based on very small groups and should be interpreted with caution.

---

## Interpretation

Positive coefficients increase the probability of:

```text
income > 50K
```

Negative coefficients decrease the probability.

---

# 9. Privacy Analysis

## Privacy Benefits

Federated Learning prevents direct sharing of customer records between participating banks.

Raw customer records remain local.

---

## Implemented

### Local Training

✅ Implemented

### Parameter Aggregation

✅ Implemented

### Data Locality

✅ Implemented

---

## Not Implemented

### Secure Aggregation

❌ Not implemented

### Differential Privacy

❌ Not implemented

### Homomorphic Encryption

❌ Not implemented

### Byzantine-Robust Aggregation

❌ Not implemented

---

# 10. Security Assessment

## Remaining Risks

### Gradient Leakage

Model updates can potentially reveal information about training data.

### Membership Inference

Attackers may infer whether a specific record participated in training.

### Model Poisoning

Malicious participants may manipulate updates.

---

## Recommended Mitigations

- Secure Aggregation
- Differential Privacy
- Client Authentication
- Update Validation
- Federated Monitoring

---

# 11. Limitations

## Technical

- Secure Aggregation not implemented
- Differential Privacy not implemented
- Simulation performed on a single machine
- Shared preprocessing pipeline (the encoder is fitted on the combined training data; in a real deployment the banks must agree on categories and scaling beforehand)
- Only a linear model is federated; Gradient Boosting was trained centrally (ROC-AUC 0.915) and locally per bank (0.909–0.920) and is more accurate than the federated model
- The small-bank benefit was not separated from simple model sharing: a model handed over by Bank A performs the same

---

## Data

- Synthetic banking scenario (GAN-generated)
- Only three participating banks
- Adult dataset may not represent real banking populations
- Many exact duplicates in the raw data (≈ 26 %), typical for GAN-generated data

---

## Fairness

Observed demographic disparities (up to 16.5 percentage points recall gap between men and women) require further investigation before deployment.

---

# 12. Deployment Recommendations

## Recommended Architecture

```text
Bank A
   \
    \
   Aggregation Server
    /
   /
Bank B

      ↑ ↓

   Global Model

      ↑ ↓

Bank C
```

---

## Recommended Pilot

### Phase 1

Proof of Concept (completed)

### Phase 2

Three-bank pilot deployment

### Phase 3

Secure Aggregation

### Phase 4

Differential Privacy

### Phase 5

Production rollout

---

# 13. Monitoring Plan

The following metrics should be monitored continuously:

## Performance

- Accuracy
- Recall
- F1
- ROC-AUC

---

## Fairness

- Group recall
- Equal opportunity difference

---

## Security

- Client participation rate
- Unusual model updates
- Aggregation anomalies

---

# 14. Final Recommendation

The Federated Learning solution successfully demonstrated that collaborative model training across institutions is possible without sharing raw customer records.

The model achieved performance practically identical to centralized training (ROC-AUC 0.891 vs. 0.893). It is not the most accurate option: gradient boosting trained by each bank alone reaches about 0.02 higher ROC-AUC. The case for the federated model rests on explainability, joint ownership and smaller institutions: a bank with only 500 customers improves from ROC-AUC 0.877 to 0.899 by joining the federation (0.900 with a model handed over by Bank A).

For production deployment, Secure Aggregation, Differential Privacy, and fairness monitoring should be added before operational use.

---

## Version History

| Version | Date | Description |
|-----------|------------|-------------|
| 1.0 | 13.12.2026 | Initial project release (results from notebooks 01–08) |
| 1.1 | 14.12.2026 | Added local gradient boosting and model hand-over as comparisons (notebook 07) |
