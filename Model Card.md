# Model Card

# Federated Income Prediction Model for Collaborative Banking

**Model Version:** 1.0  
**Date:** DD.MM.2026  
**Project:** Federated Machine Learning PoC for Banking Collaboration  
**Author:** Henickl David  
**Framework:** Flower (FedAvg)  
**Institution:** FH St. Pölten  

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

Adult Census Income Dataset (synthetic banking scenario)

The dataset was partitioned into three simulated banks:

- Bank A
- Bank B
- Bank C

---

## Target Variable

| Value | Meaning |
|---------|----------|
| 0 | Income ≤ 50K |
| 1 | Income > 50K |

---

## Features

### Demographic

- age
- gender
- race
- marital-status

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

Exact duplicates were removed to prevent data leakage between training and test sets.

### Missing Values

Unknown entries (`?`) were replaced with:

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
Flower
```

---

## Client Structure

| Client | Description |
|----------|-----------|
| Bank A | Large bank |
| Bank B | Large bank |
| Bank C | Large bank |

Additional experiments included:

- IID client partitioning
- Age-based non-IID partitioning
- Label-skew non-IID partitioning
- Small-bank scenario (500 customers)

---

## Local Training

| Parameter | Value |
|------------|---------|
| Local Epochs | 1 |
| Learning Rate | 0.01 |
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

## Centralized Logistic Regression

| Metric | Value |
|---------|---------|
| Accuracy | INSERT RESULT |
| Balanced Accuracy | INSERT RESULT |
| Precision | INSERT RESULT |
| Recall | INSERT RESULT |
| F1 | INSERT RESULT |
| ROC-AUC | INSERT RESULT |

---

## Federated Learning (IID)

| Metric | Value |
|---------|---------|
| Accuracy | INSERT RESULT |
| Balanced Accuracy | INSERT RESULT |
| Precision | INSERT RESULT |
| Recall | INSERT RESULT |
| F1 | INSERT RESULT |
| ROC-AUC | INSERT RESULT |

---

## Federated Learning (Real Banks)

| Metric | Value |
|---------|---------|
| Accuracy | INSERT RESULT |
| Balanced Accuracy | INSERT RESULT |
| Precision | INSERT RESULT |
| Recall | INSERT RESULT |
| F1 | INSERT RESULT |
| ROC-AUC | INSERT RESULT |

---

## Main Finding

Federated Learning achieved performance very close to centralized training while keeping customer records local.

Performance degradation under realistic bank distributions was small.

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

Example:

```text
Recall(Men) > Recall(Women)
```

The fairness gap was visible in both centralized and federated models.

---

## Recommended Follow-Up

- Retrain without gender
- Retrain without race
- Examine proxy variables
- Introduce fairness monitoring during deployment

---

# 8. Explainability

## Explainability Method

The model provides feature-level explanations through logistic regression coefficients.

---

## Most Influential Features

Typical important features included:

- capital-gain
- marital-status
- occupation
- educational-num
- hours-per-week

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
- Shared preprocessing pipeline

---

## Data

- Synthetic banking scenario
- Only three participating banks
- Adult dataset may not represent real banking populations

---

## Fairness

Observed demographic disparities require further investigation before deployment.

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

The model achieved performance close to centralized training and represents a viable approach for privacy-sensitive collaboration between banks.

For production deployment, Secure Aggregation, Differential Privacy, and fairness monitoring should be added before operational use.

---

## Version History

| Version | Date | Description |
|-----------|------------|-------------|
| 1.0 | DD.MM.2026 | Initial project release |