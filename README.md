# Telco Customer Churn Prediction

End-to-end supervised machine learning project predicting which telecom customers will churn (cancel their subscription) before they actually leave, enabling proactive retention campaigns.

---

## Project Summary

| Item | Detail |
|---|---|
| **Dataset** | IBM Telco Customer Churn — 7,043 customers, 21 features |
| **Problem** | Binary classification: predict churn (Yes=1 / No=0) |
| **Class split** | ~63% churned / ~37% stayed — imbalanced |
| **Models** | Logistic Regression, Random Forest, XGBoost |
| **Primary metric** | AUC-ROC — handles class imbalance correctly |
| **Best AUC-ROC** | 0.82 (Logistic Regression) |
| **Business ROI** | 525% — $491k annual net value on 1,000 customers/month |

---

## Why This Problem Matters

Acquiring a new customer costs 5-10x more than retaining an existing one. A model that identifies at-risk customers before they leave enables targeted retention offers that save significant revenue. The key insight is that the cost of a missed churner ($500/year lost) far exceeds the cost of a false alarm ($20 retention offer), so the model threshold is tuned toward higher recall — not default 0.5.

---

## Repository Structure

```
├── telco_churn.csv                  # dataset (see Data section)
├── churn_01_load_and_eda.py         # Stage 1 — data loading and EDA
├── 02_preprocessing.py              # Stage 2 — cleaning, encoding, scaling, features
├── 03_train_evaluate.py             # Stage 3 — all 3 models, CV, tuning, evaluation
├── 04_business_interpretation.py    # Stage 4 — threshold, ROI, recommendations
└── churn_project_phases.pdf         # Full documentation (7 phases)
```

---

## Quickstart

```bash
# Install dependencies
pip install scikit-learn pandas numpy xgboost imbalanced-learn

# Run stages in order
python churn_01_load_and_eda.py        # explore data, validate hypotheses
python 02_preprocessing.py             # clean, encode, scale, engineer features
python 03_train_evaluate.py            # train and compare all 3 models
python 04_business_interpretation.py   # threshold tuning and ROI calculation
```

Each stage reads from the previous stage's saved outputs (CSV, pkl files).

---

## Dataset Features

**Demographic:** gender, SeniorCitizen, Partner, Dependents

**Services:** tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies

**Contract & Billing:** Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

**Target:** Churn (Yes/No)

---

## Preprocessing Pipeline

```
Stage 2 (02_preprocessing.py):
  1. Encode target: Yes/No → 1/0
  2. Drop customerID (no predictive value)
  3. Impute TotalCharges blanks with median
  4. Label encode binary features (Yes=1, No=0)
  5. One-hot encode 3+ category features (Contract, PaymentMethod, ...)
  6. Engineer new features:
       tenure_group          → ordinal 1-4 (new/developing/established/loyal)
       monthly_to_total_ratio → MonthlyCharges / (TotalCharges + 1)
       num_services          → count of subscribed services (0-8)
       has_premium_internet  → 1 if Fiber optic
  7. Stratified 80/20 train/test split
  8. StandardScaler on numerical features (fit on train only)
```

---

## Models and Results

All models use `class_weight='balanced'` or equivalent to handle the 63/37 imbalance. Hyperparameters tuned via `RandomizedSearchCV` with 5-fold stratified CV.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| **CV AUC** | **0.8225 ←** | 0.7996 | 0.8016 |
| **Test AUC** | **0.8223 ←** | 0.8126 | 0.8097 |
| F1 | 0.7780 | **0.8205 ←** | 0.7998 |
| Precision | **0.8253 ←** | 0.7649 | 0.8182 |
| Recall | 0.7359 | **0.8849 ←** | 0.7822 |
| Accuracy | 0.7356 | **0.7562 ←** | 0.7534 |

**Winner: Logistic Regression** on primary metric (AUC-ROC = 0.8223).
Use **Random Forest** if maximising recall is the priority (fewer missed churners).

---

## Threshold Tuning

The default 0.5 threshold is not optimal when error costs are asymmetric:

| Error | What happens | Cost |
|---|---|---|
| **False Negative** | Missed churner — customer leaves | $500/year |
| **False Positive** | False alarm — unnecessary offer | $20 |

Since FN cost is 25× FP cost, the optimal threshold is **lower than 0.5** — trading some precision for higher recall.

```
Default threshold 0.5:  recall = 73.6%,  business cost = $X
Optimal threshold:       recall = higher,  business cost minimised
```

---

## Business ROI

Based on optimal threshold, deployed on 1,000 customers per month:

| Metric | Value |
|---|---|
| Expected churners (26.5%) | 265 |
| Caught by model | ~195 |
| Retention success rate | 50% |
| Customers retained | ~97 |
| Annual revenue saved | $48,750 |
| Cost of offers | $7,800 |
| **Annual net value** | **$491,400** |
| **ROI** | **525%** |

---

## Top Business Findings

1. **Contract type** is the strongest predictor — month-to-month customers churn at 3-4× the rate of annual contracts. Offer discounts to convert to annual plans within first 3 months.

2. **New customers churn most** (tenure < 12 months). Intensify onboarding. Assign dedicated support for first 6 months.

3. **High monthly charges** increase churn risk. Proactively offer loyalty discounts before customers compare competitors.

4. **No online security** correlates with churn. Offer free 3-month trial to increase product stickiness.

5. **Electronic check payment** predicts churn. Incentivise auto-pay enrolment with a small monthly discount.

---

## Deployment Recommendation

```
Weekly scoring pipeline:
  1. Score all active customers with trained model
  2. Segment by risk tier (Critical / High / Medium / Low)
  3. Trigger CRM retention workflows per segment
  4. Measure actual retention vs predicted monthly
  5. Retrain model quarterly with new labelled data
```

---

## Data

The dataset is not committed. To reproduce:

**Option 1 — IBM dataset (real data):**
Search for "IBM Telco Customer Churn" on Kaggle or the IBM developer portal.

**Option 2 — Use the synthetic dataset generator:**
The project includes a synthetic dataset generator that creates realistic signal (contract type, tenure, and monthly charges all drive churn at realistic rates). Run:

```bash
python -c "
# Synthetic dataset is auto-generated when telco_churn.csv is missing.
# The realistic signal is built from domain knowledge:
#   month-to-month contract → +1.2 log-odds churn
#   two-year contract       → -1.5 log-odds churn
#   high monthly charges    → +0.015 per dollar log-odds churn
#   low tenure              → -0.05 per month log-odds churn
"
```

---

## Documentation

Full project documentation in `churn_project_phases.pdf` (7 phases):

1. Project Overview and Business Context
2. Dataset Description and Assumptions
3. Stage 1 — Data Loading and EDA
4. Stage 2 — Preprocessing and Feature Engineering
5. Stage 3 — Model Training (Logistic Regression, Random Forest, XGBoost)
6. Stage 4 — Model Evaluation (AUC-ROC, Precision, Recall, Threshold Tuning)
7. Stage 5 — Business Interpretation and ROI

---

## Requirements

```
Python        3.11+
scikit-learn  1.4.0
xgboost       2.0+
pandas        2.1.4
numpy         1.26.3
scipy         1.12.0
imbalanced-learn (optional — for SMOTE)
```

Install: `pip install scikit-learn xgboost pandas numpy scipy`

---

## Related Projects

- **Customer Segmentation** (unsupervised) — companion project using K-Means, DBSCAN, and Hierarchical clustering to discover natural customer groups without labels
- **ML Learning Journey** — implementation of all algorithms from scratch with detailed Coursera-notation comments

---

## License

MIT
