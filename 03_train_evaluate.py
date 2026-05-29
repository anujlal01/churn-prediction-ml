import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, RandomizedSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, classification_report
)
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

# ══════════════════════════════════════════════════════════════════════
# FILE 03 — MODEL TRAINING AND EVALUATION
#
# Three models trained sequentially.
# Each model uses n_jobs=-1 internally (all CPU cores).
#
# Models:
#   1. Logistic Regression  → baseline, interpretable
#   2. Random Forest        → ensemble, handles non-linearity
#   3. XGBoost              → boosting, best accuracy on tabular data
#
# Each model goes through:
#   a) Cross validation    → estimate performance honestly
#   b) Hyperparameter tuning → RandomizedSearchCV
#   c) Final training      → on full training set with best params
#   d) Evaluation          → on held-out test set
#
# Primary metric: AUC-ROC (imbalanced classes)
# Also report: Precision, Recall, F1, Log Loss, Confusion Matrix
#
# All models use class_weight='balanced' or equivalent
# to handle the 73.5/26.5 class imbalance.
# ══════════════════════════════════════════════════════════════════════

OUTPUT_DIR = '/mnt/user-data/outputs/'

print("=" * 65)
print("  TELCO CUSTOMER CHURN — MODEL TRAINING AND EVALUATION")
print("=" * 65)


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD PROCESSED DATA
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 1: Load processed data ──")

# Scaled data → for Logistic Regression
X_train_scaled = pd.read_csv(f'{OUTPUT_DIR}X_train_scaled.csv')
X_test_scaled  = pd.read_csv(f'{OUTPUT_DIR}X_test_scaled.csv')

# Unscaled data → for Random Forest and XGBoost
X_train_raw = pd.read_csv(f'{OUTPUT_DIR}X_train_raw.csv')
X_test_raw  = pd.read_csv(f'{OUTPUT_DIR}X_test_raw.csv')

y_train = pd.read_csv(f'{OUTPUT_DIR}y_train.csv').squeeze()
y_test  = pd.read_csv(f'{OUTPUT_DIR}y_test.csv').squeeze()

print(f"  X_train: {X_train_raw.shape}")
print(f"  X_test : {X_test_raw.shape}")
print(f"  Train churn rate: {y_train.mean()*100:.1f}%")
print(f"  Test  churn rate: {y_test.mean()*100:.1f}%")

# Cross validation strategy
# StratifiedKFold preserves class ratio in each fold
# Critical for imbalanced datasets
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store all model results for final comparison
all_results = {}


# ──────────────────────────────────────────────────────────────────────
# SHARED EVALUATION FUNCTION
#
# Used by all three models — consistent metrics across models.
# ──────────────────────────────────────────────────────────────────────

def evaluate_model(name, model, X_test, y_test, threshold=0.5):
    """
    Evaluate a trained model on test data.
    Returns dict of all metrics.
    """
    # Get probabilities and predictions
    proba = model.predict_proba(X_test)[:, 1]  # P(churn=1)
    preds = (proba >= threshold).astype(int)

    # Compute all metrics
    metrics = {
        'accuracy'  : accuracy_score(y_test, preds),
        'precision' : precision_score(y_test, preds, zero_division=0),
        'recall'    : recall_score(y_test, preds, zero_division=0),
        'f1'        : f1_score(y_test, preds, zero_division=0),
        'auc_roc'   : roc_auc_score(y_test, proba),
        'log_loss'  : log_loss(y_test, proba),
    }

    print(f"\n  Test set results (threshold={threshold}):")
    print(f"  {'Metric':<15} {'Value':>10}")
    print(f"  {'-'*28}")
    for metric, val in metrics.items():
        primary = " ← PRIMARY" if metric == 'auc_roc' else ""
        print(f"  {metric:<15} {val:>10.4f}{primary}")

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    print(f"\n  Confusion Matrix:")
    print(f"                Pred Stay  Pred Churn")
    print(f"  Actual Stay   {cm[0,0]:>9}  {cm[0,1]:>10}")
    print(f"  Actual Churn  {cm[1,0]:>9}  {cm[1,1]:>10}")
    print(f"\n  True Positives  (caught churners)  : {cm[1,1]}")
    print(f"  False Negatives (missed churners)  : {cm[1,0]}")
    print(f"  False Positives (false alarms)     : {cm[0,1]}")
    print(f"  True Negatives  (correct stays)    : {cm[0,0]}")

    return metrics


def print_cv_results(cv_results, model_name):
    """Print cross-validation results cleanly."""
    metrics = {
        'test_roc_auc'   : 'AUC-ROC',
        'test_f1'        : 'F1',
        'test_precision' : 'Precision',
        'test_recall'    : 'Recall',
    }
    print(f"\n  5-Fold CV results:")
    print(f"  {'Metric':<15} {'Mean':>10} {'Std':>10}")
    print(f"  {'-'*38}")
    for key, label in metrics.items():
        if key in cv_results:
            mean = cv_results[key].mean()
            std  = cv_results[key].std()
            print(f"  {label:<15} {mean:>10.4f} {std:>10.4f}")


# ══════════════════════════════════════════════════════════════════════
# MODEL 1 — LOGISTIC REGRESSION
#
# Why: interpretable baseline. Coefficients show feature importance.
# Uses: scaled features (sensitive to scale)
# Handles imbalance: class_weight='balanced'
# n_jobs=-1: parallel CV folds across all CPU cores
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL 1 — LOGISTIC REGRESSION")
print("=" * 65)

print("""
  Why Logistic Regression:
    → Interpretable — coefficients show which features drive churn
    → Fast to train — good baseline
    → Works well when relationships are roughly linear
    → Needs scaled features (StandardScaler applied in 02)

  Hyperparameters to tune:
    C         : inverse regularization strength
                large C  = less regularization = more complex
                small C  = more regularization = simpler
    penalty   : l1 (lasso, feature selection) or
                l2 (ridge, all features shrunk)
    solver    : optimization algorithm
""")


# ── STEP 1a: Baseline cross validation ───────────────────────────────

print("── LR Step 1: Baseline cross validation ──")

lr_baseline = LogisticRegression(
    class_weight='balanced',   # handle 73.5/26.5 imbalance
    max_iter=1000,             # enough iterations to converge
    n_jobs=-1,                 # use all CPU cores for CV
    random_state=42
)

lr_cv = cross_validate(
    lr_baseline,
    X_train_scaled, y_train,
    cv=cv,
    scoring=['roc_auc', 'f1', 'precision', 'recall'],
    n_jobs=-1    # each fold runs on separate core
)

print_cv_results(lr_cv, 'Logistic Regression')


# ── STEP 1b: Hyperparameter tuning ───────────────────────────────────

print("\n── LR Step 2: Hyperparameter tuning ──")

lr_param_dist = {
    'C'       : uniform(0.001, 10),      # regularization strength
    'penalty' : ['l1', 'l2'],            # regularization type
    'solver'  : ['liblinear', 'saga'],   # support both l1 and l2
}

lr_search = RandomizedSearchCV(
    LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    ),
    param_distributions=lr_param_dist,
    n_iter=20,              # try 20 random combinations
    cv=cv,
    scoring='roc_auc',      # optimize for AUC
    n_jobs=-1,              # parallel across folds and params
    random_state=42,
    verbose=0
)

lr_search.fit(X_train_scaled, y_train)

print(f"  Best params:")
for k, v in lr_search.best_params_.items():
    print(f"    {k:<12}: {v}")
print(f"  Best CV AUC: {lr_search.best_score_:.4f}")


# ── STEP 1c: Final model ─────────────────────────────────────────────

print("\n── LR Step 3: Final model evaluation ──")

lr_best = lr_search.best_estimator_
lr_metrics = evaluate_model(
    'Logistic Regression',
    lr_best,
    X_test_scaled, y_test
)
all_results['Logistic Regression'] = lr_metrics

# Show top feature coefficients
print("\n  Top 10 features by absolute coefficient:")
feature_names = X_train_scaled.columns.tolist()
coeffs        = lr_best.coef_[0]
coeff_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coeffs,
    'abs_coeff': np.abs(coeffs)
}).sort_values('abs_coeff', ascending=False).head(10)

print(f"\n  {'Feature':<35} {'Coeff':>10}  Direction")
print(f"  {'-'*60}")
for _, row in coeff_df.iterrows():
    direction = "↑ increases churn" if row['coefficient'] > 0 \
                else "↓ decreases churn"
    print(f"  {row['feature']:<35} {row['coefficient']:>10.4f}  "
          f"{direction}")

# Save model
with open(f'{OUTPUT_DIR}model_lr.pkl', 'wb') as f:
    pickle.dump(lr_best, f)
print(f"\n  Model saved: model_lr.pkl")


# ══════════════════════════════════════════════════════════════════════
# MODEL 2 — RANDOM FOREST
#
# Why: handles non-linearity, built-in feature importance,
#      robust to outliers, no scaling needed
# Uses: unscaled features
# Handles imbalance: class_weight='balanced'
# n_jobs=-1: parallel tree building + parallel CV
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL 2 — RANDOM FOREST")
print("=" * 65)

print("""
  Why Random Forest:
    → Handles non-linear relationships automatically
    → No feature scaling needed (trees use thresholds)
    → Built-in feature importance from Gini reduction
    → Robust to outliers and irrelevant features
    → Harder to overfit than single decision tree

  Hyperparameters to tune:
    n_estimators      : number of trees
    max_depth         : depth of each tree
    max_features      : features at each split (sqrt = default)
    min_samples_split : min examples to split a node
    min_samples_leaf  : min examples in a leaf
""")


# ── STEP 2a: Baseline cross validation ───────────────────────────────

print("── RF Step 1: Baseline cross validation ──")

rf_baseline = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',   # handle imbalance
    n_jobs=-1,                 # parallel tree building
    random_state=42
)

rf_cv = cross_validate(
    rf_baseline,
    X_train_raw, y_train,
    cv=cv,
    scoring=['roc_auc', 'f1', 'precision', 'recall'],
    n_jobs=-1    # parallel CV folds
)

print_cv_results(rf_cv, 'Random Forest')


# ── STEP 2b: Hyperparameter tuning ───────────────────────────────────

print("\n── RF Step 2: Hyperparameter tuning ──")

rf_param_dist = {
    'n_estimators'     : randint(100, 500),
    'max_depth'        : [None, 5, 10, 15, 20],
    'max_features'     : ['sqrt', 'log2', 0.3],
    'min_samples_split': randint(2, 20),
    'min_samples_leaf' : randint(1, 10),
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    ),
    param_distributions=rf_param_dist,
    n_iter=20,
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=0
)

rf_search.fit(X_train_raw, y_train)

print(f"  Best params:")
for k, v in rf_search.best_params_.items():
    print(f"    {k:<22}: {v}")
print(f"  Best CV AUC: {rf_search.best_score_:.4f}")


# ── STEP 2c: Final model ─────────────────────────────────────────────

print("\n── RF Step 3: Final model evaluation ──")

rf_best    = rf_search.best_estimator_
rf_metrics = evaluate_model(
    'Random Forest',
    rf_best,
    X_test_raw, y_test
)
all_results['Random Forest'] = rf_metrics

# Feature importance
print("\n  Top 10 features by importance (Gini reduction):")
importances = rf_best.feature_importances_
feat_imp_df = pd.DataFrame({
    'feature'   : X_train_raw.columns,
    'importance': importances
}).sort_values('importance', ascending=False).head(10)

print(f"\n  {'Rank':<6} {'Feature':<35} {'Importance':>12}  Bar")
print(f"  {'-'*65}")
for rank, (_, row) in enumerate(feat_imp_df.iterrows(), 1):
    bar = "█" * int(row['importance'] * 100)
    print(f"  {rank:<6} {row['feature']:<35} "
          f"{row['importance']:>12.4f}  {bar}")

with open(f'{OUTPUT_DIR}model_rf.pkl', 'wb') as f:
    pickle.dump(rf_best, f)
print(f"\n  Model saved: model_rf.pkl")


# ══════════════════════════════════════════════════════════════════════
# MODEL 3 — XGBOOST
#
# Why: best accuracy on tabular data, handles imbalance via
#      scale_pos_weight, handles missing values, fast with early stop
# Uses: unscaled features
# Handles imbalance: scale_pos_weight = n_negative / n_positive
# n_jobs=-1: parallel boosting rounds
# Early stopping: automatically finds best n_estimators
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL 3 — XGBOOST")
print("=" * 65)

print("""
  Why XGBoost:
    → Best accuracy on tabular/structured data
    → Sequential boosting: each tree fixes previous errors
    → Built-in L1/L2 regularization (gamma, lambda)
    → Handles missing values automatically
    → scale_pos_weight handles class imbalance directly
    → Early stopping finds optimal n_estimators automatically

  Handles imbalance:
    scale_pos_weight = n_negative / n_positive
    Tells XGBoost to penalize minority class errors more.

  Hyperparameters to tune:
    learning_rate     : η — shrinkage per tree
    max_depth         : depth per tree (shallow: 3-6)
    min_child_weight  : min sum of hessians in leaf
    gamma             : minimum gain to split
    reg_lambda        : L2 regularization
    subsample         : fraction of rows per tree
    colsample_bytree  : fraction of features per tree
""")

# Calculate scale_pos_weight for imbalance
n_negative = (y_train == 0).sum()
n_positive = (y_train == 1).sum()
scale_pos_weight = n_negative / n_positive

print(f"  scale_pos_weight = {n_negative}/{n_positive} = "
      f"{scale_pos_weight:.2f}")
print(f"  (minority class errors penalized {scale_pos_weight:.1f}× more)")


# ── STEP 3a: Baseline with early stopping ────────────────────────────

print("\n── XGB Step 1: Baseline with early stopping ──")

# Split train into train + val for early stopping
from sklearn.model_selection import train_test_split as tts
X_tr, X_val, y_tr, y_val = tts(
    X_train_raw, y_train,
    test_size=0.15,
    random_state=42,
    stratify=y_train
)

xgb_baseline = XGBClassifier(
    n_estimators=1000,           # high — early stopping handles it
    learning_rate=0.1,
    max_depth=3,
    scale_pos_weight=scale_pos_weight,
    eval_metric='auc',
    early_stopping_rounds=20,    # stop if no improvement for 20 rounds
    n_jobs=-1,
    random_state=42,
    verbosity=0
)

xgb_baseline.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print(f"  Early stopping fired at round: "
      f"{xgb_baseline.best_iteration + 1}")
print(f"  Best val AUC: {xgb_baseline.best_score:.4f}")

xgb_cv = cross_validate(
    XGBClassifier(
        n_estimators=xgb_baseline.best_iteration + 1,
        learning_rate=0.1,
        max_depth=3,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=42,
        verbosity=0
    ),
    X_train_raw, y_train,
    cv=cv,
    scoring=['roc_auc', 'f1', 'precision', 'recall'],
    n_jobs=-1
)
print_cv_results(xgb_cv, 'XGBoost')


# ── STEP 3b: Hyperparameter tuning ───────────────────────────────────

print("\n── XGB Step 2: Hyperparameter tuning ──")

xgb_param_dist = {
    'learning_rate'    : uniform(0.01, 0.29),
    'max_depth'        : randint(2, 7),
    'min_child_weight' : randint(1, 10),
    'gamma'            : uniform(0, 0.5),
    'reg_lambda'       : uniform(0.5, 4.5),
    'subsample'        : uniform(0.6, 0.4),
    'colsample_bytree' : uniform(0.6, 0.4),
}

xgb_search = RandomizedSearchCV(
    XGBClassifier(
        n_estimators=xgb_baseline.best_iteration + 1,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=42,
        verbosity=0
    ),
    param_distributions=xgb_param_dist,
    n_iter=20,
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=0
)

xgb_search.fit(X_train_raw, y_train)

print(f"  Best params:")
for k, v in xgb_search.best_params_.items():
    if isinstance(v, float):
        print(f"    {k:<22}: {v:.4f}")
    else:
        print(f"    {k:<22}: {v}")
print(f"  Best CV AUC: {xgb_search.best_score_:.4f}")


# ── STEP 3c: Final model ─────────────────────────────────────────────

print("\n── XGB Step 3: Final model evaluation ──")

xgb_best    = xgb_search.best_estimator_
xgb_metrics = evaluate_model(
    'XGBoost',
    xgb_best,
    X_test_raw, y_test
)
all_results['XGBoost'] = xgb_metrics

# Feature importance
print("\n  Top 10 features by importance (gain):")
xgb_importances = xgb_best.feature_importances_
xgb_imp_df = pd.DataFrame({
    'feature'   : X_train_raw.columns,
    'importance': xgb_importances
}).sort_values('importance', ascending=False).head(10)

print(f"\n  {'Rank':<6} {'Feature':<35} {'Importance':>12}  Bar")
print(f"  {'-'*65}")
for rank, (_, row) in enumerate(xgb_imp_df.iterrows(), 1):
    bar = "█" * int(row['importance'] * 100)
    print(f"  {rank:<6} {row['feature']:<35} "
          f"{row['importance']:>12.4f}  {bar}")

with open(f'{OUTPUT_DIR}model_xgb.pkl', 'wb') as f:
    pickle.dump(xgb_best, f)
print(f"\n  Model saved: model_xgb.pkl")


# ══════════════════════════════════════════════════════════════════════
# FINAL COMPARISON — ALL THREE MODELS
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  FINAL MODEL COMPARISON")
print("=" * 65)

metrics_order = ['auc_roc', 'f1', 'precision', 'recall',
                 'accuracy', 'log_loss']
metric_labels = ['AUC-ROC', 'F1', 'Precision', 'Recall',
                 'Accuracy', 'Log Loss']

print(f"\n  {'Metric':<15}", end="")
for model_name in all_results:
    print(f"  {model_name:<22}", end="")
print()
print(f"  {'-'*75}")

for metric, label in zip(metrics_order, metric_labels):
    print(f"  {label:<15}", end="")
    values = [all_results[m][metric] for m in all_results]
    best_val = max(values) if metric != 'log_loss' \
               else min(values)
    for model_name in all_results:
        val    = all_results[model_name][metric]
        marker = " ←" if val == best_val else "  "
        print(f"  {val:.4f}{marker:<18}", end="")
    print()

print(f"\n  ← marks best value per metric")
print(f"  Primary metric is AUC-ROC (handles imbalance correctly)")

# Determine overall winner
best_model = max(all_results, key=lambda m: all_results[m]['auc_roc'])
print(f"\n  Best model by AUC-ROC: {best_model}")
print(f"  AUC-ROC: {all_results[best_model]['auc_roc']:.4f}")

# Save results
results_df = pd.DataFrame(all_results).T
results_df.to_csv(f'{OUTPUT_DIR}model_comparison.csv')
print(f"\n  Results saved: model_comparison.csv")
print(f"\n  Run 04_business_interpretation.py for business insights.")
