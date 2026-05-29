import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
import pickle
import os

# ══════════════════════════════════════════════════════════════════════
# FILE 02 — PREPROCESSING AND FEATURE ENGINEERING
#
# Goal: transform raw data into clean ML-ready features.
#
# Steps:
#   1. Load raw data
#   2. Handle target variable (Yes/No → 1/0)
#   3. Drop irrelevant features (customerID)
#   4. Handle missing values (TotalCharges → median impute)
#   5. Feature engineering (new features from existing ones)
#   6. Encode categorical features
#      Binary    → label encode (Yes=1, No=0)
#      3+ values → one-hot encode
#      Ordinal   → ordinal encode (tenure_group)
#   7. Train/test split (stratified)
#   8. Scale numerical features (for logistic regression)
#   9. Save processed datasets for model training
#
# Outputs saved:
#   X_train_raw.csv  → unscaled, for RF and XGBoost
#   X_test_raw.csv   → unscaled, for RF and XGBoost
#   X_train_scaled.csv → scaled, for logistic regression
#   X_test_scaled.csv  → scaled, for logistic regression
#   y_train.csv
#   y_test.csv
#   scaler.pkl       → fitted scaler (needed for new predictions)
#   feature_names.txt → column names
# ══════════════════════════════════════════════════════════════════════

OUTPUT_DIR = '/mnt/user-data/outputs/'

print("=" * 65)
print("  TELCO CUSTOMER CHURN — PREPROCESSING")
print("=" * 65)


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD RAW DATA
# ──────────────────────────────────────────────────────────────────────

df = pd.read_csv(os.path.join(OUTPUT_DIR, 'telco_churn.csv'))

print(f"\n── STEP 1: Loaded raw data ──")
print(f"  Shape: {df.shape}")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — HANDLE TARGET VARIABLE
#
# Convert Churn from 'Yes'/'No' string to 1/0 integer.
# y = 1 means customer churned (the positive class we care about)
# y = 0 means customer stayed
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 2: Encode target variable ──")

df['Churn'] = (df['Churn'] == 'Yes').astype(int)

print(f"  Churn=1 (churned) : {df['Churn'].sum():,}  "
      f"({df['Churn'].mean()*100:.1f}%)")
print(f"  Churn=0 (stayed)  : {(1-df['Churn']).sum():,}  "
      f"({(1-df['Churn']).mean()*100:.1f}%)")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — DROP IRRELEVANT FEATURES
#
# customerID: just a unique identifier, carries zero predictive signal.
# Including it would cause memorization not learning.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 3: Drop irrelevant features ──")

df.drop(columns=['customerID'], inplace=True)
print(f"  Dropped: customerID")
print(f"  Shape after drop: {df.shape}")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — HANDLE MISSING VALUES
#
# TotalCharges: stored as object in original, has blank strings
# which become NaN after converting to numeric.
#
# Strategy: impute with MEDIAN (not mean)
# Why median? More robust to outliers.
# TotalCharges has right skew (some very high values).
# Median is not pulled by those extremes.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 4: Handle missing values ──")

# Convert to numeric — blanks become NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

n_missing = df['TotalCharges'].isnull().sum()
median_val = df['TotalCharges'].median()

print(f"  TotalCharges missing: {n_missing}")
print(f"  Imputing with median: {median_val:.2f}")

df['TotalCharges'].fillna(median_val, inplace=True)

print(f"  Missing after imputation: {df['TotalCharges'].isnull().sum()}")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — FEATURE ENGINEERING
#
# Creating new features that may capture signal not in raw features.
#
# Feature 1: tenure_group (ordinal)
#   Groups tenure into 4 meaningful business categories.
#   New customers behave differently from loyal ones.
#   Ordinal because there IS a natural order.
#
# Feature 2: monthly_to_total_ratio
#   MonthlyCharges / (TotalCharges + 1)
#   High ratio = customer is new (paid little total vs monthly)
#   Low ratio  = customer is old (paid much total vs monthly)
#   +1 in denominator avoids division by zero for new customers
#
# Feature 3: num_services
#   Count how many add-on services the customer has.
#   More services = more integrated = less likely to churn.
#   Captures "stickiness" of the customer.
#
# Feature 4: has_premium_internet
#   1 if Fiber optic (expensive, competitive), 0 otherwise.
#   Fiber optic customers showed higher churn in EDA.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 5: Feature engineering ──")

# Feature 1 — tenure_group (ordinal)
# 0-12   → new         → 1
# 13-24  → developing  → 2
# 25-48  → established → 3
# 49+    → loyal       → 4
df['tenure_group'] = pd.cut(
    df['tenure'],
    bins=[0, 12, 24, 48, 72],
    labels=[1, 2, 3, 4]
).astype(int)

print(f"  Created tenure_group:")
print(f"    1=new(0-12m)  2=developing(13-24m)  "
      f"3=established(25-48m)  4=loyal(49+m)")

# Feature 2 — monthly_to_total_ratio
# Safe division: +1 prevents ZeroDivisionError for new customers
df['monthly_to_total_ratio'] = (
    df['MonthlyCharges'] / (df['TotalCharges'] + 1)
)

print(f"\n  Created monthly_to_total_ratio:")
print(f"    = MonthlyCharges / (TotalCharges + 1)")
print(f"    Range: {df['monthly_to_total_ratio'].min():.4f} "
      f"to {df['monthly_to_total_ratio'].max():.4f}")

# Feature 3 — num_services
# Count how many services each customer subscribes to
service_cols = [
    'PhoneService', 'MultipleLines', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies'
]
# Count 'Yes' responses across service columns
df['num_services'] = df[service_cols].apply(
    lambda row: (row == 'Yes').sum(), axis=1
)

print(f"\n  Created num_services:")
print(f"    Count of 'Yes' across {len(service_cols)} service columns")
print(f"    Range: {df['num_services'].min()} to {df['num_services'].max()}")

# Feature 4 — has_premium_internet
df['has_premium_internet'] = (
    df['InternetService'] == 'Fiber optic'
).astype(int)

print(f"\n  Created has_premium_internet:")
print(f"    1=Fiber optic, 0=DSL or No internet")
print(f"    Fiber optic customers: "
      f"{df['has_premium_internet'].sum():,}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — ENCODE CATEGORICAL FEATURES
#
# Three encoding strategies:
#
# A) Binary (Yes/No, Male/Female):
#    → Label encode: Yes=1, No=0
#    → Keeps one column, no ordering issue (only 2 values)
#
# B) 3+ categories (Contract, PaymentMethod, InternetService):
#    → One-hot encode: one binary column per category
#    → drop_first=True to avoid dummy variable trap
#      (if 2 columns are 0, third is implied — no need to include it)
#
# C) tenure_group:
#    → Already ordinal encoded as 1,2,3,4 in Step 5
#    → No further encoding needed
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 6: Encode categorical features ──")

# ── A) Binary label encoding ─────────────────────────────────────────
binary_cols = {
    'gender':            {'Female': 0, 'Male': 1},
    'Partner':           {'No': 0, 'Yes': 1},
    'Dependents':        {'No': 0, 'Yes': 1},
    'PhoneService':      {'No': 0, 'Yes': 1},
    'PaperlessBilling':  {'No': 0, 'Yes': 1},
}

print(f"\n  A) Binary label encoding:")
for col, mapping in binary_cols.items():
    df[col] = df[col].map(mapping)
    print(f"    {col:<22}: {mapping}")

# SeniorCitizen is already 0/1 — no encoding needed
print(f"    {'SeniorCitizen':<22}: already 0/1")

# ── B) One-hot encoding for 3+ category features ─────────────────────
# MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
# DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
# Contract, PaymentMethod
onehot_cols = [
    'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
]

print(f"\n  B) One-hot encoding (drop_first=True):")
cols_before = df.shape[1]

df = pd.get_dummies(
    df,
    columns=onehot_cols,
    drop_first=True    # drop one category per feature to avoid
                       # dummy variable trap (multicollinearity)
)

cols_after = df.shape[1]
print(f"    Columns before: {cols_before}")
print(f"    Columns after : {cols_after}")
print(f"    New columns added: {cols_after - cols_before}")

# Convert all boolean columns (from get_dummies) to int
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)

print(f"\n  Final shape after all encoding: {df.shape}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — TRAIN / TEST SPLIT
#
# stratify=y ensures same class ratio in both splits.
# With imbalanced data (26.5% churn) this is critical.
# Without stratify: test set might have very few churn examples.
#
# 80/20 split:
#   Train: 80% → model learns from this
#   Test:  20% → final honest evaluation (touched ONCE at end)
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 7: Train/test split ──")

# Separate features and target
y = df['Churn']
X = df.drop(columns=['Churn'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # preserve churn ratio in both splits
)

print(f"  X_train : {X_train.shape}")
print(f"  X_test  : {X_test.shape}")
print(f"\n  Train churn rate: {y_train.mean()*100:.1f}%")
print(f"  Test  churn rate: {y_test.mean()*100:.1f}%")
print(f"  ← stratify kept class ratio consistent")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — SCALE NUMERICAL FEATURES
#
# Why: logistic regression is sensitive to feature scale.
# A feature ranging 0–5000 (TotalCharges) dominates one ranging 0–1.
#
# Strategy: StandardScaler → (x - mean) / std
# Result: all features centered at 0 with std=1
#
# CRITICAL RULE:
#   Fit scaler on TRAINING data ONLY.
#   Transform both train and test using TRAINING statistics.
#   Never fit on test data → data leakage.
#
# Tree models (RF, XGBoost) do NOT need scaling.
# We save both scaled and unscaled versions.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 8: Scale numerical features ──")

numerical_features = [
    'tenure', 'MonthlyCharges', 'TotalCharges',
    'monthly_to_total_ratio', 'num_services'
]

# Fit on training data ONLY
scaler = StandardScaler()
scaler.fit(X_train[numerical_features])

print(f"  Scaler fitted on training data only")
print(f"  Features scaled: {numerical_features}")

# Create scaled versions
X_train_scaled = X_train.copy()
X_test_scaled  = X_test.copy()

X_train_scaled[numerical_features] = scaler.transform(
    X_train[numerical_features]
)
X_test_scaled[numerical_features] = scaler.transform(
    X_test[numerical_features]
)

print(f"\n  Before scaling (train):")
for f in numerical_features:
    print(f"    {f:<28}: mean={X_train[f].mean():.2f}  "
          f"std={X_train[f].std():.2f}")

print(f"\n  After scaling (train):")
for f in numerical_features:
    print(f"    {f:<28}: mean={X_train_scaled[f].mean():.4f}  "
          f"std={X_train_scaled[f].std():.4f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — SAVE PROCESSED DATA
#
# Save four versions:
#   Raw (unscaled) → for RF and XGBoost
#   Scaled         → for Logistic Regression
#
# Also save scaler for use when predicting new customers.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 9: Save processed data ──")

# Save datasets
X_train.to_csv(f'{OUTPUT_DIR}X_train_raw.csv', index=False)
X_test.to_csv(f'{OUTPUT_DIR}X_test_raw.csv',  index=False)
X_train_scaled.to_csv(f'{OUTPUT_DIR}X_train_scaled.csv', index=False)
X_test_scaled.to_csv(f'{OUTPUT_DIR}X_test_scaled.csv',  index=False)
y_train.to_csv(f'{OUTPUT_DIR}y_train.csv', index=False)
y_test.to_csv(f'{OUTPUT_DIR}y_test.csv',  index=False)

# Save scaler for later use on new data
with open(f'{OUTPUT_DIR}scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save feature names for reference
with open(f'{OUTPUT_DIR}feature_names.txt', 'w') as f:
    f.write('\n'.join(X_train.columns.tolist()))

print(f"  Saved: X_train_raw.csv     {X_train.shape}")
print(f"  Saved: X_test_raw.csv      {X_test.shape}")
print(f"  Saved: X_train_scaled.csv  {X_train_scaled.shape}")
print(f"  Saved: X_test_scaled.csv   {X_test_scaled.shape}")
print(f"  Saved: y_train.csv         {y_train.shape}")
print(f"  Saved: y_test.csv          {y_test.shape}")
print(f"  Saved: scaler.pkl")
print(f"  Saved: feature_names.txt   ({len(X_train.columns)} features)")


# ──────────────────────────────────────────────────────────────────────
# STEP 10 — PREPROCESSING SUMMARY
# ──────────────────────────────────────────────────────────────────────

print(f"""
── STEP 10: Preprocessing summary ──

  Raw data:           {df.shape[0]:,} rows × 21 columns
  After processing:   {X_train.shape[0]:,} train + {X_test.shape[0]:,} test
                      × {X_train.shape[1]} features

  Changes made:
    ✓ customerID dropped
    ✓ TotalCharges: {n_missing} missing values imputed with median
    ✓ Churn: Yes/No → 1/0
    ✓ tenure_group: ordinal 1-4
    ✓ monthly_to_total_ratio: new feature
    ✓ num_services: new feature
    ✓ has_premium_internet: new feature
    ✓ Binary features: label encoded
    ✓ Multi-category: one-hot encoded
    ✓ Numerical: StandardScaler (train fit only)
    ✓ Stratified 80/20 train/test split

  Ready for model training in 03_train_evaluate.py
""")
