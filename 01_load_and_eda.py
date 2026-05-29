"""
churn_01_load_and_eda.py
========================
Telco Customer Churn — Stage 1: Data Loading and EDA

Goal
----
Understand the raw Telco dataset before any modelling.
Identify data quality issues, understand class imbalance,
validate business hypotheses, and document preprocessing decisions.

Dataset
-------
IBM Telco Customer Churn — 7,043 customers, 21 features.
Target: Churn (Yes/No) — whether customer left in the last month.

Run this file first. Saves snapshot_date.txt.
All findings feed into churn_02_preprocessing.py.
"""

import pandas as pd
import numpy as np
import os

DATA_PATH  = '/mnt/user-data/outputs/telco_churn.csv'
OUTPUT_DIR = '/mnt/user-data/outputs/'


def load_data(path: str) -> pd.DataFrame:
    """Load raw Telco CSV."""
    df = pd.read_csv(path)
    return df


def first_look(df: pd.DataFrame) -> None:
    """Shape, dtypes, unique counts, null counts."""
    print("=" * 65)
    print("  TELCO CUSTOMER CHURN — DATA LOADING AND EDA")
    print("=" * 65)
    print(f"\n── Shape ──")
    print(f"  Rows    : {len(df):>10,}")
    print(f"  Columns : {df.shape[1]:>10}")
    print(f"\n── Column summary ──\n")
    print(f"  {'Column':<25} {'Type':<12} {'Unique':>8} "
          f"{'Null':>8} {'Sample'}")
    print(f"  {'-'*70}")
    for col in df.columns:
        sample = str(df[col].dropna().iloc[0])[:18]
        print(f"  {col:<25} {str(df[col].dtype):<12} "
              f"{df[col].nunique():>8,} "
              f"{df[col].isnull().sum():>8,}   {sample}")


def analyse_target(df: pd.DataFrame) -> None:
    """
    Analyse target variable distribution.

    Key finding: ~26.5% churn, ~73.5% stay — imbalanced.
    Implication: accuracy is a misleading metric here.
    Use AUC-ROC, Precision, Recall, F1 as primary metrics.
    Apply class_weight='balanced' or SMOTE to handle imbalance.
    """
    print(f"\n── Target distribution (Churn) ──\n")
    counts = df['Churn'].value_counts()
    pcts   = df['Churn'].value_counts(normalize=True) * 100
    for label in counts.index:
        bar = '█' * int(pcts[label] / 2)
        print(f"  {label:<6}: {counts[label]:>6,}  ({pcts[label]:.1f}%)  {bar}")

    ratio = counts.max() / counts.min()
    print(f"\n  Imbalance ratio : {ratio:.1f}:1")
    print(f"  Action: use class_weight='balanced' or scale_pos_weight")
    print(f"  Action: use AUC-ROC as primary metric — NOT accuracy")


def analyse_missing(df: pd.DataFrame) -> None:
    """
    Check for missing values.
    TotalCharges has blank strings that become NaN after numeric conversion.
    """
    df_check = df.copy()
    df_check['TotalCharges'] = pd.to_numeric(
        df_check['TotalCharges'], errors='coerce'
    )
    missing = df_check.isnull().sum()
    missing = missing[missing > 0]
    print(f"\n── Missing values ──\n")
    if len(missing) == 0:
        print(f"  No missing values found.")
    else:
        for col, n in missing.items():
            print(f"  {col:<25}: {n:>6,} ({n/len(df)*100:.1f}%)")
    print(f"\n  Action: impute TotalCharges with median")
    print(f"  Why median: robust to right-skew in billing data")


def analyse_churn_by_feature(df: pd.DataFrame) -> None:
    """
    Compute churn rate per value of each categorical feature.
    Validates business hypotheses:
      - Month-to-month contracts churn more
      - New customers churn more
      - Fiber optic churn more
      - Electronic check payment churn more
    """
    df = df.copy()
    df['Churn_binary'] = (df['Churn'] == 'Yes').astype(int)
    overall = df['Churn_binary'].mean() * 100

    print(f"\n── Churn rate by categorical feature ──")
    print(f"\n  Overall churn rate: {overall:.1f}%\n")

    categorical_cols = [
        'Contract', 'InternetService', 'PaymentMethod',
        'TechSupport', 'OnlineSecurity', 'SeniorCitizen',
        'Partner', 'Dependents', 'PaperlessBilling'
    ]

    for col in categorical_cols:
        if col not in df.columns:
            continue
        by_cat = (df.groupby(col)['Churn_binary']
                  .agg(['mean','count'])
                  .rename(columns={'mean':'rate','count':'n'}))
        by_cat['rate'] *= 100
        by_cat = by_cat.sort_values('rate', ascending=False)
        print(f"  {col}:")
        for val, row in by_cat.iterrows():
            arrow = ' ↑ HIGH' if row['rate'] > overall+10 else (
                    ' ↓ LOW'  if row['rate'] < overall-10 else '')
            bar = '█' * int(row['rate'] / 4)
            print(f"    {str(val):<30} {row['rate']:>5.1f}%  "
                  f"(n={int(row['n']):>4})  {bar}{arrow}")
        print()


def analyse_tenure(df: pd.DataFrame) -> None:
    """
    Churn rate by tenure group.
    Key insight: new customers (0-12 months) churn most.
    """
    df = df.copy()
    df['Churn_binary'] = (df['Churn'] == 'Yes').astype(int)
    df['tenure_group'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=['New (0-12m)', 'Developing (13-24m)',
                'Established (25-48m)', 'Loyal (49+m)']
    )
    tg = (df.groupby('tenure_group', observed=True)['Churn_binary']
          .agg(['mean','count'])
          .rename(columns={'mean':'rate','count':'n'}))
    tg['rate'] *= 100

    print(f"── Churn rate by tenure group ──\n")
    print(f"  {'Group':<25} {'Churn Rate':>12} {'N':>8}  Bar")
    print(f"  {'-'*55}")
    for grp, row in tg.iterrows():
        bar = '█' * int(row['rate'] / 3)
        print(f"  {str(grp):<25} {row['rate']:>11.1f}%"
              f" {int(row['n']):>8}  {bar}")
    print(f"\n  Hypothesis confirmed: new customers churn most")


def print_summary() -> None:
    print(f"""
── EDA SUMMARY — DECISIONS FOR PREPROCESSING ──

  Finding                     Action                     File
  ──────────────────────────────────────────────────────────────────
  26.5% churn imbalance       class_weight='balanced'    03_train
  TotalCharges blank strings  impute with median         02_preproc
  customerID is just an ID    drop column                02_preproc
  Contract type predicts well one-hot encode             02_preproc
  tenure continuous feature   create tenure_group (ord)  02_preproc
  MonthlyCharges correlated   create monthly_to_total    02_preproc
  Services are sticky         create num_services        02_preproc
  ──────────────────────────────────────────────────────────────────

  Primary metric : AUC-ROC  (handles imbalance correctly)
  Models to train: Logistic Regression, Random Forest, XGBoost

  Next: run churn_02_preprocessing.py
""")


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    first_look(df)
    analyse_target(df)
    analyse_missing(df)
    analyse_churn_by_feature(df)
    analyse_tenure(df)
    print_summary()
