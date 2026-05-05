"""
Data loading, feature engineering, and imbalance handling.
Supports both credit card and tax fraud datasets.
"""

import numpy as np
import pandas as pd
import requests
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

cfg = OmegaConf.load("config.yaml")
DATA_DIR = Path(cfg.paths.data_dir)
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── Credit Card ───────────────────────────────────────────────────────────────

def load_creditcard() -> pd.DataFrame:
    path = DATA_DIR / "creditcard.csv"
    if not path.exists():
        print("[preprocess] Downloading creditcard.csv...")
        r = requests.get(cfg.creditcard.url, stream=True)
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print("[preprocess] Download complete.")
    return pd.read_csv(path)


def engineer_creditcard(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Time-based features
    df["hour"] = (df["Time"] % 86400) // 3600
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    # Amount features
    df["log_amount"] = np.log1p(df["Amount"])
    df["amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
    df["is_round_amount"] = (df["Amount"] % 10 == 0).astype(int)
    df.drop(columns=["Time", "Amount"], inplace=True)
    return df


def prepare_creditcard():
    print("\n[preprocess] Preparing credit card dataset...")
    df = load_creditcard()
    df = engineer_creditcard(df)

    X = df.drop(columns=[cfg.creditcard.target_col])
    y = df[cfg.creditcard.target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.creditcard.test_size,
        stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=cfg.creditcard.val_size,
        stratify=y_train, random_state=42
    )

    scaler = RobustScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_sc = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    X_train_res, y_train_res = apply_resampling(X_train_sc, y_train)

    print(f"  Train: {len(X_train_res)} | Val: {len(X_val_sc)} | Test: {len(X_test_sc)}")
    print(f"  Fraud rate after resampling: {y_train_res.mean():.2%}")

    return {
        "X_train": X_train_res, "y_train": y_train_res,
        "X_val": X_val_sc, "y_val": y_val.reset_index(drop=True),
        "X_test": X_test_sc, "y_test": y_test.reset_index(drop=True),
        "scaler": scaler, "feature_names": list(X.columns),
    }


# ── Tax Fraud ─────────────────────────────────────────────────────────────────

def engineer_tax(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ratio features — key fraud indicators
    df["deduction_to_income_ratio"] = df["total_deductions"] / (df["income"] + 1)
    df["charitable_to_income_ratio"] = df["charitable_donations"] / (df["income"] + 1)
    df["business_to_income_ratio"] = df["business_expenses"] / (df["income"] + 1)
    df["home_office_to_income_ratio"] = df["home_office_deduction"] / (df["income"] + 1)
    df["medical_to_income_ratio"] = df["medical_expenses"] / (df["income"] + 1)

    # Round number detection (fraud indicator)
    df["charitable_is_round"] = (df["charitable_donations"] % 100 == 0).astype(int)
    df["business_is_round"] = (df["business_expenses"] % 500 == 0).astype(int)

    # Interaction features
    df["self_emp_x_business"] = df["self_employed"] * df["business_to_income_ratio"]
    df["foreign_income_flag"] = (df["foreign_income"] > 0).astype(int)
    df["high_deduction_flag"] = (df["deduction_to_income_ratio"] > 0.35).astype(int)
    df["excessive_home_office"] = (df["home_office_to_income_ratio"] > 0.15).astype(int)
    df["log_income"] = np.log1p(df["income"])

    return df


def prepare_tax():
    print("\n[preprocess] Preparing tax fraud dataset...")
    path = DATA_DIR / "tax_fraud.csv"
    if not path.exists():
        from data_gen import generate
        generate(cfg.tax.n_samples, cfg.tax.fraud_rate)

    df = pd.read_csv(path)
    df = engineer_tax(df)

    X = df.drop(columns=[cfg.tax.target_col])
    y = df[cfg.tax.target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.tax.test_size,
        stratify=y, random_state=cfg.tax.random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1,
        stratify=y_train, random_state=42
    )

    scaler = RobustScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_sc = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    X_train_res, y_train_res = apply_resampling(X_train_sc, y_train)

    print(f"  Train: {len(X_train_res)} | Val: {len(X_val_sc)} | Test: {len(X_test_sc)}")
    print(f"  Fraud rate after resampling: {y_train_res.mean():.2%}")

    return {
        "X_train": X_train_res, "y_train": y_train_res,
        "X_val": X_val_sc, "y_val": y_val.reset_index(drop=True),
        "X_test": X_test_sc, "y_test": y_test.reset_index(drop=True),
        "scaler": scaler, "feature_names": list(X.columns),
    }


# ── Resampling ────────────────────────────────────────────────────────────────

def apply_resampling(X: pd.DataFrame, y: pd.Series):
    strategy = cfg.imbalance.strategy
    print(f"  [resample] Strategy: {strategy}")

    if strategy == "smote":
        sampler = SMOTE(sampling_strategy=cfg.imbalance.smote_ratio, random_state=42)
    elif strategy == "adasyn":
        sampler = ADASYN(sampling_strategy=cfg.imbalance.adasyn_ratio, random_state=42)
    elif strategy == "smote_adasyn":
        # Apply SMOTE first then clean with Tomek links
        sampler = SMOTETomek(random_state=42)
    else:
        return X, y

    X_res, y_res = sampler.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)


if __name__ == "__main__":
    cc_data = prepare_creditcard()
    tax_data = prepare_tax()
    print("\n[preprocess] Both datasets ready.")
