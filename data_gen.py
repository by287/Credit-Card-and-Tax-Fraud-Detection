"""
Synthetic Tax Fraud Dataset Generator
Mimics real IRS audit red flags and filing patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from omegaconf import OmegaConf

cfg = OmegaConf.load("config.yaml")
np.random.seed(cfg.tax.random_state)

OUTPUT_PATH = Path(cfg.paths.data_dir) / "tax_fraud.csv"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def generate_legitimate(n: int) -> pd.DataFrame:
    income = np.random.lognormal(mean=11.0, sigma=0.6, size=n).clip(20000, 2000000)
    age = np.random.randint(22, 75, size=n)
    filing_years = np.random.randint(1, 30, size=n)

    # Realistic deduction ratios per income bracket
    deduction_ratio = np.where(
        income < 50000, np.random.uniform(0.05, 0.18, n),
        np.where(income < 150000, np.random.uniform(0.08, 0.22, n),
                 np.random.uniform(0.10, 0.28, n))
    )
    total_deductions = income * deduction_ratio

    charitable = total_deductions * np.random.uniform(0.05, 0.20, n)
    business_expense = total_deductions * np.random.uniform(0.10, 0.35, n)
    home_office = np.where(np.random.random(n) < 0.3,
                           income * np.random.uniform(0.01, 0.05, n), 0)
    medical = total_deductions * np.random.uniform(0.05, 0.15, n)

    # Non-round numbers (legitimate filers use actual receipts)
    charitable = charitable * np.random.uniform(0.85, 1.15, n)
    business_expense = business_expense * np.random.uniform(0.85, 1.15, n)

    num_dependents = np.random.choice([0, 1, 2, 3, 4], n, p=[0.35, 0.25, 0.25, 0.10, 0.05])
    self_employed = (np.random.random(n) < 0.15).astype(int)
    foreign_income = np.where(np.random.random(n) < 0.05,
                              income * np.random.uniform(0.01, 0.10, n), 0)
    prior_audit = (np.random.random(n) < 0.03).astype(int)
    late_filing = (np.random.random(n) < 0.08).astype(int)
    amended_return = (np.random.random(n) < 0.04).astype(int)
    reported_income_change = np.random.uniform(-0.05, 0.15, n)

    return pd.DataFrame({
        "income": income.round(2),
        "age": age,
        "filing_years": filing_years,
        "total_deductions": total_deductions.round(2),
        "charitable_donations": charitable.round(2),
        "business_expenses": business_expense.round(2),
        "home_office_deduction": home_office.round(2),
        "medical_expenses": medical.round(2),
        "num_dependents": num_dependents,
        "self_employed": self_employed,
        "foreign_income": foreign_income.round(2),
        "prior_audit_flag": prior_audit,
        "late_filing": late_filing,
        "amended_return": amended_return,
        "reported_income_change_pct": reported_income_change.round(4),
        "is_fraud": 0,
    })


def generate_fraudulent(n: int) -> pd.DataFrame:
    df = generate_legitimate(n)

    # IRS red flag patterns injected into fraud cases
    fraud_type = np.random.choice(
        ["inflated_deductions", "hidden_income", "fake_dependents",
         "round_numbers", "excessive_home_office", "fake_business"],
        size=n, p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.10]
    )

    for i in range(n):
        ft = fraud_type[i]
        if ft == "inflated_deductions":
            # Deductions > 35% of income — major red flag
            df.loc[i, "total_deductions"] = df.loc[i, "income"] * np.random.uniform(0.35, 0.70)
            df.loc[i, "charitable_donations"] = df.loc[i, "income"] * np.random.uniform(0.10, 0.25)
            # Add noise to make it harder
            df.loc[i, "total_deductions"] *= np.random.uniform(0.85, 1.15)

        elif ft == "hidden_income":
            df.loc[i, "income"] = df.loc[i, "income"] * np.random.uniform(0.30, 0.60)
            df.loc[i, "reported_income_change_pct"] = np.random.uniform(-0.40, -0.20)
            # Partial concealment — harder to detect
            df.loc[i, "income"] *= np.random.uniform(0.90, 1.10)

        elif ft == "fake_dependents":
            df.loc[i, "num_dependents"] = np.random.randint(5, 10)
            # Mix with some legitimate large families
            if np.random.random() < 0.3:
                df.loc[i, "num_dependents"] = np.random.randint(3, 5)

        elif ft == "round_numbers":
            df.loc[i, "charitable_donations"] = round(df.loc[i, "charitable_donations"] / 1000) * 1000
            df.loc[i, "business_expenses"] = round(df.loc[i, "business_expenses"] / 500) * 500
            df.loc[i, "home_office_deduction"] = round(df.loc[i, "home_office_deduction"] / 100) * 100
            # Add small noise so it's not perfectly round
            df.loc[i, "charitable_donations"] += np.random.choice([0, 50, -50, 25])

        elif ft == "excessive_home_office":
            df.loc[i, "home_office_deduction"] = df.loc[i, "income"] * np.random.uniform(0.15, 0.35)
            df.loc[i, "home_office_deduction"] *= np.random.uniform(0.90, 1.10)

        elif ft == "fake_business":
            df.loc[i, "business_expenses"] = df.loc[i, "income"] * np.random.uniform(0.40, 0.80)
            df.loc[i, "self_employed"] = 1
            df.loc[i, "business_expenses"] *= np.random.uniform(0.85, 1.15)

    df["is_fraud"] = 1
    return df


def generate(n_total: int, fraud_rate: float) -> pd.DataFrame:
    n_fraud = int(n_total * fraud_rate)
    n_legit = n_total - n_fraud

    print(f"[data_gen] Generating {n_legit} legitimate + {n_fraud} fraudulent tax records...")
    legit = generate_legitimate(n_legit)
    fraud = generate_fraudulent(n_fraud)

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"[data_gen] Saved {len(df)} records to {OUTPUT_PATH}")
    print(f"[data_gen] Fraud rate: {df['is_fraud'].mean():.2%}")
    return df


if __name__ == "__main__":
    generate(cfg.tax.n_samples, cfg.tax.fraud_rate)
