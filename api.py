"""
FastAPI real-time fraud scoring endpoint.
Score a single transaction in milliseconds.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from omegaconf import OmegaConf

cfg = OmegaConf.load("config.yaml")

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud scoring for credit card and tax fraud",
    version="1.0.0",
)

# Load models lazily
_models = {}
_scalers = {}


def get_model(domain: str):
    if domain not in _models:
        try:
            from models.supervised import SupervisedEnsemble
            from models.anomaly import IsolationForestDetector, AutoencoderDetector
            from models.graph import GraphFraudDetector
            from models.ensemble import FraudEnsemble
            import joblib
            from pathlib import Path

            models_dir = Path(cfg.paths.models_dir)
            ensemble = FraudEnsemble(domain)
            ensemble.supervised = joblib.load(models_dir / f"supervised_{domain}.pkl")
            ensemble.iso_forest = joblib.load(models_dir / f"isolation_forest_{domain}.pkl")
            ensemble.autoencoder = AutoencoderDetector.load(domain)

            # Load graph model
            import pandas as pd
            sample = pd.read_csv(f"data/{'creditcard' if domain == 'creditcard' else 'tax_fraud'}.csv")
            if domain == "creditcard":
                from preprocess import engineer_creditcard
                sample = engineer_creditcard(sample)
                sample = sample.drop(columns=[cfg.creditcard.target_col], errors="ignore")
            else:
                from preprocess import engineer_tax
                sample = engineer_tax(sample)
                sample = sample.drop(columns=[cfg.tax.target_col], errors="ignore")

            input_dim = sample.shape[1]
            ensemble.graph = GraphFraudDetector.load(domain)

            # Load threshold
            meta = joblib.load(models_dir / f"ensemble_{domain}_meta.pkl")
            ensemble.threshold = meta["threshold"]
            _models[domain] = ensemble
            print(f"[api] Loaded {domain} model successfully.")
        except Exception as e:
            print(f"[api] Failed to load {domain} model: {e}")
            raise
    return _models[domain]


# ── Credit Card Schema ────────────────────────────────────────────────────────
class CreditCardTransaction(BaseModel):
    amount: float
    hour: float
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0


class TaxReturn(BaseModel):
    income: float
    age: int
    filing_years: int
    total_deductions: float
    charitable_donations: float
    business_expenses: float
    home_office_deduction: float
    medical_expenses: float
    num_dependents: int
    self_employed: int
    foreign_income: float
    prior_audit_flag: int
    late_filing: int
    amended_return: int
    reported_income_change_pct: float


class FraudScore(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    model_scores: dict
    explanation: str


def risk_level(prob: float) -> str:
    if prob < 0.3:
        return "LOW"
    elif prob < 0.6:
        return "MEDIUM"
    elif prob < 0.8:
        return "HIGH"
    return "CRITICAL"


def explain(prob: float, domain: str) -> str:
    if prob < 0.3:
        return f"Transaction appears legitimate. No significant fraud indicators detected."
    elif prob < 0.6:
        return f"Some unusual patterns detected. Manual review recommended."
    elif prob < 0.8:
        return f"High fraud probability. Multiple fraud indicators triggered. Flag for investigation."
    return f"CRITICAL: Extremely high fraud probability. Immediate action required."


@app.get("/health")
def health():
    return {"status": "ok", "domains": ["creditcard", "tax"]}


@app.post("/score/creditcard", response_model=FraudScore)
def score_creditcard(txn: CreditCardTransaction):
    try:
        model = get_model("creditcard")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

        features = pd.DataFrame([txn.dict()])
        features["log_amount"] = np.log1p(features["amount"])
        features["amount_zscore"] = (features["amount"] - 88.35) / 250.12
        features["is_night"] = ((features["hour"] >= 22) | (features["hour"] <= 5)).astype(int)
        features["is_round_amount"] = (features["amount"] % 10 == 0).astype(int)

        results = model.predict_with_explanation(features)
        prob = float(results["ensemble_prob"][0])

        return FraudScore(
            fraud_probability=round(prob, 4),
            is_fraud=bool(results["prediction"][0]),
            risk_level=risk_level(prob),
            model_scores={
                "supervised": round(float(results["supervised_prob"][0]), 4),
                "isolation_forest": round(float(results["isolation_forest_prob"][0]), 4),
                "autoencoder": round(float(results["autoencoder_prob"][0]), 4),
                "graph": round(float(results["graph_prob"][0]), 4),
            },
            explanation=explain(prob, "creditcard"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/tax", response_model=FraudScore)
def score_tax(tax: TaxReturn):
    try:
        model = get_model("tax")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

        features = pd.DataFrame([tax.dict()])
        # Apply same feature engineering as training
        features["deduction_to_income_ratio"] = features["total_deductions"] / (features["income"] + 1)
        features["charitable_to_income_ratio"] = features["charitable_donations"] / (features["income"] + 1)
        features["business_to_income_ratio"] = features["business_expenses"] / (features["income"] + 1)
        features["home_office_to_income_ratio"] = features["home_office_deduction"] / (features["income"] + 1)
        features["medical_to_income_ratio"] = features["medical_expenses"] / (features["income"] + 1)
        features["charitable_is_round"] = (features["charitable_donations"] % 100 == 0).astype(int)
        features["business_is_round"] = (features["business_expenses"] % 500 == 0).astype(int)
        features["self_emp_x_business"] = features["self_employed"] * features["business_to_income_ratio"]
        features["foreign_income_flag"] = (features["foreign_income"] > 0).astype(int)
        features["high_deduction_flag"] = (features["deduction_to_income_ratio"] > 0.35).astype(int)
        features["excessive_home_office"] = (features["home_office_to_income_ratio"] > 0.15).astype(int)
        features["log_income"] = np.log1p(features["income"])

        results = model.predict_with_explanation(features)
        prob = float(results["ensemble_prob"][0])

        return FraudScore(
            fraud_probability=round(prob, 4),
            is_fraud=bool(results["prediction"][0]),
            risk_level=risk_level(prob),
            model_scores={
                "supervised": round(float(results["supervised_prob"][0]), 4),
                "isolation_forest": round(float(results["isolation_forest_prob"][0]), 4),
                "autoencoder": round(float(results["autoencoder_prob"][0]), 4),
                "graph": round(float(results["graph_prob"][0]), 4),
            },
            explanation=explain(prob, "tax"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
