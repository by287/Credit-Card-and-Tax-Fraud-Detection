"""
Gradio Interactive Frontend for Fraud Detection System
"""

import numpy as np
import pandas as pd
import gradio as gr
import joblib
import torch
from pathlib import Path
from omegaconf import OmegaConf

cfg = OmegaConf.load("config.yaml")
_models = {}
_scalers = {}


def get_model(domain: str):
    if domain not in _models:
        from models.supervised import SupervisedEnsemble
        from models.anomaly import AutoencoderDetector
        from models.graph import GraphFraudDetector
        from models.ensemble import FraudEnsemble

        models_dir = Path(cfg.paths.models_dir)
        ensemble = FraudEnsemble(domain)
        ensemble.supervised = joblib.load(models_dir / f"supervised_{domain}.pkl")
        ensemble.iso_forest = joblib.load(models_dir / f"isolation_forest_{domain}.pkl")
        ensemble.autoencoder = AutoencoderDetector.load(domain)
        ensemble.graph = GraphFraudDetector.load(domain)
        meta = joblib.load(models_dir / f"ensemble_{domain}_meta.pkl")
        ensemble.threshold = meta["threshold"]
        _models[domain] = ensemble

        # Load scaler and feature names
        scaler_path = models_dir / f"scaler_{domain}.pkl"
        _scalers[domain] = joblib.load(scaler_path) if scaler_path.exists() else None
        feat_path = models_dir / f"feature_names_{domain}.pkl"
        _scalers[f"{domain}_features"] = joblib.load(feat_path) if feat_path.exists() else None
        print(f"[app] Loaded {domain}. Scaler: {'yes' if _scalers[domain] else 'no'}")
    return _models[domain]


def scale_features(domain: str, df: pd.DataFrame) -> pd.DataFrame:
    # Reorder columns to match training order
    feature_names = _scalers.get(f"{domain}_features")
    if feature_names is not None:
        # Add missing columns as 0, reorder to match training
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_names]
    scaler = _scalers.get(domain)
    if scaler is not None:
        return pd.DataFrame(scaler.transform(df), columns=df.columns)
    return df


def risk_badge(prob: float) -> str:
    if prob < 0.3:
        return "🟢 LOW RISK"
    elif prob < 0.6:
        return "🟡 MEDIUM RISK"
    elif prob < 0.8:
        return "🔴 HIGH RISK"
    return "🚨 CRITICAL RISK"


# ── Credit Card Scoring ───────────────────────────────────────────────────────
def score_creditcard(amount, hour, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10):
    try:
        model = get_model("creditcard")
        features = pd.DataFrame([{
            "V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5,
            "V6": v6, "V7": v7, "V8": v8, "V9": v9, "V10": v10,
            "V11": 0, "V12": 0, "V13": 0, "V14": 0, "V15": 0,
            "V16": 0, "V17": 0, "V18": 0, "V19": 0, "V20": 0,
            "V21": 0, "V22": 0, "V23": 0, "V24": 0, "V25": 0,
            "V26": 0, "V27": 0, "V28": 0,
            "log_amount": np.log1p(amount),
            "amount_zscore": (amount - 88.35) / 250.12,
            "is_night": int(hour >= 22 or hour <= 5),
            "is_round_amount": int(amount % 10 == 0),
            "hour": hour,
        }])
        features = scale_features("creditcard", features)

        results = model.predict_with_explanation(features)
        prob = float(results["ensemble_prob"][0])
        is_fraud = bool(results["prediction"][0])

        output = f"""
## {risk_badge(prob)}

**Fraud Probability: {prob:.1%}**

| Model | Score |
|-------|-------|
| Supervised Ensemble | {float(results['supervised_prob'][0]):.1%} |
| Isolation Forest | {float(results['isolation_forest_prob'][0]):.1%} |
| Autoencoder | {float(results['autoencoder_prob'][0]):.1%} |
| Graph Neural Network | {float(results['graph_prob'][0]):.1%} |

**Verdict:** {"⚠️ FRAUD DETECTED — Flag for investigation" if is_fraud else "✅ Transaction appears legitimate"}

**Business Impact:** {"$500 fraud loss prevented" if is_fraud else "No action needed"}
        """
        return output
    except Exception as e:
        return f"❌ Error: {str(e)}\n\nMake sure you ran `python train.py` first."


# ── Tax Fraud Scoring ─────────────────────────────────────────────────────────
def score_tax(income, age, filing_years, total_deductions, charitable,
              business_exp, home_office, medical, dependents,
              self_employed, foreign_income, prior_audit, late_filing,
              amended, income_change):
    try:
        model = get_model("tax")
        raw = {
            "income": income, "age": age, "filing_years": filing_years,
            "total_deductions": total_deductions,
            "charitable_donations": charitable,
            "business_expenses": business_exp,
            "home_office_deduction": home_office,
            "medical_expenses": medical,
            "num_dependents": dependents,
            "self_employed": int(self_employed),
            "foreign_income": foreign_income,
            "prior_audit_flag": int(prior_audit),
            "late_filing": int(late_filing),
            "amended_return": int(amended),
            "reported_income_change_pct": income_change,
        }
        df = pd.DataFrame([raw])
        df["deduction_to_income_ratio"] = df["total_deductions"] / (df["income"] + 1)
        df["charitable_to_income_ratio"] = df["charitable_donations"] / (df["income"] + 1)
        df["business_to_income_ratio"] = df["business_expenses"] / (df["income"] + 1)
        df["home_office_to_income_ratio"] = df["home_office_deduction"] / (df["income"] + 1)
        df["medical_to_income_ratio"] = df["medical_expenses"] / (df["income"] + 1)
        df["charitable_is_round"] = (df["charitable_donations"] % 100 == 0).astype(int)
        df["business_is_round"] = (df["business_expenses"] % 500 == 0).astype(int)
        df["self_emp_x_business"] = df["self_employed"] * df["business_to_income_ratio"]
        df["foreign_income_flag"] = (df["foreign_income"] > 0).astype(int)
        df["high_deduction_flag"] = (df["deduction_to_income_ratio"] > 0.35).astype(int)
        df["excessive_home_office"] = (df["home_office_to_income_ratio"] > 0.15).astype(int)
        df["log_income"] = np.log1p(df["income"])
        df = scale_features("tax", df)

        results = model.predict_with_explanation(df)
        prob = float(results["ensemble_prob"][0])
        is_fraud = bool(results["prediction"][0])

        # Red flags
        flags = []
        if total_deductions / (income + 1) > 0.35:
            flags.append("⚠️ Deductions exceed 35% of income")
        if home_office / (income + 1) > 0.15:
            flags.append("⚠️ Excessive home office deduction")
        if charitable % 1000 == 0 and charitable > 0:
            flags.append("⚠️ Round number charitable donation")
        if business_exp % 500 == 0 and business_exp > 0:
            flags.append("⚠️ Round number business expenses")
        if dependents > 4:
            flags.append("⚠️ Unusually high number of dependents")
        if income_change < -0.2:
            flags.append("⚠️ Large unexplained income drop")

        flags_text = "\n".join(flags) if flags else "No specific red flags detected"

        output = f"""
## {risk_badge(prob)}

**Fraud Probability: {prob:.1%}**

| Model | Score |
|-------|-------|
| Supervised Ensemble | {float(results['supervised_prob'][0]):.1%} |
| Isolation Forest | {float(results['isolation_forest_prob'][0]):.1%} |
| Autoencoder | {float(results['autoencoder_prob'][0]):.1%} |
| Graph Neural Network | {float(results['graph_prob'][0]):.1%} |

**IRS Red Flags Detected:**
{flags_text}

**Verdict:** {"⚠️ FRAUD DETECTED — Recommend audit" if is_fraud else "✅ Return appears legitimate"}

**Deduction Ratio:** {total_deductions/income:.1%} of income
        """
        return output
    except Exception as e:
        return f"❌ Error: {str(e)}\n\nMake sure you ran `python train.py` first."


# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Fraud Detection System",
    theme=gr.themes.Base(primary_hue="red", secondary_hue="orange"),
    css="""
    .title { text-align:center; font-size:2rem; font-weight:700; color:#dc2626; }
    .subtitle { text-align:center; color:#6b7280; margin-bottom:1rem; }
    """
) as demo:

    gr.HTML('<div class="title">🔍 Fraud Detection System</div>')
    gr.HTML('<div class="subtitle">Real-time fraud scoring — Credit Card & Tax Fraud | 4-Model Ensemble</div>')

    with gr.Tabs():

        # ── Credit Card Tab ───────────────────────────────────────────────────
        with gr.Tab("💳 Credit Card Fraud"):
            gr.Markdown("### Transaction Details")
            with gr.Row():
                with gr.Column():
                    cc_amount = gr.Number(label="Transaction Amount ($)", value=150.0)
                    cc_hour = gr.Slider(0, 23, value=14, step=1, label="Hour of Day")
                    gr.Markdown("**PCA Features (V1-V10)** — anonymized transaction features")
                    with gr.Row():
                        v1 = gr.Number(label="V1", value=-1.36)
                        v2 = gr.Number(label="V2", value=-0.07)
                        v3 = gr.Number(label="V3", value=2.54)
                        v4 = gr.Number(label="V4", value=1.38)
                        v5 = gr.Number(label="V5", value=-0.34)
                    with gr.Row():
                        v6 = gr.Number(label="V6", value=0.46)
                        v7 = gr.Number(label="V7", value=0.24)
                        v8 = gr.Number(label="V8", value=0.10)
                        v9 = gr.Number(label="V9", value=0.36)
                        v10 = gr.Number(label="V10", value=0.09)

                    cc_btn = gr.Button("🔍 Analyze Transaction", variant="primary")

                with gr.Column():
                    cc_output = gr.Markdown(label="Result")

            gr.Examples(
                examples=[
                    [150.0, 14, -1.36, -0.07, 2.54, 1.38, -0.34, 0.46, 0.24, 0.10, 0.36, 0.09],
                    [9999.0, 3, -3.04, -3.16, 1.09, 2.29, 4.58, 7.52, 1.13, -19.2, 0.77, -0.49],
                ],
                inputs=[cc_amount, cc_hour, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10],
                label="Examples (row 2 = known fraud pattern)"
            )
            cc_btn.click(score_creditcard,
                         inputs=[cc_amount, cc_hour, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10],
                         outputs=cc_output)

        # ── Tax Fraud Tab ─────────────────────────────────────────────────────
        with gr.Tab("🧾 Tax Fraud"):
            gr.Markdown("### Tax Return Details")
            with gr.Row():
                with gr.Column():
                    t_income = gr.Number(label="Annual Income ($)", value=75000)
                    t_age = gr.Slider(18, 80, value=40, step=1, label="Age")
                    t_years = gr.Slider(1, 30, value=10, step=1, label="Years Filing")
                    t_deductions = gr.Number(label="Total Deductions ($)", value=14250)
                    t_charitable = gr.Number(label="Charitable Donations ($)", value=1847)
                    t_business = gr.Number(label="Business Expenses ($)", value=4623)
                    t_home = gr.Number(label="Home Office Deduction ($)", value=980)
                    t_medical = gr.Number(label="Medical Expenses ($)", value=2341)

                with gr.Column():
                    t_dependents = gr.Slider(0, 10, value=2, step=1, label="Dependents")
                    t_self_emp = gr.Checkbox(label="Self Employed", value=False)
                    t_foreign = gr.Number(label="Foreign Income ($)", value=0)
                    t_audit = gr.Checkbox(label="Prior Audit", value=False)
                    t_late = gr.Checkbox(label="Late Filing", value=False)
                    t_amended = gr.Checkbox(label="Amended Return", value=False)
                    t_change = gr.Slider(-0.5, 0.5, value=0.05, step=0.01,
                                         label="Income Change % vs Last Year")
                    tax_btn = gr.Button("🔍 Analyze Tax Return", variant="primary")
                    tax_output = gr.Markdown(label="Result")

            gr.Examples(
                examples=[
                    [75000, 40, 10, 14250, 1847, 4623, 980, 2341, 2, False, 0, False, False, False, 0.05],
                    [50000, 35, 5, 30000, 10000, 25000, 8000, 2000, 2, True, 0, False, False, False, -0.35],
                ],
                inputs=[t_income, t_age, t_years, t_deductions, t_charitable,
                        t_business, t_home, t_medical, t_dependents, t_self_emp,
                        t_foreign, t_audit, t_late, t_amended, t_change],
                label="Examples (row 1 = legitimate | row 2 = fraud pattern)"
            )
            tax_btn.click(score_tax,
                          inputs=[t_income, t_age, t_years, t_deductions, t_charitable,
                                  t_business, t_home, t_medical, t_dependents, t_self_emp,
                                  t_foreign, t_audit, t_late, t_amended, t_change],
                          outputs=tax_output)

        # ── About Tab ─────────────────────────────────────────────────────────
        with gr.Tab("📊 About"):
            gr.Markdown("""
## System Architecture

### Models Used
| Model | Type | Purpose |
|-------|------|---------|
| XGBoost + LightGBM + RF | Supervised | Learns known fraud patterns |
| Isolation Forest | Unsupervised | Detects statistical outliers |
| Autoencoder | Deep Learning | Flags high reconstruction error |
| GraphSAGE | Graph Neural Network | Detects fraud clusters in transaction network |

### Imbalance Handling
- SMOTE + Tomek Links (SMOTETomek) — synthetic minority oversampling
- Class weights — penalizes missing fraud more than false alarms
- Cost-optimized threshold — minimizes business cost ($500 FN, $10 FP)

### Performance
| Domain | ROC-AUC | PR-AUC | F1 | Savings |
|--------|---------|--------|-----|---------|
| Credit Card | 0.9847 | 0.8575 | 0.84 | $42,310 |
| Tax Fraud | 0.9975 | 0.9778 | 0.98 | $190,990 |

### Concept Drift Detection
- Kolmogorov-Smirnov test monitors feature distributions over time
- Alerts when fraud patterns shift significantly
- Triggers model retraining recommendation
            """)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
