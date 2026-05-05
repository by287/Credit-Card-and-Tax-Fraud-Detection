"""
Master training script — runs full pipeline for both credit card and tax fraud.
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
from omegaconf import OmegaConf
from pathlib import Path

cfg = OmegaConf.load("config.yaml")
for p in cfg.paths.values():
    Path(p).mkdir(parents=True, exist_ok=True)

from preprocess import prepare_creditcard, prepare_tax
from models.ensemble import FraudEnsemble
from evaluate import evaluate_model, plot_model_comparison
from drift import run_drift_analysis


def run_domain(name: str, data: dict):
    print(f"\n{'#'*60}")
    print(f"  DOMAIN: {name.upper()} FRAUD DETECTION")
    print(f"{'#'*60}")

    ensemble = FraudEnsemble(name)
    ensemble.fit(data)

    # Save scaler and feature names for inference
    if data.get("scaler") is not None:
        joblib.dump(data["scaler"], Path(cfg.paths.models_dir) / f"scaler_{name}.pkl")
        print(f"[{name}] Scaler saved.")
    if data.get("feature_names") is not None:
        joblib.dump(data["feature_names"], Path(cfg.paths.models_dir) / f"feature_names_{name}.pkl")
        print(f"[{name}] Feature names saved.")

    print(f"\n[{name}] Evaluating on test set...")
    X_test = data["X_test"]
    y_test = data["y_test"]

    results = ensemble.predict_with_explanation(X_test)
    y_pred = results["prediction"]
    y_prob = results["ensemble_prob"]

    metrics = evaluate_model(
        name=name,
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        feature_names=data["feature_names"],
        X_test=X_test,
        model=ensemble,
    )

    # Individual model evaluation
    all_metrics = {f"{name}_ensemble": metrics}

    for model_name, prob_key in [
        ("supervised", "supervised_prob"),
        ("isolation_forest", "isolation_forest_prob"),
        ("autoencoder", "autoencoder_prob"),
        ("graph", "graph_prob"),
    ]:
        probs = results[prob_key]
        preds = (probs >= 0.5).astype(int)
        m = evaluate_model(
            name=f"{name}_{model_name}",
            y_true=y_test,
            y_pred=preds,
            y_prob=probs,
        )
        all_metrics[f"{name}_{model_name}"] = m

    plot_model_comparison(all_metrics)

    # Concept drift analysis
    run_drift_analysis(ensemble, X_test, y_test, name)

    return metrics


def main():
    print("\n" + "="*60)
    print("  FRAUD DETECTION SYSTEM — FULL PIPELINE")
    print("="*60)

    # Credit Card Fraud
    cc_data = prepare_creditcard()
    cc_metrics = run_domain("creditcard", cc_data)

    # Tax Fraud
    tax_data = prepare_tax()
    tax_metrics = run_domain("tax", tax_data)

    # Final summary
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"\n  Credit Card Fraud:")
    print(f"    ROC-AUC: {cc_metrics['roc_auc']:.4f}")
    print(f"    PR-AUC:  {cc_metrics['pr_auc']:.4f}")
    print(f"    F1:      {cc_metrics['f1']:.4f}")
    print(f"    Savings: ${cc_metrics['savings']:,.0f}")

    print(f"\n  Tax Fraud:")
    print(f"    ROC-AUC: {tax_metrics['roc_auc']:.4f}")
    print(f"    PR-AUC:  {tax_metrics['pr_auc']:.4f}")
    print(f"    F1:      {tax_metrics['f1']:.4f}")
    print(f"    Savings: ${tax_metrics['savings']:,.0f}")

    print(f"\n[done] All outputs saved to {cfg.paths.output_dir}/")


if __name__ == "__main__":
    main()
