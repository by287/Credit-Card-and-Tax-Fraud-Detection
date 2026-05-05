"""
Comprehensive evaluation with SHAP explainability and business cost analysis.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score
)

cfg = OmegaConf.load("config.yaml")
PLOTS_DIR = Path(cfg.paths.plots_dir)
REPORTS_DIR = Path(cfg.paths.reports_dir)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-darkgrid")


def evaluate_model(name: str, y_true, y_pred, y_prob, feature_names=None, X_test=None, model=None):
    print(f"\n{'='*60}")
    print(f"  EVALUATION: {name.upper()}")
    print(f"{'='*60}")

    # Core metrics
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['Legit', 'Fraud'])}")

    # Business cost
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    cost = fn * cfg.cost.false_negative_cost + fp * cfg.cost.false_positive_cost
    baseline_cost = y_true.sum() * cfg.cost.false_negative_cost
    savings = baseline_cost - cost
    print(f"  Business Cost: ${cost:,.0f} | Savings vs baseline: ${savings:,.0f}")

    # Save metrics
    metrics = {
        "roc_auc": roc_auc, "pr_auc": pr_auc, "f1": f1,
        "precision": precision, "recall": recall,
        "business_cost": cost, "savings": savings,
    }
    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / f"metrics_{name}.csv", index=False)

    # Plots
    _plot_confusion_matrix(name, y_true, y_pred)
    _plot_roc_pr_curves(name, y_true, y_prob)

    # SHAP
    if model is not None and X_test is not None and feature_names is not None:
        _plot_shap(name, model, X_test, feature_names)

    return metrics


def _plot_confusion_matrix(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"], ax=ax)
    ax.set_title(f"Confusion Matrix — {name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close()


def _plot_roc_pr_curves(name, y_true, y_prob):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, color="#c2410c", lw=2, label=f"AUC = {auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curve — {name}", fontweight="bold")
    axes[0].legend()

    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    axes[1].plot(rec, prec, color="#1d4ed8", lw=2, label=f"AP = {pr_auc:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-Recall Curve — {name}", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"roc_pr_{name}.png", dpi=150)
    plt.close()


def _plot_shap(name, model, X_test, feature_names):
    print(f"  [shap] Computing SHAP values for {name}...")
    try:
        # Use XGBoost model for SHAP (fastest and most accurate)
        explainer = shap.TreeExplainer(model.supervised.xgb)
        X_sample = X_test.iloc[:500] if len(X_test) > 500 else X_test
        shap_values = explainer.shap_values(X_sample)

        # Summary plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                          show=False, plot_size=None)
        plt.title(f"SHAP Feature Importance — {name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"shap_summary_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                          plot_type="bar", show=False)
        plt.title(f"SHAP Mean |Value| — {name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"shap_bar_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [shap] Plots saved.")
    except Exception as e:
        print(f"  [shap] Skipped: {e}")


def plot_model_comparison(results: dict):
    """Bar chart comparing all models across key metrics."""
    metrics = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    df = pd.DataFrame(results).T[metrics]

    fig, ax = plt.subplots(figsize=(12, 6))
    df.plot(kind="bar", ax=ax, colormap="tab10", edgecolor="white")
    ax.set_title("Model Comparison", fontsize=16, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print(f"[evaluate] Model comparison saved.")
