"""
Concept drift simulation and detection.
Shows how fraud patterns evolve over time and how the model degrades.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import ks_2samp

cfg = OmegaConf.load("config.yaml")
PLOTS_DIR = Path(cfg.paths.plots_dir)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def simulate_drift(X: pd.DataFrame, y: pd.Series, n_windows: int, drift_start: int):
    """
    Split data into time windows and inject drift after drift_start.
    Simulates fraudsters adapting their behavior over time.
    """
    window_size = len(X) // n_windows
    windows = []

    for i in range(n_windows):
        start = i * window_size
        end = start + window_size
        X_w = X.iloc[start:end].copy()
        y_w = y.iloc[start:end].copy()

        if i >= drift_start:
            # Inject drift: shift fraud feature distributions
            fraud_idx = y_w[y_w == 1].index
            drift_strength = (i - drift_start + 1) * 0.15

            # Fraudsters change their patterns
            numeric_cols = X_w.select_dtypes(include=[np.number]).columns[:5]
            for col in numeric_cols:
                X_w.loc[fraud_idx, col] += (
                    X_w[col].std() * drift_strength * np.random.choice([-1, 1])
                )

        windows.append((X_w, y_w, i))

    return windows


def evaluate_drift(model, windows: list) -> pd.DataFrame:
    """Evaluate model performance across time windows."""
    results = []
    for X_w, y_w, window_idx in windows:
        if y_w.sum() == 0:
            continue
        try:
            probs = model.predict_proba(X_w)
            roc = roc_auc_score(y_w, probs)
            pr = average_precision_score(y_w, probs)
            results.append({
                "window": window_idx,
                "roc_auc": roc,
                "pr_auc": pr,
                "fraud_rate": y_w.mean(),
                "drifted": window_idx >= cfg.drift.drift_start_window,
            })
        except Exception:
            continue

    return pd.DataFrame(results)


def detect_drift_ks(X_ref: pd.DataFrame, X_new: pd.DataFrame,
                    threshold: float = 0.05) -> dict:
    """
    Kolmogorov-Smirnov test for feature distribution shift.
    Returns features that have drifted significantly.
    """
    drifted = {}
    for col in X_ref.columns:
        stat, p_value = ks_2samp(X_ref[col], X_new[col])
        if p_value < threshold:
            drifted[col] = {"ks_stat": stat, "p_value": p_value}
    return drifted


def plot_drift_analysis(drift_results: pd.DataFrame, name: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ["#c2410c" if d else "#1d4ed8" for d in drift_results["drifted"]]

    # ROC-AUC over time
    axes[0].bar(drift_results["window"], drift_results["roc_auc"],
                color=colors, edgecolor="white")
    axes[0].axvline(x=cfg.drift.drift_start_window - 0.5, color="red",
                    linestyle="--", lw=2, label="Drift starts")
    axes[0].set_xlabel("Time Window")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title(f"Model Performance Over Time — {name}", fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()

    # PR-AUC over time
    axes[1].plot(drift_results["window"], drift_results["pr_auc"],
                 marker="o", color="#c2410c", lw=2)
    axes[1].axvline(x=cfg.drift.drift_start_window - 0.5, color="red",
                    linestyle="--", lw=2, label="Drift starts")
    axes[1].fill_between(drift_results["window"], drift_results["pr_auc"],
                         alpha=0.2, color="#c2410c")
    axes[1].set_xlabel("Time Window")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_title(f"Precision-Recall AUC Over Time — {name}", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"drift_{name}.png", dpi=150)
    plt.close()
    print(f"[drift] Plot saved to {PLOTS_DIR}/drift_{name}.png")


def run_drift_analysis(model, X_test: pd.DataFrame, y_test: pd.Series, name: str):
    print(f"\n[drift] Running concept drift simulation for {name}...")
    windows = simulate_drift(
        X_test, y_test,
        cfg.drift.n_time_windows,
        cfg.drift.drift_start_window
    )
    results = evaluate_drift(model, windows)
    plot_drift_analysis(results, name)

    # KS test between pre-drift and post-drift
    pre_drift = pd.concat([w[0] for w in windows if w[2] < cfg.drift.drift_start_window])
    post_drift = pd.concat([w[0] for w in windows if w[2] >= cfg.drift.drift_start_window])
    drifted_features = detect_drift_ks(pre_drift, post_drift)

    print(f"[drift] {len(drifted_features)} features drifted significantly:")
    for feat, stats in list(drifted_features.items())[:10]:
        print(f"  {feat}: KS={stats['ks_stat']:.3f}, p={stats['p_value']:.4f}")

    results.to_csv(Path(cfg.paths.reports_dir) / f"drift_{name}.csv", index=False)
    return results
