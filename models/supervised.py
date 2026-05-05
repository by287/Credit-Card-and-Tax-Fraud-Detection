"""
Supervised fraud detection models:
XGBoost + LightGBM + Random Forest ensemble with threshold optimization.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

cfg = OmegaConf.load("config.yaml")
MODELS_DIR = Path(cfg.paths.models_dir)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_xgboost():
    return XGBClassifier(
        n_estimators=cfg.xgboost.n_estimators,
        max_depth=cfg.xgboost.max_depth,
        learning_rate=cfg.xgboost.learning_rate,
        subsample=cfg.xgboost.subsample,
        colsample_bytree=cfg.xgboost.colsample_bytree,
        scale_pos_weight=cfg.xgboost.scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=cfg.xgboost.early_stopping_rounds,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def build_lightgbm():
    return LGBMClassifier(
        n_estimators=cfg.lightgbm.n_estimators,
        max_depth=cfg.lightgbm.max_depth,
        learning_rate=cfg.lightgbm.learning_rate,
        num_leaves=cfg.lightgbm.num_leaves,
        subsample=cfg.lightgbm.subsample,
        colsample_bytree=cfg.lightgbm.colsample_bytree,
        class_weight=cfg.lightgbm.class_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=cfg.random_forest.n_estimators,
        max_depth=cfg.random_forest.max_depth,
        class_weight=cfg.random_forest.class_weight,
        random_state=42,
        n_jobs=cfg.random_forest.n_jobs,
    )


def find_optimal_threshold(y_true, y_prob):
    """
    Find threshold that minimizes business cost:
    FN cost = $500 (missed fraud), FP cost = $10 (false alarm)
    """
    fn_cost = cfg.cost.false_negative_cost
    fp_cost = cfg.cost.false_positive_cost
    thresholds = np.arange(0.01, 0.99, 0.01)
    best_thresh, best_cost = 0.5, float("inf")

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        fn = ((preds == 0) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = cost
            best_thresh = t

    return best_thresh, best_cost


class SupervisedEnsemble:
    def __init__(self, name: str = "creditcard"):
        self.name = name
        self.xgb = build_xgboost()
        self.lgbm = build_lightgbm()
        self.rf = build_random_forest()
        self.threshold = 0.5
        self.weights = [
            cfg.ensemble.weights.xgboost,
            cfg.ensemble.weights.lightgbm,
            cfg.ensemble.weights.random_forest,
        ]
        # Normalize weights to sum to 1
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

    def fit(self, X_train, y_train, X_val, y_val):
        print(f"  [supervised] Training XGBoost...")
        self.xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        print(f"  [supervised] Training LightGBM...")
        self.lgbm.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
        )
        print(f"  [supervised] Training Random Forest...")
        self.rf.fit(X_train, y_train)

        # Find optimal threshold on validation set
        val_probs = self.predict_proba(X_val)
        self.threshold, cost = find_optimal_threshold(y_val.values, val_probs)
        print(f"  [supervised] Optimal threshold: {self.threshold:.2f} | Business cost: ${cost:,.0f}")

        # Save models
        joblib.dump(self, MODELS_DIR / f"supervised_{self.name}.pkl")
        print(f"  [supervised] Saved to {MODELS_DIR}/supervised_{self.name}.pkl")

    def predict_proba(self, X) -> np.ndarray:
        p_xgb = self.xgb.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm.predict_proba(X)[:, 1]
        p_rf = self.rf.predict_proba(X)[:, 1]
        return (self.weights[0] * p_xgb +
                self.weights[1] * p_lgbm +
                self.weights[2] * p_rf)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    @classmethod
    def load(cls, name: str):
        return joblib.load(MODELS_DIR / f"supervised_{name}.pkl")
