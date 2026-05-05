"""
Final ensemble combining supervised + anomaly + graph models.
Weighted voting with cost-optimized threshold.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from omegaconf import OmegaConf
from .supervised import SupervisedEnsemble, find_optimal_threshold
from .anomaly import IsolationForestDetector, AutoencoderDetector
from .graph import GraphFraudDetector

cfg = OmegaConf.load("config.yaml")
MODELS_DIR = Path(cfg.paths.models_dir)


class FraudEnsemble:
    def __init__(self, name: str = "creditcard"):
        self.name = name
        self.supervised = None
        self.iso_forest = None
        self.autoencoder = None
        self.graph = None
        self.threshold = 0.5
        self.weights = cfg.ensemble.weights

    def fit(self, data: dict):
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        input_dim = X_train.shape[1]

        print(f"\n[ensemble] Training supervised models...")
        self.supervised = SupervisedEnsemble(self.name)
        self.supervised.fit(X_train, y_train, X_val, y_val)

        print(f"\n[ensemble] Training Isolation Forest...")
        self.iso_forest = IsolationForestDetector(self.name)
        self.iso_forest.fit(X_train)

        print(f"\n[ensemble] Training Autoencoder...")
        self.autoencoder = AutoencoderDetector(input_dim, self.name)
        # Pass only legitimate samples to autoencoder
        legit_mask = y_train.values == 0
        X_train_legit = X_train[legit_mask].reset_index(drop=True)
        self.autoencoder.fit(X_train_legit, X_val, y_val)

        print(f"\n[ensemble] Training Graph model...")
        self.graph = GraphFraudDetector(input_dim, self.name)
        self.graph.fit(X_train, y_train, X_val, y_val)

        # Optimize final ensemble threshold
        print(f"\n[ensemble] Optimizing final threshold...")
        val_probs = self.predict_proba(X_val)
        self.threshold, cost = find_optimal_threshold(y_val.values, val_probs)
        print(f"[ensemble] Final threshold: {self.threshold:.2f} | Cost: ${cost:,.0f}")

        joblib.dump({"threshold": self.threshold, "name": self.name},
                    MODELS_DIR / f"ensemble_{self.name}_meta.pkl")
        print(f"[ensemble] threshold={self.threshold:.2f} saved.")

    def predict_proba(self, X) -> np.ndarray:
        w = self.weights
        total_w = w.xgboost + w.lightgbm + w.random_forest + w.isolation_forest + w.autoencoder

        p_sup = self.supervised.predict_proba(X)
        p_iso = self.iso_forest.predict_proba(X)
        p_ae = self.autoencoder.predict_proba(X)
        p_graph = self.graph.predict_proba(X)

        # Supervised models share their weight pool
        sup_w = (w.xgboost + w.lightgbm + w.random_forest) / total_w
        iso_w = w.isolation_forest / total_w
        ae_w = w.autoencoder / total_w
        graph_w = 0.05  # reduced — graph has high recall but low precision

        # Renormalize
        total = sup_w + iso_w + ae_w + graph_w
        return (sup_w * p_sup + iso_w * p_iso +
                ae_w * p_ae + graph_w * p_graph) / total

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def predict_with_explanation(self, X) -> dict:
        """Returns prediction + individual model scores for explainability."""
        return {
            "ensemble_prob": self.predict_proba(X),
            "supervised_prob": self.supervised.predict_proba(X),
            "isolation_forest_prob": self.iso_forest.predict_proba(X),
            "autoencoder_prob": self.autoencoder.predict_proba(X),
            "graph_prob": self.graph.predict_proba(X),
            "prediction": self.predict(X),
        }
