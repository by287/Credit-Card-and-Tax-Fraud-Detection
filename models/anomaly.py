"""
Anomaly detection models:
Isolation Forest + Autoencoder (PyTorch)
Catches unknown fraud patterns without labels.
"""

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

cfg = OmegaConf.load("config.yaml")
MODELS_DIR = Path(cfg.paths.models_dir)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Isolation Forest ──────────────────────────────────────────────────────────

class IsolationForestDetector:
    def __init__(self, name: str = "creditcard"):
        self.name = name
        self.model = IsolationForest(
            n_estimators=cfg.isolation_forest.n_estimators,
            contamination=cfg.isolation_forest.contamination,
            random_state=cfg.isolation_forest.random_state,
            n_jobs=-1,
        )

    def fit(self, X_train):
        print("  [isolation_forest] Training...")
        # Train only on legitimate transactions
        self.model.fit(X_train)
        joblib.dump(self, MODELS_DIR / f"isolation_forest_{self.name}.pkl")
        print(f"  [isolation_forest] Saved.")

    def predict_proba(self, X) -> np.ndarray:
        scores = self.model.decision_function(X)
        # Negative scores = more anomalous, positive = more normal
        # Clip and normalize to [0, 0.8] max to avoid dominating ensemble
        normalized = np.clip(-scores, 0, None)
        max_val = normalized.max()
        if max_val > 0:
            normalized = normalized / max_val * 0.8
        return normalized

    def predict(self, X) -> np.ndarray:
        # -1 = anomaly (fraud), 1 = normal
        raw = self.model.predict(X)
        return (raw == -1).astype(int)

    @classmethod
    def load(cls, name: str):
        return joblib.load(MODELS_DIR / f"isolation_forest_{name}.pkl")


# ── Autoencoder ───────────────────────────────────────────────────────────────

class AutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list):
        super().__init__()
        # Encoder
        enc_layers = []
        in_dim = input_dim
        for h in hidden_dims[:len(hidden_dims)//2 + 1]:
            enc_layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.1)]
            in_dim = h
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder
        dec_layers = []
        for h in hidden_dims[len(hidden_dims)//2 + 1:]:
            dec_layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.1)]
            in_dim = h
        dec_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    def __init__(self, input_dim: int, name: str = "creditcard"):
        self.name = name
        self.input_dim = input_dim
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoencoderNet(input_dim, list(cfg.autoencoder.hidden_dims)).to(self.device)
        self.threshold = None

    def fit(self, X_train: pd.DataFrame, X_val: pd.DataFrame, y_val: pd.Series):
        print(f"  [autoencoder] Training on {self.device} (legitimate samples only)...")
        X_legit = X_train  # ensemble already filters to legit-only before calling

        X_tensor = torch.FloatTensor(X_legit.values).to(self.device)
        dataset = TensorDataset(X_tensor, X_tensor)
        loader = DataLoader(dataset, batch_size=cfg.autoencoder.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.autoencoder.learning_rate)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

        for epoch in tqdm(range(cfg.autoencoder.epochs), desc="  Autoencoder"):
            self.model.train()
            epoch_loss = 0
            for batch_x, _ in loader:
                optimizer.zero_grad()
                recon = self.model(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            scheduler.step(epoch_loss)

        # Set threshold from validation set
        val_errors = self._reconstruction_errors(X_val.values)
        self.threshold = np.percentile(val_errors, cfg.autoencoder.threshold_percentile)
        print(f"  [autoencoder] Threshold set at {self.threshold:.4f} "
              f"(p{cfg.autoencoder.threshold_percentile})")

        torch.save(self.model.state_dict(), MODELS_DIR / f"autoencoder_{self.name}.pt")
        joblib.dump({"threshold": self.threshold, "input_dim": self.input_dim,
                     "name": self.name}, MODELS_DIR / f"autoencoder_{self.name}_meta.pkl")
        print(f"  [autoencoder] Saved.")

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            recon = self.model(X_t)
            errors = torch.mean((X_t - recon) ** 2, dim=1).cpu().numpy()
        return errors

    def predict_proba(self, X) -> np.ndarray:
        errors = self._reconstruction_errors(
            X.values if isinstance(X, pd.DataFrame) else X
        )
        # Normalize to [0,1]
        normalized = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)
        return normalized

    def predict(self, X) -> np.ndarray:
        errors = self._reconstruction_errors(
            X.values if isinstance(X, pd.DataFrame) else X
        )
        return (errors > self.threshold).astype(int)

    @classmethod
    def load(cls, name: str):
        meta = joblib.load(MODELS_DIR / f"autoencoder_{name}_meta.pkl")
        detector = cls(meta["input_dim"], meta["name"])
        detector.model.load_state_dict(
            torch.load(MODELS_DIR / f"autoencoder_{name}.pt",
                       map_location=detector.device)
        )
        detector.threshold = meta["threshold"]
        return detector
