"""
Graph-based fraud detection using GraphSAGE.
Models transaction relationships as a network — fraudsters cluster together.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import joblib
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

cfg = OmegaConf.load("config.yaml")
MODELS_DIR = Path(cfg.paths.models_dir)

try:
    from torch_geometric.nn import SAGEConv
    from torch_geometric.data import Data
    GEO_AVAILABLE = True
except ImportError:
    GEO_AVAILABLE = False
    print("[graph] torch_geometric not available — using fallback GNN.")


class SAGEFraudNet(torch.nn.Module):
    def __init__(self, in_channels: int, hidden: int, out_channels: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.conv3 = SAGEConv(hidden, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)


class FallbackGNN(torch.nn.Module):
    """Simple MLP fallback when torch_geometric is not available."""
    def __init__(self, in_channels: int, hidden: int, out_channels: int, dropout: float):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_channels, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, out_channels),
        )

    def forward(self, x, edge_index=None):
        return F.log_softmax(self.net(x), dim=1)


def build_transaction_graph(X: pd.DataFrame, k: int = 10):
    """
    Build a k-NN graph where similar transactions are connected.
    Fraudsters tend to cluster with other fraudsters in feature space.
    """
    print(f"  [graph] Building k={k} nearest neighbor graph...")
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree", n_jobs=-1)
    nbrs.fit(X.values)
    distances, indices = nbrs.kneighbors(X.values)

    # Build edge list
    src, dst = [], []
    for i, neighbors in enumerate(indices):
        for j in neighbors[1:]:  # skip self
            src.append(i)
            dst.append(j)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    print(f"  [graph] {len(src)} edges for {len(X)} nodes")
    return edge_index


class GraphFraudDetector:
    def __init__(self, input_dim: int, name: str = "creditcard"):
        self.name = name
        self.input_dim = input_dim
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        hidden = cfg.graph.hidden_channels

        if GEO_AVAILABLE:
            self.model = SAGEFraudNet(input_dim, hidden, 2, cfg.graph.dropout).to(self.device)
        else:
            self.model = FallbackGNN(input_dim, hidden, 2, cfg.graph.dropout).to(self.device)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame, y_val: pd.Series):
        print(f"  [graph] Training GraphSAGE on {self.device}...")

        # Subsample for graph construction (full graph too large for memory)
        max_nodes = min(20000, len(X_train))
        idx = np.random.choice(len(X_train), max_nodes, replace=False)
        X_sub = X_train.iloc[idx].reset_index(drop=True)
        y_sub = y_train.iloc[idx].reset_index(drop=True)

        x = torch.FloatTensor(X_sub.values).to(self.device)
        y = torch.LongTensor(y_sub.values).to(self.device)

        if GEO_AVAILABLE:
            edge_index = build_transaction_graph(X_sub).to(self.device)
            data = Data(x=x, edge_index=edge_index, y=y)
        else:
            data = type("Data", (), {"x": x, "y": y, "edge_index": None})()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.graph.lr)
        # Class weights for imbalance
        fraud_weight = (y_sub == 0).sum() / (y_sub == 1).sum()
        weight = torch.FloatTensor([1.0, fraud_weight]).to(self.device)

        best_loss = float("inf")
        for epoch in tqdm(range(cfg.graph.epochs), desc="  GraphSAGE"):
            self.model.train()
            optimizer.zero_grad()
            if GEO_AVAILABLE:
                out = self.model(data.x, data.edge_index)
            else:
                out = self.model(data.x)
            loss = F.nll_loss(out, data.y, weight=weight)
            loss.backward()
            optimizer.step()
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(self.model.state_dict(),
                           MODELS_DIR / f"graph_{self.name}_best.pt")

        # Load best
        self.model.load_state_dict(
            torch.load(MODELS_DIR / f"graph_{self.name}_best.pt",
                       map_location=self.device)
        )
        joblib.dump({"input_dim": self.input_dim, "name": self.name},
                    MODELS_DIR / f"graph_{self.name}_meta.pkl")
        print(f"  [graph] Saved. Best loss: {best_loss:.4f}")

    def predict_proba(self, X) -> np.ndarray:
        self.model.eval()
        x = torch.FloatTensor(
            X.values if isinstance(X, pd.DataFrame) else X
        ).to(self.device)
        with torch.no_grad():
            if GEO_AVAILABLE and len(x) > 10:
                edge_index = build_transaction_graph(
                    pd.DataFrame(x.cpu().numpy()), k=5
                ).to(self.device)
                out = self.model(x, edge_index)
            else:
                # For small batches — return neutral score, graph needs population context
                out = torch.nn.functional.log_softmax(
                    torch.zeros(len(x), 2).to(self.device), dim=1
                )
        probs = torch.exp(out)[:, 1].cpu().numpy()
        return probs

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    @classmethod
    def load(cls, name: str):
        meta = joblib.load(MODELS_DIR / f"graph_{name}_meta.pkl")
        detector = cls(meta["input_dim"], meta["name"])
        detector.model.load_state_dict(
            torch.load(MODELS_DIR / f"graph_{name}_best.pt",
                       map_location=detector.device)
        )
        return detector
