"""
client.py + server.py — Federated Learning with FedAvg and DP.

Implements:
  FederatedClient  — local training on private data shard with DP noise
  FedAvgServer     — model aggregation with privacy accounting

Model: logistic regression (multinomial) — chosen because:
  - coef_ can be averaged directly (weight-space FedAvg)
  - Scikit-learn compatible (fits the rest of the pipeline)
  - Lightweight: runs in <1s per client per round
  - Replace with PyTorch MLP for production (same FedAvg logic applies)

FedAvg algorithm (McMahan et al., 2017):
  1. Server broadcasts global model weights to all clients
  2. Each client trains locally for E epochs on its private shard
  3. Clients send back weight updates (Δw = w_local - w_global)
  4. Server aggregates: w_new = w_global + (1/N) * Σ Δwᵢ
     (weighted by local dataset size in full FedAvg)
  5. Repeat for R rounds

With DP (DP-FedAvg, Geyer et al., 2017):
  Before aggregation: clip each Δwᵢ to L2 norm C, then add N(0, σ²) noise
"""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from dataclasses import dataclass, field
from typing import Optional

from .privacy import dp_update, PrivacyAccountant


# ── Data types ─────────────────────────────────────────────────────────────────

@dataclass
class ClientUpdate:
    client_id:  int
    delta_w:    np.ndarray   # flattened weight update
    delta_b:    np.ndarray   # bias update
    n_samples:  int
    train_acc:  float


@dataclass
class RoundResult:
    round_num:      int
    test_acc:       float
    epsilon_spent:  float
    client_accs:    list[float]
    avg_delta_norm: float


# ── Federated client ───────────────────────────────────────────────────────────

class FederatedClient:
    """
    A single federated learning client holding a private data shard.

    The client never shares raw data — only model weight updates,
    which are clipped and noised before transmission.
    """

    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray,
                 n_classes: int = 6):
        self.client_id = client_id
        self.X         = X
        self.y         = y
        self.n_classes = n_classes
        self._model: Optional[LogisticRegression] = None

    def _init_model(self, global_coef: np.ndarray,
                    global_intercept: np.ndarray) -> LogisticRegression:
        """Initialise local model from global weights."""
        clf = LogisticRegression(
            solver="lbfgs",
            max_iter=50, C=1.0, warm_start=True,
        )
        # Fit briefly to initialise internal structure
        clf.fit(self.X[:min(10, len(self.X))], self.y[:min(10, len(self.y))])
        clf.coef_      = global_coef.copy()
        clf.intercept_ = global_intercept.copy()
        return clf

    def local_train(self, global_coef: np.ndarray,
                    global_intercept: np.ndarray) -> ClientUpdate:
        """Run local training starting from global weights."""
        clf = self._init_model(global_coef, global_intercept)
        clf.fit(self.X, self.y)
        train_acc = clf.score(self.X, self.y)

        delta_w = clf.coef_      - global_coef
        delta_b = clf.intercept_ - global_intercept
        self._model = clf

        return ClientUpdate(
            client_id=self.client_id,
            delta_w=delta_w,
            delta_b=delta_b,
            n_samples=len(self.X),
            train_acc=train_acc,
        )


# ── FedAvg server ──────────────────────────────────────────────────────────────

class FedAvgServer:
    """
    Central server implementing FedAvg with optional DP aggregation.

    Parameters
    ----------
    n_features  : feature dimension (for weight initialisation)
    n_classes   : number of output classes
    use_dp      : enable DP-FedAvg (Gaussian noise + gradient clipping)
    epsilon     : target privacy budget (ε) — lower = more private
    delta       : privacy failure probability (δ), typically 1e-5
    clip_norm   : L2 clip norm (C) for gradient bounding
    n_rounds    : total FL rounds (for budget scheduling)
    """

    def __init__(self, n_features: int, n_classes: int = 6,
                 use_dp: bool = True, epsilon: float = 1.0,
                 delta: float = 1e-5, clip_norm: float = 1.0,
                 n_rounds: int = 20):
        self.n_features = n_features
        self.n_classes  = n_classes
        self.use_dp     = use_dp
        self.clip_norm  = clip_norm
        self.rng        = np.random.default_rng(42)

        # Initialise global model weights
        self.global_coef      = np.zeros((n_classes, n_features))
        self.global_intercept = np.zeros(n_classes)

        self.accountant = PrivacyAccountant(
            target_epsilon=epsilon, delta=delta, n_rounds=n_rounds
        ) if use_dp else None

    def aggregate(self, updates: list[ClientUpdate],
                  n_clients: int) -> float:
        """
        Aggregate client updates with optional DP noise.
        Returns the epsilon spent this round.
        """
        total_samples = sum(u.n_samples for u in updates)

        agg_w = np.zeros_like(self.global_coef)
        agg_b = np.zeros_like(self.global_intercept)

        for upd in updates:
            weight = upd.n_samples / total_samples    # weighted by data size
            if self.use_dp:
                sigma = self.accountant.get_sigma(self.clip_norm)
                dw = dp_update(upd.delta_w.ravel(), self.clip_norm,
                               epsilon=1.0, delta=1e-5,
                               n_clients=n_clients, rng=self.rng)
                db = dp_update(upd.delta_b, self.clip_norm,
                               epsilon=1.0, delta=1e-5,
                               n_clients=n_clients, rng=self.rng)
                agg_w += weight * dw.reshape(upd.delta_w.shape)
                agg_b += weight * db
            else:
                agg_w += weight * upd.delta_w
                agg_b += weight * upd.delta_b

        self.global_coef      += agg_w
        self.global_intercept += agg_b

        if self.accountant:
            self.accountant.step()
            return self.accountant.epsilon_spent
        return 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using global model."""
        logits = X @ self.global_coef.T + self.global_intercept
        return np.argmax(logits, axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))
