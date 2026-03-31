"""
attack.py — Membership inference attack against FL models.

Demonstrates that DP-FedAvg reduces membership inference risk
compared to centralised training.

Attack: shadow model membership inference (Shokri et al., 2017)
  1. Train N shadow models mimicking the target's training procedure
  2. For each shadow model, record predictions on IN (train) and OUT (test) samples
  3. Train an attack classifier: IN vs OUT from prediction confidence
  4. Apply to target model → estimate if each sample was in training set

Key result: DP-FedAvg reduces attack AUC by making predictions
less confident on training data (noise prevents memorisation).

Relevance:
  CyberSG CRPO  — quantifying privacy guarantees of FL systems
  Prudential    — PDPA compliance: demonstrate personal data is protected
"""

from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from dataclasses import dataclass


@dataclass
class AttackResult:
    attack_auc:     float
    attack_acc:     float
    advantage:      float    # 2 * (attack_acc - 0.5), in [0, 1]
    tp: int; fp: int; tn: int; fn: int


class MembershipInferenceAttack:
    """
    Shadow model membership inference attack.

    The attacker:
      - Knows the model architecture and training procedure
      - Has access to model predictions (black-box)
      - Does NOT have access to training data

    Lower attack AUC → better privacy.
    AUC = 0.5 → perfect privacy (random guessing)
    AUC = 1.0 → complete privacy failure
    """

    def __init__(self, n_shadow: int = 8, seed: int = 42):
        self.n_shadow = n_shadow
        self.rng      = np.random.default_rng(seed)
        self._attack_clf = None

    def _confidence_features(self, predictions: np.ndarray,
                               n_classes: int = 6) -> np.ndarray:
        """
        Extract confidence features for the attack classifier.
        Works with hard predictions (logit scores) or probabilities.
        """
        if predictions.ndim == 1:
            # Hard labels → one-hot confidence (worst case for attacker)
            proba = np.eye(n_classes)[predictions.astype(int)]
        else:
            proba = predictions

        max_conf  = proba.max(axis=1, keepdims=True)
        entropy   = -(proba * np.log2(proba + 1e-9)).sum(axis=1, keepdims=True)
        gap       = np.sort(proba, axis=1)[:, -1:] - np.sort(proba, axis=1)[:, -2:-1]

        return np.hstack([proba, max_conf, entropy, gap])

    def fit(self, X: np.ndarray, y: np.ndarray,
            target_procedure, n_classes: int = 6):
        """
        Train shadow models and fit the attack classifier.

        target_procedure: callable(X_train, y_train) → predict_fn
          Returns a function that given X returns confidence scores or labels.
        """
        feat_in, feat_out = [], []

        for i in range(self.n_shadow):
            n = len(X)
            in_idx  = self.rng.choice(n, size=n//2, replace=False)
            out_mask = np.ones(n, dtype=bool)
            out_mask[in_idx] = False

            X_in,  y_in  = X[in_idx],        y[in_idx]
            X_out, y_out = X[out_mask],       y[out_mask]

            predict_fn = target_procedure(X_in, y_in)

            feat_in.append( self._confidence_features(predict_fn(X_in),  n_classes))
            feat_out.append(self._confidence_features(predict_fn(X_out), n_classes))

        F  = np.vstack(feat_in + feat_out)
        L  = np.array([1]*sum(len(f) for f in feat_in) +
                       [0]*sum(len(f) for f in feat_out))

        self._attack_clf = RandomForestClassifier(
            n_estimators=50, random_state=42
        ).fit(F, L)
        self._n_classes = n_classes
        return self

    def evaluate(self, target_predict_fn,
                  X_train: np.ndarray, X_test: np.ndarray) -> AttackResult:
        """
        Run the attack against a target model.
        Returns AttackResult with AUC and advantage metrics.
        """
        feat_in  = self._confidence_features(target_predict_fn(X_train),
                                              self._n_classes)
        feat_out = self._confidence_features(target_predict_fn(X_test),
                                              self._n_classes)

        F = np.vstack([feat_in, feat_out])
        L = np.array([1]*len(feat_in) + [0]*len(feat_out))
        proba = self._attack_clf.predict_proba(F)[:, 1]
        preds = (proba >= 0.5).astype(int)

        tp = int(np.sum((L == 1) & (preds == 1)))
        fp = int(np.sum((L == 0) & (preds == 1)))
        tn = int(np.sum((L == 0) & (preds == 0)))
        fn = int(np.sum((L == 1) & (preds == 0)))

        auc = float(roc_auc_score(L, proba))
        acc = float(np.mean(preds == L))

        return AttackResult(
            attack_auc=auc, attack_acc=acc,
            advantage=2 * (acc - 0.5),
            tp=tp, fp=fp, tn=tn, fn=fn,
        )
