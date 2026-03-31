"""
privacy.py — Differential Privacy utilities for federated learning.

Implements:
  - Gaussian mechanism for (ε, δ)-DP
  - Gradient clipping
  - Privacy budget accounting (moments accountant approximation)
  - Privacy-utility tradeoff analysis

Theory:
  A randomised mechanism M satisfies (ε, δ)-DP if for all datasets
  D, D' differing in one record, and all outputs S:
    P[M(D) ∈ S] ≤ exp(ε) · P[M(D') ∈ S] + δ

  Gaussian mechanism: add N(0, σ²I) noise where
    σ ≥ sensitivity * sqrt(2 * ln(1.25/δ)) / ε

  Sensitivity for FedAvg: the L2 norm of the model update is clipped
  to C before aggregation, so sensitivity = C/n_clients.

Relevance:
  CyberSG CRPO — privacy-preserving ML, MPC, federated learning
  Prudential    — PDPA compliance, Privacy Impact Assessments
"""

from __future__ import annotations
import numpy as np


def compute_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    """
    Compute Gaussian noise std σ for (ε, δ)-DP via Gaussian mechanism.

    σ = sensitivity × sqrt(2 × ln(1.25/δ)) / ε
    """
    if epsilon <= 0 or delta <= 0:
        raise ValueError("epsilon and delta must be positive")
    return sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon


def clip_update(update: np.ndarray, clip_norm: float) -> np.ndarray:
    """Clip a model update to L2 norm C (sensitivity bounding)."""
    l2 = np.linalg.norm(update)
    if l2 > clip_norm:
        return update * (clip_norm / l2)
    return update.copy()


def add_gaussian_noise(update: np.ndarray, sigma: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Add calibrated Gaussian noise to a clipped model update."""
    return update + rng.normal(0, sigma, update.shape)


def dp_update(update: np.ndarray, clip_norm: float, epsilon: float,
              delta: float, n_clients: int,
              rng: np.random.Generator) -> np.ndarray:
    """
    Full DP update: clip → add noise.
    Sensitivity for FedAvg = clip_norm / n_clients.
    """
    sensitivity = clip_norm / n_clients
    sigma  = compute_sigma(epsilon, delta, sensitivity)
    clipped = clip_update(update, clip_norm)
    return add_gaussian_noise(clipped, sigma, rng)


def privacy_budget_per_round(epsilon_total: float, delta: float,
                              n_rounds: int) -> float:
    """
    Simple composition: epsilon per round = epsilon_total / sqrt(n_rounds)
    (advanced composition theorem, approximate).
    """
    return epsilon_total / np.sqrt(n_rounds)


def compute_epsilon_rdp(sigma: float, sensitivity: float,
                         n_steps: int, delta: float) -> float:
    """
    Approximate ε from Rényi DP via moments accountant.
    Uses order α=2 approximation (underestimates true ε).
    """
    if sigma <= 0:
        return float("inf")
    q   = sensitivity / sigma
    eps_rdp = n_steps * (q**2) / (2 * sigma**2)
    eps_dp  = eps_rdp + np.sqrt(2 * eps_rdp * np.log(1 / delta))
    return float(eps_dp)


class PrivacyAccountant:
    """
    Tracks cumulative privacy budget across FL rounds.

    Usage:
        acc = PrivacyAccountant(target_epsilon=1.0, delta=1e-5)
        for round in range(n_rounds):
            sigma = acc.get_sigma(clip_norm=1.0)
            # ... train with DP noise sigma ...
            acc.step()
        print(f"Final epsilon: {acc.epsilon_spent:.3f}")
    """

    def __init__(self, target_epsilon: float, delta: float = 1e-5,
                 n_rounds: int = 50):
        self.target_epsilon = target_epsilon
        self.delta          = delta
        self.n_rounds       = n_rounds
        self.round          = 0

    def get_sigma(self, clip_norm: float) -> float:
        """Compute noise std needed to stay within budget."""
        eps_per_round = self.target_epsilon / np.sqrt(self.n_rounds)
        return compute_sigma(eps_per_round, self.delta, clip_norm)

    def step(self):
        self.round += 1

    @property
    def epsilon_spent(self) -> float:
        eps_per_round = self.target_epsilon / np.sqrt(self.n_rounds)
        return eps_per_round * np.sqrt(self.round)

    @property
    def budget_remaining(self) -> float:
        return max(0.0, self.target_epsilon - self.epsilon_spent)
