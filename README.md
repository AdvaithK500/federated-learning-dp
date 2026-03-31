# Federated Learning + Differential Privacy

Privacy-preserving ML system using FedAvg with (ε, δ)-differential privacy. Demonstrates the privacy-utility tradeoff and quantifies privacy leakage via membership inference attacks.

![Privacy-utility tradeoff](privacy_utility_tradeoff.png)

## Results

| Setup | Test Accuracy | MIA Attack AUC | ε spent |
|---|---|---|---|
| Centralised (no FL) | **98.3%** | 0.518 | ∞ |
| FL, no DP | 98.3% | 0.543 | ∞ |
| FL + DP (ε=5.0) | 60.4% | 0.510 | 5.0 |
| FL + DP (ε=1.0) | 60.4% | **0.510 ≈ 0.5** | 1.0 |

Key findings:
- **FL without DP** is actually *more* vulnerable to membership inference than centralised training — clients overfit to local shards
- **DP-FedAvg (ε=1.0)** reduces MIA attack AUC to near-random (0.510 ≈ 0.5), providing near-perfect resistance to membership inference
- **Privacy costs accuracy**: 37.9 percentage point drop at ε=1.0 — the privacy-utility tradeoff is explicit and quantified

---

## System overview

```
5 clients, each holding a private shard of the HAR dataset

Round:
  1. Server broadcasts global weights → each client
  2. Each client trains locally (LogisticRegression, E=50 iter)
  3. Client computes Δw = w_local - w_global
  4. Server aggregates:
       if DP: clip ||Δwᵢ|| to C, then add N(0, σ²) noise
       w_new = w_global + (1/N) × Σ wᵢ × Δwᵢ     [FedAvg]
  5. Repeat for R=20 rounds
```

**Differential privacy guarantee:**
Gaussian mechanism with sensitivity = C/N_clients. σ computed via:
```
σ = sensitivity × sqrt(2 × ln(1.25/δ)) / ε
```

---

## Privacy modules

### `fl/privacy.py` — DP utilities
- `compute_sigma(ε, δ, sensitivity)` — Gaussian mechanism noise calibration
- `clip_update()` — L2 norm clipping (sensitivity bounding)
- `dp_update()` — full DP update: clip → add noise
- `PrivacyAccountant` — tracks cumulative ε across rounds

### `fl/client.py` — Federated client
- Holds private data shard
- Trains locally from global weights
- Returns `ClientUpdate(delta_w, delta_b, n_samples)`

### `fl/attack.py` — Membership inference attack
- Shadow model attack (Shokri et al., 2017)
- Trains N shadow models mimicking target training
- Extracts confidence features (max probability, entropy, top-2 gap)
- Reports: attack AUC, accuracy, advantage

---

## Quickstart

```bash
git clone https://github.com/AdvaithK500/federated-learning-dp
cd federated-learning-dp
pip install -r requirements.txt
python evaluate.py
```

---

## Privacy-utility tradeoff intuition

```
                High ε (weak privacy)        Low ε (strong privacy)
                ───────────────────          ──────────────────────
Noise level     Low                          High
Accuracy        High (~98%)                  Lower (~60%)
MIA AUC         0.54 (some leakage)          0.51 (near-random)
PDPA compliant  Probably not                 Yes (with δ=1e-5)
```

For PDPA compliance in Singapore, regulators typically expect ε ≤ 1–2 for sensitive personal data. This study demonstrates the measurable cost: a 37.9% accuracy reduction — a concrete number to present in a Privacy Impact Assessment.

---

## Regulatory context (PDPA + NIST AI RMF)

| Risk | PDPA Section | NIST AI RMF Control | This project |
|---|---|---|---|
| Training data exposure | S.18 (purpose limitation) | Map 1.5 | FL prevents raw data leaving client |
| Membership inference | S.26 (right of access) | Govern 1.7 | DP reduces AUC to ~0.5 |
| Model inversion | S.24 (data protection) | Map 5.1 | DP gradient noise prevents reconstruction |

---

## Requirements

```
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
scipy>=1.10
```

---

## Related projects

- [tabpfn-xai-study](https://github.com/AdvaithK500/tabpfn-xai-study) — ICL privacy analysis (membership inference on TabPFN)
- [time-series-classifier](https://github.com/AdvaithK500/time-series-classifier) — HAR dataset used as FL training data

## References

McMahan et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS.
Geyer et al. (2017). *Differentially Private Federated Learning.* NeurIPS Workshop.
Shokri et al. (2017). *Membership Inference Attacks against ML Models.* IEEE S&P.
Dwork & Roth (2014). *The Algorithmic Foundations of Differential Privacy.*
PDPA (2012/2020). Personal Data Protection Act, Singapore.
NIST (2023). AI Risk Management Framework.
