# Quantum Circuit Reasoning Models: Q-DKG Reproduction Repo

## Andrew Kiruluta, UC Berkeley, CA. Feb 2026.

This repository implements a compact, reproducible version of the algorithm proposed in **Integrating Quantum Circuit Reasoning into Large-Scale Neurosymbolic AI Architectures**.

The paper proposes a hybrid neurosymbolic architecture in which classical graph models retrieve/embed local knowledge graph neighborhoods, then a Quantum Circuit Reasoning Model (QCRM) refines predictions by enforcing logical consistency through parameterized rotations, phase penalties, and measurement. This repo focuses on the paper's first architecture: **Quantum-Enhanced Differentiable Knowledge Graph (Q-DKG)**.

## What is implemented

- A standard Countries-style relational reasoning benchmark with transitive `LocatedIn` rules and configurable injected training noise.
- Classical baselines:
  - DistMult-style embedding link predictor.
  - GCN-style link predictor.
- Hybrid Q-DKG model:
  - Classical embeddings for entities and relations.
  - A differentiable transduction interface from embeddings to quantum gate parameters.
  - A small simulated QCRM circuit with feature-conditioned rotations, soft implication behavior, phase penalties, and Pauli-Z readout.
  - A hybrid loss with link prediction BCE plus a differentiable consistency regularizer.
- Training/validation/test metric generation.
- Saved metrics under `results/metrics.json`.

## Repository layout

```text
qcrm_repo/
  qcrm/
    data.py              # Countries-style benchmark generation
    metrics.py           # AUC-PR, accuracy, consistency metrics
    models.py            # DistMult, GCN, Q-DKG/QCRM models
    train.py             # Training and evaluation loops
  scripts/
    train_qdkg.py        # Main experiment runner
    inspect_metrics.py   # Pretty-print saved metrics
  data/
    countries_tiny.json  # Generated benchmark snapshot
  results/
    metrics.json         # Reproduced train/validation/test metrics
  README.md
  requirements.txt
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_qdkg.py --epochs 120 --noise 0.10 --seed 7
python scripts/inspect_metrics.py
```

The code uses PyTorch only; no quantum hardware is required. The QCRM circuit is simulated with differentiable tensor operations.

## Benchmark

The benchmark is a small Countries-style knowledge graph. Entities are countries, subregions, and regions. Relations include:

- `LocatedIn(country, subregion)`
- `LocatedIn(subregion, region)`
- derived transitive targets `LocatedIn(country, region)`

The model must recover held-out country-to-region triples despite noisy training edges. This mirrors the paper's simulation setup: link prediction on a noisy symbolic graph where transitivity is the key reasoning rule.

## Metrics

The experiment reports:

- `auc_pr`: area under precision-recall curve.
- `accuracy`: thresholded link prediction accuracy.
- `consistency`: fraction of predicted country-to-region links that satisfy transitivity via an observed/predicted intermediate subregion path.
- `loss`: binary cross-entropy on the relevant split.

## Notes on fidelity to the paper

This is a reproducible engineering scaffold, not a claim of quantum speedup. It implements the paper's Q-DKG idea at small scale:

1. Classical embeddings produce candidate features.
2. A transduction MLP maps classical features to circuit parameters.
3. A simulated QCRM module applies parameterized rotations and a soft transitivity correction.
4. Pauli-Z-style readout produces link probabilities.
5. Training uses BCE plus logical consistency regularization.

The Q-GPS program synthesis architecture is documented conceptually in the paper but is not the focus of this runnable benchmark repo.

This repo is based on the following citation. Please cite this reference when using this repo in your work: https://www.researchgate.net/publication/399493876_Integrating_Quantum_Circuit_Reasoning_into_Large-Scale_Neurosymbolic_AI_Architectures?channel=doi&linkId=695d10c09aa6b4649dc89c42&showFulltext=true