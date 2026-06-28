from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import CountriesDataset, split_to_tensors
from .metrics import binary_metrics, transitivity_consistency
from .models import DistMult, SimpleGCNLinkPredictor, QDKG


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_edge_index(dataset: CountriesDataset) -> torch.Tensor:
    edges = [(h, t) for h, _, t in dataset.train_pos]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _path_support(dataset: CountriesDataset, triples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    known = set(map(tuple, dataset.train_pos))
    supports, contradictions = [], []
    for h, r, t in triples.tolist():
        support = 0.0
        if h in dataset.country_ids and t in dataset.region_ids:
            for mid in dataset.subregion_ids:
                if (h, r, mid) in known and (mid, r, t) in known:
                    support = 1.0; break
        # contradiction proxy: entity type mismatch for country->country or region->country LocatedIn
        contradiction = 1.0 if (h in dataset.region_ids and t in dataset.country_ids) or h == t else 0.0
        supports.append(support); contradictions.append(contradiction)
    return torch.tensor(supports, dtype=torch.float32), torch.tensor(contradictions, dtype=torch.float32)


def evaluate(model, dataset: CountriesDataset, split: str, kind: str) -> Dict[str, float]:
    triples, labels = split_to_tensors(dataset, split)
    with torch.no_grad():
        if kind == "gcn":
            logits = model(triples, make_edge_index(dataset))
        elif kind == "qdkg":
            support, contra = _path_support(dataset, triples)
            logits = model(triples, support, contra)
        else:
            logits = model(triples)
        probs = torch.sigmoid(logits).cpu().numpy()
        labels_np = labels.cpu().numpy()
        loss = F.binary_cross_entropy(torch.tensor(probs), labels).item()
    m = binary_metrics(labels_np, probs)
    pred_pos = [tuple(tri.tolist()) for tri, p in zip(triples, probs) if p >= 0.5]
    m["consistency"] = transitivity_consistency(pred_pos, dataset.train_pos + dataset.valid_pos + dataset.test_pos, dataset.country_ids, dataset.region_ids)
    m["loss"] = float(loss)
    return m


def train_model(kind: str, dataset: CountriesDataset, epochs: int = 120, lr: float = 0.03, seed: int = 7) -> Tuple[object, Dict[str, Dict[str, float]]]:
    set_seed(seed)
    if kind == "distmult": model = DistMult(dataset.num_entities, dataset.num_relations)
    elif kind == "gcn": model = SimpleGCNLinkPredictor(dataset.num_entities, dataset.num_relations)
    elif kind == "qdkg": model = QDKG(dataset.num_entities, dataset.num_relations)
    else: raise ValueError(kind)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    triples, labels = split_to_tensors(dataset, "train")
    edge_index = make_edge_index(dataset)

    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        if kind == "gcn":
            logits = model(triples, edge_index)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        elif kind == "qdkg":
            support, contra = _path_support(dataset, triples)
            logits = model(triples, support, contra)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            # Add consistency regularizer on all closure edges.
            closure = torch.tensor(dataset.true_closure, dtype=torch.long)
            closure_support, _ = _path_support(dataset, closure)
            loss = loss + 0.20 * model.consistency_loss(closure, closure_support)
        else:
            logits = model(triples)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward(); opt.step()

    model.eval()
    metrics = {split: evaluate(model, dataset, split, kind) for split in ["train", "valid", "test"]}
    return model, metrics


def run_all(dataset: CountriesDataset, epochs: int, seed: int) -> Dict[str, Dict[str, Dict[str, float]]]:
    out = {}
    for kind in ["distmult", "gcn", "qdkg"]:
        _, m = train_model(kind, dataset, epochs=epochs, seed=seed)
        out[kind] = m
    return out


def save_metrics(metrics: Dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
