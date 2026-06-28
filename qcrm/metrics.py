from __future__ import annotations

from typing import Dict, Iterable, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, accuracy_score

Triple = Tuple[int, int, int]


def binary_metrics(labels, probs, threshold: float = 0.5) -> Dict[str, float]:
    labels_np = np.asarray(labels, dtype=np.float32)
    probs_np = np.asarray(probs, dtype=np.float32)
    preds = (probs_np >= threshold).astype(np.float32)
    return {
        "auc_pr": float(average_precision_score(labels_np, probs_np)),
        "accuracy": float(accuracy_score(labels_np, preds)),
    }


def transitivity_consistency(predicted_positive: Iterable[Triple], known_positive: Iterable[Triple], country_ids, region_ids) -> float:
    """Fraction of predicted country->region edges supported by a country->subregion->region path."""
    known = set(map(tuple, known_positive))
    pred = set(map(tuple, predicted_positive))
    country_set, region_set = set(country_ids), set(region_ids)
    targets = [tri for tri in pred if tri[0] in country_set and tri[2] in region_set]
    if not targets:
        return 0.0
    good = 0
    for h, r, t in targets:
        supported = any((h, r, mid) in known and (mid, r, t) in known for mid in range(max(region_set) + 1000))
        if supported:
            good += 1
    return good / len(targets)
