from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

Triple = Tuple[int, int, int]


@dataclass
class CountriesDataset:
    entities: List[str]
    relations: List[str]
    train_pos: List[Triple]
    valid_pos: List[Triple]
    test_pos: List[Triple]
    train_neg: List[Triple]
    valid_neg: List[Triple]
    test_neg: List[Triple]
    true_closure: List[Triple]
    noisy_train_flips: List[Triple]
    country_ids: List[int]
    subregion_ids: List[int]
    region_ids: List[int]

    @property
    def num_entities(self) -> int:
        return len(self.entities)

    @property
    def num_relations(self) -> int:
        return len(self.relations)

    def to_json(self, path: str | Path) -> None:
        payload = asdict(self)
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _negative_samples(num_entities: int, relation: int, positives: set[Triple], n: int, rng: random.Random) -> List[Triple]:
    out: List[Triple] = []
    seen = set(positives)
    while len(out) < n:
        h = rng.randrange(num_entities)
        t = rng.randrange(num_entities)
        tri = (h, relation, t)
        if h != t and tri not in seen:
            out.append(tri)
            seen.add(tri)
    return out


def generate_countries_dataset(
    seed: int = 7,
    noise: float = 0.20,
    n_regions: int = 4,
    subregions_per_region: int = 3,
    countries_per_subregion: int = 6,
    valid_frac: float = 0.15,
    test_frac: float = 0.20,
) -> CountriesDataset:
    """Generate a compact Countries S3-style KG with transitive LocatedIn targets.

    True rules:
        LocatedIn(country, subregion) and LocatedIn(subregion, region)
        imply LocatedIn(country, region).

    Training corruption flips/removes a portion of positive edges to stress logical consistency.
    """
    rng = random.Random(seed)
    entities: List[str] = []
    region_ids, subregion_ids, country_ids = [], [], []

    for r in range(n_regions):
        region_ids.append(len(entities)); entities.append(f"region_{r}")
        for s in range(subregions_per_region):
            subregion_ids.append(len(entities)); entities.append(f"subregion_{r}_{s}")
            for c in range(countries_per_subregion):
                country_ids.append(len(entities)); entities.append(f"country_{r}_{s}_{c}")

    relations = ["LocatedIn"]
    located = 0

    base_edges: List[Triple] = []
    closure_edges: List[Triple] = []
    for r in range(n_regions):
        region_id = region_ids[r]
        for s in range(subregions_per_region):
            sub_idx = r * subregions_per_region + s
            sub_id = subregion_ids[sub_idx]
            base_edges.append((sub_id, located, region_id))
            for c in range(countries_per_subregion):
                country_idx = (r * subregions_per_region + s) * countries_per_subregion + c
                country_id = country_ids[country_idx]
                base_edges.append((country_id, located, sub_id))
                closure_edges.append((country_id, located, region_id))

    rng.shuffle(closure_edges)
    n_total = len(closure_edges)
    n_test = int(test_frac * n_total)
    n_valid = int(valid_frac * n_total)
    test_pos = closure_edges[:n_test]
    valid_pos = closure_edges[n_test:n_test+n_valid]
    train_closure_pos = closure_edges[n_test+n_valid:]

    clean_train_pos = base_edges + train_closure_pos
    n_flip = int(noise * len(clean_train_pos))
    noisy_train_flips = rng.sample(clean_train_pos, n_flip)
    train_pos = [tri for tri in clean_train_pos if tri not in set(noisy_train_flips)]

    all_true = set(base_edges + closure_edges)
    train_neg = _negative_samples(len(entities), located, all_true, len(train_pos), rng)
    valid_neg = _negative_samples(len(entities), located, all_true, len(valid_pos), rng)
    test_neg = _negative_samples(len(entities), located, all_true, len(test_pos), rng)

    return CountriesDataset(
        entities=entities,
        relations=relations,
        train_pos=train_pos,
        valid_pos=valid_pos,
        test_pos=test_pos,
        train_neg=train_neg,
        valid_neg=valid_neg,
        test_neg=test_neg,
        true_closure=closure_edges,
        noisy_train_flips=noisy_train_flips,
        country_ids=country_ids,
        subregion_ids=subregion_ids,
        region_ids=region_ids,
    )


def split_to_tensors(dataset: CountriesDataset, split: str):
    import torch
    pos = getattr(dataset, f"{split}_pos")
    neg = getattr(dataset, f"{split}_neg")
    triples = torch.tensor(pos + neg, dtype=torch.long)
    labels = torch.tensor([1.0] * len(pos) + [0.0] * len(neg), dtype=torch.float32)
    return triples, labels
