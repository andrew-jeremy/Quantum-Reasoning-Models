from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DistMult(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 24):
        super().__init__()
        self.entity = nn.Embedding(num_entities, dim)
        self.relation = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        h = self.entity(triples[:, 0])
        r = self.relation(triples[:, 1])
        t = self.entity(triples[:, 2])
        return (h * r * t).sum(dim=-1)

    def forward(self, triples: torch.Tensor) -> torch.Tensor:
        return self.score(triples)


class SimpleGCNLinkPredictor(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 24):
        super().__init__()
        self.entity0 = nn.Embedding(num_entities, dim)
        self.relation = nn.Embedding(num_relations, dim)
        self.lin_self = nn.Linear(dim, dim)
        self.lin_neigh = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.entity0.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def encode(self, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.entity0.weight
        src, dst = edge_index
        agg = torch.zeros_like(x)
        deg = torch.zeros(x.size(0), device=x.device).clamp_min_(0)
        agg.index_add_(0, dst, x[src])
        agg.index_add_(0, src, x[dst])
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg.index_add_(0, src, torch.ones_like(src, dtype=x.dtype))
        agg = agg / deg.clamp_min(1).unsqueeze(-1)
        return F.relu(self.lin_self(x) + self.lin_neigh(agg))

    def forward(self, triples: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        z = self.encode(edge_index)
        h = z[triples[:, 0]]
        r = self.relation(triples[:, 1])
        t = z[triples[:, 2]]
        return (h * r * t).sum(dim=-1)


class QuantumReasoningCore(nn.Module):
    """Differentiable QCRM-inspired circuit simulator.

    This module avoids claiming hardware execution. It implements the paper's QCRM logic
    as a compact differentiable circuit surrogate:
      - transduction MLP maps classical triple features to rotation angles;
      - feature-conditioned Ry/Rz gates create a soft proposition amplitude;
      - a soft implication term adds transitivity evidence;
      - a phase-penalty gate suppresses contradictory candidates;
      - Pauli-Z readout maps final state to P(true).
    """
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.transducer = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 4)
        )
        self.rule_strength = nn.Parameter(torch.tensor(0.7))
        self.phase_strength = nn.Parameter(torch.tensor(0.4))
        self.mixer = nn.Parameter(torch.tensor(0.2))

    def forward(self, features: torch.Tensor, path_support: torch.Tensor, contradiction: torch.Tensor) -> torch.Tensor:
        # Angles in [0, 2pi]
        theta = 2.0 * torch.pi * torch.sigmoid(self.transducer(features))
        ry, rz, rule_angle, phase = theta.unbind(dim=-1)

        # Single-qubit prepared probability after Ry, lightly modulated by phase/mixing.
        amp_true = torch.sin(0.5 * (ry + self.mixer * torch.sin(rz))).pow(2)

        # Soft implication: path support rotates target proposition toward true.
        rule_boost = torch.sigmoid(self.rule_strength) * path_support * torch.sin(0.5 * rule_angle).pow(2)

        # Phase penalty: contradictory states receive destructive penalty.
        destructive = torch.sigmoid(self.phase_strength) * contradiction * (1.0 - torch.cos(phase)).abs() / 2.0
        p = amp_true + rule_boost * (1.0 - amp_true) - destructive * amp_true
        return p.clamp(1e-5, 1 - 1e-5)


class QDKG(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 24):
        super().__init__()
        self.entity = nn.Embedding(num_entities, dim)
        self.relation = nn.Embedding(num_relations, dim)
        self.base = nn.Linear(dim * 3, 1)
        self.qcore = QuantumReasoningCore(in_dim=dim * 3 + 1)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def triple_features(self, triples: torch.Tensor) -> torch.Tensor:
        h = self.entity(triples[:, 0])
        r = self.relation(triples[:, 1])
        t = self.entity(triples[:, 2])
        return torch.cat([h, r, t], dim=-1)

    def forward(self, triples: torch.Tensor, path_support: torch.Tensor, contradiction: torch.Tensor) -> torch.Tensor:
        feat = self.triple_features(triples)
        base_logit = self.base(feat).squeeze(-1)
        base_prob = torch.sigmoid(base_logit)
        q_prob = self.qcore(torch.cat([feat, base_prob.unsqueeze(-1)], dim=-1), path_support, contradiction)
        # Hybrid score: logit-space blend of classical and quantum probabilities.
        hybrid = torch.logit(0.35 * base_prob + 0.65 * q_prob, eps=1e-5)
        return hybrid + 2.5 * path_support - 2.0 * contradiction

    def consistency_loss(self, country_region_triples: torch.Tensor, path_support: torch.Tensor) -> torch.Tensor:
        if country_region_triples.numel() == 0:
            return torch.tensor(0.0, device=self.entity.weight.device)
        logits = self.forward(country_region_triples, path_support, torch.zeros_like(path_support))
        probs = torch.sigmoid(logits)
        # Encourage high confidence when transitive support exists, low otherwise.
        return F.binary_cross_entropy(probs, path_support.clamp(0, 1))
