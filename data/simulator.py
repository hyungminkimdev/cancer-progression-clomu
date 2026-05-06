"""Synthetic AML clonal-tree simulator with planted ground-truth fitness structure.

Used as a fallback when real Morita 2020 data is not on disk and as a sanity-check
oracle: the planted mutual-exclusivity / synergy patterns must be recoverable by
the trained beta matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import networkx as nx
import numpy as np

# Recurrently mutated AML driver genes (subset of the Morita 2020 panel)
AML_DRIVERS: List[str] = [
    "DNMT3A", "NPM1", "FLT3", "IDH1", "IDH2",
    "TET2", "ASXL1", "RUNX1", "TP53", "SRSF2",
    "NRAS", "KRAS", "CEBPA", "WT1", "KIT",
]


@dataclass
class GroundTruth:
    alpha: np.ndarray
    beta: np.ndarray
    gene_names: List[str]


def build_aml_priors(seed: int = 0) -> GroundTruth:
    """Construct biologically motivated ground-truth (alpha, beta).

    Patterns planted (the model is expected to recover them):
        mutual exclusivity:   IDH1<->IDH2, NRAS<->KRAS, FLT3<->KIT
        synergy:              DNMT3A->NPM1, NPM1->FLT3, DNMT3A->FLT3, TET2->SRSF2
    """
    rng = np.random.default_rng(seed)
    m = len(AML_DRIVERS)
    idx = {g: i for i, g in enumerate(AML_DRIVERS)}

    alpha = rng.normal(0.0, 0.3, size=m)
    alpha[idx["DNMT3A"]] += 1.5
    alpha[idx["NPM1"]] += 0.8

    beta = np.zeros((m, m))

    def me(a, b, w=-3.0):
        beta[idx[a], idx[b]] = w
        beta[idx[b], idx[a]] = w

    def syn(a, b, w=2.0):
        beta[idx[a], idx[b]] = w

    me("IDH1", "IDH2")
    me("NRAS", "KRAS")
    me("FLT3", "KIT")

    syn("DNMT3A", "NPM1", 2.5)
    syn("NPM1", "FLT3", 2.0)
    syn("DNMT3A", "FLT3", 1.0)
    syn("TET2", "SRSF2", 1.5)

    np.fill_diagonal(beta, 0.0)
    return GroundTruth(alpha=alpha, beta=beta, gene_names=AML_DRIVERS)


def _next_mutation_probs(V: np.ndarray, gt: GroundTruth):
    f = (gt.alpha + V.astype(float) @ gt.beta).astype(float)
    f[V > 0] = -np.inf
    if not np.isfinite(f).any():
        return None
    f = f - f.max()
    p = np.exp(f)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        return None
    return p / s


def _simulate_tree(
    gt: GroundTruth,
    rng: np.random.Generator,
    max_depth: int = 5,
    branch_prob: float = 0.3,
) -> nx.DiGraph:
    m = len(gt.gene_names)
    T = nx.DiGraph()
    T.add_node(0, genotype=np.zeros(m, dtype=np.int8))
    next_id = 1
    frontier = [(0, np.zeros(m, dtype=np.int8), 0)]

    while frontier:
        parent_id, V, depth = frontier.pop()
        if depth >= max_depth or V.sum() >= m:
            continue
        n_children = 1 + (1 if rng.random() < branch_prob and depth >= 1 else 0)
        chosen_this_level = set()
        for _ in range(n_children):
            p = _next_mutation_probs(V, gt)
            if p is None:
                break
            for c in chosen_this_level:
                p[c] = 0.0
            s = p.sum()
            if s <= 0:
                break
            p = p / s
            j = int(rng.choice(m, p=p))
            chosen_this_level.add(j)
            V_child = V.copy()
            V_child[j] = 1
            T.add_node(next_id, genotype=V_child)
            T.add_edge(parent_id, next_id, mutation=j)
            frontier.append((next_id, V_child, depth + 1))
            next_id += 1
    return T


def simulate_cohort(
    n_patients: int = 200,
    seed: int = 0,
    max_depth: int = 5,
    branch_prob: float = 0.3,
) -> Tuple[List[nx.DiGraph], GroundTruth]:
    gt = build_aml_priors(seed=seed)
    rng = np.random.default_rng(seed + 1)
    trees = [
        _simulate_tree(gt, rng, max_depth=max_depth, branch_prob=branch_prob)
        for _ in range(n_patients)
    ]
    return trees, gt
