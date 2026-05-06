"""Convert phylogenetic trees into the (V_parent, j_target) edge pairs that
the fitness model is trained on.

For each tree edge parent_clone -> child_clone, the supervised target is the
single mutation gained. Edges that gain >1 mutation simultaneously are split
into a chain of unit-gain steps (arbitrary order), since the fitness model
follows the infinite-sites assumption (one mutation per step).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch


@dataclass
class EdgeBatch:
    V: torch.Tensor          # (E, m) float32 binary parent genotype
    j: torch.Tensor          # (E,)   long target mutation index
    patient_id: torch.Tensor # (E,)   long, useful for grouping / CV splits

    def to(self, device) -> "EdgeBatch":
        return EdgeBatch(
            V=self.V.to(device),
            j=self.j.to(device),
            patient_id=self.patient_id.to(device),
        )

    def __len__(self) -> int:
        return self.V.shape[0]


def _expand_multi_gain(V_parent: np.ndarray, V_child: np.ndarray) -> List[Tuple[np.ndarray, int]]:
    gained = np.where((V_child.astype(int) - V_parent.astype(int)) > 0)[0].tolist()
    pairs: List[Tuple[np.ndarray, int]] = []
    V = V_parent.copy()
    for j in gained:
        pairs.append((V.copy(), int(j)))
        V = V.copy()
        V[j] = 1
    return pairs


def trees_to_edge_pairs(
    trees: Sequence[nx.DiGraph],
    n_mutations: int,
) -> EdgeBatch:
    Vs: List[np.ndarray] = []
    js: List[int] = []
    pids: List[int] = []

    for pid, T in enumerate(trees):
        for u, v, edge_data in T.edges(data=True):
            V_parent = T.nodes[u]["genotype"].astype(np.int8)
            V_child = T.nodes[v]["genotype"].astype(np.int8)
            j = edge_data.get("mutation")
            unit_gain = (int(V_child.sum()) - int(V_parent.sum())) == 1

            if j is not None and unit_gain:
                Vs.append(V_parent)
                js.append(int(j))
                pids.append(pid)
            else:
                for V_step, j_step in _expand_multi_gain(V_parent, V_child):
                    Vs.append(V_step)
                    js.append(j_step)
                    pids.append(pid)

    if not Vs:
        return EdgeBatch(
            V=torch.zeros(0, n_mutations, dtype=torch.float32),
            j=torch.zeros(0, dtype=torch.long),
            patient_id=torch.zeros(0, dtype=torch.long),
        )

    V = torch.tensor(np.stack(Vs), dtype=torch.float32)
    j = torch.tensor(js, dtype=torch.long)
    pid = torch.tensor(pids, dtype=torch.long)
    return EdgeBatch(V=V, j=j, patient_id=pid)
