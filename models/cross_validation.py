"""Patient-level k-fold cross-validation.

Splits patient trees into k folds; for each fold, trains on the union of the
other folds (~80%) and evaluates Top-k accuracy on the held-out fold (~20%).
This measures generalization to unseen patients — the key concern flagged in
the technical spec §5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Type

import networkx as nx
import numpy as np
import torch

from utils.preprocessing import trees_to_edge_pairs

from .evaluation import top_k_accuracy
from .fitness_model import FitnessModel
from .loss import supervised_loss


@dataclass
class FoldResult:
    fold: int
    n_train_patients: int
    n_test_patients: int
    n_train_edges: int
    n_test_edges: int
    train_topk: Dict[int, float]
    test_topk: Dict[int, float]
    train_nll: float
    test_nll: float


@dataclass
class CVResult:
    model_name: str
    folds: List[FoldResult] = field(default_factory=list)

    def summary(self) -> Dict[str, float]:
        ks = sorted(self.folds[0].train_topk)
        out: Dict[str, float] = {}
        for k in ks:
            out[f"train_top{k}_mean"] = float(np.mean([f.train_topk[k] for f in self.folds]))
            out[f"train_top{k}_std"] = float(np.std([f.train_topk[k] for f in self.folds]))
            out[f"test_top{k}_mean"] = float(np.mean([f.test_topk[k] for f in self.folds]))
            out[f"test_top{k}_std"] = float(np.std([f.test_topk[k] for f in self.folds]))
        out["train_nll_mean"] = float(np.mean([f.train_nll for f in self.folds]))
        out["test_nll_mean"] = float(np.mean([f.test_nll for f in self.folds]))
        return out


def _make_folds(n: int, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    sizes = [n // n_folds] * n_folds
    for i in range(n % n_folds):
        sizes[i] += 1
    folds = []
    start = 0
    for s in sizes:
        folds.append(perm[start : start + s])
        start += s
    return folds


def _train_one(model, batch_V, batch_j, lam_l1, n_epochs, lr, weight_decay):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss, _nll, _l1 = supervised_loss(model, batch_V, batch_j, lam_l1=lam_l1)
        loss.backward()
        opt.step()
    return model


def cross_validate(
    trees: Sequence[nx.DiGraph],
    n_mutations: int,
    model_factory: Callable[[], torch.nn.Module] = lambda m=None: FitnessModel(m),
    n_folds: int = 5,
    n_epochs: int = 1500,
    lr: float = 5e-2,
    lam_l1: float = 1e-2,
    weight_decay: float = 0.0,
    seed: int = 0,
    model_name: str = "linear",
) -> CVResult:
    """Run patient-level k-fold CV. `model_factory` is a zero-arg callable that
    returns a fresh model instance (e.g. `lambda: FitnessModel(m)`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    folds = _make_folds(len(trees), n_folds, seed)
    results = CVResult(model_name=model_name)

    for fi, test_idx in enumerate(folds):
        train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fi])
        train_trees = [trees[int(i)] for i in train_idx]
        test_trees = [trees[int(i)] for i in test_idx]

        train_batch = trees_to_edge_pairs(train_trees, n_mutations=n_mutations)
        test_batch = trees_to_edge_pairs(test_trees, n_mutations=n_mutations)

        model = model_factory()
        _train_one(model, train_batch.V, train_batch.j, lam_l1, n_epochs, lr, weight_decay)

        with torch.no_grad():
            train_logp = model.log_prob_next(train_batch.V)
            train_nll = float(-train_logp.gather(1, train_batch.j.unsqueeze(1)).mean().item())
            test_logp = model.log_prob_next(test_batch.V)
            test_nll = float(-test_logp.gather(1, test_batch.j.unsqueeze(1)).mean().item())

        train_topk = top_k_accuracy(model, train_batch.V, train_batch.j)
        test_topk = top_k_accuracy(model, test_batch.V, test_batch.j)

        results.folds.append(
            FoldResult(
                fold=fi,
                n_train_patients=len(train_idx),
                n_test_patients=len(test_idx),
                n_train_edges=len(train_batch),
                n_test_edges=len(test_batch),
                train_topk=train_topk,
                test_topk=test_topk,
                train_nll=train_nll,
                test_nll=test_nll,
            )
        )
    return results
