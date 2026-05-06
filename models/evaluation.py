"""Evaluation metrics for the fitness model.

- top_k_accuracy: for each observed (V, j) edge pair, check whether the true
  next mutation j is among the model's top-k highest-probability predictions.
  This is the natural per-edge accuracy: P(model places observed mutation in
  the top-k of its ranking | parent genotype V).
"""
from __future__ import annotations

from typing import Dict, Iterable

import torch


def top_k_accuracy(
    model,
    V: torch.Tensor,
    j: torch.Tensor,
    k_values: Iterable[int] = (1, 3, 5),
) -> Dict[int, float]:
    """Return {k: accuracy} for each k. Accuracy = P(j in top-k of log_prob_next(V))."""
    model.eval()
    with torch.no_grad():
        logp = model.log_prob_next(V)  # (E, m)
    out: Dict[int, float] = {}
    for k in k_values:
        k_eff = min(int(k), logp.shape[-1])
        topk = logp.topk(k_eff, dim=-1).indices  # (E, k)
        hit = (topk == j.unsqueeze(-1)).any(dim=-1)
        out[int(k)] = float(hit.float().mean().item())
    return out


def evaluate_model(model, V: torch.Tensor, j: torch.Tensor) -> Dict[str, float]:
    """Convenience: NLL + chance baseline + top-k {1,3,5}."""
    import numpy as np

    model.eval()
    with torch.no_grad():
        logp = model.log_prob_next(V)
        nll = float(-logp.gather(1, j.unsqueeze(1)).mean().item())
    topk = top_k_accuracy(model, V, j, k_values=(1, 3, 5))
    return {
        "nll": nll,
        "chance_log_m": float(np.log(V.shape[-1])),
        "top1": topk[1],
        "top3": topk[3],
        "top5": topk[5],
        "n_edges": int(V.shape[0]),
    }
