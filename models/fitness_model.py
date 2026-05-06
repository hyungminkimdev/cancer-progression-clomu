"""Fitness models — both implementations from the technical spec §3.A.

A1. FitnessModel — parametric / interpretable:
        f(V, j) = alpha_j + sum_{i in V} beta_{ij}
    Off-diagonal entries of beta encode pairwise epistasis:
        beta_{ij} > 0 = synergy, beta_{ij} < 0 = mutual exclusivity / synthetic lethality.
    The diagonal is masked so a mutation never modulates its own (re-)acquisition.

A2. NeuralFitnessModel — CloMu-style 2-layer FC + ReLU:
        f_theta(V) = W2 ReLU(W1 V + b1) + b2
    Captures nonlinear high-order epistasis the linear model cannot. Less
    interpretable; trained with weight_decay instead of L1 (its `beta_eff`
    property is zeros so the shared `supervised_loss` API still works without
    introducing a stray L1 term).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FitnessModel(nn.Module):
    """Parametric epistasis model: f(V, j) = alpha_j + sum_{i in V} beta_{ij}."""

    def __init__(self, n_mutations: int):
        super().__init__()
        self.m = n_mutations
        self.alpha = nn.Parameter(torch.zeros(n_mutations))
        self.beta = nn.Parameter(torch.zeros(n_mutations, n_mutations))
        self.register_buffer("_off_diag", 1.0 - torch.eye(n_mutations))

    @property
    def beta_eff(self) -> torch.Tensor:
        return self.beta * self._off_diag

    def fitness(self, V: torch.Tensor) -> torch.Tensor:
        """V: (B, m) float -> (B, m) fitness scores per candidate next mutation."""
        return self.alpha.unsqueeze(0) + V @ self.beta_eff

    def masked_fitness(self, V: torch.Tensor) -> torch.Tensor:
        return self.fitness(V).masked_fill(V > 0, float("-inf"))

    def log_prob_next(self, V: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.masked_fitness(V), dim=-1)


class NeuralFitnessModel(nn.Module):
    """CloMu-style 2-layer fully-connected network with ReLU.

    Input  : V in {0,1}^m  (B, m)
    Hidden : ReLU(Linear(m -> hidden_dim))
    Output : Linear(hidden_dim -> m)  raw scores per candidate mutation

    Default hidden_dim follows the CloMu paper's L=5 bottleneck, which keeps
    parameter count comparable to the linear model and prevents overfitting on
    the small AML cohort.
    """

    def __init__(self, n_mutations: int, hidden_dim: int = 5):
        super().__init__()
        self.m = n_mutations
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(n_mutations, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_mutations),
        )

    @property
    def beta_eff(self) -> torch.Tensor:
        """No closed-form beta; returns zeros so `l1_penalty(model)` cleanly
        contributes nothing to the loss. NN regularization is via weight_decay."""
        return torch.zeros(
            self.m, self.m, device=next(self.parameters()).device
        )

    def fitness(self, V: torch.Tensor) -> torch.Tensor:
        return self.net(V)

    def masked_fitness(self, V: torch.Tensor) -> torch.Tensor:
        return self.fitness(V).masked_fill(V > 0, float("-inf"))

    def log_prob_next(self, V: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.masked_fitness(V), dim=-1)
