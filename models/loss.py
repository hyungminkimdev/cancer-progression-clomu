"""Training objectives for the fitness model.

- nll_loss             : masked-softmax NLL of observed (V_parent, j) edges
- l1_penalty           : off-diagonal L1 on beta to surface sparse structure
- supervised_loss      : nll + lambda * L1, the primary training objective
- gumbel_softmax_sample: differentiable sampling of the next mutation
- gumbel_softmax_loss  : Gumbel-Softmax surrogate for the discrete step,
                         used when the loss is embedded in multi-step
                         trajectory training where the discrete 'next mutation'
                         choice would otherwise block backprop
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def nll_loss(model, V: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    logp = model.log_prob_next(V)
    return F.nll_loss(logp, j)


def l1_penalty(model) -> torch.Tensor:
    return model.beta_eff.abs().sum()


def supervised_loss(
    model,
    V: torch.Tensor,
    j: torch.Tensor,
    lam_l1: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nll = nll_loss(model, V, j)
    l1 = l1_penalty(model)
    return nll + lam_l1 * l1, nll, l1


def gumbel_softmax_sample(
    model,
    V: torch.Tensor,
    tau: float = 1.0,
    hard: bool = True,
) -> torch.Tensor:
    """Differentiable categorical sample of the next mutation given V.

    Returns a (B, m) tensor; hard=True yields a straight-through one-hot.
    """
    f = model.masked_fitness(V)
    return F.gumbel_softmax(f, tau=tau, hard=hard, dim=-1)


def gumbel_softmax_loss(
    model,
    V: torch.Tensor,
    j: torch.Tensor,
    tau: float = 1.0,
    lam_l1: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gumbel-Softmax-relaxed NLL.

    A relaxed sample y_soft from the categorical is drawn; the loss is the
    cross-entropy between the observed target j and y_soft. As tau -> 0 this
    converges to the discrete cross-entropy; for finite tau it provides a
    smoother surrogate suitable for multi-step rollouts.
    """
    f = model.masked_fitness(V)
    y_soft = F.gumbel_softmax(f, tau=tau, hard=False, dim=-1)
    target = F.one_hot(j, num_classes=f.shape[-1]).float()
    nll = -(target * torch.log(y_soft.clamp_min(1e-12))).sum(dim=-1).mean()
    l1 = l1_penalty(model)
    return nll + lam_l1 * l1, nll, l1
