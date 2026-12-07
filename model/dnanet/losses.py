"""Stable SFCR NLL, retaining the original prediction-defined action population."""

import torch
from torch.nn import functional as F


def logit_risk_mass(logits, objects, weights):
    if logits.ndim != 4 or logits.shape[1] != 1 or not torch.isfinite(logits).all():
        raise ValueError("Finite native B1HW logits required for logit SFCR")
    total = logits.sum() * 0
    for i, j, ids in objects["mass_background_rows"]:
        nll = F.softplus(logits[i, 0].flatten()[ids])
        total = total + weights["risk"][i, j].detach() * weights["suppression"][i, j] * nll.sum()
    return total / logits.numel()
