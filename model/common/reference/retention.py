from __future__ import annotations

import torch
import torch.nn.functional as F

from .types import TargetInstanceBatch


def instance_softmax_pool(
    probability_m1: torch.Tensor,
    targets: TargetInstanceBatch,
    *,
    temperature: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    if probability_m1.ndim != 4 or probability_m1.shape[1] != 1:
        raise ValueError("probability_m1 must have shape [B,1,H,W]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    masks = targets.masks_m1.to(
        device=probability_m1.device,
        dtype=torch.bool,
    )
    if masks.shape[0] != probability_m1.shape[0] or masks.shape[-2:] != probability_m1.shape[-2:]:
        raise ValueError("target batch and probability geometry must match")
    if masks.shape[1] == 0:
        return probability_m1.new_zeros((probability_m1.shape[0], 0))
    probability = probability_m1.float()[:, 0, None]
    valid = targets.valid.to(device=probability.device)
    masked = probability.masked_fill(~masks, float("-inf"))
    maximum = masked.amax(dim=(-2, -1))
    safe_maximum = torch.where(valid, maximum, torch.zeros_like(maximum))
    exponent = torch.exp((probability - safe_maximum[..., None, None]) / temperature)
    exponent = exponent * masks.to(dtype=probability.dtype)
    count = masks.sum(dim=(-2, -1)).to(dtype=probability.dtype).clamp_min(1.0)
    pooled = safe_maximum + temperature * (
        torch.log(exponent.sum(dim=(-2, -1)).clamp_min(eps)) - torch.log(count)
    )
    return torch.where(valid, pooled, torch.zeros_like(pooled))
