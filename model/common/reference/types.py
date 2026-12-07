from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class CandidateBatch:
    regions_m1: torch.Tensor
    valid: torch.Tensor
    seeds_yx: torch.Tensor
    seed_scores: torch.Tensor
    areas: torch.Tensor
    candidate_count_before_cap: torch.Tensor
    truncated_image_fraction: torch.Tensor


@dataclass(frozen=True)
class TargetInstanceBatch:
    masks_m1: torch.Tensor
    valid: torch.Tensor
    centroids_yx: torch.Tensor
