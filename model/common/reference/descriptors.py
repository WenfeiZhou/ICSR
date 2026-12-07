from __future__ import annotations

import torch
import torch.nn.functional as F

from .types import CandidateBatch


def _weighted_mean(
    feature: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    numerator = (feature[:, None] * weight[:, :, None]).sum(dim=(-2, -1))
    denominator = weight.sum(dim=(-2, -1)).unsqueeze(-1).clamp_min(eps)
    return numerator / denominator


def _support_max(feature: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    support = weight > 1e-6
    expanded = feature[:, None].expand(-1, weight.shape[1], -1, -1, -1)
    masked = expanded.masked_fill(~support[:, :, None], float("-inf"))
    result = masked.amax(dim=(-2, -1))
    return torch.where(torch.isfinite(result), result, torch.zeros_like(result))


def _resize_regions(regions: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    batch_size, count, height, width = regions.shape
    resized = F.interpolate(
        regions.reshape(batch_size * count, 1, height, width),
        size=size,
        mode="area",
    )
    return resized.reshape(batch_size, count, *size)


def build_sfcr_descriptor(
    feature_d2: torch.Tensor,
    probability_m1: torch.Tensor,
    candidates: CandidateBatch,
    *,
    ring_radius: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    if feature_d2.ndim != 4 or probability_m1.ndim != 4:
        raise ValueError("feature_d2 and probability_m1 must be four-dimensional")
    if probability_m1.shape[1] != 1:
        raise ValueError("probability_m1 must have one channel")
    if ring_radius <= 0:
        raise ValueError("ring_radius must be positive")
    feature = feature_d2.detach().float()
    probability = probability_m1.detach().float()[:, 0]
    regions_m1 = candidates.regions_m1.detach().float()
    if feature.shape[0] != probability.shape[0] or regions_m1.shape[0] != feature.shape[0]:
        raise ValueError("feature, probability, and candidate batch sizes must match")
    regions_d2 = _resize_regions(regions_m1, feature.shape[-2:])
    kernel = 2 * ring_radius + 1
    dilated = F.max_pool2d(
        regions_m1.reshape(-1, 1, *regions_m1.shape[-2:]),
        kernel_size=kernel,
        stride=1,
        padding=ring_radius,
    ).reshape_as(regions_m1)
    ring_m1 = (dilated - regions_m1).clamp_min(0.0)
    ring_d2 = _resize_regions(ring_m1, feature.shape[-2:])

    feature_mean = _weighted_mean(feature, regions_d2, eps=eps)
    feature_max = _support_max(feature, regions_d2)
    residual = (feature - F.avg_pool2d(feature, 3, stride=1, padding=1)).abs()
    residual_mean = _weighted_mean(residual, regions_d2, eps=eps)
    ring_mean = _weighted_mean(feature, ring_d2, eps=eps)

    probability_feature = probability[:, None]
    probability_mean = _weighted_mean(probability_feature, regions_m1, eps=eps)[..., 0]
    probability_ring_mean = _weighted_mean(probability_feature, ring_m1, eps=eps)[..., 0]
    probability_max = _support_max(probability_feature, regions_m1)[..., 0]
    soft_area = regions_m1.sum(dim=(-2, -1))
    ring_area = ring_m1.sum(dim=(-2, -1))
    context_contrast = torch.where(
        ring_area > eps,
        probability_mean - probability_ring_mean,
        torch.zeros_like(probability_mean),
    )
    scalars = torch.stack(
        (
            torch.log1p(soft_area),
            probability_mean,
            probability_max,
            context_contrast,
        ),
        dim=-1,
    )
    descriptor = torch.cat(
        (feature_mean, feature_max, residual_mean, ring_mean, scalars),
        dim=-1,
    )
    descriptor = torch.where(
        candidates.valid.unsqueeze(-1),
        descriptor,
        torch.zeros_like(descriptor),
    )
    return descriptor.detach()
