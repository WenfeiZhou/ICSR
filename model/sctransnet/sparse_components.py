"""Describe each 8-connected foreground component above probability 0.5 using a local window."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from skimage import measure
from model.common.reference.types import CandidateBatch
from model.common.reference.descriptors import build_sfcr_descriptor


@dataclass
class SparseComponents:
    valid: torch.Tensor
    pixel_indices: torch.Tensor
    region_weights: torch.Tensor
    seeds_yx: torch.Tensor
    areas: torch.Tensor
    components: list


def build_sparse_components(feature, p, config, *, ring_radius=5):
    if (
        p.ndim != 4
        or p.shape[1] != 1
        or not torch.isfinite(p).all()
        or bool(((p < 0) | (p > 1)).any())
    ):
        raise ValueError("Finite B1HW probabilities required")
    component_rows = []
    seed_rows = []
    for arr in p.detach()[:, 0].cpu().numpy():
        labels = measure.label(arr > 0.5, connectivity=2)
        seeds = []
        rows = []
        for component in measure.regionprops(labels):
            coords = component.coords
            coords = coords[np.lexsort((coords[:, 1], coords[:, 0]))]
            scores = arr[coords[:, 0], coords[:, 1]]
            y, x = map(int, coords[int(np.argmax(scores))])
            score = float(arr[y, x])
            seeds.append((score, y, x))
            rows.append(
                dict(
                    component_label=int(component.label),
                    area=int(component.area),
                    seed_yx=[y, x],
                    peak=score,
                )
            )
        seed_rows.append(seeds)
        component_rows.append(rows)
    b, _, h, w = p.shape
    k = max(map(len, seed_rows), default=0)
    radius = config.patch_radius
    side = 2 * radius + 1
    points = side * side
    valid = torch.zeros((b, k), dtype=torch.bool, device=p.device)
    indices = torch.zeros((b, k, points), dtype=torch.long, device=p.device)
    mass = p.new_zeros((b, k, points))
    seeds = p.new_full((b, k, 2), -1, dtype=torch.long)
    areas = p.new_zeros((b, k))
    descriptors = p.new_zeros((b, k, 4 * feature.shape[1] + 4))
    offsets = torch.arange(-radius, radius + 1, device=p.device)
    for i, rows in enumerate(seed_rows):
        n = len(rows)
        if not n:
            continue
        centers = torch.tensor([[r[1], r[2]] for r in rows], device=p.device)
        seeds[i, :n] = centers
        valid[i, :n] = True
        yy = (centers[:, 0, None, None] + offsets[None, :, None]).expand(n, side, side)
        xx = (centers[:, 1, None, None] + offsets[None, None, :]).expand(n, side, side)
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        flat = (yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)).reshape(n, points)
        local = p.detach()[i, 0].flatten()[flat].reshape(n, 1, side, side)
        occupancy = (
            (
                torch.logit(local.clamp(1e-6, 1 - 1e-6))
                - torch.logit(p.new_tensor(config.floor_threshold).clamp(1e-6, 1 - 1e-6))
            )
            / config.temperature
        ).sigmoid()
        region = torch.zeros_like(local)
        region[:, 0, radius, radius] = 1
        for _ in range(config.grow_steps):
            region = (
                torch.maximum(region, occupancy * F.max_pool2d(region, 3, 1, 1)) * inside[:, None]
            )
        weights = region[:, 0].reshape(n, points)
        indices[i, :n] = flat
        mass[i, :n] = weights
        areas[i, :n] = weights.sum(1)
        # Materialize at most eight full maps only for the unchanged descriptor primitive.
        for start in range(0, n, 8):
            stop = min(n, start + 8)
            full = p.new_zeros((1, stop - start, h, w))
            for local_slot, j in enumerate(range(start, stop)):
                y, x = rows[j][1:]
                y0 = max(0, y - radius)
                y1 = min(h, y + radius + 1)
                x0 = max(0, x - radius)
                x1 = min(w, x + radius + 1)
                sy = y0 - (y - radius)
                sx = x0 - (x - radius)
                full[0, local_slot, y0:y1, x0:x1] = region[
                    j, 0, sy : sy + y1 - y0, sx : sx + x1 - x0
                ]
            count = stop - start
            cv = torch.ones((1, count), dtype=torch.bool, device=p.device)
            candidate = CandidateBatch(
                full,
                cv,
                centers[None, start:stop],
                p.new_tensor([[r[0] for r in rows[start:stop]]]),
                full.sum((-2, -1)),
                torch.tensor([count], device=p.device),
                p.new_tensor(0.0),
            )
            descriptors[i : i + 1, start:stop] = build_sfcr_descriptor(
                feature[i : i + 1], p[i : i + 1], candidate, ring_radius=ring_radius
            )
    return (
        SparseComponents(valid, indices, mass.detach(), seeds, areas.detach(), component_rows),
        descriptors.detach(),
        component_rows,
    )


def background_nll(p, candidates):
    b, k = candidates.valid.shape
    if not k:
        return p.new_zeros((b, 0))
    flat = p.float()[:, 0].flatten(1)
    values = flat.gather(1, candidates.pixel_indices.reshape(b, -1)).reshape_as(
        candidates.region_weights
    )
    nll = -torch.log1p(-values.clamp(max=1 - 1e-6))
    return (nll * candidates.region_weights).sum(-1) / candidates.areas.clamp_min(1e-6)
