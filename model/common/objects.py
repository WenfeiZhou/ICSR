"""Prediction components, instance descriptors and risk labels shared by the native adapters."""

from dataclasses import replace
import numpy as np
import torch
from skimage import measure
from torch.nn import functional as F
from .reference.component_labels import label_component_rows
from .reference.config import CandidateConfig
from .reference.descriptors import build_sfcr_descriptor
from .reference.population import Spec, build_population
from .reference.types import CandidateBatch, TargetInstanceBatch
from .sparse_components import build_sparse_components

CANDIDATES = CandidateConfig((0.5, 0.25, 0.1), 16, 9, 5, 5, 0.25, 0.5)


def descriptor(feature, p, candidates):
    if candidates.valid.shape[1] == 0:
        return feature.new_zeros((len(feature), 0, 4 * feature.shape[1] + 4))
    result = feature.new_zeros(
        (*candidates.valid.shape, 4 * feature.shape[1] + 4), dtype=torch.float32
    )
    # Chunk object reduction to bound temporary B*K*C*H*W memory; no object is dropped.
    for i in range(len(feature)):
        count = int(candidates.valid[i].sum())
        if count and not bool(candidates.valid[i, :count].all()):
            raise ValueError("Noncontiguous valid object slots")
        for j in range(0, count, 8):
            c = replace(
                candidates,
                regions_m1=candidates.regions_m1[i : i + 1, j : j + 8],
                valid=candidates.valid[i : i + 1, j : j + 8],
            )
            result[i : i + 1, j : j + 8] = build_sfcr_descriptor(
                feature[i : i + 1], p[i : i + 1], c, ring_radius=5
            )
    return result


def prepare_objects(feature, p, y, uids):
    candidates, desc, components = build_sparse_components(feature, p.detach(), CANDIDATES)
    labels = torch.zeros_like(candidates.valid, dtype=torch.float32)
    rows = label_component_rows(p.detach(), y, components, uids)
    for row in rows:
        labels[row["batch_item"], row["slot"]] = row["label"]
    population = build_population(y, Spec())
    counts = [sum(r.image == i for r in population.regions) for i in range(len(p))]
    k = max(counts, default=0)
    masks = torch.zeros((len(p), k, *p.shape[-2:]), dtype=torch.bool, device=p.device)
    valid = torch.zeros((len(p), k), dtype=torch.bool, device=p.device)
    centers = p.new_zeros((len(p), k, 2))
    ordered = []
    slots = [0] * len(p)
    for region in population.regions:
        i = region.image
        j = slots[i]
        slots[i] += 1
        indices = torch.as_tensor(region.positive, device=p.device)
        masks[i, j].view(-1)[indices] = True
        valid[i, j] = True
        centers[i, j] = torch.stack(
            ((indices // p.shape[-1]).float().mean(), (indices % p.shape[-1]).float().mean())
        )
        ordered.append((region, i, j))
    targets = TargetInstanceBatch(masks, valid, centers)
    tc = CandidateBatch(
        masks.float(),
        valid,
        centers.long(),
        p.new_zeros(valid.shape),
        masks.sum((-2, -1)).float(),
        torch.tensor(counts, device=p.device),
        p.new_zeros((len(p),)),
    )
    return add_background_population(
        dict(
            candidates=candidates,
            descriptor=desc,
            labels=labels,
            rows=rows,
            population=population,
            targets=targets,
            target_descriptor=descriptor(feature, p, tc).detach(),
            ordered=ordered,
        ),
        p,
        y,
    )


def risk_loss(logits, objects):
    valid = objects["candidates"].valid
    y = objects["labels"]
    values = logits[valid]
    labels = y[valid]
    if not len(values):
        return logits.sum() * 0
    groups = [
        F.binary_cross_entropy_with_logits(values[labels == i], labels[labels == i])
        for i in (0, 1)
        if bool((labels == i).any())
    ]
    return sum(groups) / len(groups)


def add_background_population(objects, p, target):
    if p.shape != target.shape or p.ndim != 4 or p.shape[1] != 1:
        raise ValueError("Matching native B1HW probabilities and soft masks required")
    if not torch.isfinite(target).all() or bool(((target < 0) | (target > 1)).any()):
        raise ValueError("Finite native soft masks in [0,1] required")
    rows = []
    eligible = torch.zeros_like(objects["candidates"].valid)
    stats = dict(
        valid_components=int(eligible.numel() and objects["candidates"].valid.sum()),
        eligible_components=0,
        eligible_matched_components=0,
        eligible_unmatched_components=0,
        prediction_component_pixels=0,
        strict_zero_action_pixels=0,
        excluded_nonzero_GT_pixels=0,
        population_pixels=target.numel(),
        operative_theta=None,
        definition="FULL_P_GREATER_0_5_8_CONNECTED_COMPONENT_INTERSECT_SOFT_GT_EXACTLY_ZERO",
    )
    for i, (prob, gt) in enumerate(
        zip(p.detach()[:, 0].cpu().numpy(), target.detach()[:, 0].cpu().numpy())
    ):
        labels = measure.label(prob > 0.5, connectivity=2)
        components = objects["candidates"].components[i]
        if len(components) != int(objects["candidates"].valid[i].sum()) or int(labels.max()) != len(
            components
        ):
            raise ValueError("Foreground component counts differ between the prediction and its descriptors")
        for j, component in enumerate(components):
            label = component["component_label"]
            mask = labels == label
            if int(mask.sum()) != component["area"] or not mask[tuple(component["seed_yx"])]:
                raise ValueError("Full component differs from the risk descriptor source")
            ids = np.flatnonzero(mask & (gt == 0))
            count = len(ids)
            stats["prediction_component_pixels"] += int(mask.sum())
            stats["strict_zero_action_pixels"] += count
            stats["excluded_nonzero_GT_pixels"] += int(mask.sum()) - count
            if count:
                eligible[i, j] = True
                stats["eligible_components"] += 1
                key = (
                    "eligible_unmatched_components"
                    if bool(objects["labels"][i, j])
                    else "eligible_matched_components"
                )
                stats[key] += 1
                rows.append((i, j, torch.as_tensor(ids, device=p.device, dtype=torch.long)))
    objects["mass_background_rows"] = rows
    objects["mass_eligible"] = eligible
    objects["mass_statistics"] = stats
    return objects
