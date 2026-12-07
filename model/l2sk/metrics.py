"""Raw component metrics and the upstream normalized L2SK metric."""

import numpy as np
import torch
from model.common.reference.metrics import (
    pdfa_image_contribution,
    batch_intersection_union,
    batch_intersection_union_n,
)

PROFILES = ("raw_official", "raw_component_matching", "upstream_normalized")


def summarize_prediction(probability, gt, uid, profile="raw_component_matching"):
    if profile not in PROFILES or probability.shape != gt.shape or probability.ndim != 2:
        raise ValueError("Unknown profile or prediction geometry")
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in (probability, gt)):
        raise ValueError("Finite probabilities and soft labels in [0,1] required")
    p = torch.from_numpy(probability > 0.5).float()[None, None]
    y = torch.from_numpy(gt.copy()).float()[None, None]
    inter, union = batch_intersection_union(p, y)
    ninter, nunion = batch_intersection_union_n(
        torch.from_numpy(probability)[None, None], y, 1, 0.5
    )
    if profile == "upstream_normalized":
        peak = float(probability.max())
        # An upstream all-zero map yields NaNs and no positive pixels.
        det = (probability / peak > 0.5) if peak > 0 else np.zeros_like(probability, dtype=bool)
        det_gt = gt.astype(np.int64) > 0
        version = "official"
    else:
        det = probability > 0.5
        det_gt = gt > 0.5 if profile == "raw_component_matching" else gt
        version = "component_matching" if profile == "raw_component_matching" else "official"
    detail = pdfa_image_contribution(
        torch.from_numpy(det).float(),
        torch.from_numpy(det_gt).float(),
        list(gt.shape),
        metric_version=version,
    )
    row = dict(
        uid=uid,
        profile=profile,
        intersection=int(inter.sum()),
        union=int(union.sum()),
        nintersection=int(ninter.sum()),
        nunion=int(nunion.sum()),
        total_pixels=int(gt.size),
        GT=int(detail["target_count"]),
        matched_GT=int(detail["matched_targets"]),
        FP_area=int(detail["false_alarm_pixels"]),
        zero_max=bool(probability.max() == 0),
        matching=detail.get("matched_component_pairs", []),
    )
    return row, detail
