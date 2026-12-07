from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from skimage import measure


PDFA_METRIC_VERSIONS = ("official", "component_matching")
PDFA_CONNECTIVITY = 2
PDFA_CENTROID_DISTANCE_PIXELS = 3.0
PDFA_DISTANCE_COST_DECIMALS = 12


@dataclass
class _FlowEdge:
    to: int
    reverse_index: int
    capacity: int
    cost: tuple[int, int]


def _add_flow_edge(
    graph: list[list[_FlowEdge]],
    source: int,
    target: int,
    capacity: int,
    cost: tuple[int, int],
) -> _FlowEdge:
    forward = _FlowEdge(target, len(graph[target]), capacity, cost)
    reverse = _FlowEdge(source, len(graph[source]), 0, (-cost[0], -cost[1]))
    graph[source].append(forward)
    graph[target].append(reverse)
    return forward


def _add_cost(left: tuple[int, int], right: tuple[int, int]) -> tuple[int, int]:
    return left[0] + right[0], left[1] + right[1]


def _pdfa_component_distances(gt_regions: list[Any], pred_regions: list[Any]):
    for gt_index, gt_region in enumerate(gt_regions):
        gt_centroid = np.asarray(gt_region.centroid, dtype=np.float64)
        for pred_index, pred_region in enumerate(pred_regions):
            pred_centroid = np.asarray(pred_region.centroid, dtype=np.float64)
            yield gt_index, pred_index, float(np.linalg.norm(pred_centroid - gt_centroid))


def _deterministic_min_cost_maximum_matching(
    gt_regions: list[Any],
    pred_regions: list[Any],
) -> list[tuple[int, int]]:
    candidates: list[tuple[int, int, int]] = []
    distance_scale = 10**PDFA_DISTANCE_COST_DECIMALS
    for gt_index, pred_index, distance in _pdfa_component_distances(gt_regions, pred_regions):
        if distance < PDFA_CENTROID_DISTANCE_PIXELS:
            candidates.append((gt_index, pred_index, int(round(distance * distance_scale))))
    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[0], item[1]))
    gt_count = len(gt_regions)
    pred_count = len(pred_regions)
    source = 0
    gt_offset = 1
    pred_offset = gt_offset + gt_count
    sink = pred_offset + pred_count
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]
    for gt_index in range(gt_count):
        _add_flow_edge(graph, source, gt_offset + gt_index, 1, (0, 0))
    for pred_index in range(pred_count):
        _add_flow_edge(graph, pred_offset + pred_index, sink, 1, (0, 0))

    candidate_edges: list[tuple[int, int, _FlowEdge]] = []
    edge_count = len(candidates)
    for rank, (gt_index, pred_index, distance_cost) in enumerate(candidates):
        # The unique negative bitset makes the earliest sorted label-pair win
        # when cardinality and the quantized total centroid distance are equal.
        label_tie_cost = -(1 << (edge_count - rank - 1))
        edge = _add_flow_edge(
            graph,
            gt_offset + gt_index,
            pred_offset + pred_index,
            1,
            (distance_cost, label_tie_cost),
        )
        candidate_edges.append((gt_index, pred_index, edge))

    node_count = len(graph)
    while True:
        distances: list[tuple[int, int] | None] = [None] * node_count
        previous: list[tuple[int, int] | None] = [None] * node_count
        distances[source] = (0, 0)
        for _ in range(node_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                source_cost = distances[node]
                if source_cost is None:
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge.capacity <= 0:
                        continue
                    candidate_cost = _add_cost(source_cost, edge.cost)
                    if distances[edge.to] is None or candidate_cost < distances[edge.to]:
                        distances[edge.to] = candidate_cost
                        previous[edge.to] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if distances[sink] is None:
            break
        node = sink
        while node != source:
            step = previous[node]
            if step is None:
                raise RuntimeError("Incomplete augmenting path in corrected PDFA matching")
            previous_node, edge_index = step
            edge = graph[previous_node][edge_index]
            edge.capacity -= 1
            graph[node][edge.reverse_index].capacity += 1
            node = previous_node

    return [
        (gt_index, pred_index)
        for gt_index, pred_index, edge in candidate_edges
        if edge.capacity == 0
    ]


def _legacy_pdfa_image_contribution(
    preds: torch.Tensor,
    labels: torch.Tensor,
    size: list[int] | tuple[int, int],
) -> dict[str, Any]:
    # This intentionally preserves the published project's historical behavior,
    # including area-value identity and greedy matching, for reproducibility.
    pred_arr = preds.detach().cpu().numpy().astype("int64")
    label_arr = labels.detach().cpu().numpy().astype("int64")
    image = measure.label(pred_arr, connectivity=PDFA_CONNECTIVITY)
    coord_image = measure.regionprops(image)
    label = measure.label(label_arr, connectivity=PDFA_CONNECTIVITY)
    coord_label = measure.regionprops(label)

    image_area_total = [np.array(region.area) for region in coord_image]
    image_area_match = []
    distance_match = []
    for label_region in coord_label:
        centroid_label = np.array(list(label_region.centroid))
        for index, image_region in enumerate(coord_image):
            centroid_image = np.array(list(image_region.centroid))
            distance = np.linalg.norm(centroid_image - centroid_label)
            area_image = np.array(image_region.area)
            if distance < PDFA_CENTROID_DISTANCE_PIXELS:
                distance_match.append(distance)
                image_area_match.append(area_image)
                del coord_image[index]
                break
    dismatch = [area for area in image_area_total if area not in image_area_match]
    return {
        "matched_targets": len(distance_match),
        "target_count": len(coord_label),
        "false_alarm_pixels": float(np.sum(dismatch)),
        "total_pixels": float(size[0] * size[1]),
        "matched_component_pairs": None,
    }


def _validate_corrected_pdfa_inputs(
    preds: torch.Tensor,
    labels: torch.Tensor,
    size: list[int] | tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    pred_arr = preds.detach().cpu().numpy()
    label_arr = labels.detach().cpu().numpy()
    if pred_arr.ndim != 2 or label_arr.ndim != 2:
        raise ValueError(
            "component_matching PDFA expects two-dimensional prediction and label tensors"
        )
    if pred_arr.shape != label_arr.shape:
        raise ValueError(
            f"Predict and label shapes do not match: {pred_arr.shape} vs {label_arr.shape}"
        )
    if len(size) != 2:
        raise ValueError("size must contain exactly [height, width]")
    normalized_size = int(size[0]), int(size[1])
    if normalized_size != pred_arr.shape or min(normalized_size) <= 0:
        raise ValueError(
            f"size must equal the positive prediction shape: {normalized_size} vs {pred_arr.shape}"
        )
    for name, array in (("prediction", pred_arr), ("label", label_arr)):
        if not np.isfinite(array).all():
            raise ValueError(f"component_matching {name} must contain only finite binary values")
        if not np.logical_or(array == 0, array == 1).all():
            raise ValueError(
                f"component_matching {name} must be thresholded and contain only 0/1 values"
            )
    return pred_arr.astype(bool), label_arr.astype(bool), normalized_size


def corrected_pdfa_image_details(
    preds: torch.Tensor,
    labels: torch.Tensor,
    size: list[int] | tuple[int, int],
) -> dict[str, Any]:
    """Expose the exact one-to-one component/matching structures for diagnostics."""
    pred_arr, label_arr, normalized_size = _validate_corrected_pdfa_inputs(preds, labels, size)
    prediction_labels = measure.label(pred_arr, connectivity=PDFA_CONNECTIVITY)
    ground_truth_labels = measure.label(label_arr, connectivity=PDFA_CONNECTIVITY)
    pred_regions = sorted(
        measure.regionprops(prediction_labels),
        key=lambda region: region.label,
    )
    gt_regions = sorted(
        measure.regionprops(ground_truth_labels),
        key=lambda region: region.label,
    )
    matches = _deterministic_min_cost_maximum_matching(gt_regions, pred_regions)
    matched_prediction_indices = {pred_index for _, pred_index in matches}
    false_alarm_pixels = sum(
        int(region.area)
        for pred_index, region in enumerate(pred_regions)
        if pred_index not in matched_prediction_indices
    )
    contribution = {
        "matched_targets": len(matches),
        "target_count": len(gt_regions),
        "false_alarm_pixels": float(false_alarm_pixels),
        "total_pixels": float(normalized_size[0] * normalized_size[1]),
        "matched_component_pairs": [
            {
                "gt_label": int(gt_regions[gt_index].label),
                "prediction_label": int(pred_regions[pred_index].label),
            }
            for gt_index, pred_index in sorted(matches)
        ],
    }
    return {
        "contribution": contribution,
        "prediction_labels": prediction_labels,
        "ground_truth_labels": ground_truth_labels,
        "prediction_regions": pred_regions,
        "ground_truth_regions": gt_regions,
        "eligibility": [
            {
                "gt_label": int(gt_regions[gi].label),
                "prediction_label": int(pred_regions[pi].label),
                "distance": distance,
                "eligible": distance < PDFA_CENTROID_DISTANCE_PIXELS,
                "matched": (gi, pi) in matches,
            }
            for gi, pi, distance in _pdfa_component_distances(gt_regions, pred_regions)
        ],
    }


def _corrected_pdfa_image_contribution(
    preds: torch.Tensor,
    labels: torch.Tensor,
    size: list[int] | tuple[int, int],
) -> dict[str, Any]:
    return corrected_pdfa_image_details(preds, labels, size)["contribution"]


def pdfa_image_contribution(
    preds: torch.Tensor,
    labels: torch.Tensor,
    size: list[int] | tuple[int, int],
    *,
    metric_version: str = "official",
) -> dict[str, Any]:
    if metric_version not in PDFA_METRIC_VERSIONS:
        raise ValueError(
            f"Unsupported PDFA metric_version={metric_version!r}; "
            f"choices={list(PDFA_METRIC_VERSIONS)}"
        )
    if metric_version == "official":
        return _legacy_pdfa_image_contribution(preds, labels, size)
    return _corrected_pdfa_image_contribution(preds, labels, size)


def batch_intersection_union(
    output: torch.Tensor, target: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    predict = (output > 0).float()
    if len(target.shape) == 3:
        target = target.unsqueeze(1).float()
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")
    intersection = predict * ((predict == target).float())
    area_inter, _ = np.histogram(intersection.cpu(), bins=1, range=(1, 1))
    area_pred, _ = np.histogram(predict.cpu(), bins=1, range=(1, 1))
    area_lab, _ = np.histogram(target.cpu(), bins=1, range=(1, 1))
    area_union = area_pred + area_lab - area_inter
    if not (area_inter <= area_union).all():
        raise AssertionError("Intersection area should be smaller than union")
    return area_inter, area_union


def batch_intersection_union_n(
    output: torch.Tensor, target: torch.Tensor, nclass: int, score_thresh: float
) -> tuple[np.ndarray, np.ndarray]:
    output_np = output.detach().cpu().numpy()
    predict = (output_np > score_thresh).astype("int64")
    if len(target.shape) == 3:
        target_np = target.unsqueeze(1).cpu().numpy().astype("int64")
    elif len(target.shape) == 4:
        target_np = target.cpu().numpy().astype("int64")
    else:
        raise ValueError("Unknown target dimension")

    intersection = predict * (predict == target_np)
    area_inter_arr = np.zeros(intersection.shape[0])
    area_union_arr = np.zeros(intersection.shape[0])
    for batch_idx in range(intersection.shape[0]):
        area_inter, _ = np.histogram(intersection[batch_idx], bins=nclass, range=(1, nclass))
        area_pred, _ = np.histogram(predict[batch_idx], bins=nclass, range=(1, nclass))
        area_lab, _ = np.histogram(target_np[batch_idx], bins=nclass, range=(1, nclass))
        area_union = area_pred + area_lab - area_inter
        area_inter_arr[batch_idx] = area_inter.item()
        area_union_arr[batch_idx] = area_union.item()
    return area_inter_arr, area_union_arr
