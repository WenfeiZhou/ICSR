from .metrics import pdfa_image_contribution


def label_component_rows(probability, target, components, sample_ids):
    """Diagnostic labels only: exact one-to-one match identity, no proxy band."""
    if target.shape != probability.shape or len(sample_ids) != probability.shape[0]:
        raise ValueError("component diagnostic batch identity mismatch")
    rows = []
    for bi, (image_components, sample_id) in enumerate(zip(components, sample_ids, strict=True)):
        p = (probability[bi, 0].detach().cpu() > 0.5).float()
        gt = (target[bi, 0].detach().cpu() > 0.5).float()
        contribution = pdfa_image_contribution(
            p, gt, list(p.shape), metric_version="component_matching"
        )
        matched = {
            int(pair["prediction_label"]): int(pair["gt_label"])
            for pair in contribution["matched_component_pairs"]
        }
        image_rows = [
            {
                **row,
                "sample_id": str(sample_id),
                "batch_item": bi,
                "slot": slot,
                "label": int(row["component_label"] not in matched),
                "identity": "FP" if row["component_label"] not in matched else "TP",
                "matched_gt_label": matched.get(row["component_label"]),
            }
            for slot, row in enumerate(image_components)
        ]
        if (
            sum(r["area"] for r in image_rows if r["label"] == 1)
            != contribution["false_alarm_pixels"]
        ):
            raise ValueError("component areas do not reproduce one-to-one Fa")
        if len(matched) != sum(r["label"] == 0 for r in image_rows):
            raise ValueError("component TP labels do not reproduce matcher")
        rows.extend(image_rows)
    return rows
