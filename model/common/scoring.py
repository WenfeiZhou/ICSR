"""Target micro-F1 with frozen component_matching matching; official pixel/area views stay separate."""

import numpy as np
from skimage import measure
from fractions import Fraction
from types import SimpleNamespace


def metadata(gt8):
    gt = gt8.astype(np.float32) / 255.0
    compact = lambda a: [
        SimpleNamespace(centroid=r.centroid)
        for r in measure.regionprops(measure.label(a, connectivity=2))
    ]
    return dict(
        legacy=compact(gt.astype(np.int64)),
        target=compact(gt > 0.5),
        lab=int(np.histogram(gt, bins=1, range=(1, 1))[0][0]),
        ni_lab=int((gt8 == 255).sum()),
    )


def counts(pred, gt8, meta, metric):
    assert pred.dtype == bool and pred.shape == gt8.shape
    regions = measure.regionprops(measure.label(pred, connectivity=2))
    pairs = metric._deterministic_min_cost_maximum_matching(meta["target"], regions)
    matched_prediction_ids = {j for _, j in pairs}
    n = len(regions)
    g = len(meta["target"])
    m = len(pairs)
    areas = [int(r.area) for r in regions]
    remaining = list(range(n))
    legacy_areas = []
    for target in meta["legacy"]:
        for k, j in enumerate(remaining):
            if np.linalg.norm(np.asarray(target.centroid) - regions[j].centroid) < 3:
                legacy_areas.append(areas[j])
                del remaining[k]
                break
    i = int((pred & (gt8 == 255)).sum())
    a = int(pred.sum())
    return dict(
        Npred=n,
        Ngt=g,
        M=m,
        TP=m,
        FP=n - m,
        FN=g - m,
        pairs=[list(p) for p in pairs],
        intersection=i,
        union=a + meta["lab"] - i,
        niou_union=a + meta["ni_lab"] - i,
        legacy_GT=len(meta["legacy"]),
        legacy_M=len(legacy_areas),
        legacy_FP_area=sum(a for a in areas if a not in legacy_areas),
        corrected_FP_area=sum(areas[j] for j in range(n) if j not in matched_prediction_ids),
        pixels=pred.size,
    )


def fraction(c):
    d = c["Npred"] + c["Ngt"]
    return Fraction(2 * c["M"], d) if d else Fraction(0)


def aggregate(rows, *, float64_fa=False):
    keys = [
        "Npred",
        "Ngt",
        "M",
        "TP",
        "FP",
        "FN",
        "intersection",
        "union",
        "legacy_GT",
        "legacy_M",
        "legacy_FP_area",
        "corrected_FP_area",
        "pixels",
    ]
    t = {k: sum(r[k] for r in rows) for k in keys}
    assert t["TP"] == t["M"] and t["FP"] == t["Npred"] - t["M"] and t["FN"] == t["Ngt"] - t["M"]
    def fa(area):
        if float64_fa:
            return 1e6 * (area / t["pixels"])
        inverse_pixels = np.float32(1) / np.float32(t["pixels"])
        return 1e6 * float(np.float32(inverse_pixels) * np.float32(area))

    return dict(
        counts=t,
        target=dict(
            F1=100 * float(fraction(t)),
            F1_fraction=str(fraction(t)),
            Precision=100 * t["M"] / t["Npred"] if t["Npred"] else 0.0,
            Recall=100 * t["M"] / t["Ngt"] if t["Ngt"] else 0.0,
        ),
        metrics=dict(
            IoU=100 * t["intersection"] / (t["union"] + np.spacing(1)),
            nIoU=100
            * float(np.mean([r["intersection"] / (r["niou_union"] + np.spacing(1)) for r in rows])),
            Pd=100 * t["legacy_M"] / t["legacy_GT"] if t["legacy_GT"] else 0.0,
            Fa=fa(t["legacy_FP_area"]),
        ),
        component_matching=dict(
            Pd=100 * t["M"] / t["Ngt"] if t["Ngt"] else 0.0, Fa=fa(t["corrected_FP_area"])
        ),
        images=len(rows),
    )
