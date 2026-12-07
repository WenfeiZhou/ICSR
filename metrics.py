"""Native-resolution infrared small-target metrics. Units: percentages and Fa ppm.

Published SCTransNet evaluation semantics are intentionally preserved,
including grey-mask histogram behavior and equal-area exclusion in official Fa.
Target F1 uses a separate binary GT and one-to-one minimum-cost maximum matching.
"""

import math
import numpy as np
from model.common.reference import metrics as reference
from model.common import scoring


class NativeMetrics:
    def __init__(self, *, float64_fa=False):
        self.float64_fa = float64_fa
        self.rows = []
        self.ids = set()
        self.pixel = dict(TP=0, FP=0, FN=0, TN=0)

    def update(self, probability, gt8, image_id=None):
        p, g = np.asarray(probability), np.asarray(gt8)
        if p.ndim != 2 or p.shape != g.shape or g.dtype != np.uint8:
            raise ValueError("Expected native HxW probability and uint8 GT of identical shape")
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Invalid probabilities")
        if image_id is not None:
            if image_id in self.ids:
                raise ValueError("Duplicate evaluation image: " + str(image_id))
            self.ids.add(image_id)
        pred, truth = p > 0.5, g.astype(np.float32) / 255.0 > 0.5
        row = scoring.counts(pred, g, scoring.metadata(g), reference)
        row["image_id"] = image_id
        row["shape"] = list(g.shape)
        self.rows.append(row)
        self.pixel["TP"] += int(np.count_nonzero(pred & truth))
        self.pixel["FP"] += int(np.count_nonzero(pred & ~truth))
        self.pixel["FN"] += int(np.count_nonzero(~pred & truth))
        self.pixel["TN"] += int(np.count_nonzero(~pred & ~truth))
        return row

    def compute(self):
        if not self.rows:
            raise ValueError("Empty evaluation population")
        result = scoring.aggregate(self.rows, float64_fa=self.float64_fa)
        c, t, m = result["counts"], result["target"], result["metrics"]
        t.update({k: c[k] for k in ("TP", "FP", "FN", "Npred", "Ngt")})
        t.update(TN=None, TN_definition="Not defined for connected-component target detection")
        result["pixel"] = dict(self.pixel)
        result["protocol"] = "native_component_and_pixel_metrics"
        result["units"] = dict(IoU="percent", nIoU="percent", Pd="percent", Fa="ppm", F1="percent")
        if not all(math.isfinite(v) for v in m.values()):
            raise ValueError("Nonfinite evaluation result")
        return result
