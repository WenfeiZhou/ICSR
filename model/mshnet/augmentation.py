"""Native-pixel TRAIN crops with bounded target sampling and lossless geometry."""

import random
import numpy as np
from scipy.ndimage import label, find_objects
import torch
import torch.nn.functional as F

POLICY = dict(
    crop_size=256,
    resample=False,
    target_crop_probability=0.75,
    geometric="INDEPENDENT_HFLIP_VFLIP_TRANSPOSE_P0_5",
    photometric_probability=0.5,
    contrast_range=[0.9, 1.1],
    brightness_range=[-0.03, 0.03],
    photometric_clipping="ADAPT_GAIN_OFFSET_TO_OBSERVED_RANGE_NO_NEW_SATURATION",
    padding="ZERO_AFTER_IMAGENET_NORMALIZATION",
    gaussian_blur_probability=0.0,
    mask="ORIGINAL_L_UINT8_DIV255_NO_BINARIZATION_OR_INTERPOLATION",
    apply_to="ALL_TRAIN_FIT_PREPARATION_AND_QUERY_VIEWS",
    evaluation="UNCHANGED_NATIVE_PAD16",
)
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None]


def transform(image, mask, policy=POLICY, *, rng=random):
    if policy != POLICY:
        raise ValueError("Unregistered augmentation policy")
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gt = np.asarray(mask.convert("L"), dtype=np.uint8)
    if rgb.shape[:2] != gt.shape:
        raise ValueError("Training image/GT geometry mismatch")
    h, w = gt.shape
    size = policy["crop_size"]
    max_y = max(0, h - size)
    max_x = max(0, w - size)
    positive = gt > 127
    regions = []
    guided = False
    selected = None
    if positive.any() and rng.random() < policy["target_crop_probability"]:
        components, _ = label(positive, structure=np.ones((3, 3), np.uint8))
        regions = find_objects(components)
        # Pick an instance, not a positive pixel, to avoid favoring large objects.
        regions = [r for r in regions if r is not None]
        region = regions[rng.randrange(len(regions))]
        ys, xs = region
        lo_y = max(0, ys.stop - size)
        hi_y = min(ys.start, max_y)
        lo_x = max(0, xs.stop - size)
        hi_x = min(xs.start, max_x)
        if lo_y <= hi_y and lo_x <= hi_x:
            top = rng.randint(lo_y, hi_y)
            left = rng.randint(lo_x, hi_x)
            guided = True
            selected = [ys.start, ys.stop, xs.start, xs.stop]
        else:
            # Oversized annotations cannot fit entirely; use the normal crop path.
            top = rng.randint(0, max_y)
            left = rng.randint(0, max_x)
    else:
        top = rng.randint(0, max_y)
        left = rng.randint(0, max_x)
    crop = rgb[top : top + size, left : left + size].astype(np.float32) / 255.0
    target = gt[top : top + size, left : left + size].astype(np.float32) / 255.0
    gain = 1.0
    offset = 0.0
    photo = rng.random() < policy["photometric_probability"]
    if photo:
        gain = rng.uniform(*policy["contrast_range"])
        offset = rng.uniform(*policy["brightness_range"])
        lower, upper = float(crop.min()), float(crop.max())
        spread = upper - lower
        mean = float(crop.mean())
        low_offset, high_offset = policy["brightness_range"]
        limits = [gain]
        if spread > 0:
            limits.append(1.0 / spread)
        if mean > lower:
            limits.append((mean + high_offset) / (mean - lower))
        if upper > mean:
            limits.append((1 - mean - low_offset) / (upper - mean))
        gain = min(limits)
        # Intersect the declared offset interval with the no-clipping interval.
        # Shrinking gain toward 1 guarantees a nonempty feasible intersection.
        feasible_low = max(low_offset, -mean + gain * (mean - lower))
        feasible_high = min(high_offset, 1 - mean - gain * (upper - mean))
        if feasible_low > feasible_high + 1e-10:
            raise ValueError("No feasible bounded intensity transform")
        offset = min(max(offset, feasible_low), feasible_high)
        crop = (gain * (crop - mean) + mean + offset).clip(0, 1)
    normalized = (np.ascontiguousarray(crop.transpose(2, 0, 1)) - MEAN) / STD
    x = torch.from_numpy(np.ascontiguousarray(normalized))
    y = torch.from_numpy(np.ascontiguousarray(target[None]))
    x = F.pad(x, (0, size - x.shape[-1], 0, size - x.shape[-2]), value=0.0)
    y = F.pad(y, (0, size - y.shape[-1], 0, size - y.shape[-2]), value=0.0)
    geometry = [rng.random() < 0.5 for _ in range(3)]
    if geometry[0]:
        x = x.flip(-1)
        y = y.flip(-1)
    if geometry[1]:
        x = x.flip(-2)
        y = y.flip(-2)
    if geometry[2]:
        x = x.transpose(-2, -1)
        y = y.transpose(-2, -1)
    x, y = x.contiguous(), y.contiguous()
    if not torch.isfinite(x).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("Invalid augmented pixels")
    if guided and not bool((y > 0.5).any()):
        raise ValueError("Guided crop lost its selected target")
    trace = dict(
        native_size=[h, w],
        crop_xy=[left, top],
        selected_bbox=selected,
        guided=guided,
        crop_valid_size=list(target.shape),
        geometry=geometry,
        photometric=photo,
        contrast=gain,
        brightness=offset,
        resized=False,
        blurred=False,
        positive_pixels=int((y > 0.5).sum()),
        soft_pixels=int(((y > 0) & (y < 1)).sum()),
    )
    return x, y, trace
