"""Native-space input transforms for DNANet."""

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF


def basic_crop(image, mask, *, rng, patch_size=256, pos_prob=0.5, trace=None):
    if image.ndim != 3 or image.shape[2] != 3 or mask.ndim != 2:
        raise ValueError("Expected native HWC RGB and HW soft mask")
    if image.shape[:2] != mask.shape:
        raise ValueError("Image/mask geometry mismatch")
    h, w = mask.shape
    if min(h, w) < patch_size:
        bottom, right = max(h, patch_size) - h, max(w, patch_size) - w
        image = np.pad(image, ((0, bottom), (0, right), (0, 0)), mode="constant")
        mask = np.pad(mask, ((0, bottom), (0, right)), mode="constant")
        h, w = mask.shape
    cur_prob = rng.random()
    selected = None
    if pos_prob is None or cur_prob > pos_prob or mask.max() == 0:
        branch = "uniform"
        h_start = rng.randint(0, h - patch_size)
        w_start = rng.randint(0, w - patch_size)
    else:
        branch = "target_guided"
        loc = np.where(mask > 0)
        idx = 0 if len(loc[0]) <= 1 else rng.randint(0, len(loc[0]) - 1)
        selected = [int(loc[0][idx]), int(loc[1][idx])]
        h_start = rng.randint(max(0, loc[0][idx] - patch_size), min(loc[0][idx], h - patch_size))
        w_start = rng.randint(max(0, loc[1][idx] - patch_size), min(loc[1][idx], w - patch_size))
    if trace is not None:
        trace.update(
            branch=branch,
            selected_pixel=selected,
            top=int(h_start),
            left=int(w_start),
            patch_size=patch_size,
            resized=False,
        )
    return (
        image[h_start : h_start + patch_size, w_start : w_start + patch_size],
        mask[h_start : h_start + patch_size, w_start : w_start + patch_size],
    )


def transform(image, mask, *, training, rng, size=256, trace=None):
    if mask.mode != "L" or image.size != mask.size:
        raise ValueError("Bound uint8 L soft mask and matching native image required")
    image = image.convert("RGB")
    if training:
        flip = rng.random() < 0.5
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        x, y = basic_crop(
            np.asarray(image), np.asarray(mask), rng=rng, patch_size=size, pos_prob=0.5, trace=trace
        )
        image = Image.fromarray(np.ascontiguousarray(x))
        blur = rng.random() < 0.5
        radius = rng.random() if blur else None
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))
        if trace is not None:
            trace.update(horizontal_flip=flip, gaussian_blur=blur, blur_radius=radius)
        x = TF.normalize(
            TF.to_tensor(np.array(image)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        )
    else:
        # Pad in normalized pixel space.
        # normalize original RGB first, then constant zero in normalized space.
        x = TF.normalize(
            TF.to_tensor(np.array(image)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        )
        h, w = x.shape[-2:]
        x = torch.nn.functional.pad(x, (0, (-w) % 16, 0, (-h) % 16))
        y = np.asarray(mask)
    y = torch.from_numpy(np.array(y, dtype=np.float32, copy=True)[None] / 255.0)
    return x, y
