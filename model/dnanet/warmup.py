"""DNANet backbone warm-up augmentations before the instance-training phase."""

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torchvision.transforms import functional as TF

PROFILE = {
    "blur_probability": 0.1,
    "blur_radius_maximum": 0.5,
    "intensity_gain": [0.9, 1.1],
    "intensity_offset": [-0.02, 0.02],
    "intensity_probability": 0.5,
}


def official_transform(img, mask, *, training, rng, size=256):
    """Same operation order/interpolation as pinned author's Train/TestSetLoader."""
    img = img.convert("RGB")
    if mask.mode not in ("L", "1"):
        raise ValueError("Single-channel author mask required; no silent conversion")
    if training:
        if rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        long_size = rng.randint(int(size * 0.5), int(size * 2))
        w, h = img.size
        if h > w:
            oh = long_size
            ow = int(w * long_size / h + 0.5)
            short_size = ow
        else:
            ow = long_size
            oh = int(h * long_size / w + 0.5)
            short_size = oh
        img = img.resize((ow, oh), Image.Resampling.BILINEAR)
        mask = mask.resize((ow, oh), Image.Resampling.NEAREST)
        if short_size < size:
            border = (0, 0, max(0, size - ow), max(0, size - oh))
            img = ImageOps.expand(img, border=border, fill=0)
            mask = ImageOps.expand(mask, border=border, fill=0)
        w, h = img.size
        x1 = rng.randint(0, w - size)
        y1 = rng.randint(0, h - size)
        box = (x1, y1, x1 + size, y1 + size)
        img = img.crop(box)
        mask = mask.crop(box)
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.random()))
    else:
        img = img.resize((size, size), Image.Resampling.BILINEAR)
        mask = mask.resize((size, size), Image.Resampling.NEAREST)
    x = TF.normalize(TF.to_tensor(np.array(img)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    y = torch.from_numpy(
        np.expand_dims(np.array(mask, dtype=np.float32), 0).astype(np.float32) / 255.0
    )
    return x, y


def geometry(x, y, code):
    if code & 1:
        x = x.flip(-1)
        y = y.flip(-1)
    if code & 2:
        x = x.flip(-2)
        y = y.flip(-2)
    if code & 4:
        x = x.transpose(-1, -2)
        y = y.transpose(-1, -2)
    return x.contiguous(), y.contiguous()


def transform(image, mask, *, rng, extra, size=256):
    image = image.convert("RGB")
    if mask.mode not in ("L", "1"):
        raise ValueError("Single-channel mask required")
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    long_size = rng.randint(int(size * 0.5), int(size * 2))
    w, h = image.size
    if h > w:
        oh = long_size
        ow = int(w * long_size / h + 0.5)
        short = ow
    else:
        ow = long_size
        oh = int(h * long_size / w + 0.5)
        short = oh
    image = image.resize((ow, oh), Image.Resampling.BILINEAR)
    mask = mask.resize((ow, oh), Image.Resampling.NEAREST)
    if short < size:
        border = (0, 0, max(0, size - ow), max(0, size - oh))
        image = ImageOps.expand(image, border=border, fill=0)
        mask = ImageOps.expand(mask, border=border, fill=0)
    w, h = image.size
    left = rng.randint(0, w - size)
    top = rng.randint(0, h - size)
    box = (left, top, left + size, top + size)
    image = image.crop(box)
    mask = mask.crop(box)
    blur_draw = rng.random()
    radius = rng.random() if blur_draw < 0.5 else 0.0
    blurred = blur_draw < PROFILE["blur_probability"]
    if blurred:
        image = image.filter(
            ImageFilter.GaussianBlur(radius=radius * PROFILE["blur_radius_maximum"])
        )
    x = TF.to_tensor(np.array(image))
    y = torch.from_numpy(np.array(mask, dtype=np.float32)[None] / 255.0)
    code = extra.randrange(8)
    x, y = geometry(x, y, code)
    gain, offset = 1.0, 0.0
    if extra.random() < PROFILE["intensity_probability"]:
        gain = extra.uniform(*PROFILE["intensity_gain"])
        offset = extra.uniform(*PROFILE["intensity_offset"])
    # Keep a monotone affine map. Adapt its parameters, not individual pixels,
    # so negative offsets cannot flatten an entire dim image into zero.
    lo, hi, mean = float(x.min()), float(x.max()), float(x.mean())
    gain = min(gain, 1.0 / max(hi - lo, 1e-12))
    lower = -(mean + gain * (lo - mean))
    upper = 1.0 - (mean + gain * (hi - mean))
    offset = min(max(offset, lower), max(lower, upper))
    changed = mean + gain * (x - mean) + offset
    # Only a final floating-point roundoff clamp; violations >1e-6 are errors.
    if float(changed.min()) < -1e-6 or float(changed.max()) > 1.0 + 1e-6:
        raise ValueError("Intensity range constraint failed")
    clipped = float(((changed < -1e-6) | (changed > 1.0 + 1e-6)).float().mean())
    x = changed.clamp(0, 1)
    x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return (
        x,
        y,
        dict(
            d4=code,
            gain=gain,
            offset=offset,
            clipped_fraction=clipped,
            blur=blurred,
            blur_radius=radius * 0.5 if blurred else 0.0,
        ),
    )
