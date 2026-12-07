"""Official IRSTD-1K and SIRST-v2 image lists and native-resolution loading."""

from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from utils import ROOT, read_json

SOURCES = {
    "IRSTD": ("IRSTD-1k", "IRSTD1k_Img", "IRSTD1k_Label", ""),
    "SIRSTV2": ("sirst-v2", "mixed", "annotations/masks", "_pixels0"),
}
COUNTS = {"IRSTD": {"train": 800, "test": 201}, "SIRSTV2": {"train": 512, "test": 256}}


@lru_cache(maxsize=1)
def checksums():
    return read_json(ROOT / "datasets/checksums.json")


def split(source, part):
    folder, images, masks, suffix = SOURCES[source]
    path = ROOT / "datasets" / folder / "img_idx" / (part + ".txt")
    ids = path.read_text(encoding="utf8").splitlines()
    if len(ids) != COUNTS[source][part] or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected size or duplicate sample in {path}.")
    rows = []
    for name in ids:
        uid = source + ":" + name
        image_sha, mask_sha = checksums()[uid]
        rows.append(
            {
                "uid": uid,
                "source": source,
                "role": part.upper(),
                "image": f"{folder}/{images}/{name}.png",
                "image_sha256": image_sha,
                "mask": f"{folder}/{masks}/{name}{suffix}.png",
                "mask_sha256": mask_sha,
            }
        )
    return rows


def training_rows():
    return split("IRSTD", "train") + split("SIRSTV2", "train")


def read_bytes(root, row, kind):
    path = Path(root) / row[kind]
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != row[kind + "_sha256"]:
        raise ValueError(f"Dataset file differs from the published split: {path}")
    return buf


def grayscale(content):
    import cv2

    a = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("The supplied image cannot be decoded.")
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    return a


def native_pair(root, row):
    with Image.open(io.BytesIO(read_bytes(root, row, "image"))) as raw:
        image = raw.convert("RGB")
    with Image.open(io.BytesIO(read_bytes(root, row, "mask"))) as raw:
        mask = raw.convert("L")
    if image.size != mask.size:
        raise ValueError(f"Image and mask geometry differ for {row['uid']}.")
    return image, mask
