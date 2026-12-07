"""Deterministic native-crop augmentation and epoch-explicit sampling."""

import hashlib
import numpy as np
import torch
from scipy.ndimage import label
from torch.utils.data import Dataset, Sampler, DataLoader
from PIL import Image
import io
from dataset import training_rows, read_bytes


def seed_for(seed, *parts):
    payload = "|".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def augment(x, y, *, seed, config, crop_key=None, hard_crop_stream="empty_crop"):
    r = np.random.default_rng(seed)
    side = config["crop_size"]
    h, w = x.shape
    if h < side or w < side:
        pad = ((0, max(0, side - h)), (0, max(0, side - w)))
        x = np.pad(x, pad, mode="constant")
        y = np.pad(y, pad, mode="constant")
        h, w = x.shape
    top = int(r.integers(h - side + 1))
    left = int(r.integers(w - side + 1))
    target_crop = False
    if r.random() < config["target_crop_probability"]:
        components, n = label(y > 0.5, np.ones((3, 3), np.uint8))
        if n:
            yy, xx = np.where(components == int(r.integers(1, n + 1)))
            jitter = config["center_jitter"]
            dy, dx = r.integers(-jitter, jitter + 1, 2)
            top = int(np.clip(round(float(yy.mean())) - side // 2 + dy, 0, h - side))
            left = int(np.clip(round(float(xx.mean())) - side // 2 + dx, 0, w - side))
            target_crop = True
    old_top, old_left = top, left
    changed = False
    if crop_key is not None:
        from .crops import select

        top, left, changed = select(y, top, left, target_crop, crop_key, hard_crop_stream)
    x = x[top : top + side, left : left + side] / 255.0
    y = y[top : top + side, left : left + side]
    rotation = int(r.integers(4))
    x = np.rot90(x, rotation)
    y = np.rot90(y, rotation)
    flip = bool(r.integers(2))
    if flip:
        x = np.fliplr(x)
        y = np.fliplr(y)
    # Intensity changes only affect x; labels retain original soft values.
    gamma = float(r.uniform(*config["gamma"]))
    contrast = float(r.uniform(*config["contrast"]))
    offset = float(r.uniform(*config["brightness"]))
    x = (np.clip(x, 0, 1) ** gamma - 0.5) * contrast + 0.5 + offset
    sigma = float(r.uniform(0, config["noise_sigma_max"]))
    if sigma:
        x = x + r.normal(0, sigma, x.shape)
    x = np.clip(x, 0, 1).astype(np.float32)
    return (
        x,
        np.ascontiguousarray(y, dtype=np.float32),
        dict(
            top=top,
            left=left,
            original_top=old_top,
            original_left=old_left,
            hard_background=changed,
            target_crop=target_crop,
            rotation=rotation,
            flip=flip,
            gamma=gamma,
            contrast=contrast,
            offset=offset,
            noise_sigma=sigma,
        ),
    )


class EpochSampler(Sampler):
    """Keys carry the epoch into persistent workers; no parent-only mutable state."""

    def __init__(self, indices, *, seed, branch, epoch, stream="fit"):
        self.indices = list(indices)
        self.seed = seed
        self.branch = branch
        self.epoch = epoch
        self.stream = stream
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("Duplicate training index")

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        r = np.random.default_rng(
            seed_for(self.seed, self.branch, self.epoch, self.stream, "order")
        )
        for index in r.permutation(self.indices).tolist():
            yield (self.branch, self.epoch, self.stream, index)


def make_train_loader(dataset, *, branch, epoch, batch_size, workers, pin_memory=True):
    indices = [
        i for i, r in enumerate(dataset.rows) if branch != "TARGET" or r["source"] == "IRSTD"
    ]
    sampler = EpochSampler(indices, seed=dataset.config["seed"], branch=branch, epoch=epoch)
    generator = torch.Generator().manual_seed(
        seed_for(dataset.config["seed"], branch, epoch, "workers") % (2**63)
    )
    args = dict(
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        drop_last=False,
        pin_memory=pin_memory,
        generator=generator,
    )
    if workers:
        args.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **args)


class TrainingData(Dataset):
    def __init__(self, root, config, streams):
        self.root = root
        self.rows = training_rows()
        self.config = config["data"]
        self.streams = streams
        self.stats = config["normalization"]

    def pixels(self, row):
        with Image.open(io.BytesIO(read_bytes(self.root, row, "image"))) as im:
            x = np.array(im.convert("I"), dtype=np.float32)
        with Image.open(io.BytesIO(read_bytes(self.root, row, "mask"))) as im:
            y = np.array(im.convert("L"), dtype=np.float32) / 255.0
        if x.shape != y.shape:
            raise ValueError("Input image and target geometry differ.")
        return x, y

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        branch, epoch, stream, index = key
        row = self.rows[index]
        x, y = self.pixels(row)
        x, y, meta = augment(
            x,
            y,
            seed=seed_for(
                self.config["seed"],
                self.streams["bank_view"] if branch == "fixed_feedback" else branch,
                epoch,
                stream,
                row["uid"],
            ),
            config=self.config,
            crop_key=(branch, epoch, stream, row["uid"]),
            hard_crop_stream=self.streams["hard_crop"],
        )
        stat = self.stats[row["source"]]
        x = (x - stat["mean"]) / stat["std"]
        return (
            torch.from_numpy(np.ascontiguousarray(x[None])),
            torch.from_numpy(y[None]),
            dict(
                uid=row["uid"],
                source=row["source"],
                epoch=epoch,
                branch=branch,
                stream=stream,
                **meta,
            ),
        )
