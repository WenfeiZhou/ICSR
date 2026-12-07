"""Training views for the DNANet and L2SK-UNet adaptations."""

from __future__ import annotations

import random

import numpy as np
import torch

from dataset import grayscale, native_pair, read_bytes, training_rows
from utils import ROOT, read_json
from .sampling import seed_for


class Pairs:
    def __init__(self, root):
        self.root = root
        self.rows = {r["uid"]: r for r in training_rows()}

    def pairs(self, ids):
        return [native_pair(self.root, self.rows[uid]) for uid in ids]


class TrainingViews:
    role = "TRAIN"

    def __init__(self, root, cfg, streams):
        self.source = Pairs(root)
        self.cfg, self.seed, self.streams = cfg, cfg["seed"], streams
        self.index = self.source.rows
        self.ids = list(self.index)
        self.is_dna = cfg["backbone"] == "DNANet"
        self.feedback = self
        if self.is_dna:
            from model.dnanet.views import Views

            data = read_json(ROOT / "configs/sampling/dnanet.json")
            ids, boxes = data["feedback_ids"], data["empty_boxes"]
            if (
                len(set(ids)) != 1056
                or not set(ids).issubset(self.index)
                or len(boxes) != 255
                or not set(boxes).issubset(self.index)
            ):
                raise ValueError(
                    "Unexpected DNANet feedback subset or background crop configuration."
                )
            self.native_fit = Views(self.source, self.ids, boxes, streams)
            self.feedback = Views(self.source, ids, boxes, streams)

    def order(self, epoch, purpose, count=None):
        if self.is_dna and epoch > self.cfg["prefix_epochs"]:
            return self.native_fit.order(epoch, purpose, count)
        ids = list(self.ids)
        np.random.default_rng(seed_for(self.seed, epoch, purpose)).shuffle(ids)
        return ids[:count]

    def one(self, uid, epoch, purpose):
        if self.is_dna:
            if epoch > self.cfg["prefix_epochs"]:
                xs, ys, _ = self.native_fit.batch([uid], epoch, purpose, "cpu")
                return xs[0], ys[0]
            from model.dnanet import warmup

            image, mask = native_pair(self.source.root, self.index[uid])
            base = random.Random(seed_for(self.seed, epoch, purpose, uid))
            with image, mask:
                if epoch <= self.cfg["first_batch_size_through"]:
                    return warmup.official_transform(image, mask, training=True, rng=base)
                extra = random.Random(
                    seed_for(self.seed, epoch, purpose, uid, self.streams["prefix_intensity"])
                )
                x, y, _ = warmup.transform(
                    image, mask, rng=base, extra=extra, size=self.cfg["image_size"]
                )
                return x, y

        from model.l2sk.transform import transform

        row = self.index[uid]
        x = grayscale(read_bytes(self.source.root, row, "image")).astype(np.float32) / 255.0
        y = grayscale(read_bytes(self.source.root, row, "mask")).astype(np.float32) / 255.0
        return transform(x, y, training=True, cfg=self.cfg, uid=uid, epoch=epoch, purpose=purpose)

    def batch(self, ids, epoch, purpose, device):
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected a nonempty training batch of distinct images.")
        values = [self.one(uid, epoch, purpose) for uid in ids]
        return (
            torch.stack([x for x, _ in values]).to(device),
            torch.stack([y for _, y in values]).to(device),
            list(ids),
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        epoch, uid = key
        x, y = self.one(uid, epoch, "fit")
        return x, y, uid


class EpochBatches:
    def __init__(self, views, batch_size):
        self.views, self.batch_size = views, batch_size
        self.epoch = 1

    def __len__(self):
        return len(self.views) // self.batch_size

    def __iter__(self):
        ids = self.views.order(self.epoch, "fit")
        for pos in range(0, len(ids), self.batch_size):
            yield [(self.epoch, uid) for uid in ids[pos : pos + self.batch_size]]
