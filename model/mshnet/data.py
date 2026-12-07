"""Official train-only input population and reproducible native-pixel views."""

from collections import Counter
import hashlib
import math
import random

import numpy as np
import torch

from dataset import native_pair, training_rows
from model.common.state import digest
from utils import ROOT, read_json
from .augmentation import transform


def seed_for(*parts):
    data = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little") % (2**31)


def view_hash(x, y, uid):
    def tensor_hash(value):
        t = value.detach().cpu().contiguous()
        return hashlib.sha256(
            str((str(t.dtype), tuple(t.shape))).encode() + t.numpy().tobytes()
        ).hexdigest()

    return digest({"uid": uid, "image": tensor_hash(x), "target": tensor_hash(y)})


class TrainViews:
    role = "TRAIN"

    def __init__(self, root, config, sampling):
        self.root, self.cfg = root, config
        self.seed, self.query_key = config["seed"], sampling["query"]
        rows = training_rows()
        if Counter(row["source"] for row in rows) != config["training_sets"]:
            raise ValueError("The MSHNet protocol requires both official training lists.")
        # The dataset prefix is part of the hash that determines the crop for each image.
        self.rows = {row["uid"].replace("IRSTD:", "IRSTD1K:", 1): row for row in rows}
        self.ids = tuple(self.rows)
        manifest = [
            (uid, row["image_sha256"], row["mask_sha256"]) for uid, row in self.rows.items()
        ]
        if (
            len(self.ids) != config["train_images"]
            or digest(manifest) != config["training_manifest_sha256"]
        ):
            raise ValueError("The ordered training IDs or file identities have changed.")
        self.seeds = None
        if self.query_key == "published_feedback_seeds":
            schedule = read_json(ROOT / "configs/sampling/mshnet.json")
            if digest(schedule) != config["feedback_seeds_sha256"]:
                raise ValueError("The published feedback sampling table has changed.")
            size = config["train_batch_size"]
            epochs = config["epochs"] - config["pure_through"]
            slots = math.ceil(math.ceil(len(self.ids) / size) / config["feedback_every_batches"])
            if (
                schedule["seed"] != self.seed
                or schedule["first_epoch"] != config["auxiliary_start_epoch"]
                or schedule["batch_interval"] != config["feedback_every_batches"]
                or len(schedule["seeds"]) != epochs
                or any(len(row) != slots for row in schedule["seeds"])
            ):
                raise ValueError("Use a named query stream for a custom seed or schedule.")
            self.seeds = schedule["seeds"]

    def query_seed(self, epoch, batch):
        if self.seeds is None:
            return seed_for(self.seed, epoch, batch, self.query_key)
        return self.seeds[epoch - self.cfg["auxiliary_start_epoch"]][
            batch // self.cfg["feedback_every_batches"]
        ]

    def order(self, epoch, stream="fit"):
        rng = np.random.default_rng(seed_for(self.seed, epoch, stream, "order"))
        return [self.ids[i] for i in rng.permutation(len(self.ids))]

    def view(self, uid, epoch, stream):
        row = self.rows[uid]
        image, mask = native_pair(self.root, row)
        rng = random.Random(seed_for(self.seed, epoch, stream, uid))
        with image, mask:
            x, y, _ = transform(image, mask, self.cfg["augmentation"], rng=rng)
        return x, y, uid

    def batch(self, ids, epoch, stream, device):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected a nonempty batch of distinct training IDs.")
        xs, ys, uids = zip(*(self.view(uid, epoch, stream) for uid in ids))
        return torch.stack(xs).to(device), torch.stack(ys).to(device), list(uids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        epoch, uid = key
        return self.view(uid, epoch, "fit")
