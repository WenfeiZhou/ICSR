"""Deterministic source-stratified fit, calibration and feedback views."""

import hashlib
import random
from model.common.state import digest
from model.common.sampling import seed_for, view_hash
from . import transform as source_transform


class Views:
    role = "TRAIN"

    def __init__(self, decoder, ids, boxes, streams):
        self.decoder = decoder
        self.ids = list(ids)
        self.allowed = set(ids)
        self.boxes = {uid: box for uid, box in boxes.items() if uid in self.allowed}
        self.ir = [uid for uid in ids if uid.startswith("IRSTD:")]
        self.pos = [uid for uid in ids if not uid.startswith("IRSTD:") and uid not in self.boxes]
        self.empty = list(self.boxes)
        self.bank = None
        self.streams = streams

    def rank(self, purpose, uid):
        return hashlib.sha256(f"{self.streams['rank']}|42|{purpose}|{uid}".encode()).digest()

    def balanced(self, purpose, count):
        ir_pool, pos_pool = self.ir, self.pos
        if purpose == "scales":
            if self.bank is None:
                raise ValueError("Register the actual TRAIN views before source calibration")
            ir_pool = [u for u in ir_pool if self.bank["GT_pixels"][u] > 0]
            pos_pool = [u for u in pos_pool if self.bank["GT_pixels"][u] > 0]
        if count % 4 or count > 4 * min(map(len, (ir_pool, pos_pool, self.empty))):
            raise ValueError("Unsupported stratified count")
        chunks = count // 4
        if len(ir_pool) < 2 * chunks:
            raise ValueError("Too few IR sources")
        ir = sorted(ir_pool, key=lambda u: self.rank(purpose, u))[: 2 * chunks]
        sp = sorted(pos_pool, key=lambda u: self.rank(purpose, u))[:chunks]
        bl = sorted(self.empty, key=lambda u: self.rank(purpose, u))[:chunks]
        return [u for i in range(chunks) for u in (ir[2 * i], sp[i], bl[i], ir[2 * i + 1])]

    def order(self, epoch, purpose, count=None):
        if purpose in ("head_cache", "scales"):
            result = self.balanced(purpose, count)
        elif purpose == "theta":
            result = sorted(self.ids, key=lambda u: self.rank("theta", u))[:count]
        elif purpose == "fit":
            result = list(self.ids)
            random.Random(seed_for(42, 1500 + epoch, self.streams["fit_order"])).shuffle(result)
            if count is not None:
                result = result[:count]
        else:
            raise ValueError("Unregistered ordering purpose")
        return result

    def batch(self, ids, epoch, purpose, device):
        import torch

        if not ids or len(set(ids)) != len(ids) or not set(ids) <= self.allowed:
            raise ValueError("Non-fitting or repeated UID")
        # Fixed bank views are independent of fit iteration; they are regenerated from source bytes and hash checked.
        render_purpose = (
            self.streams["feedback_view"] if purpose in ("scales", "query", "bank") else purpose
        )
        render_epoch = (
            1500 if purpose in ("scales", "query", "bank", "head_cache", "theta") else 1500 + epoch
        )
        pairs = self.decoder.pairs(ids)
        tensors = []
        try:
            for uid, (im, ma) in zip(ids, pairs, strict=True):
                rng = random.Random(seed_for(42, render_epoch, render_purpose, uid))
                if uid in self.boxes:
                    box = tuple(self.boxes[uid])
                    with im.crop(box) as src, ma.crop(box) as lab:
                        x, y = source_transform.transform(
                            src, lab, training=True, rng=rng, size=256
                        )
                    if bool(y.any()):
                        raise ValueError("A positive pixel entered a certified native-empty crop")
                else:
                    x, y = source_transform.transform(im, ma, training=True, rng=rng, size=256)
                assert (
                    x.shape == (3, 256, 256)
                    and y.shape == (1, 256, 256)
                    and torch.isfinite(x).all()
                    and torch.isfinite(y).all()
                )
                if self.bank is not None and purpose in ("scales", "query"):
                    assert view_hash(x, y, uid) == self.bank["hashes"][uid]
                tensors.append((x, y))
        finally:
            for im, ma in pairs:
                im.close()
                ma.close()
        return (
            torch.stack([x for x, _ in tensors]).to(device),
            torch.stack([y for _, y in tensors]).to(device),
            list(ids),
        )

    def query(self, epoch, batch, exclude, device):
        denied = set(exclude)
        selected = []
        if self.bank is None:
            raise ValueError("Initialize the fixed training views before sampling feedback.")
        ir = [u for u in self.ir if self.bank["GT_pixels"][u] > 0]
        pos = [u for u in self.pos if self.bank["GT_pixels"][u] > 0]
        for slot, pool in (("IR", ir), ("S_pos", pos), ("blank", self.empty), ("global", self.ids)):
            req = f"query|{epoch}|{batch}|{slot}"
            u = min((u for u in pool if u not in denied), key=lambda k: self.rank(req, k))
            selected.append(u)
            denied.add(u)
        return self.batch(selected, 0, "query", device)

    def attach(self, bank):
        if set(bank["hashes"]) != self.allowed or set(bank["GT_pixels"]) != self.allowed:
            raise ValueError("The saved fixed feedback views do not match this training subset.")
        self.bank = bank

    def build_bank(self):
        """Build fixed TRAIN-only feedback views directly from the official data."""
        pixels, hashes = {}, {}
        for start in range(0, len(self.ids), 8):
            x, y, ids = self.batch(self.ids[start : start + 8], 0, "bank", "cpu")
            for xx, yy, uid in zip(x, y, ids, strict=True):
                pixels[uid] = int((yy > 0.5).sum())
                hashes[uid] = view_hash(xx, yy, uid)
        bank = {"hashes": hashes, "GT_pixels": pixels, "digest": digest(hashes)}
        self.attach(bank)
        return bank
