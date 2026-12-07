import hashlib
import numpy as np
import torch


def seed_for(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16) % 2**32


def view_hash(x, y, uid):
    h = hashlib.sha256(uid.encode())
    for value in (x, y):
        a = value.detach().cpu().contiguous().numpy()
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()
