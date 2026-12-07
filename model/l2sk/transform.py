import cv2
import numpy as np
import torch
from model.common.sampling import seed_for


def transform(x, y, *, training, cfg, uid, epoch, purpose):
    if tuple(x.shape) != (512, 512):
        x = cv2.resize(x, (512, 512), interpolation=cv2.INTER_LINEAR)
        y = cv2.resize(y, (512, 512), interpolation=cv2.INTER_NEAREST)
    aug = cfg["augmentation"]
    if training and aug["enabled"]:
        rng = np.random.default_rng(seed_for(cfg["seed"], epoch, purpose, uid))
        if aug["horizontal_flip"] and rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        if aug["vertical_flip"] and rng.random() < 0.5:
            x, y = x[::-1, :], y[::-1, :]
        if aug["rotation90"]:
            k = int(rng.integers(4))
            x, y = np.rot90(x, k), np.rot90(y, k)
        x = np.power(np.clip(x, 0, 1), rng.uniform(*aug["gamma"]))
        mean = x.mean()
        x = (x - mean) * rng.uniform(*aug["contrast"]) + mean + rng.uniform(*aug["brightness"])
        sigma = rng.uniform(0, aug["noise_sigma_max"])
        x = np.clip(x + rng.normal(0, sigma, x.shape), 0, 1)
    return torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)), torch.from_numpy(
        np.ascontiguousarray(y[None], dtype=np.float32)
    )
