"""Complete branch state and durable epoch-boundary transactions."""

from pathlib import Path
from contextlib import contextmanager
import copy, hashlib, json, os, random
import numpy as np
import torch


def rng_state():
    n = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(n[0], torch.from_numpy(n[1].astype(np.int64)), n[2], n[3], n[4]),
        torch_cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    )


def digest(value):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            y = x.detach().cpu().contiguous()
            h.update(str((y.dtype, tuple(y.shape))).encode())
            h.update(y.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda a: str(a)):
                h.update(repr(k).encode())
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode())

    visit(value)
    return h.hexdigest()
