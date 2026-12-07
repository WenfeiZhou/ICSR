"""Map the suppressive gate towards one when its raw value is below one."""

import torch


def effective_gate(raw, kind):
    if kind == 0:
        # Use the identity branch at equality, including the very first meta step.
        return torch.where(raw < 1, 1 + 0.5 * (raw - 1), raw)
    if kind == 1:
        return raw
    raise ValueError(f"Unknown coordinator object type {kind}")
