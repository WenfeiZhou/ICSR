"""Deterministic global max pooling for channel attention."""

import torch
from torch import nn


class GlobalMaxPool1x1(nn.Module):
    def forward(self, x):
        if x.ndim != 4 or x.shape[-1] < 1 or x.shape[-2] < 1:
            raise ValueError("Only nonempty BCHW global1x1 pooling")
        # dim max keeps the first flattened index on a tie, unlike amax's split gradient.
        return x.flatten(2).max(dim=2, keepdim=True).values.unsqueeze(-1)


def install_on_native(native):
    """Replace only state-free ChannelAttention.max_pool modules on an isolated copy."""
    names = []
    for name, module in native.named_modules():
        if module.__class__.__name__ != "ChannelAttention":
            continue
        pool = module.max_pool
        if (
            not isinstance(pool, nn.AdaptiveMaxPool2d)
            or pool.output_size not in (1, (1, 1))
            or pool.return_indices
        ):
            raise ValueError("Unexpected original ChannelAttention pooling contract")
        replacement = GlobalMaxPool1x1()
        replacement.train(pool.training)
        module.max_pool = replacement
        names.append(name + ".max_pool")
    if not names:
        raise ValueError("No bound DNANet ChannelAttention found")
    return names
