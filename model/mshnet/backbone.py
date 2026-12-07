"""The authors' RGB backbone and multi-scale SLS loss, with a training-only feature tap."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .upstream import ready


@dataclass
class Output:
    side_logits: list
    logits: torch.Tensor
    probability: torch.Tensor
    feature: torch.Tensor | None


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        if not ready():
            raise FileNotFoundError(
                "Run python scripts/prepare_mshnet.py to install MSHNet and SLS."
            )
        from ._upstream.MSHNet import MSHNet
        from ._upstream.loss import SLSIoULoss

        self.native = MSHNet(3)
        self.loss_fn = SLSIoULoss()
        for layer in self.native.modules():
            if isinstance(layer, torch.nn.AdaptiveMaxPool2d) and layer.output_size not in (
                1,
                (1, 1),
            ):
                raise ValueError("The native CUDA pooling policy covers only global max pooling.")

    def forward(self, x, epoch=None, *, capture=False):
        if x.ndim != 4 or x.shape[1] != 3 or any(s % 16 for s in x.shape[-2:]):
            raise ValueError("Expected RGB input padded to a multiple of 16.")
        if epoch is not None and epoch < 1:
            raise ValueError("Training epochs start at one.")
        observed = []
        handle = None
        if capture:
            handle = self.native.decoder_1.register_forward_hook(
                lambda _, __, y: observed.append(y)
            )
        try:
            sides, logits = self.native(x, epoch is None or epoch > 6)
        finally:
            if handle is not None:
                handle.remove()
        feature = observed[0] if capture else None
        if capture and tuple(feature.shape[1:]) != (32, x.shape[-2] // 2, x.shape[-1] // 2):
            raise ValueError("Unexpected decoder feature geometry.")
        return Output(sides, logits, logits.sigmoid(), feature)

    def main_loss(self, out, target, epoch):
        if out.logits.shape != target.shape:
            raise ValueError("Expected a full-resolution target.")
        loss = self.loss_fn(out.logits, target, 5, epoch - 1)
        scale_target = target
        for index, logits in enumerate(out.side_logits):
            if index:
                scale_target = F.max_pool2d(scale_target, 2, 2)
            loss = loss + self.loss_fn(logits, scale_target, 5, epoch - 1)
        return loss / (len(out.side_logits) + 1)

    def main_optimizer(self, lr=0.05):
        return torch.optim.Adagrad(
            self.native.parameters(),
            lr=lr,
            lr_decay=0,
            weight_decay=0,
            initial_accumulator_value=0,
            eps=1e-10,
        )
