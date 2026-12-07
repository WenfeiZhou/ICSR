from dataclasses import dataclass
import torch
from .vendor.l2sknet.L2SKNet import L2SKNet_UNet


class Native(L2SKNet_UNet):
    @property
    def outc(self):
        return self.Conv

    def forward(self, x, *, return_logits=False):
        if not return_logits:
            return super().forward(x)
        captured = []
        handle = self.Conv.register_forward_hook(lambda module, args, out: captured.append(out))
        try:
            super().forward(x)
            return captured[-1]
        finally:
            handle.remove()


@dataclass
class Output:
    probability: torch.Tensor
    logits: torch.Tensor | None = None
    feature: torch.Tensor | None = None


class Adapter(torch.nn.Module):
    feature_channels = 16

    def __init__(self):
        super().__init__()
        self.native = Native()

    def forward(self, image, epoch=0, *, capture=False):
        if image.ndim != 4 or image.shape[1] != 1 or any(v % 8 for v in image.shape[-2:]):
            raise ValueError("Native B1HW input with spatial multiples of 8 required")
        captured = []
        handle = (
            self.native.Conv.register_forward_hook(
                lambda module, args, out: captured.append((args[0], out))
            )
            if capture
            else None
        )
        try:
            probability = self.native(image)
            feature, logits = captured[-1] if capture else (None, None)
            return Output(probability, logits, feature)
        finally:
            if handle is not None:
                handle.remove()

    @staticmethod
    def main_loss(out, target, epoch=0):
        # Official global B,C,H,W Soft-IoU, smoothing 1, NOT a mean of image IoUs.
        p = out.probability
        intersection = (p * target).sum()
        return 1 - (intersection + 1) / (p.sum() + target.sum() - intersection + 1)

    def main_optimizer(self, cfg):
        opts = dict(cfg["adam"])
        opts["betas"] = tuple(opts["betas"])
        return torch.optim.Adam(self.native.parameters(), lr=cfg["main_lr"], **opts)
