from dataclasses import dataclass
import torch
from torch import nn
from .vendor.dnanet.model_DNANet import DNANet, Res_CBAM_block
from .vendor.dnanet.loss import SoftIoULoss


@dataclass
class Output:
    logits: torch.Tensor
    probability: torch.Tensor
    outputs: list[torch.Tensor]
    feature: torch.Tensor | None


def weights_init_xavier(module):
    # Exact upstream behavior: Conv2d weights only. Biases retain native init.
    if "Conv2d" in module.__class__.__name__:
        nn.init.xavier_normal_(module.weight.data)


class Adapter(nn.Module):
    feature_channels = 16

    def __init__(self):
        super().__init__()
        self.native = DNANet(1, 3, Res_CBAM_block, [2, 2, 2, 2], [16, 32, 64, 128, 256], True)
        self.native.apply(weights_init_xavier)

    def forward(self, image, epoch=None, *, capture=False):
        if image.ndim != 4 or image.shape[1] != 3 or any(s % 16 for s in image.shape[-2:]):
            raise ValueError("Native DNANet requires B3HW and multiples of 16")
        features = []
        handle = (
            self.native.conv0_4_final.register_forward_hook(lambda _m, _i, o: features.append(o))
            if capture
            else None
        )
        try:
            outputs = self.native(image)
        finally:
            if handle is not None:
                handle.remove()
        if len(outputs) != 4 or any(z.shape != outputs[-1].shape for z in outputs):
            raise ValueError("Four native deep-supervision logits required")
        return Output(outputs[-1], outputs[-1].sigmoid(), outputs, features[0] if capture else None)

    @staticmethod
    def main_loss(out, target, epoch=None):
        return sum(SoftIoULoss(z, target) for z in out.outputs) / len(out.outputs)

    def main_optimizer(self, cfg):
        return torch.optim.Adagrad(self.native.parameters(), lr=cfg["main_lr"], **cfg["adagrad"])

    @property
    def output_parameters(self):
        return tuple(self.native.final4.parameters())
