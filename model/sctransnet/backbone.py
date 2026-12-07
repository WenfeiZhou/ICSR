"""Pinned SCTransNet backbone and training-only feature hooks."""

from pathlib import Path
import importlib.util
import torch
from torch import nn


def build_model(root, *, width=32, device="cpu", initialize=True):
    if width != 32:
        raise ValueError("This version fixes width32")
    path = Path(root) / "model/sctransnet/_upstream/SCTransNet.py"
    from utils import check_sctransnet

    check_sctransnet(path)
    spec = importlib.util.spec_from_file_location("upstream_sctransnet", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.get_CTranS_config()
    config.base_channel = width
    config.KV_size = 15 * width
    model = module.SCTransNet(
        config, n_channels=1, n_classes=1, img_size=256, vis=False, mode="train", deepsuper=True
    ).to(device)
    if initialize:
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)
    return model


class FeatureTap:
    def __init__(self, model):
        self.feature = None
        self.logits = None
        self.d2 = None
        self.handle = model.outc.register_forward_hook(self._take)
        self.d2_handle = model.up_decoder2.register_forward_hook(self._take_d2)

    def _take(self, module, args, output):
        self.feature = args[0]
        self.logits = output

    def _take_d2(self, module, args, output):
        self.d2 = output

    def clear(self):
        self.feature = None
        self.logits = None
        self.d2 = None

    def close(self):
        self.handle.remove()
        self.d2_handle.remove()
        self.clear()


def learning_rate(epoch, *, initial=0.001, minimum=1e-5):
    """Absolute epoch program: e1=.0001; e10=.001; e1000=eta_min."""
    import math

    if not 1 <= epoch <= 1000:
        raise ValueError("Absolute epoch outside contract")
    if epoch <= 10:
        return initial * epoch / 10
    return minimum + (initial - minimum) * 0.5 * (1 + math.cos(math.pi * (epoch - 10) / 990))


def segmentation_loss(outputs, target):
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 6:
        raise ValueError("Six native outputs required")
    return sum(torch.nn.functional.binary_cross_entropy(p, target) for p in outputs)
