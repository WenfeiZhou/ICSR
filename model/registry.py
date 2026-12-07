"""Build a released backbone adaptation for training or deployment."""

from contextlib import redirect_stdout
import importlib
import sys

import torch

from utils import MODELS, ROOT


def implementation(name, module):
    return importlib.import_module(f"model.{MODELS[name]}.{module}")


def build_backbone(name, device, *, initialize=True):
    if name == "SCTransNet":
        with redirect_stdout(sys.stderr):
            return implementation(name, "backbone").build_model(
                ROOT, width=32, device=device, initialize=initialize
            )
    model = implementation(name, "backbone").Adapter().to(device)
    if name == "DNANet":
        from .dnanet.empty_reduction import EmptyReduction
        from .dnanet.pooling import install_on_native

        if len(install_on_native(model.native)) != 26:
            raise ValueError("Unexpected DNANet channel attention layout.")
        model.main_loss = EmptyReduction(model.main_loss)
    return model


def deployment_model(name, weights, device):
    model = build_backbone(name, device, initialize=False)
    native = model if name == "SCTransNet" else model.native
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    if saved.get("backbone", name) != name:
        raise ValueError("The checkpoint belongs to another backbone.")
    parameters = saved.get("model", saved)
    native.load_state_dict(parameters, strict=True)
    return model.eval()
