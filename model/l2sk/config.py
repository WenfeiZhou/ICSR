import json
import math
from pathlib import Path

ID = "L2SK-UNet"


def load():
    return json.loads((Path(__file__).resolve().parents[2] / "configs/l2sk.json").read_bytes())


def ramp(epoch, cfg):
    return min(1.0, max(0.0, (epoch - cfg["auxiliary_start_epoch"] + 1) / cfg["ramp_epochs"]))


def learning_rate(epoch, cfg):
    if not 1 <= epoch <= cfg["epochs"]:
        raise ValueError("Epoch outside native400")
    schedule = cfg["main_scheduler"]
    if schedule["name"] == "MultiStepLR":
        return cfg["main_lr"] * schedule["gamma"] ** sum(epoch > v for v in schedule["milestones"])
    warmup = schedule["warmup_epochs"]
    if epoch <= warmup:
        return cfg["main_lr"] * epoch / warmup
    progress = (epoch - warmup) / (cfg["epochs"] - warmup)
    return schedule["minimum_lr"] + 0.5 * (cfg["main_lr"] - schedule["minimum_lr"]) * (
        1 + math.cos(math.pi * progress)
    )


def build_scheduler(optimizer, cfg):
    import torch

    if cfg["main_scheduler"]["name"] == "MultiStepLR":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, cfg["main_scheduler"]["milestones"], gamma=0.1
        )
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda completed: learning_rate(min(completed + 1, cfg["epochs"]), cfg) / cfg["main_lr"],
    )


def head_lr(epoch, cfg):
    return cfg["head_lr"]
