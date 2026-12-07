import copy
import json
import math
import warnings
from pathlib import Path

ID = "DNANet"


def load():
    return json.loads((Path(__file__).resolve().parents[2] / "configs/dnanet.json").read_bytes())


def ramp(epoch, cfg):
    return min(1.0, max(0.0, (epoch - cfg["auxiliary_start_epoch"] + 1) / cfg["ramp_epochs"]))


def learning_rate(epoch, cfg):
    if not 1 <= epoch <= cfg["epochs"]:
        raise ValueError("Epoch outside native1500")
    s = cfg["main_scheduler"]
    return s["eta_min"] + (cfg["main_lr"] - s["eta_min"]) * (1 + math.cos(math.pi / s["T_max"])) / 2


class OfficialSingleStepScheduler:
    """The author calls CosineAnnealingLR.step once in __init__, never in the loop.

    step() below only records completed epochs. The real scheduler remains at 1.
    """

    def __init__(self, optimizer, cfg):
        import torch

        self.optimizer = optimizer
        self.cfg = copy.deepcopy(cfg)
        self.completed_epochs = 0
        self.native = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg["main_scheduler"]["eta_min"]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Detected call of.*lr_scheduler.step")
            self.native.step()
        self.check()

    def check(self):
        if self.native.last_epoch != 1 or any(
            abs(g["lr"] - learning_rate(1, self.cfg)) > 1e-15 for g in self.optimizer.param_groups
        ):
            raise ValueError("Official one-step scheduler identity changed")

    def step(self):
        self.check()
        self.completed_epochs += 1
        if self.completed_epochs > self.cfg["epochs"]:
            raise ValueError("Epoch accounting exceeds frozen horizon")

    def state_dict(self):
        return dict(
            name="UPSTREAM_SINGLE_INITIAL_COSINE_STEP",
            completed_epochs=self.completed_epochs,
            native=self.native.state_dict(),
        )

    def load_state_dict(self, state):
        if state["name"] != "UPSTREAM_SINGLE_INITIAL_COSINE_STEP":
            raise ValueError("Foreign scheduler state")
        self.native.load_state_dict(state["native"])
        self.completed_epochs = state["completed_epochs"]
        self.check()


def build_scheduler(optimizer, cfg):
    return OfficialSingleStepScheduler(optimizer, cfg)


def head_lr(epoch, cfg):
    return cfg["head_lr"]
