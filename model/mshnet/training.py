"""Train with SLS, then activate instance correction and retention on the same train split."""

import warnings

import torch

from model.common import state
from model.common.data import EpochBatches
from . import preparation
from .backbone import Adapter
from .config import budgets, refresh_after
from .data import TrainViews
from .method import Method


class Trainer:
    def __init__(self, cfg, root, device, sampling):
        if torch.device(device).type == "cuda":
            # Upstream global adaptive max pooling has exactly one output per channel.
            torch.use_deterministic_algorithms(True, warn_only=True)
            warnings.filterwarnings(
                "error", message=r".*does not have a deterministic implementation.*"
            )
            warnings.filterwarnings(
                "default",
                message=r"adaptive_max_pool2d_backward_cuda does not have a deterministic implementation.*",
            )
        self.device = device
        self.views = TrainViews(root, cfg, sampling)
        self.batches = EpochBatches(self.views, cfg["train_batch_size"])
        if len(self.views) % cfg["train_batch_size"]:
            raise ValueError("The published training split must yield complete physical batches.")
        self.cfg = dict(cfg, train_batches_per_epoch=len(self.batches))
        self.cfg["work_limits"] = budgets(self.cfg)
        self.model = Adapter().to(device)
        self.optimizer = self.model.main_optimizer(cfg["main_lr"])
        self.method = Method(self.model, self.cfg)
        self.bank, self.loader = None, None
        self.head_fit_ids = []

    def fit(self, epoch, workers):
        if self.loader is None or self.loader.num_workers != workers:
            self.close()
            self.loader = torch.utils.data.DataLoader(
                self.views,
                batch_sampler=self.batches,
                num_workers=workers,
                persistent_workers=workers > 0,
                generator=torch.Generator().manual_seed(self.cfg["seed"]),
            )
        self.batches.epoch = epoch
        loss = 0.0
        for index, (images, masks, names) in enumerate(self.loader):
            uids = list(names)
            feedback = None
            if (
                epoch >= self.cfg["auxiliary_start_epoch"]
                and index % self.cfg["feedback_every_batches"] == 0
            ):
                feedback = preparation.query(
                    self.views, self.bank, epoch, index, uids, self.cfg, self.device
                )
            result = self.method.step(
                self.optimizer,
                images.to(self.device),
                masks.to(self.device),
                uids,
                epoch=epoch,
                feedback=feedback,
            )
            loss += result["total"]
        if refresh_after(epoch, self.cfg):
            with state.isolated(self.model):
                if epoch == self.cfg["pure_through"]:
                    caches = preparation.prepare_head(self.method, self.views)["caches"]
                    self.head_fit_ids = [uid for cache in caches for uid in cache["ids"]]
                self.bank = preparation.mine_bank(
                    self.method, self.views, epoch, head_fit_ids=set(self.head_fit_ids)
                )
        self.check_age(epoch)
        return loss / len(self.batches)

    def check_age(self, epoch):
        if self.method.counts["main_updates"] != epoch * len(self.batches):
            raise ValueError("The backbone update count differs from the completed epoch.")
        if epoch < self.cfg["pure_through"]:
            if self.method.head is not None or self.bank is not None or self.head_fit_ids:
                raise ValueError("Unexpected auxiliary state before head preparation.")
            return
        refresh = self.cfg["query_refresh_every_epochs"]
        last = (
            self.cfg["pure_through"]
            + ((min(epoch, self.cfg["epochs"] - 1) - self.cfg["pure_through"]) // refresh) * refresh
        )
        expected_ids = self.views.order(self.cfg["pure_through"], "head_prepare")[
            : self.cfg["head_initial_images"] + self.cfg["head_second_images"]
        ]
        if (
            self.method.head is None
            or self.head_fit_ids != expected_ids
            or self.bank is None
            or self.bank["epoch"] != last
            or self.bank["version"] != preparation.BANK_FORMAT
            or self.bank["role"] != self.views.role
            or [r["uid"] for r in self.bank["rows"]] != list(self.views.ids)
        ):
            raise ValueError(
                "The head or its training feedback bank is inconsistent with this epoch."
            )

    def snapshot(self):
        return dict(
            model=self.model.native.state_dict(),
            optimizer=self.optimizer.state_dict(),
            method=self.method.state(),
            bank=self.bank,
            head_fit_ids=self.head_fit_ids,
        )

    def restore(self, data):
        self.model.native.load_state_dict(data["model"], strict=True)
        self.optimizer.load_state_dict(data["optimizer"])
        self.method.load(data["method"])
        self.bank, self.head_fit_ids = data["bank"], data["head_fit_ids"]
        self.check_age(data["epoch"])

    def close(self):
        self.loader = None
