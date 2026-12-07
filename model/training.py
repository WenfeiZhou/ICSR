"""Fit DNANet and L2SK-UNet with their backbone-specific ICSR updates."""

from contextlib import nullcontext
import copy
import gc

import torch

from .common import state
from .common.data import EpochBatches, TrainingViews
from .registry import build_backbone, implementation


class Trainer:
    def __init__(self, cfg, root, device, sampling):
        self.cfg, self.device = cfg, device
        self.name = cfg["backbone"]
        self.dna = self.name == "DNANet"
        self.model = build_backbone(self.name, device)
        self.method = implementation(self.name, "method").Method(self.model, cfg)
        self.optimizer = self.model.main_optimizer(cfg)
        self.scheduler = implementation(self.name, "config").build_scheduler(self.optimizer, cfg)
        self.prep = implementation(self.name, "preparation")
        self.views = TrainingViews(root, cfg, sampling)
        self.bank = None
        self.loader = self.batches = None
        if self.dna:
            self.method.counts.update(
                calibration_forwards=0,
                calibration_proposals=0,
                displacement_observations=0,
                sentinel_forwards=0,
            )
            self.method.main_optimizer_reference = self.optimizer
            self.policy = {"query_limits": cfg["numerics"]}

    def restore(self, data):
        self.model.native.load_state_dict(data["model"], strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(data["optimizer"]))
        self.scheduler.load_state_dict(copy.deepcopy(data["scheduler"]))
        self.method.load(data["method"])
        self.bank = data["bank"]
        if self.dna and self.bank is not None:
            self.views.feedback.attach(self.bank)
        self.check_age(data["epoch"])

    def check_age(self, epoch):
        if self.dna:
            boundary = self.cfg["first_batch_size_through"]
            updates = min(epoch, boundary) * 82 + max(0, epoch - boundary) * 164
        else:
            updates = epoch * 164
        if self.method.counts["main_updates"] != updates:
            raise ValueError("Backbone optimizer age does not match the completed epoch.")

    def prepare(self, epoch):
        c, m = self.cfg, self.method
        if epoch not in (c["head_init_epoch"], c["calibration_epoch"]):
            return
        initial = epoch == c["head_init_epoch"]
        if (initial and m.head is not None) or (not initial and m.scales is not None):
            return
        views = self.views.feedback
        if self.dna and self.bank is None:
            self.bank = views.build_bank()
        stage = "initial" if initial else "calibration"
        with state.isolated(self.model):
            if initial:
                m.initialize()
            cache = self.prep.collect_cache(m, views, epoch, c["head_cache_images"][stage])
            self.prep.fit_head(m, cache, c["head_fit_steps"])
            if not initial:
                self.prep.calibrate_theta(m, views, epoch, c["theta_images"])
                if self.dna:
                    from .dnanet.calibration import calibrate

                    calibrate(m, self.optimizer, views, self.policy)
                else:
                    self.prep.calibrate_scales(m, views, epoch, c["calibration_batches"])
                    self.bank = self.prep.mine_bank(m, views, epoch, c["query_bank_images"])

    def feedback(self, epoch, batch, uids):
        cfg = self.cfg
        if epoch < cfg["auxiliary_start_epoch"] or batch % cfg["feedback_every_batches"]:
            return None
        if self.dna:
            return self.views.feedback.query(epoch, batch, uids, self.device)
        return self.prep.query(
            self.views,
            self.bank,
            epoch=epoch,
            batch=batch,
            exclude=uids,
            device=self.device,
            config=cfg,
        )

    def update(self, images, targets, uids, epoch, feedback=None):
        m, optimizer = self.method, self.optimizer
        if not self.dna or epoch <= self.cfg["prefix_epochs"]:
            return m.step(optimizer, images, targets, uids, epoch=epoch, feedback=feedback)
        from .dnanet.guards import guarded_coordination
        from .dnanet.observation import observed_step

        guard = (
            guarded_coordination(m, optimizer, self.policy, {}, oracle=False)
            if feedback
            else nullcontext()
        )
        with guard:
            return observed_step(
                m,
                optimizer,
                images,
                targets,
                uids,
                epoch=epoch,
                feedback=feedback,
                policy=self.policy,
            )

    def check_reference_views(self):
        from .dnanet.guards import stats

        views = self.views.feedback
        ids = views.order(0, "scales", 16)
        limits = self.policy["query_limits"]
        with state.isolated(self.model), torch.no_grad():
            self.model.eval()
            for i in range(0, len(ids), 4):
                x, _, _ = views.batch(ids[i : i + 4], 0, "query", self.device)
                stat = stats(self.model(x, capture=False).logits)
                self.method.counts["sentinel_forwards"] += 1
                if (
                    not stat["finite"]
                    or stat["absmax"] > limits["absolute_logit_max"]
                    or stat["rms"] > limits["logit_rms"]
                ):
                    raise FloatingPointError(
                        "Reference-view logits exceeded their numerical bound."
                    )

    def fit(self, epoch, workers):
        self.prepare(epoch - 1)
        size = self.cfg["train_batch_size"]
        if self.dna and epoch <= self.cfg["first_batch_size_through"]:
            size = self.cfg["initial_batch_size"]
        if self.loader is None or self.batches.batch_size != size:
            self.loader = None
            gc.collect()
            self.batches = EpochBatches(self.views, size)
            self.loader = torch.utils.data.DataLoader(
                self.views,
                batch_sampler=self.batches,
                num_workers=workers,
                persistent_workers=workers > 0,
                generator=torch.Generator().manual_seed(self.cfg["seed"]),
            )
        self.batches.epoch = epoch
        loss_sum = 0.0
        for j, (images, targets, names) in enumerate(self.loader):
            uids = list(names)
            fb = self.feedback(epoch, j, uids)
            row = self.update(images.to(self.device), targets.to(self.device), uids, epoch, fb)
            loss_sum += row["total"]
        if self.dna and epoch > self.cfg["prefix_epochs"]:
            self.check_reference_views()
        self.scheduler.step()
        self.check_age(epoch)
        return loss_sum / len(self.loader)

    def snapshot(self):
        return {
            "model": self.model.native.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "method": self.method.state(),
            "bank": self.bank,
        }

    def close(self):
        self.loader = None
