"""Backbone warm-up, learned risk correction, retention and IRSTD refinement."""

from collections import Counter
import copy
import gc

import torch

from . import calibration, fullcourse_query, state
from .data import TrainingData, make_train_loader
from .fullcourse import FullCourseMethod
from .risk_mass import calibrate_risk_mass
from model.registry import build_backbone


class Trainer:
    def __init__(self, cfg, root, device, sampling):
        self.cfg, self.device = cfg, device
        self.model = build_backbone("SCTransNet", device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["main_lr"])
        self.work = Counter()
        self.method = FullCourseMethod(self.model, cfg, self.record)
        self.views = TrainingData(root, cfg, sampling)
        self.bank = None
        self.phase = "COMMON"
        self.target_prepared = False
        self.loader = None
        self.loader_phase = None

    def record(self, key, count=1):
        self.work[key] += count

    def restore(self, data):
        self.model.load_state_dict(data["model"], strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(data["optimizer"]))
        self.method.load(data["method"])
        self.work = Counter(data["work"])
        self.bank = data["bank"]
        self.phase = data["phase"]
        self.target_prepared = data["target_prepared"]
        if self.bank is not None:
            fullcourse_query.validate_bank(self.bank, self.views)
        self.check_age(data["epoch"])

    def check_age(self, epoch):
        boundary = self.cfg["irstd_only_after_epoch"]
        updates = 82 * min(epoch, boundary) + 50 * max(0, epoch - boundary)
        if self.method.main_steps != updates or self.work["main_updates"] != updates:
            raise ValueError("SCTransNet optimizer age does not match the completed epoch.")

    def prepare(self, epoch):
        cfg, m = self.cfg, self.method
        if epoch not in (
            cfg["head_init_epoch"],
            cfg["calibration_epoch"],
            cfg["irstd_only_after_epoch"],
        ):
            return
        target = epoch == cfg["irstd_only_after_epoch"]
        if (
            (epoch == cfg["head_init_epoch"] and m.head is not None)
            or (epoch == cfg["calibration_epoch"] and self.bank is not None)
            or (target and self.target_prepared)
        ):
            return
        branch = "TARGET" if target else "COMMON"
        parent = state.digest(
            (self.model.state_dict(), self.optimizer.state_dict(), state.rng_state())
        )
        if not target:
            if epoch == cfg["head_init_epoch"]:
                m.initialize_aux()
            count = cfg["head_cache_images"][int(epoch == cfg["calibration_epoch"])]
            cache = calibration.collect_cache(
                m, self.views, branch=branch, epoch=epoch, count=count, phase="head_cache"
            )
            calibration.fit_head(m, cache, steps=cfg["head_fit_steps"], branch=branch, epoch=epoch)
        if target or epoch == cfg["calibration_epoch"]:
            calibration.calibrate_theta(
                m, self.views, branch=branch, epoch=epoch, count=cfg["calibration_images"]
            )
            calibration.calibrate_scales(
                m, self.views, branch=branch, epoch=epoch, batches=cfg["calibration_batches"]
            )
            if target:
                m.mass_calibrated = False
            calibrate_risk_mass(
                m,
                self.optimizer,
                self.views,
                branch=branch,
                epoch=epoch,
                batches=cfg["calibration_batches"],
            )
            if not target:
                self.bank = fullcourse_query.mine_bank(m, self.optimizer, self.views)
            self.target_prepared = target
        if parent != state.digest(
            (self.model.state_dict(), self.optimizer.state_dict(), state.rng_state())
        ):
            raise RuntimeError("Calibration changed the backbone, optimizer or RNG.")

    def fit(self, epoch, workers):
        self.prepare(epoch - 1)
        self.phase = "COMMON" if epoch <= self.cfg["irstd_only_after_epoch"] else "TARGET"
        if self.loader is None or self.phase != self.loader_phase:
            self.loader = None
            gc.collect()
            self.loader = make_train_loader(
                self.views,
                branch=self.phase,
                epoch=epoch,
                batch_size=self.cfg["train_batch_size"],
                workers=workers,
            )
            self.loader_phase = self.phase
        self.loader.sampler.set_epoch(epoch)
        loss_sum = 0.0
        for batch, (x, y, meta) in enumerate(self.loader, 1):
            uids = list(meta["uid"])
            feedback = None
            if (
                epoch >= self.cfg["auxiliary_start_epoch"]
                and (batch - 1) % self.cfg["feedback_every_batches"] == 0
            ):
                qx, qy, _ = fullcourse_query.query_batch(
                    self.views,
                    self.bank,
                    branch=self.phase,
                    epoch=epoch,
                    update=batch,
                    exclude=uids,
                    device=self.device,
                )
                feedback = qx, qy
            row = self.method.step(
                self.optimizer,
                x.to(self.device),
                y.to(self.device),
                uids,
                epoch=epoch,
                feedback=feedback,
            )
            loss_sum += row["total_loss"]
        self.check_age(epoch)
        return loss_sum / len(self.loader)

    def snapshot(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "method": self.method.state(),
            "work": dict(self.work),
            "bank": self.bank,
            "phase": self.phase,
            "target_prepared": self.target_prepared,
        }

    def close(self):
        self.method.close()
        self.loader = None
