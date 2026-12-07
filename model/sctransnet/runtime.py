"""Training-only coordination. Gate feedback is isolated from the actual main update."""

from contextlib import contextmanager
import copy, math, random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import FeatureTap, segmentation_loss, learning_rate
from .objectives import (
    RiskHead,
    Coordinator,
    prepare_objects,
    risk_loss,
    weights,
    object_terms,
    auxiliary,
    virtual_adam,
    feedback_loss,
)


@contextmanager
def isolated_model(model, *, training):
    modes = {n: m.training for n, m in model.named_modules()}
    buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    devices = [torch.cuda.current_device()] if next(model.parameters()).is_cuda else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.train(training)
            yield
    finally:
        with torch.no_grad():
            for n, b in model.named_buffers():
                if not torch.equal(b, buffers[n]):
                    b.copy_(buffers[n])
        for n, m in model.named_modules():
            m.training = modes[n]


def finite_grad(parameters, *, required=False):
    gradients = [p.grad for p in parameters if p.grad is not None]
    if required and not gradients:
        raise ValueError("Missing optimizer gradient")
    if any(not bool(torch.isfinite(g).all()) for g in gradients):
        raise FloatingPointError("Nonfinite optimizer gradient")
    return (
        float(sum(g.detach().double().square().sum() for g in gradients).sqrt())
        if gradients
        else 0.0
    )


class Method:
    def __init__(self, model, config, ledger):
        self.model = model
        self.config = config
        self.ledger = ledger
        self.tap = FeatureTap(model)
        self.head = None
        self.gate = None
        self.head_optimizer = None
        self.gate_optimizer = None
        self.feedback_observer = None
        self.theta = None
        self.scales = None
        self.main_steps = 0
        self.head_steps = 0
        self.gate_steps = 0

    def add(self, key, n=1):
        self.ledger(key, n)

    def initialize_aux(self):
        if self.head is not None:
            raise ValueError("Auxiliary modules already initialized")
        device = next(self.model.parameters()).device
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.config["seed"] + 300)
            self.head = RiskHead(self.config["width"]).to(device)
            self.gate = Coordinator(self.config["width"]).to(device)
        self.head.register_forward_hook(lambda *args: self.add("head_forwards"))
        self.gate.register_forward_hook(lambda *args: self.add("gate_forwards"))
        self.head_optimizer = torch.optim.Adam(self.head.parameters(), lr=0.001)
        self.gate_optimizer = torch.optim.Adam(self.gate.parameters(), lr=self.config["gate_lr"])

    def grad(self, *args, **kwargs):
        self.add("autograd_calls")
        return torch.autograd.grad(*args, **kwargs)

    def main_learning_rate(self, epoch):
        return learning_rate(epoch)

    def feedback_objective(self, logits, target):
        return feedback_loss(logits, target)

    def head_objective(self, logits, objects):
        return risk_loss(logits, objects)

    def coordination_objective(self, logits, target, *, feature, parameters):
        return self.feedback_objective(logits, target)

    def coordination_task(self, optimizer, seg, p, objects, epoch, fx, fy):
        fit_feature = self.tap.feature.detach()
        parameters = (self.model.outc.weight, self.model.outc.bias)
        base_grad = self.grad(seg, parameters, retain_graph=True)
        pw = parameters[0].detach().clone().requires_grad_()
        pb = parameters[1].detach().clone().requires_grad_()
        proxy = F.conv2d(fit_feature, pw, pb).sigmoid()
        mw = weights(self.gate, self.head, objects, epoch, detach=False)
        mt = self.object_terms(proxy, objects, mw, self.theta)
        ml = auxiliary(mt, self.scales, epoch)
        aux_grad = self.grad(ml, (pw, pb), create_graph=True)
        virtual = virtual_adam(
            parameters, [b.detach() + a for b, a in zip(base_grad, aux_grad)], optimizer
        )
        self.add("virtual_adam_steps")
        with isolated_model(self.model, training=False), torch.no_grad():
            self.add("feedback_forwards")
            self.model(fx)
            feedback_feature = self.tap.feature.detach()
        feedback_logits = F.conv2d(feedback_feature, virtual[0], virtual[1])
        objective = self.coordination_objective(
            feedback_logits, fy, feature=feedback_feature, parameters=parameters
        )
        return objective, mw

    def coordination_grad(self, objective, parameters):
        return self.grad(objective, parameters, allow_unused=True)

    def base_objective(self, segmentation, outputs, image, target):
        return segmentation

    def prepare_objects(self, feature, p, target, uids):
        return prepare_objects(feature, p, target, uids)

    def object_terms(self, p, objects, w, theta):
        return object_terms(p, objects, w, theta)

    def step(self, optimizer, image, target, uids, *, epoch, feedback=None):
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        self.tap.clear()
        for group in optimizer.param_groups:
            group["lr"] = self.main_learning_rate(epoch)
        self.add("main_train_forwards")
        outputs = self.model(image)
        seg = self.base_objective(segmentation_loss(outputs, target), outputs, image, target)
        p = outputs[-1]
        base = float(seg.detach())
        gate_stats = {}
        terms = {}
        head_value = 0.0
        head_norm = 0.0
        meta_value = None
        gate_norm = 0.0
        if epoch > 300:
            if self.head is None:
                raise ValueError("Missing auxiliary warmup initialization")
            self.head.train()
            self.gate.train()
            self.head_optimizer.zero_grad(set_to_none=True)
            for group in self.head_optimizer.param_groups:
                group["lr"] = learning_rate(epoch)
            objects = self.prepare_objects(self.tap.d2, p, target, uids)
            logits = self.head(objects["descriptor"])
            rl = self.head_objective(logits, objects)
            head_value = float(rl.detach())
            if epoch >= 321:
                if self.theta is None or self.scales is None:
                    raise ValueError("Calibration not committed")
                if feedback is not None:
                    fx, fy = feedback
                    objective, mw = self.coordination_task(
                        optimizer, seg, p, objects, epoch, fx, fy
                    )
                    vals = [
                        mw["suppression"][objects["candidates"].valid],
                        mw["retention"][objects["targets"].valid],
                    ]
                    vals = [v for v in vals if v.numel()]
                    if vals:
                        regularizer = (
                            self.config["gate_identity_regularizer"]
                            * torch.cat(vals).sub(1).square().mean()
                        )
                        if self.feedback_observer is not None:
                            self.feedback_observer(
                                objective, regularizer, tuple(self.gate.parameters()), epoch
                            )
                        objective = objective + regularizer
                        self.gate_optimizer.zero_grad(set_to_none=True)
                        gradients = self.coordination_grad(objective, tuple(self.gate.parameters()))
                        for param, g in zip(self.gate.parameters(), gradients):
                            param.grad = g
                        gate_norm = finite_grad(self.gate.parameters(), required=True)
                        nn.utils.clip_grad_norm_(
                            self.gate.parameters(),
                            self.config["gate_gradient_clip"],
                            error_if_nonfinite=True,
                        )
                        self.gate_optimizer.step()
                        self.gate_steps += 1
                        self.add("gate_updates")
                    meta_value = float(objective.detach())
                    del objective, mw
                current = weights(self.gate, self.head, objects, epoch, detach=True)
                terms = self.object_terms(p, objects, current, self.theta)
                loss = seg + auxiliary(terms, self.scales, epoch)
                for name, key, valid in [
                    ("suppression", "suppression", objects["candidates"].valid),
                    ("retention", "retention", objects["targets"].valid),
                ]:
                    values = current[key][valid]
                    gate_stats[name] = dict(
                        count=values.numel(),
                        mean=float(values.mean()) if values.numel() else None,
                        min=float(values.min()) if values.numel() else None,
                        max=float(values.max()) if values.numel() else None,
                    )
            else:
                loss = seg
            if bool(objects["candidates"].valid.any()):
                rl.backward()
                head_norm = finite_grad(self.head.parameters(), required=True)
                self.head_optimizer.step()
                self.head_steps += 1
                self.add("head_updates")
        else:
            loss = seg
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite main objective")
        loss.backward()
        norm = finite_grad(self.model.parameters(), required=True)
        nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["main_gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        self.main_steps += 1
        self.add("main_updates")
        self.tap.clear()
        return dict(
            epoch=epoch,
            main_steps=self.main_steps,
            main_lr=optimizer.param_groups[0]["lr"],
            seg_loss=base,
            total_loss=float(loss.detach()),
            main_gradient_norm=norm,
            head_loss=head_value,
            head_gradient_norm=head_norm,
            head_steps=self.head_steps,
            gate_steps=self.gate_steps,
            gate_gradient_norm=gate_norm,
            feedback_loss=meta_value,
            terms={k: float(v.detach()) for k, v in terms.items()},
            gates=gate_stats,
            theta=self.theta,
            scales=self.scales,
        )

    def state(self):
        return dict(
            main_steps=self.main_steps,
            head_steps=self.head_steps,
            gate_steps=self.gate_steps,
            theta=self.theta,
            scales=self.scales,
            head=None if self.head is None else self.head.state_dict(),
            gate=None if self.gate is None else self.gate.state_dict(),
            head_optimizer=None if self.head is None else self.head_optimizer.state_dict(),
            gate_optimizer=None if self.gate is None else self.gate_optimizer.state_dict(),
        )

    def load(self, s):
        if s["head"] is not None:
            if self.head is None:
                self.initialize_aux()
            self.head.load_state_dict(s["head"])
            self.gate.load_state_dict(s["gate"])
            self.head_optimizer.load_state_dict(s["head_optimizer"])
            self.gate_optimizer.load_state_dict(s["gate_optimizer"])
        elif self.head is not None:
            raise ValueError("Warmup state cannot erase initialized auxiliaries")
        for key in ["main_steps", "head_steps", "gate_steps", "theta", "scales"]:
            setattr(self, key, copy.deepcopy(s[key]))

    def close(self):
        self.tap.close()
