"""gate feedback through a full-main-model virtual Adam proposal."""

import math
import torch
from . import runtime
from .step_normalized import StepNormalizedMethod, normalized_task_change

VERSION = "full_model_virtual_adam"


def full_model_adam(named_parameters, gradients, optimizer, *, clip_limit):
    """Differentiable Adam proposal. None gradients neither update nor age a parameter."""
    named = list(named_parameters)
    grads = list(gradients)
    if len(named) != len(grads) or not math.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("Complete main parameter gradient list and positive clipping required")
    values = [g for g in grads if g is not None]
    if not values:
        raise ValueError("Virtual full model has no gradients")
    total = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g, 2) for g in values]), 2
    )
    coefficient = (clip_limit / (total + 1e-6)).clamp(max=1.0)
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("Nonfinite virtual gradient")
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    if set(groups) != {id(p) for _, p in named}:
        raise ValueError("Main Adam ownership differs from full model")
    virtual = {}
    updated = 0
    for (name, p), g in zip(named, grads, strict=True):
        group = groups[id(p)]
        if (
            group.get("amsgrad", False)
            or group.get("weight_decay", 0) != 0
            or group.get("maximize", False)
        ):
            raise ValueError("Frozen Adam requires AMSGrad/weight_decay/maximize disabled")
        if g is None:
            virtual[name] = p.detach()
            continue
        g = g * coefficient
        old = optimizer.state.get(p, {})
        step = int(old.get("step", 0)) + 1
        b1, b2 = group["betas"]
        m = old.get("exp_avg", torch.zeros_like(p)).detach()
        v = old.get("exp_avg_sq", torch.zeros_like(p)).detach()
        mt = b1 * m + (1 - b1) * g
        vt = b2 * v + (1 - b2) * g.square()
        virtual[name] = p.detach() - group["lr"] * (mt / (1 - b1**step)) / (
            torch.sqrt((vt / (1 - b2**step)).clamp_min(1e-30)) + group["eps"]
        )
        updated += 1
    return virtual, dict(
        parameters=len(named),
        updated_parameters=updated,
        none_gradient_parameters=len(named) - updated,
        preclip_norm=float(total.detach()),
        clip_limit=clip_limit,
        clip_coefficient=float(coefficient.detach()),
        full_model_parameter_scope=True,
        real_optimizer_modified=False,
        base_gradient_detached=True,
    )


class FullModelVirtualMethod(StepNormalizedMethod):
    def __init__(self, model, config, ledger):
        if config["full_virtual_policy"] != VERSION:
            raise ValueError("Wrong full-model virtual program")
        super().__init__(model, config, ledger)
        self.full_virtual_statistics = None

    def coordination_task(self, optimizer, seg, p, objects, epoch, fx, fy):
        named = list(self.model.named_parameters())
        params = tuple(v for _, v in named)
        base = self.grad(seg, params, retain_graph=True, allow_unused=True)
        mw = runtime.weights(self.gate, self.head, objects, epoch, detach=False)
        terms = self.object_terms(p, objects, mw, self.theta)
        loss = runtime.auxiliary(terms, self.scales, epoch)
        auxiliary = self.grad(loss, params, create_graph=True, retain_graph=True, allow_unused=True)
        gradients = [
            a if b is None else b.detach() if a is None else b.detach() + a
            for b, a in zip(base, auxiliary)
        ]
        virtual, statistics = full_model_adam(
            named, gradients, optimizer, clip_limit=self.config["main_gradient_clip"]
        )
        self.add("virtual_adam_steps")
        with runtime.isolated_model(self.model, training=False):
            with torch.no_grad():
                self.add("feedback_forwards")
                self.model(fx)
                reference = self.tap.logits.detach()
            buffers = {name: value.detach().clone() for name, value in self.model.named_buffers()}
            self.add("virtual_feedback_forwards")
            torch.func.functional_call(self.model, (virtual, buffers), (fx,), strict=True)
            logits = self.tap.logits
            result, self.coordination_statistics = normalized_task_change(
                logits,
                reference,
                fy,
                self.feedback_objective,
                floor=self.config["coordination_denominator_floor"],
            )
        self.coordination_statistics["scope"] = (
            "FULL_VIRTUAL_MAIN_NETWORK_AND_CURRENT_MAIN_NETWORK_SAME_TRAIN_QUERY_EVAL_BN"
        )
        self.full_virtual_statistics = statistics
        return result, mw

    def coordination_grad(self, objective, parameters):
        # The full virtual auxiliary reuses the real fit graph; real backward follows.
        return self.grad(objective, parameters, allow_unused=True, retain_graph=True)

    def step(self, *args, **kwargs):
        self.full_virtual_statistics = None
        try:
            row = super().step(*args, **kwargs)
            if kwargs.get("feedback") is not None:
                if self.full_virtual_statistics is None:
                    raise ValueError("Missing full-main virtual update")
                row["full_virtual"] = dict(self.full_virtual_statistics)
            return row
        finally:
            self.full_virtual_statistics = None

    def full_virtual_state(self):
        return dict(
            version=VERSION,
            parameter_scope="ALL_MAIN_PARAMETERS",
            main_clip=self.config["main_gradient_clip"],
            query_mode="EVAL_WITH_CLONED_CURRENT_BUFFERS",
        )

    def state(self):
        return dict(super().state(), full_model_virtual=self.full_virtual_state())

    def load(self, s):
        if s["full_model_virtual"] != self.full_virtual_state():
            raise ValueError("Foreign full-model virtual state")
        super().load(s)
