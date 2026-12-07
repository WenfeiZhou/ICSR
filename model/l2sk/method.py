"""Backbone-specific learned ICRG with official L2SK Soft-IoU and full Adam feedback."""

import copy
import torch
from model.common import state as c
from .config import load, head_lr, learning_rate, ID
from . import objectives as o
from .virtual import full_adam, normalized_change
from .identity_offload import IdentityCPUOffload


def grad_norm(parameters):
    values = [p.grad for p in parameters if p.grad is not None]
    if not values or any(not torch.isfinite(g).all() for g in values):
        raise FloatingPointError("Missing or nonfinite optimizer gradients")
    return float(torch.stack([g.detach().double().square().sum() for g in values]).sum().sqrt())


class Method:
    def __init__(self, model, config=None):
        self.model = model
        self.config = load() if config is None else copy.deepcopy(config)
        self.head = self.gate = self.head_optimizer = self.gate_optimizer = None
        self.theta = self.scales = None
        self.matched_support_admitted = False
        self.counts = dict(
            main_updates=0,
            head_updates=0,
            gate_updates=0,
            main_forwards=0,
            query_forwards=0,
            virtual_query_forwards=0,
            autograd_calls=0,
            preparation_forwards=0,
            cached_head_updates=0,
            mining_forwards=0,
        )

    def initialize(self):
        if self.head is not None:
            raise ValueError("Auxiliary initialization already consumed")
        with c.isolated():
            c.seed(self.config["seed"] + self.config["auxiliary_seed_offset"])
            device = next(self.model.parameters()).device
            self.head = o.RiskHead(self.model.feature_channels).to(device)
            self.gate = o.Coordinator(self.model.feature_channels, self.config).to(device)
        self.head_optimizer = torch.optim.Adam(self.head.parameters(), lr=0.001)
        self.gate_optimizer = torch.optim.Adam(self.gate.parameters(), lr=self.config["gate_lr"])
        owners = [
            {id(p) for p in ps}
            for ps in (
                self.model.native.parameters(),
                self.head.parameters(),
                self.gate.parameters(),
            )
        ]
        if any(owners[i] & owners[j] for i in range(3) for j in range(i)):
            raise ValueError("Optimizer parameter ownership overlaps")

    def grad(self, *args, **kwargs):
        self.ensure(autograd_calls=1)
        self.counts["autograd_calls"] += 1
        return torch.autograd.grad(*args, **kwargs)

    def ensure(self, **increments):
        if any(key not in self.counts or count < 0 for key, count in increments.items()):
            raise ValueError("Invalid training counter update")

    def coordination(self, optimizer, seg, probability, objects, epoch, fx, fy):
        # CPU storage only: preserve full virtual Adam and every gradient path.
        # Unpinned storage avoids locking large amounts of host physical memory.
        with IdentityCPUOffload():
            return self._coordination(optimizer, seg, probability, objects, epoch, fx, fy)

    def _coordination(self, optimizer, seg, probability, objects, epoch, fx, fy):
        self.ensure(gate_updates=1, query_forwards=1, virtual_query_forwards=1, autograd_calls=3)
        named = list(self.model.native.named_parameters())
        params = tuple(p for _, p in named)
        base = self.grad(seg, params, retain_graph=True, allow_unused=True)
        w = o.weights(self.gate, self.head, objects, epoch, detach=False)
        auxiliary = o.auxiliary(
            o.object_terms(probability, objects, w, self.theta), self.scales, epoch, self.config
        )
        aux = self.grad(auxiliary, params, create_graph=True, retain_graph=True, allow_unused=True)
        gradients = [
            a if b is None else b.detach() if a is None else b.detach() + a
            for b, a in zip(base, aux, strict=True)
        ]
        virtual, info = full_adam(named, gradients, optimizer, self.config["main_gradient_clip"])
        native = self.model.native
        modes = {n: m.training for n, m in native.named_modules()}
        # Both query calls use independent cloned buffers. Real fit BN buffers
        # must not be copied in-place while the real training graph is alive.
        buffers = {n: b.detach().clone() for n, b in native.named_buffers()}
        try:
            native.eval()
            with torch.no_grad():
                ref = torch.func.functional_call(
                    native,
                    ({n: p.detach() for n, p in named}, {n: b.clone() for n, b in buffers.items()}),
                    (fx,),
                    {"return_logits": True},
                    strict=True,
                )
                self.counts["query_forwards"] += 1
            logits = torch.func.functional_call(
                native, (virtual, buffers), (fx,), {"return_logits": True}, strict=True
            )
            self.counts["virtual_query_forwards"] += 1
            task, change = normalized_change(
                logits, ref, fy, o.feedback_loss, self.config["coordination_denominator_floor"]
            )
        finally:
            for n, m in native.named_modules():
                m.training = modes[n]
        values = [
            w["suppression"][objects["candidates"].valid],
            w["retention"][objects["targets"].valid],
        ]
        values = [v for v in values if v.numel()]
        if not values:
            return None, dict(virtual=info, change=change, empty_objects=True)
        regularizer = (
            self.config["gate_identity_regularizer"] * torch.cat(values).sub(1).square().mean()
        )
        objective = task + regularizer
        self.gate_optimizer.zero_grad(set_to_none=True)
        gradients = self.grad(
            objective, tuple(self.gate.parameters()), allow_unused=True, retain_graph=True
        )
        for p, g in zip(self.gate.parameters(), gradients, strict=True):
            p.grad = g
        norm = grad_norm(self.gate.parameters())
        torch.nn.utils.clip_grad_norm_(
            self.gate.parameters(), self.config["gate_gradient_clip"], error_if_nonfinite=True
        )
        self.gate_optimizer.step()
        self.counts["gate_updates"] += 1
        return float(objective.detach()), dict(
            virtual=info,
            change=change,
            gradient_norm=norm,
            clip_coefficient=min(1.0, self.config["gate_gradient_clip"] / (norm + 1e-6)),
        )

    def step(self, optimizer, image, target, uids, *, epoch, feedback=None):
        self.ensure(
            main_updates=1,
            main_forwards=1,
            head_updates=int(epoch > self.config["head_init_epoch"]),
        )
        if not 1 <= epoch <= self.config["epochs"]:
            raise ValueError("Epoch outside finite native horizon")
        if feedback is not None and (epoch < self.config["auxiliary_start_epoch"]):
            raise ValueError("Gate feedback before activation")
        if epoch > self.config["head_init_epoch"] and self.head is None:
            raise ValueError("Own risk-head preparation is required")
        if epoch >= self.config["auxiliary_start_epoch"] and (
            self.scales is None or not self.matched_support_admitted
        ):
            raise ValueError("Own pre-intervention calibration is required")
        if any(
            abs(g["lr"] - learning_rate(epoch, self.config)) > 1e-15 for g in optimizer.param_groups
        ):
            raise ValueError("Frozen native MultiStepLR epoch/learning rate mismatch")
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        out = self.model(image, epoch, capture=epoch > self.config["head_init_epoch"])
        self.counts["main_forwards"] += 1
        seg = self.model.main_loss(out, target, epoch)
        loss = seg
        terms = {}
        gate_info = {}
        head_value = None
        gates = {}
        if epoch > self.config["head_init_epoch"]:
            objects = o.prepare_objects(out.feature.detach(), out.probability, target, uids)
            self.head.train()
            self.gate.train()
            self.head_optimizer.zero_grad(set_to_none=True)
            for group in self.head_optimizer.param_groups:
                group["lr"] = head_lr(epoch, self.config)
            risk = o.risk_loss(self.head(objects["descriptor"]), objects)
            if epoch >= self.config["auxiliary_start_epoch"]:
                if feedback is not None:
                    fx, fy, query_ids = feedback
                    if len(set(query_ids)) != len(query_ids) or set(uids) & set(query_ids):
                        raise ValueError("Fit and TRAIN query IDs must be disjoint")
                    _, gate_info = self.coordination(
                        optimizer, seg, out.probability, objects, epoch, fx, fy
                    )
                applied = o.weights(self.gate, self.head, objects, epoch, detach=True)
                terms = o.object_terms(out.probability, objects, applied, self.theta)
                loss = seg + o.auxiliary(terms, self.scales, epoch, self.config)
                for name, mask in [
                    ("suppression", objects["mass_eligible"]),
                    ("retention", objects["targets"].valid),
                ]:
                    v = applied[name][mask]
                    gates[name] = dict(
                        count=v.numel(),
                        mean=float(v.mean()) if v.numel() else None,
                        minimum=float(v.min()) if v.numel() else None,
                        maximum=float(v.max()) if v.numel() else None,
                    )
            if objects["candidates"].valid.any():
                risk.backward()
                grad_norm(self.head.parameters())
                self.head_optimizer.step()
                self.counts["head_updates"] += 1
                head_value = float(risk.detach())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite native main objective")
        loss.backward()
        norm = grad_norm(self.model.native.parameters())
        if self.config["main_gradient_clip"] is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.native.parameters(),
                self.config["main_gradient_clip"],
                error_if_nonfinite=True,
            )
        optimizer.step()
        self.counts["main_updates"] += 1
        return dict(
            epoch=epoch,
            segmentation=float(seg.detach()),
            total=float(loss.detach()),
            terms={k: float(v.detach()) for k, v in terms.items()},
            head_loss=head_value,
            gate=gate_info,
            applied_gates=gates,
            main_gradient_norm=norm,
            main_clip=self.config["main_gradient_clip"],
            main_clip_coefficient=(
                1.0
                if self.config["main_gradient_clip"] is None
                else min(1.0, self.config["main_gradient_clip"] / (norm + 1e-6))
            ),
            counts=dict(self.counts),
        )

    def state(self):
        return copy.deepcopy(
            dict(
                method_id=ID,
                config_hash=c.digest(self.config),
                counts=self.counts,
                theta=self.theta,
                scales=self.scales,
                matched_support_admitted=self.matched_support_admitted,
                head=None if self.head is None else self.head.state_dict(),
                gate=None if self.gate is None else self.gate.state_dict(),
                head_optimizer=None if self.head is None else self.head_optimizer.state_dict(),
                gate_optimizer=None if self.gate is None else self.gate_optimizer.state_dict(),
            )
        )

    def load(self, state):
        state = copy.deepcopy(state)
        if state["method_id"] != ID or state["config_hash"] != c.digest(self.config):
            raise ValueError("Foreign L2SK-UNet method/configuration state")
        if state["head"] is not None:
            if self.head is None:
                self.initialize()
            for name in ("head", "gate", "head_optimizer", "gate_optimizer"):
                getattr(self, name).load_state_dict(state[name])
        elif self.head is not None:
            raise ValueError("Cannot erase initialized modules")
        for name in ("counts", "theta", "scales", "matched_support_admitted"):
            setattr(self, name, copy.deepcopy(state[name]))
