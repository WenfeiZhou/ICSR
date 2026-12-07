"""Learned MSHNet coordination with explicit optimizer ownership and work ledger."""

import copy
import torch
from model.common import state as c
from .virtual import full_adagrad
from . import objectives as o, scaling as s
from .config import ramp, head_lr


class Method:
    def __init__(self, model, config):
        self.model = model
        self.config = copy.deepcopy(config)
        self.head = self.gate = self.head_optimizer = self.gate_optimizer = None
        self.counts = {k: 0 for k in config["work_limits"]}
        self.last_scales = None

    def charge(self, **values):
        for k, v in values.items():
            if type(v) is not int or v < 0 or self.counts[k] + v > self.config["work_limits"][k]:
                raise ValueError("MSHNet finite work budget exceeded: " + k)
        for k, v in values.items():
            self.counts[k] += v

    def initialize(self):
        if self.head is not None:
            raise ValueError("Auxiliary preparation already exists")
        with c.isolated():
            c.seed(self.config["seed"] + self.config["auxiliary_seed_offset"])
            device = next(self.model.parameters()).device
            self.head = o.RiskHead(32).to(device)
            self.gate = o.Coordinator(32, self.config).to(device)
        self.head_optimizer = torch.optim.Adam(
            self.head.parameters(),
            lr=self.config["head_lr_initial"],
            foreach=self.config["risk_head_adam_foreach"],
        )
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
            raise ValueError("Overlapping optimizer ownership")

    def grad(self, *args, **kwargs):
        self.charge(autograd_calls=1)
        return torch.autograd.grad(*args, **kwargs)

    def coordinate(self, opt, out, objects, epoch, base, scales, feedback):
        fx, fy, ids = feedback
        params = tuple(self.model.native.parameters())
        named = list(self.model.native.named_parameters())
        w = o.weights(self.gate, self.head, objects, epoch, self.config)
        terms = o.object_terms(out.logits, objects, w)
        auxiliary = ramp(epoch, self.config) * sum(scales[k] * terms[k] for k in scales)
        aux = self.grad(auxiliary, params, create_graph=True, retain_graph=True, allow_unused=True)
        coefficient, guard = s.guard(base, aux, params, opt, self.config)
        main_parameters, _ = full_adagrad(
            named, [None if g is None else g.detach() for g in base], opt
        )
        proposed, virtual_info = full_adagrad(
            named, s.add([None if g is None else g.detach() for g in base], aux, coefficient), opt
        )
        native = self.model.native
        modes = {n: m.training for n, m in native.named_modules()}
        buffers = {n: b.detach().clone() for n, b in native.named_buffers()}
        try:
            native.eval()
            self.charge(query_forwards=1, virtual_query_forwards=1)
            with torch.no_grad():
                reference = torch.func.functional_call(
                    native,
                    (main_parameters, {n: b.clone() for n, b in buffers.items()}),
                    (fx, True),
                    strict=True,
                )[-1]
                population = o.feedback_population(reference, fy, self.config)
                baseline = o.feedback_loss(reference, fy, population, self.config)
                denominator = baseline.abs().clamp_min(self.config["feedback_denominator_floor"])
            candidate = torch.func.functional_call(
                native, (proposed, buffers), (fx, True), strict=True
            )[-1]
            after = o.feedback_loss(candidate, fy, population, self.config)
            objective = (after - baseline) / denominator + o.identity_regularizer(
                w, objects, self.config
            )
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite gate feedback")
            gradients = self.grad(
                objective, tuple(self.gate.parameters()), retain_graph=True, allow_unused=True
            )
        finally:
            for n, m in native.named_modules():
                m.training = modes[n]
        self.gate_optimizer.zero_grad(set_to_none=True)
        for p, g in zip(self.gate.parameters(), gradients, strict=True):
            p.grad = g
        norm = s.norm(gradients)
        if not all(g is None or bool(torch.isfinite(g).all()) for g in gradients):
            raise FloatingPointError("Nonfinite gate gradients")
        if norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.gate.parameters(), self.config["gate_gradient_clip"], error_if_nonfinite=True
            )
            self.gate_optimizer.step()
            self.charge(gate_updates=1)
        return dict(
            reference="MAIN_ONLY_ADAGRAD",
            reference_loss=float(baseline),
            virtual_loss=float(after.detach()),
            objective=float(objective.detach()),
            gradient_norm=norm,
            updated=norm > 0,
            clip_coefficient=min(1.0, self.config["gate_gradient_clip"] / (norm + 1e-6)),
            guard=guard,
            virtual=virtual_info,
            query_ids=list(ids),
            hard_background_pixels=sum(len(ids) for _, ids in population["hard_background"]),
        )

    def step(self, opt, image, target, uids, *, epoch, feedback=None, engineering=False):
        cfg = self.config
        if not 1 <= epoch <= cfg["epochs"]:
            raise ValueError("Epoch outside MSHNet horizon")
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or target.shape != (len(image), 1, *image.shape[-2:])
        ):
            raise ValueError("Malformed training tensors")
        if not engineering and tuple(image.shape) != (
            cfg["train_batch_size"],
            cfg["input_channels"],
            cfg["image_size"],
            cfg["image_size"],
        ):
            raise ValueError("The fit batch size or crop geometry differs from the configuration.")
        if len(uids) != len(image) or len(set(uids)) != len(uids):
            raise ValueError("Training batch identity invalid")
        if any(g["lr"] != cfg["main_lr"] for g in opt.param_groups):
            raise ValueError("Native main LR changed")
        active = epoch > cfg["pure_through"]
        if feedback is not None and not active:
            raise ValueError("Feedback before ICSR onset")
        if active and self.head is None:
            raise ValueError("Initialize the risk head at the training stage boundary.")
        self.model.train()
        opt.zero_grad(set_to_none=True)
        self.charge(main_forwards=1)
        out = self.model(image, epoch, capture=active)
        seg = self.model.main_loss(out, target, epoch)
        record = dict(
            epoch=epoch, segmentation=float(seg.detach()), ICSR_active=active, ramp=ramp(epoch, cfg)
        )
        loss = seg
        if active:
            objects = o.prepare_objects(out.feature.detach(), out.probability, target, uids)
            self.head.train()
            self.gate.train()
            self.head_optimizer.zero_grad(set_to_none=True)
            for group in self.head_optimizer.param_groups:
                group["lr"] = head_lr(epoch, cfg)
            risk = o.risk_loss(self.head(objects["descriptor"]), objects)
            head_norm = 0.0
            if bool(objects["candidates"].valid.any()):
                risk.backward()
                head_norm = s.norm([p.grad for p in self.head.parameters()])
                if not torch.isfinite(risk) or not all(
                    p.grad is None or bool(torch.isfinite(p.grad).all())
                    for p in self.head.parameters()
                ):
                    raise FloatingPointError("Nonfinite risk-head update")
                self.head_optimizer.step()
                self.charge(online_head_updates=1)
            params = tuple(self.model.native.parameters())
            base = self.grad(seg, params, retain_graph=True, allow_unused=True)
            unit = o.weights(self.gate, self.head, objects, epoch, cfg, detach=True, unit=True)
            raw = o.object_terms(out.logits, objects, unit)
            raw_gradients = {
                k: self.grad(v, params, retain_graph=True, allow_unused=True)
                for k, v in raw.items()
            }
            scales, normalization = s.normalized_scales(base, raw_gradients, params, opt, cfg)
            self.last_scales = scales
            unit_aux = [None] * len(params)
            for k, grads in raw_gradients.items():
                unit_aux = s.add(unit_aux, grads, ramp(epoch, cfg) * scales[k])
            del raw_gradients, raw
            gate_info = {}
            if feedback is not None:
                if len(feedback[2]) != len(set(feedback[2])) or set(uids) & set(feedback[2]):
                    raise ValueError("Fit/query overlap")
                gate_info = self.coordinate(opt, out, objects, epoch, base, scales, feedback)
            applied = o.weights(self.gate, self.head, objects, epoch, cfg, detach=True)
            terms = o.object_terms(out.logits, objects, applied)
            auxiliary = ramp(epoch, cfg) * sum(scales[k] * terms[k] for k in scales)
            aux = self.grad(auxiliary, params, retain_graph=True, allow_unused=True)
            coefficient, guard = s.guard(base, aux, params, opt, cfg)
            learned_delta = s.displacement(params, s.add(base, aux, coefficient), opt)
            unit_coefficient, _ = s.guard(base, unit_aux, params, opt, cfg)
            unit_delta = s.displacement(params, s.add(base, unit_aux, unit_coefficient), opt)
            gate_effect = s.norm([a - b for a, b in zip(learned_delta, unit_delta, strict=True)])
            loss = seg + coefficient * auxiliary
            gates = {}
            for name, mask in [
                ("suppression", objects["mass_eligible"]),
                ("retention", objects["targets"].valid),
            ]:
                values = applied[name][mask]
                if len(values) and (
                    abs(float(values.mean()) - 1) > 1e-5
                    or float(values.min()) < 0
                    or float(values.max()) > 2
                ):
                    raise ValueError("Mean-one gate invariant failed")
                gates[name] = dict(
                    count=len(values),
                    mean=float(values.mean()) if len(values) else None,
                    minimum=float(values.min()) if len(values) else None,
                    maximum=float(values.max()) if len(values) else None,
                )
            record.update(
                head_loss=float(risk.detach()),
                head_gradient_norm=head_norm,
                terms={k: float(v.detach()) for k, v in terms.items()},
                scales=scales,
                normalization=normalization,
                guard=guard,
                gate=gate_info,
                applied_gates=gates,
                learned_vs_unit_update_difference=gate_effect,
                population=objects["mass_statistics"],
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite main objective")
        loss.backward()
        if not all(
            p.grad is None or bool(torch.isfinite(p.grad).all())
            for p in self.model.native.parameters()
        ):
            raise FloatingPointError("Nonfinite main gradients")
        record["main_gradient_norm"] = s.norm([p.grad for p in self.model.native.parameters()])
        opt.step()
        self.charge(main_updates=1)
        record.update(total=float(loss.detach()), counts=dict(self.counts))
        return record

    def state(self):
        return copy.deepcopy(
            dict(
                backbone=self.config["backbone"],
                config_hash=c.digest(self.config),
                counts=self.counts,
                last_scales=self.last_scales,
                head=None if self.head is None else self.head.state_dict(),
                gate=None if self.gate is None else self.gate.state_dict(),
                head_optimizer=None if self.head is None else self.head_optimizer.state_dict(),
                gate_optimizer=None if self.gate is None else self.gate_optimizer.state_dict(),
            )
        )

    def load(self, state):
        if state["backbone"] != self.config["backbone"] or state["config_hash"] != c.digest(
            self.config
        ):
            raise ValueError("Foreign method state")
        if state["head"] is None:
            self.head = self.gate = self.head_optimizer = self.gate_optimizer = None
        else:
            if self.head is None:
                self.initialize()
            self.head.load_state_dict(state["head"])
            self.gate.load_state_dict(state["gate"])
            self.head_optimizer.load_state_dict(state["head_optimizer"])
            self.gate_optimizer.load_state_dict(state["gate_optimizer"])
        self.counts = copy.deepcopy(state["counts"])
        self.last_scales = copy.deepcopy(state["last_scales"])
