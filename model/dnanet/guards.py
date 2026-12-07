from contextlib import contextmanager
import copy
import math
import sys
import numpy as np
import torch
from torch import nn
from model.common import state as c
from .config import learning_rate


class QualificationStop(RuntimeError):
    def __init__(self, codes, evidence=None):
        self.codes = list(dict.fromkeys(codes))
        self.evidence = evidence or {}
        super().__init__("STOP_REVIEW_NO_AUTOMATIC_RETRY: " + ", ".join(self.codes))


def require(codes, evidence=None):
    if codes:
        raise QualificationStop(codes, evidence)


def finite(value):
    return bool(torch.isfinite(value).all())


def stats(value):
    x = value.detach().double()
    if not x.numel() or not finite(x):
        return dict(finite=False, count=x.numel())
    return dict(
        finite=True,
        count=x.numel(),
        rms=float(x.square().mean().sqrt()),
        absmax=float(x.abs().max()),
        minimum=float(x.min()),
        maximum=float(x.max()),
    )


def scalar_integer(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or not finite(value):
            return None
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0 or int(value) != value:
        return None
    return int(value)


def state_audit(native, optimizer, cfg, *, expected_updates, expected_bn_batches):
    """Numerical/state structure check, NEVER a provenance or stage certificate."""
    codes, bn_rows, opt_rows = [], [], []
    if scalar_integer(expected_updates) is None or scalar_integer(expected_bn_batches) is None:
        raise QualificationStop(["INVALID_EXPECTED_COUNTS"])
    if not isinstance(optimizer, torch.optim.Adagrad):
        raise QualificationStop(["NOT_ADAGRAD"])
    named = list(native.named_parameters())
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    if (
        len(owned) != len(named)
        or len({id(p) for p in owned}) != len(owned)
        or {id(p) for p in owned} != {id(p) for _, p in named}
    ):
        codes.append("ADAGRAD_OWNERSHIP")
    if set(optimizer.state) != set(owned):
        codes.append("ADAGRAD_STATE_OWNERSHIP")
    for group in optimizer.param_groups:
        if group.get("lr") != learning_rate(1, cfg):
            codes.append("ADAGRAD_LR")
        for key, value in cfg["adagrad"].items():
            if group.get(key) != value:
                codes.append("ADAGRAD_OPTION_" + key)
    for name, parameter in named:
        if not finite(parameter):
            codes.append("NONFINITE_PARAMETER")
        state = optimizer.state.get(parameter, {})
        step = scalar_integer(state.get("step"))
        accumulator = state.get("sum")
        if step != expected_updates:
            codes.append("ADAGRAD_STEP")
        ok = (
            isinstance(accumulator, torch.Tensor)
            and accumulator.shape == parameter.shape
            and accumulator.dtype == parameter.dtype
            and accumulator.device == parameter.device
        )
        if not ok:
            codes.append("ADAGRAD_ACCUMULATOR_LAYOUT")
            continue
        if not finite(accumulator) or bool((accumulator < 0).any()):
            codes.append("ADAGRAD_ACCUMULATOR_VALUE")
            continue
        opt_rows.append(
            dict(
                name=name,
                step=step,
                minimum=float(accumulator.min()),
                maximum=float(accumulator.max()),
                zero_fraction=float((accumulator == 0).double().mean()),
            )
        )
    for name, layer in native.named_modules():
        if not isinstance(layer, nn.BatchNorm2d):
            continue
        if not layer.track_running_stats or layer.running_mean is None or layer.running_var is None:
            codes.append("BN_RUNNING_STATE_MISSING")
            continue
        count = scalar_integer(layer.num_batches_tracked)
        if count != expected_bn_batches:
            codes.append("BN_COUNTER")
        if (
            not finite(layer.running_mean)
            or not finite(layer.running_var)
            or bool((layer.running_var < 0).any())
        ):
            codes.append("BN_INVALID_RUNNING_STATE")
            continue
        if layer.eps != 1e-5 or layer.momentum != 0.1 or not layer.affine:
            codes.append("BN_CONFIGURATION")
            continue
        weight = layer.weight.detach() if layer.affine else torch.ones_like(layer.running_var)
        gain = weight.abs() / (layer.running_var + layer.eps).sqrt()
        bn_rows.append(
            dict(
                name=name,
                batches=count,
                minimum_variance=float(layer.running_var.min()),
                maximum_variance=float(layer.running_var.max()),
                affine_gain_max=float(gain.max()),
            )
        )
    evidence = dict(
        claim="STATE_STRUCTURE_ONLY_NOT_STAGE_QUALIFICATION",
        parameter_tensors=len(named),
        bn_layers=len(bn_rows),
        expected_updates=expected_updates,
        expected_bn_batches=expected_bn_batches,
        adagrad=opt_rows,
        bn=bn_rows,
    )
    require(codes, evidence)
    return evidence


def auxiliary_audit(method):
    codes = []
    for name, key, lr in (
        ("head", "head_updates", method.config["head_lr"]),
        ("gate", "gate_updates", method.config["gate_lr"]),
    ):
        module, opt = getattr(method, name), getattr(method, name + "_optimizer")
        expected = method.counts[key]
        if module is None:
            if opt is not None or expected:
                codes.append("AUXILIARY_ABSENT_STATE")
            continue
        params = list(module.parameters())
        owned = [p for group in opt.param_groups for p in group["params"]]
        if len(owned) != len(params) or {id(p) for p in owned} != {id(p) for p in params}:
            codes.append("AUXILIARY_OPTIMIZER_OWNERSHIP")
        if any(not finite(p) for p in params):
            codes.append("AUXILIARY_NONFINITE_PARAMETER")
        if any(group["lr"] != lr for group in opt.param_groups):
            codes.append("AUXILIARY_LR")
        for parameter in params:
            state = opt.state.get(parameter, {})
            if expected == 0:
                if state:
                    codes.append("UNUSED_AUXILIARY_HAS_OPTIMIZER_HISTORY")
                continue
            if scalar_integer(state.get("step")) != expected:
                codes.append("AUXILIARY_OPTIMIZER_STEP")
            for field in ("exp_avg", "exp_avg_sq"):
                value = state.get(field)
                if (
                    not isinstance(value, torch.Tensor)
                    or value.shape != parameter.shape
                    or not finite(value)
                ):
                    codes.append("AUXILIARY_OPTIMIZER_MOMENT")
                elif field == "exp_avg_sq" and bool((value < 0).any()):
                    codes.append("AUXILIARY_OPTIMIZER_MOMENT")
    require(codes)
    return dict(status="PASS_AUXILIARY_STATE_ONLY")


def query_audit(reference, virtual, policy):
    limits = policy["query_limits"]
    if reference.shape != virtual.shape or reference.numel() == 0:
        raise QualificationStop(["QUERY_GEOMETRY"])
    ref, after = stats(reference), stats(virtual)
    if not ref["finite"] or not after["finite"]:
        raise QualificationStop(["QUERY_NONFINITE"], dict(reference=ref, virtual=after))
    delta = stats(virtual.detach().double() - reference.detach().double())
    ratio = delta["rms"] / max(ref["rms"], limits["reference_rms_floor"])
    report = dict(
        reference=ref,
        virtual=after,
        delta_rms=delta["rms"],
        delta_over_reference_rms=ratio,
        reference_abs_ge_20_fraction=float((reference.detach().abs() >= 20).double().mean()),
        virtual_abs_ge_20_fraction=float((virtual.detach().abs() >= 20).double().mean()),
    )
    codes = []
    for role, row in (("REFERENCE", ref), ("VIRTUAL", after)):
        if row["absmax"] > limits["absolute_logit_max"]:
            codes.append(role + "_LOGIT_ABSMAX")
        if row["rms"] > limits["logit_rms"]:
            codes.append(role + "_LOGIT_RMS")
    if delta["rms"] > limits["delta_rms"]:
        codes.append("QUERY_DELTA_RMS")
    if ratio > limits["delta_over_reference_rms"]:
        codes.append("QUERY_RELATIVE_CHANGE")
    require(codes, report)
    return report


def proposal_audit(named, proposed, optimizer, policy):
    named = list(named)
    if set(proposed) != {name for name, _ in named}:
        raise QualificationStop(["PROPOSAL_KEYS"])
    limits, delta_sq, parameter_sq, over_lr = policy["query_limits"], 0.0, 0.0, 0.0
    owners = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    for name, parameter in named:
        value = proposed[name]
        if value.shape != parameter.shape or value.dtype != parameter.dtype or not finite(value):
            raise QualificationStop(["PROPOSAL_NONFINITE_OR_LAYOUT"])
        d = value.detach().double() - parameter.detach().double()
        delta_sq += float(d.square().sum())
        parameter_sq += float(parameter.detach().double().square().sum())
        over_lr = max(over_lr, float(d.abs().max()) / owners[id(parameter)]["lr"])
    relative = math.sqrt(delta_sq) / max(math.sqrt(parameter_sq), limits["parameter_norm_floor"])
    report = dict(
        delta_l2=math.sqrt(delta_sq),
        parameter_l2=math.sqrt(parameter_sq),
        relative_delta_l2=relative,
        maximum_abs_delta_over_lr=over_lr,
    )
    codes = []
    if relative > limits["parameter_delta_over_parameter_l2"]:
        codes.append("PROPOSAL_RELATIVE_L2")
    if over_lr > limits["adagrad_delta_over_lr"]:
        codes.append("PROPOSAL_ADAGRAD_BOUND")
    require(codes, report)
    return report


class QueryBNObserver:
    """Observe actual eval BN inputs. Does not compute a train-mode alternative."""

    def __init__(self, native):
        self.native = native
        self.rows = []
        self.handles = []

    def __enter__(self):
        def hook(name):
            def observe(layer, inputs):
                if layer.training:
                    return
                x = inputs[0].detach().double()
                mean = x.mean((0, 2, 3))
                std = x.var((0, 2, 3), unbiased=False).sqrt()
                running_std = (layer.running_var.detach().double() + layer.eps).sqrt()
                shift = ((mean - layer.running_mean.detach().double()) / running_std).abs()
                ratio = std / running_std
                gain = layer.weight.detach().double().abs() / running_std
                ok = finite(shift) and finite(ratio) and finite(gain)
                # Failed evidence must itself remain strict-JSON serializable.
                self.rows.append(
                    dict(
                        name=name,
                        finite=ok,
                        mean_shift=float(shift.max()) if ok else None,
                        std_ratio=float(ratio.max()) if ok else None,
                        affine_gain=float(gain.max()) if ok else None,
                    )
                )

            return observe

        for name, layer in self.native.named_modules():
            if isinstance(layer, nn.BatchNorm2d):
                self.handles.append(layer.register_forward_pre_hook(hook(name)))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()

    def audit(self, policy):
        limits, codes = policy["query_limits"], []
        expected = 2 * sum(isinstance(m, nn.BatchNorm2d) for m in self.native.modules())
        if len(self.rows) != expected:
            codes.append("QUERY_BN_OBSERVATION_COUNT")
        for row in self.rows:
            if not row["finite"]:
                codes.append("QUERY_BN_NONFINITE")
                continue
            if row["mean_shift"] > limits["bn_mean_shift_in_running_std"]:
                codes.append("QUERY_BN_MEAN_MISMATCH")
            if row["std_ratio"] > limits["bn_batch_std_over_running_std"]:
                codes.append("QUERY_BN_STD_MISMATCH")
            if row["affine_gain"] > limits["bn_affine_gain"]:
                codes.append("QUERY_BN_AFFINE_GAIN")
        report = dict(layers_per_query=expected // 2, calls=len(self.rows), rows=self.rows)
        require(codes, report)
        return report


@contextmanager
def guarded_coordination(method, optimizer, policy, evidence, *, oracle=True):
    """Qualification-only guard around frozen coordination, before any optimizer.step.

    Single worker only: temporarily replaces two module globals, always restores.
    A STOP aborts this disposable probe; it does not rerun with relaxed limits.
    """
    module = sys.modules[type(method).__module__]
    original_proposal, original_change = module.full_adagrad, module.normalized_change
    native = method.model.native
    original_coordination = method.coordination
    evidence.update(proposals=[], query_checks=[], oracle_checks=[], bn_checks=[])

    def proposal(named, gradients, opt, clip=None):
        named, gradients = list(named), list(gradients)
        before = copy.deepcopy((native.state_dict(), opt.state_dict()))
        values, info = original_proposal(named, gradients, opt, clip)
        if not c.equal(before, (native.state_dict(), opt.state_dict())):
            raise QualificationStop(["VIRTUAL_MUTATED_REAL_STATE"])
        if oracle:
            replica = copy.deepcopy(native)
            # Construct a new optimizer with replica ownership; never load into the parent.
            replica_opt = torch.optim.Adagrad(
                replica.parameters(), lr=method.config["main_lr"], **method.config["adagrad"]
            )
            replica_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
            for parameter, gradient in zip(replica.parameters(), gradients, strict=True):
                parameter.grad = None if gradient is None else gradient.detach().clone()
            replica_opt.step()
            maximum = max(
                float((values[n].detach() - p.detach()).abs().max())
                for n, p in replica.named_parameters()
            )
            evidence["oracle_checks"].append(
                dict(
                    parameter_tensors=len(named), max_abs_error=maximum, disposable_adagrad_steps=1
                )
            )
            if maximum != 0:
                raise QualificationStop(
                    ["VIRTUAL_ADAGRAD_ORACLE_PARITY"], evidence["oracle_checks"][-1]
                )
            del replica, replica_opt
        try:
            evidence["proposals"].append(proposal_audit(named, values, opt, policy))
        except QualificationStop as stop:
            evidence["proposals"].append(dict(stop_codes=stop.codes, **stop.evidence))
            raise
        return values, info

    def change(virtual, reference, target, objective, floor):
        codes = []
        try:
            evidence["query_checks"].append(query_audit(reference, virtual, policy))
        except QualificationStop as stop:
            codes += stop.codes
            evidence["query_checks"].append(dict(stop_codes=stop.codes, **stop.evidence))
        try:
            evidence["bn_checks"].append(observer.audit(policy))
        except QualificationStop as stop:
            codes += stop.codes
            evidence["bn_checks"].append(dict(stop_codes=stop.codes, **stop.evidence))
        require(codes, evidence)
        result = original_change(virtual, reference, target, objective, floor)
        if not finite(result[0]):
            raise QualificationStop(["NORMALIZED_QUERY_NONFINITE"])
        return result

    def coordination(*args, **kwargs):
        evidence["fit_state"] = state_audit(
            native,
            optimizer,
            method.config,
            expected_updates=method.counts["main_updates"],
            expected_bn_batches=method.counts["main_updates"] + 1,
        )
        before = copy.deepcopy(
            (
                native.state_dict(),
                optimizer.state_dict(),
                method.head.state_dict(),
                method.head_optimizer.state_dict(),
                c.rng_state(),
            )
        )
        modes = {n: m.training for n, m in native.named_modules()}
        try:
            return original_coordination(*args, **kwargs)
        finally:
            after = (
                native.state_dict(),
                optimizer.state_dict(),
                method.head.state_dict(),
                method.head_optimizer.state_dict(),
                c.rng_state(),
            )
            if not c.equal(before, after) or modes != {
                n: m.training for n, m in native.named_modules()
            }:
                raise QualificationStop(["QUERY_MUTATED_REAL_MAIN_BN_ADAGRAD_HEAD_RNG_OR_MODES"])

    with QueryBNObserver(native) as observer:
        module.full_adagrad, module.normalized_change = proposal, change
        method.coordination = coordination
        try:
            yield
        finally:
            module.full_adagrad, module.normalized_change = original_proposal, original_change
            del method.coordination
