"""Per-batch detached normalization and verified exact Adagrad displacement guard."""

import math
import torch


def norm(grads):
    values = [g.detach().double().square().sum() for g in grads if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def add(base, aux, weight=1.0):
    return [
        (
            None
            if a is None and b is None
            else weight * b if a is None else a if b is None else a + weight * b
        )
        for a, b in zip(base, aux, strict=True)
    ]


def preconditioners(params, base, opt):
    result = []
    for p, g in zip(params, base, strict=True):
        state = opt.state[p]
        if "sum" not in state:
            raise ValueError("Missing Adagrad accumulator")
        result.append(
            (state["sum"].detach() + (torch.zeros_like(p) if g is None else g.detach().square()))
            .clamp_min(1e-30)
            .sqrt()
            + opt.param_groups[0]["eps"]
        )
    return result


def normalized_scales(base, terms, params, opt, cfg):
    den = preconditioners(params, base, opt)
    scaled = lambda gs: [
        None if g is None else g.detach() / d for g, d in zip(gs, den, strict=True)
    ]
    main = norm(scaled(base))
    result = {}
    details = {}
    for key, grads in terms.items():
        value = norm(scaled(grads))
        if main <= cfg["gradient_norm_floor"] or value <= cfg["gradient_norm_floor"]:
            scale = 0.0
            reason = "ZERO_REFERENCE_OR_TERM_GRADIENT"
        else:
            scale = cfg["scale_targets"][key] * main / value
            reason = "MEASURED"
            if not math.isfinite(scale) or scale > cfg["scale_numerical_limit"]:
                raise FloatingPointError("Unmeasurable auxiliary normalization: " + key)
        result[key] = scale
        details[key] = dict(
            raw_preconditioned_norm=value,
            scale=scale,
            achieved_ratio=scale * value / main if main else 0.0,
            target=cfg["scale_targets"][key],
            reason=reason,
        )
    return result, dict(
        main_preconditioned_norm=main,
        scope="FULL_NATIVE_BACKBONE_COMMON_ADAGRAD_REFERENCE",
        terms=details,
    )


def displacement(params, grads, opt):
    groups = {id(p): g for g in opt.param_groups for p in g["params"]}
    result = []
    for p, grad in zip(params, grads, strict=True):
        if grad is None:
            result.append(torch.zeros_like(p))
            continue
        g = grad.detach()
        group = groups[id(p)]
        state = opt.state[p]
        if group["weight_decay"] != 0 or group["lr_decay"] != 0:
            raise ValueError("Non-native Adagrad options")
        result.append(
            -group["lr"]
            * g
            / ((state["sum"].detach() + g.square()).clamp_min(1e-30).sqrt() + group["eps"])
        )
    return result


def guard(base, aux, params, opt, cfg):
    # The final check concerns exact Adagrad update difference, not raw norms.
    before = displacement(params, base, opt)
    baseline = norm(before)
    if baseline <= cfg["gradient_norm_floor"]:
        return 0.0, dict(
            coefficient=0.0,
            actual_update_ratio=0.0,
            main_update_norm=baseline,
            reason="ZERO_MAIN_UPDATE",
        )
    coefficient = 1.0
    ratio = 0.0
    for iteration in range(cfg["guard_iterations"] + 1):
        candidate = displacement(params, add(base, aux, coefficient), opt)
        ratio = norm([a - b for a, b in zip(candidate, before, strict=True)]) / baseline
        if ratio <= cfg["maximum_auxiliary_update_ratio"] * (1 + 1e-7):
            return coefficient, dict(
                coefficient=coefficient,
                actual_update_ratio=ratio,
                main_update_norm=baseline,
                iterations=iteration,
                reason="VERIFIED_EXACT_ADAGRAD_UPDATE_BOUND",
            )
        coefficient *= 0.99 * cfg["maximum_auxiliary_update_ratio"] / ratio
    raise FloatingPointError("Exact Adagrad auxiliary budget did not converge")
