"""Differentiable full-backbone Adam proposal, matching real Adam without state mutation."""

import torch


def full_adam(named_parameters, gradients, optimizer, clip=None):
    if not isinstance(optimizer, torch.optim.Adam):
        raise ValueError("L2SK coordination requires real Adam")
    named, grads = list(named_parameters), list(gradients)
    owners = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    if len(named) != len(grads) or set(owners) != {id(p) for _, p in named}:
        raise ValueError("Full-main Adam ownership mismatch")
    present = [g for g in grads if g is not None]
    if not present or any(not torch.isfinite(g).all() for g in present):
        raise FloatingPointError("Missing or nonfinite virtual gradients")
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in present]))
    coefficient = norm.new_tensor(1.0) if clip is None else (clip / (norm + 1e-6)).clamp(max=1.0)
    result = {}
    for (name, p), gradient in zip(named, grads, strict=True):
        group = owners[id(p)]
        if group["weight_decay"] or group["amsgrad"] or group.get("maximize", False):
            raise ValueError("Unsupported native Adam options")
        if gradient is None:
            result[name] = p.detach()
            continue
        g = gradient * coefficient
        old = optimizer.state.get(p, {})
        step = int(old.get("step", 0)) + 1
        b1, b2 = group["betas"]
        m = b1 * old.get("exp_avg", torch.zeros_like(p)).detach() + (1 - b1) * g
        v = b2 * old.get("exp_avg_sq", torch.zeros_like(p)).detach() + (1 - b2) * g.square()
        # Numerical floor only protects the higher derivative at exact zero.
        denom = (v / (1 - b2**step)).clamp_min(1e-30).sqrt() + group["eps"]
        result[name] = p.detach() - group["lr"] * (m / (1 - b1**step)) / denom
    return result, dict(
        optimizer="Adam",
        parameters=len(named),
        updated=sum(g is not None for g in grads),
        clip_coefficient=float(coefficient.detach()),
        real_optimizer_modified=False,
        variance_floor=1e-30,
    )


def normalized_change(virtual, reference, target, objective, floor=1e-4):
    if virtual.shape != reference.shape or target.shape != virtual.shape:
        raise ValueError("Query geometry mismatch")
    with torch.no_grad():
        rms = (virtual.detach().double() - reference.detach().double()).square().mean().sqrt()
        denom = rms.clamp_min(floor)
        base = objective(reference.detach(), target)
    after = objective(virtual, target)
    value = (after.double() - base.double()) / denom
    if not torch.isfinite(value):
        raise FloatingPointError("Nonfinite coordination objective")
    return value, dict(
        reference=float(base),
        virtual=float(after.detach()),
        logit_step_rms=float(rms),
        denominator=float(denom),
        floor_active=bool(rms < floor),
    )
