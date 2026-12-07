"""Differentiable full-main Adagrad proposal; no mutation of real state."""

import torch


def full_adagrad(named_parameters, gradients, optimizer, clip=None):
    if not isinstance(optimizer, torch.optim.Adagrad):
        raise ValueError("DNANet coordination requires real Adagrad")
    named, grads = list(named_parameters), list(gradients)
    owners = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    if (
        len(named) != len(grads)
        or len({n for n, _ in named}) != len(named)
        or set(owners) != {id(p) for _, p in named}
    ):
        raise ValueError("Full-main Adagrad ownership mismatch")
    present = [g for g in grads if g is not None]
    if not present or any(not torch.isfinite(g).all() for g in present):
        raise FloatingPointError("Missing/nonfinite virtual gradients")
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in present]))
    coefficient = norm.new_tensor(1.0) if clip is None else (clip / (norm + 1e-6)).clamp(max=1.0)
    result = {}
    for (name, p), gradient in zip(named, grads, strict=True):
        group = owners[id(p)]
        if group["weight_decay"] or group.get("maximize", False) or group.get("fused", False):
            raise ValueError("Unsupported native Adagrad options")
        if gradient is None:
            result[name] = p.detach()
            continue
        old = optimizer.state[p]
        step = int(old["step"]) + 1
        g = gradient * coefficient
        accumulator = torch.addcmul(old["sum"].detach(), g, g, value=1)
        # sqrt'(0) is undefined. Exact forward value; zero derivative at exactly
        # zero accumulator is a declared finite subgradient for an unused entry.
        positive = accumulator > 0
        root = torch.where(
            positive,
            torch.where(positive, accumulator, torch.ones_like(accumulator)).sqrt(),
            torch.zeros_like(accumulator),
        )
        denom = root + group["eps"]
        lr = group["lr"] / (1 + (step - 1) * group["lr_decay"])
        # Match torch Adagrad's addcdiv forward arithmetic.
        result[name] = torch.addcdiv(p.detach(), g, denom, value=-lr)
    return result, dict(
        optimizer="Adagrad",
        parameters=len(named),
        updated=sum(g is not None for g in grads),
        clip_coefficient=float(coefficient.detach()),
        real_optimizer_modified=False,
        zero_accumulator_derivative="ZERO_SUBGRADIENT_FORWARD_EXACT",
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
