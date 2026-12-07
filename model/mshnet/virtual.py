"""Differentiable proposal using the native full-backbone Adagrad state."""

import torch


def full_adagrad(named_parameters, gradients, optimizer):
    if not isinstance(optimizer, torch.optim.Adagrad):
        raise ValueError("MSHNet coordination requires its real Adagrad optimizer")
    named = list(named_parameters)
    gradients = list(gradients)
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    if len(named) != len(gradients) or set(groups) != {id(p) for _, p in named}:
        raise ValueError("Full main optimizer ownership mismatch")
    result = {}
    updated = 0
    for (name, p), grad in zip(named, gradients, strict=True):
        group = groups[id(p)]
        if group["weight_decay"] != 0 or group.get("maximize", False):
            raise ValueError("Unregistered Adagrad options")
        if grad is None:
            result[name] = p.detach()
            continue
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite virtual main gradient")
        old = optimizer.state[p]
        step = int(old["step"]) + 1
        accumulator = old["sum"].detach() + grad.square()
        # sqrt(0)' is undefined. At exactly zero g the update is exactly zero;
        # this guard gives a finite derivative without perturbing nonzero sums.
        denom = accumulator.clamp_min(1e-30).sqrt() + group["eps"]
        lr = group["lr"] / (1 + (step - 1) * group["lr_decay"])
        result[name] = p.detach() - lr * grad / denom
        updated += 1
    return result, dict(
        parameters=len(named),
        updated=updated,
        none=len(named) - updated,
        optimizer="Adagrad",
        real_optimizer_modified=False,
        main_clip=None,
    )
