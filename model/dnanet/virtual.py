import torch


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
