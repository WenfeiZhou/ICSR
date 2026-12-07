import math
import torch


def observed_step(method, optimizer, *args, policy, **kwargs):
    method.ensure(displacement_observations=1)
    named = list(method.model.native.named_parameters())
    old = {n: p.detach().clone() for n, p in named}
    result = method.step(optimizer, *args, **kwargs)
    # The observer does not change any gradient or update. Store evidence on STOP.
    delta_sq = param_sq = 0.0
    maximum = 0.0
    owners = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    for name, p in named:
        delta = p.detach().double() - old[name].double()
        delta_sq += float(delta.square().sum())
        param_sq += float(old[name].double().square().sum())
        maximum = max(maximum, float(delta.abs().max()) / owners[id(p)]["lr"])
    row = dict(
        delta_l2=math.sqrt(delta_sq),
        parameter_l2=math.sqrt(param_sq),
        relative_delta_l2=math.sqrt(delta_sq)
        / max(math.sqrt(param_sq), policy["query_limits"]["parameter_norm_floor"]),
        maximum_abs_delta_over_lr=maximum,
    )
    method.counts["displacement_observations"] += 1
    result["actual_main_displacement"] = row
    result["counts"] = dict(method.counts)
    if (
        not all(math.isfinite(v) for v in row.values())
        or row["relative_delta_l2"] > policy["query_limits"]["parameter_delta_over_parameter_l2"]
        or maximum > policy["query_limits"]["adagrad_delta_over_lr"]
    ):
        from .guards import QualificationStop

        raise QualificationStop(
            ["ACTUAL_MAIN_DISPLACEMENT_STOP"],
            dict(completed_row=result, optimizer_step_already_executed=True),
        )
    return result
