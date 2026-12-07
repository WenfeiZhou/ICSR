"""train-only gate feedback normalized by the actual virtual logit step."""

import math
import torch
from torch.nn import functional as F
from .risk_mass import RiskMassMethod

VERSION = "step_normalized_feedback"
FLOOR = 1e-4


def normalized_task_change(virtual_logits, reference_logits, target, objective, *, floor=FLOOR):
    if (
        floor != FLOOR
        or virtual_logits.shape != reference_logits.shape
        or target.shape != virtual_logits.shape
    ):
        raise ValueError("Frozen normalization floor and matching TRAIN query tensors required")
    reference = reference_logits.detach()
    with torch.no_grad():
        rms = (virtual_logits.detach().double() - reference.double()).square().mean().sqrt()
        denominator = rms.clamp_min(floor)
        reference_value = objective(reference, target)
    task = objective(virtual_logits, target)
    # Scalar double arithmetic does not change the original FP32 task computation.
    difference = task.double() - reference_value.detach().double()
    result = difference / denominator
    if not bool(torch.isfinite(result)) or not bool(torch.isfinite(rms)):
        raise FloatingPointError("Nonfinite normalized coordination feedback")
    statistics = dict(
        version=VERSION,
        raw_virtual_task=float(task.detach()),
        raw_reference_task=float(reference_value),
        raw_task_change=float(difference.detach()),
        raw_logit_step_RMS=float(rms),
        denominator=float(denominator),
        denominator_floor=floor,
        floor_active=bool(rms < floor),
        task_gradient_multiplier=float(denominator.reciprocal()),
        normalized_task=float(result.detach()),
        reference_and_denominator_detached=True,
        task_gradient_relation="NORMALIZED_GRADIENT_EQUALS_RAW_GRADIENT_DIVIDE_DETACHED_DENOMINATOR",
        scope="EXISTING_TRAIN_FEEDBACK_FEATURES_WITH_DETACHED_CURRENT_OUTC_REFERENCE",
    )
    return result, statistics


class StepNormalizedMethod(RiskMassMethod):
    def __init__(self, model, config, ledger):
        if (
            config["coordination_policy"] != VERSION
            or config["coordination_denominator_floor"] != FLOOR
        ):
            raise ValueError("Wrong normalized coordination recipe")
        super().__init__(model, config, ledger)
        self.coordination_statistics = None

    def coordination_objective(self, logits, target, *, feature, parameters):
        self.add("reference_output_projections")
        with torch.no_grad():
            reference = F.conv2d(feature.detach(), parameters[0].detach(), parameters[1].detach())
        result, self.coordination_statistics = normalized_task_change(
            logits,
            reference,
            target,
            self.feedback_objective,
            floor=self.config["coordination_denominator_floor"],
        )
        return result

    def step(self, *args, **kwargs):
        self.coordination_statistics = None
        try:
            row = super().step(*args, **kwargs)
            if kwargs.get("feedback") is not None:
                if self.coordination_statistics is None:
                    raise ValueError("Registered TRAIN coordination reference missing")
                row["coordination"] = dict(self.coordination_statistics)
            return row
        finally:
            self.coordination_statistics = None

    def coordination_state(self):
        return dict(
            version=VERSION, denominator_floor=self.config["coordination_denominator_floor"]
        )

    def state(self):
        return dict(super().state(), coordination=self.coordination_state())

    def load(self, s):
        if s["coordination"] != self.coordination_state():
            raise ValueError("Foreign normalized coordination state")
        super().load(s)
