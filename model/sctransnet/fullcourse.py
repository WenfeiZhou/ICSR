"""Cold-start phase adapter for the accepted six-output learned risk-mass recipe."""

from . import runtime
from .full_model_virtual import FullModelVirtualMethod

VERSION = "backbone_warmup_then_icsr"


class FullCourseMethod(FullModelVirtualMethod):
    def __init__(self, model, config, ledger):
        if config["fullcourse_policy"] != VERSION:
            raise ValueError("Wrong full-course warmup policy")
        super().__init__(model, config, ledger)

    def step(self, optimizer, image, target, uids, *, epoch, feedback=None):
        if not 1 <= epoch <= 1000:
            raise ValueError("Full-course absolute epoch outside the registered horizon")
        if epoch <= 320:
            if feedback is not None:
                raise ValueError("No neural gate feedback before e321")
            if self.mass_calibrated:
                raise ValueError("Calibrated post-e320 state cannot repeat warmup updates")
            # The original base step owns e1-300 segmentation and e301-320 head warmup.
            # RiskMassMethod.step requires calibrated active SFCR and is used from e321.
            row = runtime.Method.step(
                self, optimizer, image, target, uids, epoch=epoch, feedback=None
            )
            row["longrun_phase"] = "SEGMENTATION_ONLY" if epoch <= 300 else "HEAD_WARMUP_ONLY"
            return row
        row = super().step(optimizer, image, target, uids, epoch=epoch, feedback=feedback)
        row["longrun_phase"] = "LEARNED_RISK_MASS_FULL_MODEL_ICSR"
        return row

    def state(self):
        return dict(
            super().state(),
            fullcourse=dict(
                version=VERSION,
                auxiliary_initialization_epoch=300,
                head_warmup_last_epoch=320,
                ICSR_first_epoch=321,
                segmentation_objective="ORIGINAL_SIX_OUTPUT_BCE_SUM",
            ),
        )

    def load(self, s):
        expected = dict(
            version=VERSION,
            auxiliary_initialization_epoch=300,
            head_warmup_last_epoch=320,
            ICSR_first_epoch=321,
            segmentation_objective="ORIGINAL_SIX_OUTPUT_BCE_SUM",
        )
        if s.get("fullcourse") != expected:
            raise ValueError("Foreign full-course phase state")
        super().load(s)
