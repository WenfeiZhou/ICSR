from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateConfig:
    thresholds: tuple[float, ...]
    max_candidates: int
    nms_kernel: int
    patch_radius: int
    grow_steps: int
    floor_threshold: float
    temperature: float
