"""Replace eligible empty-image crops with one of their fixed hard-background crops."""

from functools import lru_cache
from utils import ROOT, read_json


@lru_cache(maxsize=1)
def origins():
    return read_json(ROOT / "configs/sampling/sctransnet_crops.json")


def select(mask, top, left, target_crop, key, stream):
    from .data import seed_for

    branch, epoch, purpose, uid = key
    if not (purpose == "fit" and 321 <= epoch <= 500 and not target_crop and uid in origins()):
        return top, left, False
    if branch != "COMMON" or mask.any():
        raise ValueError(
            "Hard-background sampling requires an empty training image in the mixed phase."
        )
    draw = seed_for(42, stream, branch, epoch, uid)
    if draw % 4:
        return top, left, False
    choices = origins()[uid]
    t, l = choices[(draw // 4) % len(choices)]
    if t < 0 or l < 0 or mask[t : t + 256, l : l + 256].shape != (256, 256):
        raise ValueError("Hard-background crop lies outside the padded image.")
    return t, l, (top, left) != (t, l)
