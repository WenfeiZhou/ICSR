"""Image-mean Soft-IoU on a real, active, completely empty batch of eight."""

import torch


class EmptyReduction:
    def __init__(self, original):
        self.original = original
        self.last = None

    def __call__(self, out, target, epoch=None):
        self.last = None
        if (
            epoch is None
            or epoch < 480
            or target.shape[0] != 8
            or bool(torch.count_nonzero(target))
        ):
            return self.original(out, target, epoch)
        with torch.no_grad():
            reference = float(self.original(out, target, epoch))
        losses = [(1 - 1 / (1 + z.sigmoid().flatten(1).sum(1))).mean() for z in out.outputs]
        result = torch.stack(losses).mean()
        self.last = dict(
            source_pooled_soft_IoU=reference,
            per_image_soft_IoU=float(result.detach()),
            head_losses=[float(x.detach()) for x in losses],
            soft_GT_pixels=0,
        )
        return result
