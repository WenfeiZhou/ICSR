"""Stable logit losses, mean-one learned routing and fixed-reference hard background."""

import math
import torch
from torch.nn import functional as F
from torch import nn
from model.common.objects import prepare_objects, risk_loss
from .config import ramp
from model.common.reference.retention import instance_softmax_pool
from model.common.reference.population import build_population


class RiskHead(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(4 * width + 4), nn.Linear(4 * width + 4, 96), nn.SiLU(), nn.Linear(96, 1)
        )

    def forward(self, descriptor):
        return self.net(descriptor).squeeze(-1)


class Coordinator(nn.Module):
    """Shared instance-conditioned network, object type plus native backbone descriptor."""

    def __init__(self, width, config):
        super().__init__()
        self.config = dict(config)
        self.net = nn.Sequential(
            nn.LayerNorm(4 * width + 4 + 4),
            nn.Linear(4 * width + 8, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, descriptor, risk, kind, epoch):
        shape = descriptor.shape[:-1]
        scalars = torch.stack(
            (
                risk.detach(),
                torch.full(shape, float(kind), device=descriptor.device),
                torch.full(shape, epoch / self.config["epochs"], device=descriptor.device),
                torch.full(shape, ramp(epoch, self.config), device=descriptor.device),
            ),
            dim=-1,
        )
        return 2 * self.net(torch.cat((descriptor.detach(), scalars), -1)).squeeze(-1).sigmoid()


def center_gate(raw, valid):
    if not bool(valid.any()):
        return raw * 0
    average = raw[valid].mean()
    return torch.where(valid, 1 + 0.5 * (raw - average), torch.zeros_like(raw))


def weights(gate, head, objects, epoch, cfg, *, detach=False, unit=False):
    rho = (
        cfg["risk_floor"] + (1 - cfg["risk_floor"]) * head(objects["descriptor"]).sigmoid().detach()
    )
    sv = objects["mass_eligible"]
    tv = objects["targets"].valid
    if unit:
        sg = sv.to(rho.dtype)
        tg = tv.to(rho.dtype)
    else:
        sg = center_gate(gate(objects["descriptor"], rho, 0, epoch), sv)
        tr = objects["target_descriptor"].new_zeros(tv.shape)
        tg = center_gate(gate(objects["target_descriptor"], tr, 1, epoch), tv)
    if detach:
        sg, tg = sg.detach(), tg.detach()
    return dict(suppression=sg, retention=tg, risk=rho)


def object_terms(logits, objects, w):
    p = logits.sigmoid()
    zero = logits.sum() * 0
    ssr = zero
    for i, j, ids in objects["mass_background_rows"]:
        ssr = (
            ssr
            + w["risk"][i, j]
            * w["suppression"][i, j]
            * F.softplus(logits[i, 0].flatten()[ids]).sum()
        )
    ssr = ssr / logits.numel()
    targets = objects["targets"]
    valid = targets.valid
    pool = instance_softmax_pool(p, targets, temperature=0.1)
    tr = (
        (0.1 * F.softplus((0.5 - pool) / 0.1) * w["retention"])[valid].mean()
        if bool(valid.any())
        else zero
    )
    ns = []
    locs = []
    width = p.shape[-1]
    for region, i, j in objects["ordered"]:
        pos = torch.as_tensor(region.positive, device=p.device)
        bg = torch.as_tensor(region.background, device=p.device)
        z = logits[i, 0].flatten()
        fp = p[i, 0].flatten()
        positive = F.softplus(-z[pos]).mean()
        n = 0.5 * (positive + F.softplus(z[bg]).mean()) if len(bg) else positive
        ids = torch.cat((pos, bg))
        mass = fp[ids] + 1e-6
        q = mass / mass.sum()
        xy = torch.stack(((ids // width).to(p.dtype), (ids % width).to(p.dtype)), -1)
        center = torch.stack(((pos // width).float().mean(), (pos % width).float().mean()))
        loc = F.smooth_l1_loss(
            (q[:, None] * xy).sum(0) / 3 - center / 3, torch.zeros_like(center), beta=1.0
        )
        ns.append(n * w["retention"][i, j])
        locs.append(loc * w["retention"][i, j])
    return dict(
        SSR=ssr,
        TR2=tr,
        N=torch.stack(ns).mean() if ns else zero,
        LOC=torch.stack(locs).mean() if locs else zero,
    )


def feedback_population(reference, target, cfg):
    hard = []
    for i in range(len(target)):
        ids = torch.nonzero(target[i, 0].flatten() == 0).flatten()
        if len(ids):
            k = min(
                len(ids),
                max(
                    cfg["feedback_background_min_pixels"],
                    math.ceil(cfg["feedback_background_fraction"] * len(ids)),
                ),
            )
            order = torch.argsort(
                reference[i, 0].detach().flatten()[ids], descending=True, stable=True
            )[:k]
            hard.append((i, ids[order]))
    return dict(hard_background=hard, targets=build_population(target).regions)


def feedback_loss(logits, target, population, cfg):
    bg = [
        F.softplus(logits[i, 0].flatten()[ids]).mean() for i, ids in population["hard_background"]
    ]
    positive = [
        F.softplus(
            -logits[r.image, 0].flatten()[torch.as_tensor(r.positive, device=logits.device)]
        ).mean()
        for r in population["targets"]
    ]
    zero = logits.sum() * 0
    p = logits.sigmoid()
    dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (
        p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1
    )
    return (
        cfg["feedback_background_weight"] * (torch.stack(bg).mean() if bg else zero)
        + (torch.stack(positive).mean() if positive else zero)
        + dice.mean()
    )


def identity_regularizer(w, objects, cfg):
    costs = []
    for name, valid in [
        ("suppression", objects["mass_eligible"]),
        ("retention", objects["targets"].valid),
    ]:
        if bool(valid.any()):
            costs.append(w[name][valid].sub(1).square().mean())
    return (
        cfg["gate_identity_regularizer"] * sum(costs) / len(costs) if costs else w["risk"].sum() * 0
    )
