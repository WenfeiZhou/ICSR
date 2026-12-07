"""Component risk, instance retention and training feedback for DNANet."""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.common.reference.retention import instance_softmax_pool
from model.common.reference.population import build_population, Spec
from model.common.objects import (
    CANDIDATES,
    add_background_population,
    descriptor,
    prepare_objects,
    risk_loss,
)
from .config import load, ramp

VERSION = "dnanet_component_risk_and_retention"


class RiskHead(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(4 * width + 4), nn.Linear(4 * width + 4, 96), nn.SiLU(), nn.Linear(96, 1)
        )

    def forward(self, descriptor):
        return self.net(descriptor).squeeze(-1)


class Coordinator(nn.Module):
    """Shared instance-conditioned network, object type plus native backbone descriptor."""

    def __init__(self, width=128, config=None):
        super().__init__()
        self.config = load() if config is None else dict(config)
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


def weights(gate, head, objects, epoch, *, detach):
    rho = head(objects["descriptor"]).sigmoid().detach()
    target_risk = objects["target_descriptor"].new_zeros(objects["targets"].valid.shape)
    context_provider = getattr(gate, "object_context", None)
    if context_provider is None:
        sg = gate(objects["descriptor"], rho, 0, epoch)
        tg = gate(objects["target_descriptor"], target_risk, 1, epoch)
    else:
        context = context_provider(objects, rho)
        sg = gate(objects["descriptor"], rho, 0, epoch, context=context)
        tg = gate(objects["target_descriptor"], target_risk, 1, epoch, context=context)
    # The GT-object representation itself carries response and local contrast; its type is explicit.
    if detach:
        sg, tg = sg.detach(), tg.detach()
    return dict(suppression=sg, retention=tg, risk=rho)


def object_terms(p, objects, w, theta, *, logits):
    from .losses import logit_risk_mass

    ssr = logit_risk_mass(logits, objects, w)
    targets = objects["targets"]
    tv = targets.valid
    pool = instance_softmax_pool(p, targets, temperature=0.1)
    tr = (
        (0.1 * F.softplus((0.5 - pool) / 0.1) * w["retention"])[tv].mean()
        if bool(tv.any())
        else p.sum() * 0
    )
    ns = []
    locs = []
    h, width = p.shape[-2:]
    for region, i, j in objects["ordered"]:
        flat = p[i, 0].flatten()
        pos = torch.as_tensor(region.positive, device=p.device)
        bg = torch.as_tensor(region.background, device=p.device)
        positive = F.softplus(-logits[i, 0].flatten()[pos]).mean()
        n = (
            0.5 * (positive - (1 - flat[bg].clamp(1e-6, 1 - 1e-6)).log().mean())
            if len(bg)
            else positive
        )
        ids = torch.cat((pos, bg))
        mass = flat[ids] + 1e-6
        q = mass / mass.sum()
        xy = torch.stack(((ids // width).to(p.dtype), (ids % width).to(p.dtype)), -1)
        center = torch.stack(((pos // width).float().mean(), (pos % width).float().mean()))
        loc = F.smooth_l1_loss(
            ((q[:, None] * xy).sum(0) - center) / 3, torch.zeros_like(center), beta=1.0
        )
        ns.append(n * w["retention"][i, j])
        locs.append(loc * w["retention"][i, j])
    return dict(
        SSR=ssr,
        TR2=tr,
        N=torch.stack(ns).mean() if ns else p.sum() * 0,
        LOC=torch.stack(locs).mean() if locs else p.sum() * 0,
    )


def auxiliary(terms, scales, epoch, config):
    return ramp(epoch, config) * sum(scales[k] * terms[k] for k in ("SSR", "TR2", "N", "LOC"))


def feedback_loss(logits, target):
    """Train-only Fa/Pd/overlap surrogate, not a learned label made from action dose."""
    p = logits.sigmoid()
    pop = build_population(target)
    bg = target == 0
    background = F.softplus(logits)[bg].mean() if bool(bg.any()) else logits.sum() * 0
    positive = []
    for r in pop.regions:
        ids = torch.as_tensor(r.positive, device=logits.device)
        positive.append(F.softplus(-logits[r.image, 0].flatten()[ids]).mean())
    keep = torch.stack(positive).mean() if positive else logits.sum() * 0
    dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (
        p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1
    )
    return 2 * background + keep + dice.mean()


def risk_mass_loss(p, objects, weights):
    """Equal image weight; pixel sum / H*W retains area, unlike object means."""
    total = p.sum() * 0
    for i, j, ids in objects["mass_background_rows"]:
        values = p[i, 0].flatten()[ids]
        nll = -torch.log1p(-values.clamp(max=1 - 1e-6))
        total = total + weights["risk"][i, j].detach() * weights["suppression"][i, j] * nll.sum()
    return total / p.numel()
