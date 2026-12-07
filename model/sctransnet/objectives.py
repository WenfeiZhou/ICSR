"""Component risk, instance retention and training feedback for SCTransNet."""

from __future__ import annotations
import math
from dataclasses import replace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model.common.reference.config import CandidateConfig
from model.common.reference.types import CandidateBatch, TargetInstanceBatch
from model.common.reference.descriptors import build_sfcr_descriptor
from model.common.reference.retention import instance_softmax_pool
from model.common.reference.component_labels import label_component_rows
from model.common.reference.population import build_population, Spec
from .sparse_components import build_sparse_components, background_nll

VERSION = "risk_and_retention"
CANDIDATES = CandidateConfig((0.5, 0.25, 0.1), 16, 9, 5, 5, 0.25, 0.5)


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

    def __init__(self, width=32):
        super().__init__()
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
                torch.full(shape, epoch / 1000.0, device=descriptor.device),
                torch.full(shape, min(1.0, max(0.0, (epoch - 320) / 10)), device=descriptor.device),
            ),
            dim=-1,
        )
        from .gate import effective_gate

        raw = 2 * self.net(torch.cat((descriptor.detach(), scalars), -1)).squeeze(-1).sigmoid()
        return effective_gate(raw, kind)


def descriptor(feature, p, candidates):
    if candidates.valid.shape[1] == 0:
        return feature.new_zeros((len(feature), 0, 4 * feature.shape[1] + 4))
    result = feature.new_zeros(
        (*candidates.valid.shape, 4 * feature.shape[1] + 4), dtype=torch.float32
    )
    # Chunk object reduction to bound temporary B*K*C*H*W memory; no object is dropped.
    for i in range(len(feature)):
        count = int(candidates.valid[i].sum())
        if count and not bool(candidates.valid[i, :count].all()):
            raise ValueError("Noncontiguous valid object slots")
        for j in range(0, count, 8):
            c = replace(
                candidates,
                regions_m1=candidates.regions_m1[i : i + 1, j : j + 8],
                valid=candidates.valid[i : i + 1, j : j + 8],
            )
            result[i : i + 1, j : j + 8] = build_sfcr_descriptor(
                feature[i : i + 1], p[i : i + 1], c, ring_radius=5
            )
    return result


def prepare_objects(feature, p, y, uids):
    candidates, desc, components = build_sparse_components(feature, p.detach(), CANDIDATES)
    labels = torch.zeros_like(candidates.valid, dtype=torch.float32)
    rows = label_component_rows(p.detach(), y, components, uids)
    for row in rows:
        labels[row["batch_item"], row["slot"]] = row["label"]
    population = build_population(y, Spec())
    counts = [sum(r.image == i for r in population.regions) for i in range(len(p))]
    k = max(counts, default=0)
    masks = torch.zeros((len(p), k, *p.shape[-2:]), dtype=torch.bool, device=p.device)
    valid = torch.zeros((len(p), k), dtype=torch.bool, device=p.device)
    centers = p.new_zeros((len(p), k, 2))
    ordered = []
    slots = [0] * len(p)
    for region in population.regions:
        i = region.image
        j = slots[i]
        slots[i] += 1
        indices = torch.as_tensor(region.positive, device=p.device)
        masks[i, j].view(-1)[indices] = True
        valid[i, j] = True
        centers[i, j] = torch.stack(
            ((indices // p.shape[-1]).float().mean(), (indices % p.shape[-1]).float().mean())
        )
        ordered.append((region, i, j))
    targets = TargetInstanceBatch(masks, valid, centers)
    tc = CandidateBatch(
        masks.float(),
        valid,
        centers.long(),
        p.new_zeros(valid.shape),
        masks.sum((-2, -1)).float(),
        torch.tensor(counts, device=p.device),
        p.new_zeros((len(p),)),
    )
    return dict(
        candidates=candidates,
        descriptor=desc,
        labels=labels,
        rows=rows,
        population=population,
        targets=targets,
        target_descriptor=descriptor(feature, p, tc),
        ordered=ordered,
    )


def risk_loss(logits, objects):
    valid = objects["candidates"].valid
    y = objects["labels"]
    values = logits[valid]
    labels = y[valid]
    if not len(values):
        return logits.sum() * 0
    groups = [
        F.binary_cross_entropy_with_logits(values[labels == i], labels[labels == i])
        for i in (0, 1)
        if bool((labels == i).any())
    ]
    return sum(groups) / len(groups)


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


def object_terms(p, objects, w, theta):
    c = objects["candidates"]
    valid = c.valid
    response = background_nll(p, c)
    action = ((w["risk"] - theta) / (1 - theta)).clamp(0, 1).detach()
    denom = valid.sum(1).clamp_min(1).to(p.dtype)
    ssr = (
        ((response * action * w["suppression"] * valid).sum(1) / denom).mean()
        if valid.shape[1]
        else p.sum() * 0
    )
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
        pp = flat[pos].clamp(1e-6, 1 - 1e-6)
        positive = -pp.log().mean()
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


def auxiliary(terms, scales, epoch):
    ramp = min(1.0, max(0.0, (epoch - 320) / 10))
    return ramp * sum(scales[k] * terms[k] for k in ("SSR", "TR2", "N", "LOC"))


def virtual_adam(parameters, gradients, optimizer):
    """Differentiate through one head-only Adam step; real states remain immutable."""
    found = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    result = []
    for p, g in zip(parameters, gradients, strict=True):
        group = found[id(p)]
        if group.get("amsgrad", False) or group.get("weight_decay", 0) != 0:
            raise ValueError("Proxy matches Adam without weight decay/AMSGrad")
        state = optimizer.state[p]
        step = int(state.get("step", 0)) + 1
        b1, b2 = group["betas"]
        m = state.get("exp_avg", torch.zeros_like(p)).detach()
        v = state.get("exp_avg_sq", torch.zeros_like(p)).detach()
        mt = b1 * m + (1 - b1) * g
        vt = b2 * v + (1 - b2) * g.square()
        result.append(
            p.detach()
            - group["lr"]
            * (mt / (1 - b1**step))
            / (torch.sqrt((vt / (1 - b2**step)).clamp_min(1e-30)) + group["eps"])
        )
    return result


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
