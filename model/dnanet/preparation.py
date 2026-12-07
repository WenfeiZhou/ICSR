from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from model.common import state as c
from model.common.sampling import seed_for, view_hash
from .method import grad_norm
from . import objectives as o


def groups(ids, size=4):
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def collect_cache(method, views, epoch, count):
    ds = []
    ls = []
    hashes = []
    device = next(method.model.parameters()).device
    if views.role != "TRAIN":
        raise ValueError("TRAIN preparation only")
    for ids in groups(
        views.order(epoch, "head_cache", count), method.config["preparation_batch_size"]
    ):
        method.ensure(preparation_forwards=1)
        x, y, uids = views.batch(ids, epoch, "head_cache", device)
        with c.isolated(method.model), torch.no_grad():
            method.model.train()
            out = method.model(x, epoch, capture=True)
            obj = o.prepare_objects(out.feature, out.probability, y, uids)
            v = obj["candidates"].valid
            ds.append(obj["descriptor"][v].cpu())
            ls.append(obj["labels"][v].cpu())
        hashes.extend(view_hash(a, b, i) for a, b, i in zip(x, y, uids, strict=True))
        method.counts["preparation_forwards"] += 1
    if not ds or not sum(len(d) for d in ds):
        raise ValueError("PREPARATION_STOP_NO_TRAIN_COMPONENTS")
    return dict(descriptors=torch.cat(ds), labels=torch.cat(ls), epoch=epoch, views=hashes)


def fit_head(method, cache, steps):
    device = next(method.head.parameters()).device
    d = cache["descriptors"].to(device)
    labels = cache["labels"].to(device)
    classes = [torch.nonzero(labels == k).flatten().cpu().numpy() for k in (0, 1)]
    if not sum(map(len, classes)):
        raise ValueError("Empty TRAIN head cache")
    rng = np.random.default_rng(seed_for(method.config["seed"], cache["epoch"], "head_fit"))
    losses = []
    for g in method.head_optimizer.param_groups:
        g["lr"] = method.config["head_lr"]
    for _ in range(steps):
        method.ensure(head_updates=1, cached_head_updates=1)
        chosen = np.concatenate(
            [
                rng.choice(x, method.config["head_fit_class_samples"], replace=True)
                for x in classes
                if len(x)
            ]
        )
        idx = torch.as_tensor(chosen, device=device)
        method.head_optimizer.zero_grad(set_to_none=True)
        z = method.head(d[idx])
        yy = labels[idx]
        loss = sum(
            F.binary_cross_entropy_with_logits(z[yy == k], yy[yy == k])
            for k in (0, 1)
            if (yy == k).any()
        ) / sum(bool((yy == k).any()) for k in (0, 1))
        loss.backward()
        grad_norm(method.head.parameters())
        method.head_optimizer.step()
        method.counts["head_updates"] += 1
        method.counts["cached_head_updates"] += 1
        losses.append(float(loss.detach()))
    return dict(class_counts=list(map(len, classes)), steps=steps, losses=losses)


def calibrate_theta(method, views, epoch, count):
    tp = []
    fp = []
    device = next(method.model.parameters()).device
    if views.role != "TRAIN":
        raise ValueError("TRAIN calibration only")
    for ids in groups(views.order(epoch, "theta", count), method.config["preparation_batch_size"]):
        method.ensure(preparation_forwards=1)
        x, y, uids = views.batch(ids, epoch, "theta", device)
        with c.isolated(method.model), torch.no_grad():
            method.model.train()
            out = method.model(x, epoch, capture=True)
            obj = o.prepare_objects(out.feature, out.probability, y, uids)
            scores = method.head(obj["descriptor"]).sigmoid()
            v = obj["candidates"].valid
            tp += scores[v & (obj["labels"] == 0)].cpu().tolist()
            fp += scores[v & (obj["labels"] == 1)].cpu().tolist()
        method.counts["preparation_forwards"] += 1
    if not tp:
        raise ValueError("TRAIN_SUPPORT_STOP_NO_MATCHED_COMPONENTS")
    rank = math.ceil(method.config["theta_quantile"] * len(tp))
    theta = sorted(tp)[rank - 1]
    if not 0 <= theta < 1:
        raise ValueError("PREPARATION_STOP_INVALID_THETA")
    method.theta = theta
    method.matched_support_admitted = True
    return dict(
        theta=theta,
        operative=False,
        support_admitted=True,
        TP=len(tp),
        FP=len(fp),
        TP_above=sum(v > theta for v in tp),
        FP_above=sum(v > theta for v in fp),
        rank=rank,
        note="TP leakage quantile-constrained, FP coverage is component-based",
    )


def vector_norm(grads):
    values = [g.detach().double().square().sum() for g in grads if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0
