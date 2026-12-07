"""Finite training-only preparation. Never reads an evaluation record or changes main Adam."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from .data import seed_for
from .runtime import isolated_model, finite_grad
from .backbone import segmentation_loss
from .objectives import prepare_objects, weights, object_terms


def batch(dataset, keys, device):
    rows = [dataset[k] for k in keys]
    return (
        torch.stack([r[0] for r in rows]).to(device),
        torch.stack([r[1] for r in rows]).to(device),
        [r[2]["uid"] for r in rows],
    )


def keys(dataset, *, branch, epoch, phase, count, target_only=False):
    population = [
        i for i, r in enumerate(dataset.rows) if not target_only or r["source"] == "IRSTD"
    ]
    if count > len(population):
        raise ValueError("Calibration population exceeds unique legal training images")
    rng = np.random.default_rng(
        seed_for(dataset.config["seed"], branch, epoch, phase, "population")
    )
    return [(branch, epoch, phase, int(i)) for i in rng.permutation(population)[:count]]


def collect_cache(method, dataset, *, branch, epoch, count, phase):
    planned = keys(dataset, branch=branch, epoch=epoch, phase=phase, count=count)
    device = next(method.model.parameters()).device
    size = method.config["train_batch_size"]
    desc = []
    labels = []
    ids = []
    for i in range(0, len(planned), size):
        x, y, uids = batch(dataset, planned[i : i + size], device)
        with isolated_model(method.model, training=True), torch.no_grad():
            method.add("calibration_forwards")
            p = method.model(x)[-1]
            obj = prepare_objects(method.tap.d2, p, y, uids)
            valid = obj["candidates"].valid
            desc.append(obj["descriptor"][valid].cpu())
            labels.append(obj["labels"][valid].cpu())
            ids.extend(uids)
        method.tap.clear()
    if not desc or not sum(len(d) for d in desc):
        raise ValueError("No risk components in frozen training cache")
    return dict(
        descriptor=torch.cat(desc),
        label=torch.cat(labels),
        uids=ids,
        phase=phase,
        epoch=epoch,
        branch=branch,
    )


def fit_head(method, cache, *, steps, branch, epoch):
    device = next(method.model.parameters()).device
    d = cache["descriptor"].to(device)
    y = cache["label"].to(device)
    groups = [torch.nonzero(y == k).flatten().cpu().numpy() for k in (0, 1)]
    rng = np.random.default_rng(seed_for(method.config["seed"], branch, epoch, "head_fit"))
    history = []
    method.head.train()
    for group in method.head_optimizer.param_groups:
        group["lr"] = 0.001
    for step in range(steps):
        selected = [
            rng.choice(a, method.config["head_fit_class_samples"], replace=True)
            for a in groups
            if len(a)
        ]
        indices = torch.as_tensor(np.concatenate(selected), device=device)
        method.head_optimizer.zero_grad(set_to_none=True)
        logits = method.head(d[indices])
        labels = y[indices]
        losses = [
            F.binary_cross_entropy_with_logits(logits[labels == k], labels[labels == k])
            for k in (0, 1)
            if bool((labels == k).any())
        ]
        loss = sum(losses) / len(losses)
        loss.backward()
        norm = finite_grad(method.head.parameters(), required=True)
        method.head_optimizer.step()
        method.head_steps += 1
        method.add("head_updates")
        method.add("cached_head_fit_updates")
        history.append(dict(step=step + 1, loss=float(loss.detach()), gradient_norm=norm))
    return dict(
        steps=steps,
        class_counts=[len(a) for a in groups],
        single_class_training=len([a for a in groups if len(a)]) == 1,
        history=history,
    )


def calibrate_theta(method, dataset, *, branch, epoch, count):
    planned = keys(
        dataset, branch=branch, epoch=epoch, phase="theta", count=count, target_only=True
    )
    device = next(method.model.parameters()).device
    size = method.config["train_batch_size"]
    tp = []
    fp = []
    ids = []
    for i in range(0, len(planned), size):
        x, y, uids = batch(dataset, planned[i : i + size], device)
        with isolated_model(method.model, training=True), torch.no_grad():
            method.add("calibration_forwards")
            p = method.model(x)[-1]
            o = prepare_objects(method.tap.d2, p, y, uids)
            rho = method.head(o["descriptor"]).sigmoid()
            v = o["candidates"].valid
            tp += rho[v & (o["labels"] == 0)].cpu().tolist()
            fp += rho[v & (o["labels"] == 1)].cpu().tolist()
            ids += uids
        method.tap.clear()
    if not tp:
        raise ValueError("No matched training components to calibrate theta")
    ordered = sorted(tp)
    rank = math.ceil(method.config["theta_quantile"] * len(tp))
    theta = ordered[rank - 1]
    if not math.isfinite(theta) or not 0 <= theta < 1:
        raise ValueError("Invalid train-only theta")
    method.theta = theta
    return dict(
        theta=theta,
        TP_count=len(tp),
        FP_count=len(fp),
        TP_active=sum(x > theta for x in tp),
        FP_active=sum(x > theta for x in fp),
        quantile=method.config["theta_quantile"],
        rank=rank,
        TP_scores=tp,
        FP_scores=fp,
        uids=ids,
        model_optimizer_updates=0,
    )


def calibrate_scales(method, dataset, *, branch, epoch, batches):
    size = method.config["train_batch_size"]
    planned = keys(
        dataset, branch=branch, epoch=epoch, phase="scales", count=batches * size, target_only=True
    )
    device = next(method.model.parameters()).device
    parameters = tuple(method.model.outc.parameters())
    rows = []
    for i in range(batches):
        x, y, uids = batch(dataset, planned[i * size : (i + 1) * size], device)
        with isolated_model(method.model, training=True):
            method.add("calibration_forwards")
            outputs = method.model(x)
            p = outputs[-1]
            seg = segmentation_loss(outputs, y)
            o = prepare_objects(method.tap.d2, p, y, uids)
            w = weights(method.gate, method.head, o, epoch, detach=True)
            t = object_terms(p, o, w, method.theta)
            norm = lambda g: float(sum(x.detach().double().square().sum() for x in g).sqrt())
            base = norm(method.grad(seg, parameters, retain_graph=True))
            ratios = {}
            if not math.isfinite(base) or base <= 1e-12:
                raise ValueError("No finite output-head reference gradient")
            for name, loss in t.items():
                ratios[name] = norm(method.grad(loss, parameters, retain_graph=True)) / base
            rows.append(dict(batch=i + 1, uids=uids, seg_head_gradient_norm=base, ratios=ratios))
        method.tap.clear()
        del outputs, p, seg, o, w, t
    if batches < 2 or batches % 2:
        raise ValueError("Two equal fixed RMS groups required")
    scales = {}
    rms = {}
    for k, target in method.config["scale_targets"].items():
        values = [r["ratios"][k] for r in rows]
        rms[k] = [
            math.sqrt(sum(v * v for v in values[j : j + batches // 2]) / (batches // 2))
            for j in [0, batches // 2]
        ]
        denominator = max(rms[k])
        if not math.isfinite(denominator) or denominator <= 1e-12:
            raise ValueError("Unmeasured finite auxiliary scale: " + k)
        scales[k] = min(method.config["maximum_scale"], target / denominator)
    method.scales = scales
    return dict(
        scales=scales,
        group_RMS=rms,
        rows=rows,
        normalization_parameter_group="outc.weight_and_bias_only",
        gradient_scope_not_a_full_backbone_bound=True,
        main_updates=0,
    )
