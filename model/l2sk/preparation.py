"""Own-state TRAIN-only preparation, fixed nonzero-RMS scales and query bank."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from model.common import state as c
from .metrics import summarize_prediction
from . import objectives as o
from model.common.sampling import seed_for, view_hash
from .method import grad_norm
from .config import load


def groups(ids, size=4):
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def collect_cache(method, views, epoch, count):
    ds = []
    ls = []
    hashes = []
    device = next(method.model.parameters()).device
    for ids in groups(views.order(epoch, "head_cache", count)):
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
        g["lr"] = 0.001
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
    for ids in groups(views.order(epoch, "theta", count)):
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


def scale_from_rows(rows, targets, maximum):
    if len(rows) < 2 or len(rows) % 2:
        raise ValueError("Two equal nonempty RMS groups required")
    half = len(rows) // 2
    scales = {}
    meta = {}
    for key, target in targets.items():
        rms = [
            math.sqrt(sum(r["ratios"][key] ** 2 for r in rows[j : j + half]) / half)
            for j in (0, half)
        ]
        den = max(rms)
        if not math.isfinite(den) or den <= 1e-12:
            raise ValueError("PREPARATION_STOP_UNMEASURED_SCALE_" + key)
        raw = target / den
        scales[key] = min(maximum, raw)
        meta[key] = dict(group_RMS=rms, raw=raw, capped=scales[key], cap_active=raw > maximum)
    return scales, meta


def calibrate_scales(method, views, epoch, batches):
    rows = []
    device = next(method.model.parameters()).device
    full = tuple(method.model.native.parameters())
    output = tuple(method.model.native.outc.parameters())
    for ids in groups(views.order(epoch, "scales", batches * 4)):
        method.ensure(preparation_forwards=1, autograd_calls=6)
        x, y, uids = views.batch(ids, epoch, "scales", device)
        with c.isolated(method.model):
            method.model.train()
            out = method.model(x, epoch, capture=True)
            seg = method.model.main_loss(out, y, epoch)
            obj = o.prepare_objects(out.feature.detach(), out.probability, y, uids)
            weights = o.weights(method.gate, method.head, obj, epoch, detach=True)
            terms = o.object_terms(out.probability, obj, weights, method.theta)
            bases = {
                key: vector_norm(method.grad(seg, params, retain_graph=True, allow_unused=True))
                for key, params in [("full", full), ("output", output)]
            }
            if any(not math.isfinite(v) or v <= 1e-12 for v in bases.values()):
                raise ValueError("PREPARATION_STOP_NO_MAIN_REFERENCE_GRADIENT")
            ratios = {}
            for key, term in terms.items():
                params = full if key == "SSR" else output
                scope = "full" if key == "SSR" else "output"
                ratios[key] = (
                    vector_norm(method.grad(term, params, retain_graph=True, allow_unused=True))
                    / bases[scope]
                )
            rows.append(
                dict(uids=uids, ratios=ratios, main_norms=bases, population=obj["mass_statistics"])
            )
        method.counts["preparation_forwards"] += 1
    method.scales, meta = scale_from_rows(
        rows, method.config["scale_targets"], method.config["scale_maximum"]
    )
    return dict(
        rows=rows,
        scales=method.scales,
        details=meta,
        zero_batches_retained=True,
        scope=dict(SSR="full_native_backbone", ITR="native.Conv.weight_and_bias"),
        not_a_global_bound_or_optimizer_displacement=True,
    )


def mine_bank(method, views, epoch, count):
    if views.role != "TRAIN":
        raise ValueError("TRAIN bank only")
    rows = []
    device = next(method.model.parameters()).device
    for ids in groups(list(views.ids)[:count]):
        method.ensure(mining_forwards=1)
        x, y, uids = views.batch(ids, epoch, "query_bank", device)
        with c.isolated(method.model), torch.no_grad():
            method.model.eval()
            p = method.model(x, epoch).probability.cpu()
        method.counts["mining_forwards"] += 1
        for xx, yy, pp, uid in zip(x.cpu(), y.cpu(), p, uids, strict=True):
            summary, _ = summarize_prediction(pp[0].numpy(), yy[0].numpy(), uid)
            rows.append(
                dict(
                    uid=uid,
                    FP_area=summary["FP_area"],
                    GT_count=summary["GT"],
                    matched_GT=summary["matched_GT"],
                    positive_pixels=int((yy > 0.5).sum()),
                    empty_target=not bool((yy > 0.5).any()),
                    hash=view_hash(xx, yy, uid),
                )
            )
    return dict(version="l2sk_false_alarm_bank", role="TRAIN", epoch=epoch, rows=rows, remine=False)


def query(views, bank, *, epoch, batch, exclude, device, config=None):
    config = load() if config is None else config
    if (
        bank["role"] != "TRAIN"
        or bank["version"] != "l2sk_false_alarm_bank"
        or any(r["uid"] not in views.index for r in bank["rows"])
    ):
        raise ValueError("Foreign/test query bank")
    ids = [r["uid"] for r in bank["rows"]]
    if (
        len(set(ids)) != len(ids)
        or bank["epoch"] != config["query_bank_epoch"]
        or bank.get("remine") is not False
    ):
        raise ValueError("Wrong fixed TRAIN bank identity")
    if any(
        type(r["FP_area"]) is not int or not 0 <= r["FP_area"] <= config["image_size"] ** 2
        for r in bank["rows"]
    ):
        raise ValueError("Invalid TRAIN FP weights")
    eligible = [r for r in bank["rows"] if r["uid"] not in set(exclude)]
    if len(eligible) < 4:
        raise ValueError("Insufficient disjoint TRAIN feedback views")
    rng = np.random.default_rng(seed_for(getattr(views, "seed", 42), epoch, batch, "query"))
    hard = [r for r in eligible if r["FP_area"] > 0]
    chosen = []
    if hard:
        area = np.array([r["FP_area"] for r in hard], dtype=float)
        chosen = [
            hard[int(i)]
            for i in rng.choice(len(hard), min(2, len(hard)), replace=False, p=area / area.sum())
        ]
    rest = [r for r in eligible if r not in chosen]
    chosen.extend(rest[int(i)] for i in rng.choice(len(rest), 4 - len(chosen), replace=False))
    x, y, uids = views.batch([r["uid"] for r in chosen], bank["epoch"], "query_bank", device)
    if any(view_hash(a, b, i) != r["hash"] for a, b, i, r in zip(x, y, uids, chosen, strict=True)):
        raise ValueError("TRAIN query view hash mismatch")
    return x, y, uids
