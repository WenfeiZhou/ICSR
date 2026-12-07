"""TRAIN-only e100 head preparation and periodically refreshed query evidence."""

import numpy as np
import torch
from torch.nn import functional as F
from model.common import state as c
from model.common.reference.metrics import pdfa_image_contribution
from .data import seed_for, view_hash
from . import objectives as o

BANK_FORMAT = "mshnet.training.query_bank.1"


def groups(ids, size):
    for i in range(0, len(ids), size):
        yield ids[i : i + size]


def collect_cache(method, views, ids, epoch, stream):
    features = []
    labels = []
    device = next(method.model.parameters()).device
    for part in groups(ids, method.config["preparation_batch_size"]):
        x, y, uids = views.batch(part, epoch, stream, device)
        method.charge(preparation_forwards=1)
        with c.isolated(method.model), torch.no_grad():
            method.model.train()
            out = method.model(x, epoch, capture=True)
            obj = o.prepare_objects(out.feature, out.probability, y, uids)
            valid = obj["candidates"].valid
            features.append(obj["descriptor"][valid].cpu())
            labels.append(obj["labels"][valid].cpu())
    if not features or not sum(len(v) for v in features):
        raise ValueError("PREPARATION_NO_TRAIN_COMPONENT_SUPPORT")
    return dict(
        descriptor=torch.cat(features),
        labels=torch.cat(labels),
        ids=list(ids),
        epoch=epoch,
        stream=stream,
    )


def fit_head(method, cache):
    cfg = method.config
    device = next(method.head.parameters()).device
    x = cache["descriptor"].to(device)
    y = cache["labels"].to(device)
    classes = [torch.nonzero(y == i).flatten().cpu().numpy() for i in (0, 1)]
    rng = np.random.default_rng(seed_for(cfg["seed"], cache["epoch"], cache["stream"], "fit"))
    losses = []
    for _ in range(cfg["head_fit_steps"]):
        indices = np.concatenate(
            [rng.choice(v, cfg["head_class_samples"], replace=True) for v in classes if len(v)]
        )
        indices = torch.as_tensor(indices, device=device)
        logits = method.head(x[indices])
        truth = y[indices]
        parts = [
            F.binary_cross_entropy_with_logits(logits[truth == i], truth[truth == i])
            for i in (0, 1)
            if bool((truth == i).any())
        ]
        loss = sum(parts) / len(parts)
        method.head_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or not all(
            p.grad is None or bool(torch.isfinite(p.grad).all()) for p in method.head.parameters()
        ):
            raise FloatingPointError("Risk-head preparation nonfinite")
        method.head_optimizer.step()
        method.charge(cached_head_updates=1)
        losses.append(float(loss.detach()))
    return dict(
        class_counts=list(map(len, classes)),
        steps=len(losses),
        first_loss=losses[0],
        last_loss=losses[-1],
        ids=cache["ids"],
    )


def prepare_head(method, views):
    cfg = method.config
    epoch = cfg["pure_through"]
    method.initialize()
    count = cfg["head_initial_images"]
    order = views.order(epoch, "head_prepare")
    first = order[:count]
    second = order[count : count + cfg["head_second_images"]]
    if set(first) & set(second):
        raise ValueError("Preparation caches must be disjoint")
    results = []
    for ids, stream in [(first, "head_prepare_first"), (second, "head_prepare_second")]:
        cache = collect_cache(method, views, ids, epoch, stream)
        results.append(fit_head(method, cache))
    return dict(
        caches=results,
        disjoint_ids=True,
        scale_policy=cfg["scale_policy"],
        static_scale_cap_removed=True,
    )


def auc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    pos = labels == 1
    neg = labels == 0
    if not pos.any() or not neg.any():
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    n = int(pos.sum())
    return float((ranks[pos].sum() - n * (n + 1) / 2) / (n * int(neg.sum())))


def mine_bank(method, views, epoch, *, head_fit_ids=()):
    cfg = method.config
    rows = []
    labels = []
    scores = []
    held_labels = []
    held_scores = []
    device = next(method.model.parameters()).device
    for part in groups(list(views.ids), cfg["preparation_batch_size"]):
        x, y, uids = views.batch(part, epoch, "query_bank", device)
        method.charge(mining_forwards=1)
        with c.isolated(method.model), torch.no_grad():
            method.model.eval()
            out = method.model(x, epoch, capture=True)
            obj = o.prepare_objects(out.feature, out.probability, y, uids)
            risks = method.head(obj["descriptor"]).sigmoid()
            for i, uid in enumerate(uids):
                valid = obj["candidates"].valid[i]
                ls = obj["labels"][i][valid].cpu().tolist()
                rs = risks[i][valid].cpu().tolist()
                labels.extend(ls)
                scores.extend(rs)
                if uid not in head_fit_ids:
                    held_labels.extend(ls)
                    held_scores.extend(rs)
            for xx, yy, pp, uid in zip(x.cpu(), y.cpu(), out.probability.cpu(), uids, strict=True):
                summary = pdfa_image_contribution(
                    pp[0] > 0.5,
                    yy[0] > 0.5,
                    list(yy.shape[-2:]),
                    metric_version="component_matching",
                )
                rows.append(
                    dict(
                        uid=uid,
                        FP_area=summary["false_alarm_pixels"],
                        GT_count=summary["target_count"],
                        matched_GT=summary["matched_targets"],
                        empty_target=not bool((yy > 0.5).any()),
                        hash=view_hash(xx, yy, uid),
                    )
                )
    if len(rows) != cfg["train_images"] or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Incomplete TRAIN query refresh")
    return dict(
        version=BANK_FORMAT,
        role="TRAIN",
        epoch=epoch,
        rows=rows,
        risk_audit=dict(
            component_count=len(labels),
            FP_components=sum(labels),
            AUROC=auc(labels, scores),
            outside_initial_cache_components=len(held_labels),
            outside_initial_cache_AUROC=auc(held_labels, held_scores),
            scope="TRAIN_DIAGNOSTIC_NOT_INDEPENDENT_TEST",
        ),
        FP_positive_views=sum(r["FP_area"] > 0 for r in rows),
        empty_views=sum(r["empty_target"] for r in rows),
    )


def query(views, bank, epoch, batch, exclude, cfg, device):
    if bank["role"] != "TRAIN" or bank["version"] != BANK_FORMAT:
        raise ValueError("Foreign query bank")
    expected = (
        cfg["pure_through"]
        + ((epoch - 1 - cfg["pure_through"]) // cfg["query_refresh_every_epochs"])
        * cfg["query_refresh_every_epochs"]
    )
    if bank["epoch"] != expected:
        raise ValueError("Query bank is stale or from a future phase")
    if {r["uid"] for r in bank["rows"]} != set(views.ids) or len(bank["rows"]) != len(views.ids):
        raise ValueError("Query population changed")
    excluded = set(exclude)
    eligible = [r for r in bank["rows"] if r["uid"] not in excluded]
    if len(eligible) < cfg["feedback_batch_size"]:
        raise ValueError("Insufficient disjoint TRAIN query images")
    rng = np.random.default_rng(views.query_seed(epoch, batch))
    hard = [r for r in eligible if r["FP_area"] > 0]
    chosen = []
    if hard:
        p = np.asarray([r["FP_area"] for r in hard], float)
        p /= p.sum()
        chosen = [
            hard[int(i)]
            for i in rng.choice(
                len(hard), min(cfg["feedback_hard_slots"], len(hard)), replace=False, p=p
            )
        ]
    rest = [r for r in eligible if r["uid"] not in {x["uid"] for x in chosen}]
    chosen.extend(
        rest[int(i)]
        for i in rng.choice(len(rest), cfg["feedback_batch_size"] - len(chosen), replace=False)
    )
    x, y, ids = views.batch([r["uid"] for r in chosen], bank["epoch"], "query_bank", device)
    if any(
        view_hash(a, b, uid) != r["hash"] for a, b, uid, r in zip(x, y, ids, chosen, strict=True)
    ):
        raise ValueError("Query view changed within refresh window")
    return x, y, ids
