"""Full-course fixed TRAIN-only false-alarm view bank and stateless mixed query sampling."""

import hashlib
import json
import re

import numpy as np
import torch

from model.common.reference.metrics import pdfa_image_contribution
from .data import seed_for
from .runtime import isolated_model
from . import state

VERSION = "two_hard_two_uniform"
METHOD_VERSION = "fixed_irstd_feedback"
BANK_BRANCH = "fixed_feedback"
BANK_STREAM = "fixed_train_view"
BANK_EPOCH = 320


def training_indices(dataset):
    if any(row["role"] != "TRAIN" for row in dataset.rows):
        raise ValueError("Query bank accepts only TRAIN records")
    indices = [i for i, row in enumerate(dataset.rows) if row["source"] == "IRSTD"]
    if len(indices) != 800 or len({dataset.rows[i]["uid"] for i in indices}) != 800:
        raise ValueError("Query bank requires exactly the authorized 800 unique IRSTD TRAIN IDs")
    return indices


def view_hash(image, target, uid):
    if (
        image.dtype != torch.float32
        or target.dtype != torch.float32
        or image.shape != target.shape
        or image.ndim != 3
        or image.shape[0] != 1
    ):
        raise ValueError("Original FP32 1HW training view required")
    if (
        not torch.isfinite(image).all()
        or not torch.isfinite(target).all()
        or bool(((target < 0) | (target > 1)).any())
    ):
        raise ValueError("Finite image and native soft mask in [0,1] required")
    h = hashlib.sha256(
        json.dumps(dict(uid=uid, shape=list(image.shape), dtype="float32"), sort_keys=True).encode()
    )
    for tensor in [image, target]:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def training_fp_counts(probability, target):
    if probability.shape != target.shape or probability.ndim != 3 or probability.shape[0] != 1:
        raise ValueError("Matching 1HW TRAIN probability and soft mask required")
    if not torch.isfinite(probability).all() or bool(((probability < 0) | (probability > 1)).any()):
        raise ValueError("Finite TRAIN probability required")
    if not torch.isfinite(target).all() or bool(((target < 0) | (target > 1)).any()):
        raise ValueError("Finite native soft TRAIN mask required")
    counts = pdfa_image_contribution(
        (probability[0].detach().cpu() > 0.5).float(),
        (target[0].detach().cpu() > 0.5).float(),
        list(probability.shape[-2:]),
        metric_version="component_matching",
    )
    return dict(
        FP_area=int(counts["false_alarm_pixels"]),
        matched_GT=int(counts["matched_targets"]),
        GT_count=int(counts["target_count"]),
        pixels=int(counts["total_pixels"]),
    )


def validate_bank(bank, dataset):
    indices = training_indices(dataset)
    if (
        bank.get("version") != VERSION
        or bank.get("seed") != dataset.config["seed"]
        or len(bank.get("rows", [])) != 800
    ):
        raise ValueError("Foreign query bank identity")
    for i, row in zip(indices, bank["rows"], strict=True):
        source = dataset.rows[i]
        if (
            row["uid"] != source["uid"]
            or row["source"] != "IRSTD"
            or row["role"] != "TRAIN"
            or row["key"] != [BANK_BRANCH, BANK_EPOCH, BANK_STREAM, i]
        ):
            raise ValueError("Query bank source/order/key mismatch")
        if not re.fullmatch("[0-9a-f]{64}", row["view_sha256"]):
            raise ValueError("Invalid bound training-view hash")
        for name in ["FP_area", "matched_GT", "GT_count", "pixels"]:
            if type(row[name]) is not int or row[name] < 0:
                raise ValueError("Invalid TRAIN mining count")
        if (
            row["pixels"] <= 0
            or row["FP_area"] > row["pixels"]
            or row["matched_GT"] > row["GT_count"]
        ):
            raise ValueError("Impossible TRAIN mining counts")
    hard = sum(row["FP_area"] > 0 for row in bank["rows"])
    if bank.get("hard_views") != hard or bank.get("total_FP_area") != sum(
        row["FP_area"] for row in bank["rows"]
    ):
        raise ValueError("TRAIN bank summary differs from rows")
    return bank


def mine_bank(method, optimizer, dataset):
    indices = training_indices(dataset)
    before = state.digest(
        (method.model.state_dict(), optimizer.state_dict(), method.state(), state.rng_state())
    )
    modes = {n: m.training for n, m in method.model.named_modules()}
    device = next(method.model.parameters()).device
    rows = []
    for offset in range(0, 800, 16):
        chosen = indices[offset : offset + 16]
        keys = [(BANK_BRANCH, BANK_EPOCH, BANK_STREAM, i) for i in chosen]
        batch = [dataset[key] for key in keys]
        for i, (x, y, meta) in zip(chosen, batch, strict=True):
            if meta["uid"] != dataset.rows[i]["uid"] or meta["source"] != "IRSTD":
                raise ValueError("TRAIN mining dataset identity changed")
            view_hash(x, y, meta["uid"])
        x = torch.stack([row[0] for row in batch]).to(device)
        with isolated_model(method.model, training=False), torch.no_grad():
            method.add("query_mining_forwards")
            method.add("query_mining_images", len(batch))
            output = method.model(x)[-1].detach().cpu()
        if output.shape != torch.stack([row[1] for row in batch]).shape:
            raise ValueError("TRAIN mining output shape differs")
        for key, (image, target, meta), probability in zip(keys, batch, output, strict=True):
            rows.append(
                dict(
                    uid=meta["uid"],
                    source="IRSTD",
                    role="TRAIN",
                    key=list(key),
                    view_sha256=view_hash(image, target, meta["uid"]),
                    **training_fp_counts(probability, target),
                )
            )
        method.tap.clear()
    after = state.digest(
        (method.model.state_dict(), optimizer.state_dict(), method.state(), state.rng_state())
    )
    if before != after or modes != {n: m.training for n, m in method.model.named_modules()}:
        raise ValueError("TRAIN mining modified learning state, BN, modes or RNG")
    bank = dict(
        version=VERSION,
        seed=dataset.config["seed"],
        rows=rows,
        hard_views=sum(row["FP_area"] > 0 for row in rows),
        total_FP_area=sum(row["FP_area"] for row in rows),
        learning_state_and_RNG_unchanged=True,
        learning_state_digest=before,
        source_mode="fixed_training_views",
        optimizer_updates=0,
        autograd_calls=0,
        test_images=0,
        mining_forwards=50,
        mining_images=800,
        predictions_retained=False,
        adaptation="FIXED_BANK_NO_REMINE_OR_TEST_FEEDBACK",
    )
    return validate_bank(bank, dataset)


def sample_rows(bank, *, seed, branch, epoch, update, exclude, stream=VERSION):
    valid_stage = (
        branch == "COMMON" and 321 <= epoch <= 500 or branch == "TARGET" and 501 <= epoch <= 1000
    )
    limit = 82 if branch == "COMMON" else 50
    if (
        bank["version"] != VERSION
        or seed != bank["seed"]
        or not valid_stage
        or update not in range(1, limit + 1, 4)
    ):
        raise ValueError("Foreign query sampling identity/window")
    excluded = set(exclude)
    eligible = [row for row in bank["rows"] if row["uid"] not in excluded]
    if len(eligible) < 4:
        raise ValueError("Fewer than four disjoint TRAIN query views")
    hard = [row for row in eligible if row["FP_area"] > 0]
    rng = np.random.default_rng(seed_for(seed, stream, branch, epoch, "query", update))
    count = min(2, len(hard))
    selected = []
    if count:
        area = np.array([row["FP_area"] for row in hard], dtype=np.float64)
        selected = [
            hard[int(i)] for i in rng.choice(len(hard), count, replace=False, p=area / area.sum())
        ]
    chosen = {row["uid"] for row in selected}
    remaining = [row for row in eligible if row["uid"] not in chosen]
    selected += [remaining[int(i)] for i in rng.choice(len(remaining), 4 - count, replace=False)]
    uids = [row["uid"] for row in selected]
    if len(set(uids)) != 4 or excluded.intersection(uids):
        raise ValueError("Fit/query or within-query UID collision")
    info = dict(
        version=VERSION,
        branch=branch,
        epoch=epoch,
        batch=update,
        uids=uids,
        roles=["AREA_WEIGHTED_HARD"] * count + ["UNIFORM_REMAINDER"] * (4 - count),
        planned_hard_slots=2,
        actual_hard_slots=count,
        hard_slot_shortfall=2 - count,
        eligible_hard_views=len(hard),
        bank_FP_area=[row["FP_area"] for row in selected],
        actual_FP_positive_views=sum(row["FP_area"] > 0 for row in selected),
        uniform_FP_positive_views=sum(row["FP_area"] > 0 for row in selected[count:]),
        input_view_hashes=[row["view_sha256"] for row in selected],
        global_RNG_used=False,
        test_used=False,
    )
    return selected, info


def query_batch(dataset, bank, *, branch, epoch, update, exclude, device):
    selected, info = sample_rows(
        bank,
        seed=dataset.config["seed"],
        branch=branch,
        epoch=epoch,
        update=update,
        exclude=exclude,
        stream=dataset.streams["query"],
    )
    rows = [dataset[tuple(row["key"])] for row in selected]
    for source, (image, target, meta) in zip(selected, rows, strict=True):
        if (
            meta["uid"] != source["uid"]
            or meta["source"] != "IRSTD"
            or view_hash(image, target, meta["uid"]) != source["view_sha256"]
        ):
            raise ValueError("Fixed TRAIN query view or source differs from its immutable bank")
    return (
        torch.stack([row[0] for row in rows]).to(device),
        torch.stack([row[1] for row in rows]).to(device),
        info,
    )
