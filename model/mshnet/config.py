"""MSHNet training schedule and update counts derived from the official train split."""

import math


def budgets(cfg):
    active = cfg["epochs"] - cfg["pure_through"]
    batches = cfg["train_batches_per_epoch"]
    queries = active * math.ceil(batches / cfg["feedback_every_batches"])
    banks = len(range(cfg["pure_through"], cfg["epochs"], cfg["query_refresh_every_epochs"]))
    return dict(
        main_updates=cfg["epochs"] * batches,
        main_forwards=cfg["epochs"] * batches,
        online_head_updates=active * batches,
        cached_head_updates=2 * cfg["head_fit_steps"],
        gate_updates=queries,
        query_forwards=queries,
        virtual_query_forwards=queries,
        autograd_calls=6 * active * batches + 2 * queries,
        preparation_forwards=math.ceil(
            (cfg["head_initial_images"] + cfg["head_second_images"]) / cfg["preparation_batch_size"]
        ),
        mining_forwards=banks * math.ceil(cfg["train_images"] / cfg["preparation_batch_size"]),
    )


def ramp(epoch, cfg):
    return min(1.0, max(0.0, (epoch - cfg["pure_through"]) / cfg["ramp_epochs"]))


def head_lr(epoch, cfg):
    t = min(
        1.0,
        max(
            0.0,
            (epoch - cfg["auxiliary_start_epoch"]) / (cfg["epochs"] - cfg["auxiliary_start_epoch"]),
        ),
    )
    return cfg["head_lr_final"] + 0.5 * (cfg["head_lr_initial"] - cfg["head_lr_final"]) * (
        1 + math.cos(math.pi * t)
    )


def refresh_after(epoch, cfg):
    return (
        cfg["pure_through"] <= epoch < cfg["epochs"]
        and (epoch - cfg["pure_through"]) % cfg["query_refresh_every_epochs"] == 0
    )
