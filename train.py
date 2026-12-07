"""Train ICSR on one backbone or resume a full checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch

from dataset import COUNTS, SOURCES, split
from model.common import state
from utils import MODELS, UPSTREAM, config_for, model_name, read_json, save_atomic


def sampling_keys(cfg, provided=None):
    result = cfg["sampling"] if provided is None else provided
    if set(result) != set(cfg["sampling"]) or not all(
        isinstance(x, str) and x for x in result.values()
    ):
        raise ValueError("Unexpected random-stream configuration for this backbone.")
    return dict(result)


def load_state(path, name):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "icsr.training.1" or data.get("backbone") != name:
        raise ValueError("Supply a full training checkpoint for the selected backbone.")
    return data


def build_trainer(name, cfg, root, device, sampling):
    if name == "SCTransNet":
        from model.sctransnet.training import Trainer

        torch.backends.cudnn.allow_tf32 = True
    elif name == "MSHNet":
        from model.mshnet.training import Trainer
    else:
        from model.training import Trainer
    return Trainer(cfg, root, device, sampling)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=model_name, choices=MODELS, default="SCTransNet")
    cli.add_argument("--data-root", type=Path, default=Path("datasets"))
    cli.add_argument("--output", type=Path, help="New output directory (default: runs/<backbone>)")
    cli.add_argument("--resume", type=Path, help="Continue from a full training state")
    cli.add_argument(
        "--epochs",
        type=int,
        help="Last absolute epoch to commit; retains the configured LR schedule",
    )
    cli.add_argument("--workers", type=int, help="Number of image loading processes")
    cli.add_argument(
        "--sampling-profile",
        type=Path,
        help="Optional deterministic sampling keys for a fresh trajectory",
    )
    cli.add_argument(
        "--check",
        action="store_true",
        help="Check configuration and split lists on CPU, without training",
    )
    args = cli.parse_args()
    cfg = config_for(args.model)
    if args.resume and args.sampling_profile:
        cli.error("A resumed trajectory takes its sampling keys from the checkpoint.")
    workers = cfg["workers"] if args.workers is None else args.workers
    if workers < 0:
        cli.error("--workers must be nonnegative.")
    saved = load_state(args.resume, args.model) if args.resume else None
    streams = sampling_keys(
        cfg,
        (
            saved["sampling"]
            if saved is not None
            else (read_json(args.sampling_profile) if args.sampling_profile else None)
        ),
    )
    epoch = saved["epoch"] if saved is not None else 0
    if not 0 <= epoch <= cfg["epochs"]:
        cli.error("Checkpoint is outside the configured training horizon.")
    split_counts = {s: {p: len(split(s, p)) for p in ("train", "test")} for s in SOURCES}
    if split_counts != COUNTS:
        raise ValueError("The dataset lists do not match the training protocol.")
    if args.check and saved is None:
        details = {}
        if args.model == "SCTransNet":
            details["upstream_model_ready"] = UPSTREAM.is_file()
        elif args.model == "MSHNet":
            from model.mshnet.data import TrainViews
            from model.mshnet.upstream import ready

            views = TrainViews(args.data_root, cfg, streams)
            batches = len(views) // cfg["train_batch_size"]
            details.update(
                training_images=len(views),
                batches_per_epoch=batches,
                main_updates=batches * cfg["epochs"],
                upstream_model_ready=ready(),
            )
        print(
            json.dumps(
                {
                    "backbone": args.model,
                    "split_counts": split_counts,
                    "epochs": cfg["epochs"],
                    "training_from_scratch": True,
                    **details,
                },
                indent=2,
            )
        )
        return
    end = cfg["epochs"] if args.epochs is None else args.epochs
    if not args.check and not epoch < end <= cfg["epochs"]:
        cli.error(
            "--epochs must be later than the loaded epoch and no later than the configured horizon."
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = "cpu" if args.check else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("Training requires CUDA. Use --check to inspect a configuration on CPU.")
    state.runtime()
    state.seed(cfg["seed"])
    trainer = build_trainer(args.model, cfg, args.data_root, device, streams)
    try:
        if saved is not None:
            if saved["config_hash"] != state.digest(cfg):
                raise ValueError("The checkpoint and training configuration differ.")
            trainer.restore(saved)
            rng = dict(saved["rng"])
            if device == "cpu":
                rng["cuda"] = []
            state.restore_rng(rng)
            del saved
        if args.check:
            print(f"Verified {args.model} training state at epoch {epoch}.")
            return
        out = args.output or Path("runs") / MODELS[args.model]
        out.mkdir(parents=True, exist_ok=False)
        for current in range(epoch + 1, end + 1):
            loss = trainer.fit(current, workers)
            data = trainer.snapshot()
            # Keep each eligible inference model and a rolling complete state separately.
            if current >= cfg.get("save_weights_from_epoch", cfg["epochs"] // 2):
                save_atomic(
                    out / "weights" / f"epoch_{current:04d}.pt", data["model"], exclusive=True
                )
            data.update(
                format="icsr.training.1",
                backbone=args.model,
                epoch=current,
                sampling=streams,
                config_hash=state.digest(cfg),
                rng=state.rng_state(),
            )
            save_atomic(out / "latest.pt", data)
            print(f"{args.model} epoch {current}/{end}  loss {loss:.6f}", flush=True)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
