"""Evaluate ICSR on an official split, or write a mask for a single infrared image."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from dataset import grayscale, read_bytes, split
from metrics import NativeMetrics
from model.common import state
from model.registry import deployment_model
from utils import MODELS, config_for, model_name


@torch.inference_mode()
def probability(model, name, data, source, config):
    if name == "SCTransNet":
        with Image.open(io.BytesIO(data)) as raw:
            pixels = np.array(raw.convert("I"), dtype=np.float32)
        stats = config["normalization"][source]
        x = torch.from_numpy((pixels / 255.0 - stats["mean"]) / stats["std"])[None]
        stride = 32
    elif name in ("DNANet", "MSHNet"):
        with Image.open(io.BytesIO(data)) as raw:
            x = TF.normalize(
                TF.to_tensor(raw.convert("RGB")), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            )
        stride = 16
    else:
        x = torch.from_numpy(grayscale(data).astype(np.float32) / np.float32(255))[None]
        stride = 8
    h, w = x.shape[-2:]
    x = torch.nn.functional.pad(x, (0, -w % stride, 0, -h % stride))[None]
    x = x.to(next(model.parameters()).device)
    if name == "MSHNet":
        _, logits = model.native(x, True)
        probability_map = logits[..., :h, :w].sigmoid()
        if not torch.isfinite(probability_map).all():
            raise FloatingPointError("Nonfinite native MSHNet probability.")
        return probability_map[0, 0].cpu().numpy()
    result = model(x)
    p = result[-1] if name == "SCTransNet" else result.probability
    return p[0, 0, :h, :w].cpu().numpy()


def target_for(name, data, source):
    if name == "L2SK-UNet":
        return grayscale(data)
    with Image.open(io.BytesIO(data)) as raw:
        if name == "SCTransNet" and source == "SIRSTV2":
            result = np.array(raw)
            return result[:, :, 0] if result.ndim == 3 else result
        return np.array(raw.convert("L"), dtype=np.uint8)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=model_name, choices=MODELS, required=True)
    cli.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="User-supplied deployment state dict or full checkpoint",
    )
    cli.add_argument("--dataset", choices=["IRSTD", "SIRSTV2"], required=True)
    cli.add_argument("--data-root", type=Path, default=Path("datasets"))
    cli.add_argument(
        "--image", type=Path, help="Predict one image instead of evaluating the test split"
    )
    cli.add_argument("--output", type=Path, help="Output mask PNG for --image")
    cli.add_argument(
        "--probability", type=Path, help="Optional output .npy probability map for --image"
    )
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    if args.image:
        if (
            not args.output
            or args.output.suffix.lower() != ".png"
            or args.image.resolve() == args.output.resolve()
            or (
                args.probability
                and (
                    args.probability.suffix.lower() != ".npy"
                    or args.probability.resolve() == args.image.resolve()
                )
            )
        ):
            cli.error(
                "Choose a separate --output PNG and an optional .npy for one-image prediction."
            )
    elif args.output or args.probability:
        cli.error("Use --image with --output or --probability.")
    if not args.weights.is_file():
        cli.error(f"Weight file not found: {args.weights}")
    state.runtime()
    cfg = config_for(args.model)
    model = deployment_model(args.model, args.weights, args.device)
    if args.image:
        values = probability(model, args.model, args.image.read_bytes(), args.dataset, cfg)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((values > 0.5).astype(np.uint8) * 255).save(args.output)
        if args.probability:
            args.probability.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.probability, values)
        return

    # The MSHNet reference evaluator divides aggregate false-alarm area by native pixels in double precision.
    metrics = NativeMetrics(float64_fa=(args.model == "MSHNet"))
    for row in split(args.dataset, "test"):
        values = probability(
            model, args.model, read_bytes(args.data_root, row, "image"), args.dataset, cfg
        )
        target = target_for(args.model, read_bytes(args.data_root, row, "mask"), args.dataset)
        metrics.update(values, target, row["uid"])
    result = metrics.compute()
    print(
        json.dumps(
            {
                "backbone": args.model,
                "dataset": args.dataset,
                "images": len(metrics.rows),
                "metrics": result["metrics"],
                "target": result["target"],
                "counts": result["counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
