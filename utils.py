"""Shared paths and experiment-independent file formats."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {"SCTransNet": "sctransnet", "DNANet": "dnanet", "MSHNet": "mshnet", "L2SK-UNet": "l2sk"}
UPSTREAM = ROOT / "model/sctransnet/_upstream/SCTransNet.py"
SC_COMMIT = "e0276283794e9a54db334c2105f6e70107312202"
SC_SOURCE_HASH = "5fb7ce711f190ead2bfcc910d2971266b2561e643c9f8a524d2032ffd48c0aeb"


def model_name(name):
    normalized = name.lower().replace("-", "").replace("_", "")
    for display, short in MODELS.items():
        if normalized in {short, display.lower().replace("-", "")}:
            return display
    raise argparse.ArgumentTypeError("Choose one of " + ", ".join(MODELS) + ".")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def config_for(name):
    return read_json(ROOT / "configs" / (MODELS[name] + ".json"))


def check_sctransnet(path=UPSTREAM):
    if not path.is_file():
        raise FileNotFoundError(
            "SCTransNet model source is required. Run python scripts/prepare_sctransnet.py."
        )
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != SC_SOURCE_HASH:
        raise ValueError("SCTransNet.py differs from the pinned upstream revision.")


def save_atomic(path, value, *, exclusive=False):
    import os
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + ".writing")
    if temp.exists():
        raise FileExistsError("Uncommitted prefix must be reviewed: " + str(temp))
    with temp.open("xb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    if exclusive and path.exists():
        raise FileExistsError(path)
    os.replace(temp, path)
