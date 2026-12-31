"""Compare saved denoiser outputs, which include trajectory drift after step 1."""

import argparse
import json
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cpu", type=Path)
parser.add_argument("hybrid", type=Path)
args = parser.parse_args()
folders = [p / "steps" for p in (args.cpu, args.hybrid)]
settings = [json.loads((p / "run.json").read_text()) for p in folders]
for config in settings:
    config.pop("mode")
if settings[0] != settings[1]:
    parser.error("Expected matching seed, prompt and weights")
for step in range(1, 9):
    files = [p / f"step-{step}.pt" for p in folders]
    if not all(p.exists() for p in files):
        break
    a, b = (torch.load(p, weights_only=True, map_location="cpu").float() for p in files)
    if a.shape != b.shape or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Bad checkpoint")
    print("step", step, "relative L2", float((a - b).norm() / a.norm()))
