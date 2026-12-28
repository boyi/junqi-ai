"""Export just the learned reply tensors as readable, round-trippable JSON."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch


def export(source, output):
    weights = torch.load(source, map_location="cpu", weights_only=True)["weights"]
    if not weights or any(v.dtype != torch.float32 for v in weights.values()):
        raise ValueError("expected float32 weights")
    data = {k: v.tolist() for k, v in weights.items()}
    text = json.dumps({"weights": data}, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")
    return sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(export(args.source, args.output))
