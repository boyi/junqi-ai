"""Attach final public tactical checks to exactly the 016 search baseline."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from junqi.training.storage import save


def build(source, output):
    data = source.read_bytes()
    if (
        sha256(data).hexdigest()
        != "82e9ac2611cff38a4aaae042169e75e8e556494bb929f845ea383bbe0255653f"
    ):
        raise ValueError("expected original TACTIC-016 weights")
    payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    save(output, dict(payload, verify035=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    build(**vars(parser.parse_args()))
