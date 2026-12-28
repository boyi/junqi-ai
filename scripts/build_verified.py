"""Attach final public tactical checks to exactly the 016 search baseline."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from junqi.training.storage import save


def build(
    source,
    output,
    *,
    rescue=False,
    committed=False,
    material=None,
    strength=3.0,
    closing=None,
):
    data = source.read_bytes()
    if (
        sha256(data).hexdigest()
        != "82e9ac2611cff38a4aaae042169e75e8e556494bb929f845ea383bbe0255653f"
    ):
        raise ValueError("expected original TACTIC-016 weights")
    payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if material is not None:
        from junqi.search.exchange import values

        if not 0 < strength <= 8:
            raise ValueError("expected a positive exchange strength up to 8")
        fitted = json.loads(material.read_text())["material"]
        payload["exchange037"] = values(fitted)[1:]
        payload["strength037"] = strength
    if closing is not None:
        if (
            closing not in ("proof", "attempt", "compare")
            or not committed
            or material is None
        ):
            raise ValueError("closing requires --committed and --material")
        payload["closing038"] = closing
    if committed:
        payload["commit036"] = True
    if rescue or committed:
        payload["rescue036"] = True
    save(output, dict(payload, verify035=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--rescue", action="store_true", help="include 036 continuous defence"
    )
    parser.add_argument(
        "--committed",
        action="store_true",
        help="verify the underlying policy would choose the threatened move",
    )
    parser.add_argument("--material", type=Path, help="037 fitted material scores")
    parser.add_argument("--strength", type=float, default=3.0)
    parser.add_argument("--closing", choices=("proof", "attempt", "compare"))
    build(**vars(parser.parse_args()))
