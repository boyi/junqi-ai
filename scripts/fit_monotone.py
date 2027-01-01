"""Train on 045 A+B only. Report the unchanged two-batch rule on C's search labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.search import monotone
from junqi.training.storage import records
from scripts import fit_advantage as original


def train(folder):
    train = [folder / f"both-{key}.jsonl" for key in "ab"]
    x, y, ids, _ = original.arrays(train)
    versions = {k: monotone.solve(x, y, k) for k in monotone.MODES}
    reference = Path(__file__).resolve().parents[1] / "junqi/web/advantage045.json"
    old = json.loads(reference.read_text())
    if (
        old["margin"] != 0
        or len(ids) != old["train"]
        or not np.allclose(versions["ridge"], old["weights"], rtol=0, atol=1e-10)
    ):
        raise ValueError("failed to reproduce frozen comparator")
    versions["ridge"] = old["weights"]
    for k, w in versions.items():
        monotone.validate(w, k)
        print(k, np.round(w, 6).tolist(), flush=True)
    return versions, ids


def diagnostics(folder, full, versions, ids):
    source = folder / "both-c.jsonl"
    a, b, valid, second = original.arrays([source], True)
    if ids & valid:
        raise ValueError("overlapping splits")
    cut = len(b) // 2
    labels = []
    for r, s in zip(list(records(source))[cut:], records(full), strict=True):
        if any(r[k] != s[k] for k in ("board", "game", "actions", "ply")):
            raise ValueError("misaligned labels")
        u, v = s["full"]
        if u not in (0, 0.5, 1) or v not in (0, 0.5, 1):
            raise ValueError("invalid rewards")
        labels.append(v - u)
    x, z, y = a[cut:], second[cut:], np.asarray(labels)
    for k, w in versions.items():
        print(k, "guided", original.report(x, b[cut:], z, w, 0.0))
        print(
            k,
            "searched",
            original.report(x, y, z, w, 0.0),
            "mse",
            np.mean((x @ w - y) ** 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "full", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    versions, ids = train(args.folder)
    diagnostics(args.folder, args.full, versions, ids)
    with args.output.open("x") as out:
        json.dump(versions, out, allow_nan=False)
