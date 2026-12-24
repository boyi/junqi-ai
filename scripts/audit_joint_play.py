"""Measure raw rank probabilities on the same masked prefixes as the 004 control."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import bucket, replay
from junqi.models.belief import possibilities
from junqi.models.informed import COUNTS
from junqi.models.policy import encode
from junqi.training.branches import decision
from junqi.training.games import Table
from junqi.training.storage import records
from scripts.joint_play import Joint, labels


def examples(path):
    for rec in records(path):
        b = rec["initial"]
        if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
            raise ValueError("expected test formations")
        replay(rec)
        t = Table(rec["game"], b, rec["first"], rec["players"], rec["events"], result=rec["result"])
        for ply, truth in enumerate(labels(t)):
            if ply % 9 == 0:
                yield decision(rec, ply), truth


@torch.no_grad()
def audit(path, games):
    torch.set_num_threads(1)
    model = Joint()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["actor"])
    dataset = list(examples(games))
    rows = []
    for offset in range(0, len(dataset), 128):
        views, targets = zip(*dataset[offset : offset + 128])
        predicted = model.ranks(encode(views, informed=True)).softmax(-1)
        for v, target, probs in zip(views, targets, predicted, strict=True):
            for cell, options in possibilities(v.history).items():
                if v.board[cell] != -13 or len(options) < 2:
                    continue
                y = target[cell]
                if y + 1 not in options:
                    raise ValueError("incompatible truth")
                base = torch.tensor([n if r in options else 0 for r, n in enumerate(COUNTS)][1:])
                base = base / base.sum()
                rows.append(
                    (
                        v.moved[cell],
                        base[y],
                        probs[cell, y],
                        base.argmax() == y,
                        probs[cell].argmax() == y,
                    )
                )
    moved, a, b, x, y = torch.tensor(rows, dtype=torch.float32).T
    report = {}
    for key, mask in (("all", moved >= 0), ("moved", moved > 0), ("stationary", moved == 0)):
        if mask.any():
            report[key] = dict(
                n=int(mask.sum()),
                base_acc=float(x[mask].mean()),
                joint_acc=float(y[mask].mean()),
                base_nll=float(-a[mask].log().mean()),
                joint_nll=float(-b[mask].log().mean()),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("games", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
