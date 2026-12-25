"""Check matched training inputs, live rank predictions and forward placement rates."""

import json
from pathlib import Path
import sys

import torch
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import records
from scripts.formation_belief import Belief, dataset, pattern
from scripts.world_audit import check


def rates(patterns):
    return dict(
        engineer=sum(k & 3 == 3 for k in patterns) / len(patterns),
        bombs=sum((k >> 2).bit_count() == 2 for k in patterns) / len(patterns),
    )


@torch.no_grad()
def report(games, old, root):
    torch.set_num_threads(1)
    rows, x, y, _, folds = dataset(games, old)
    model = Belief()
    model.load_state_dict(torch.load(root / "belief.pt", weights_only=True, map_location="cpu"))
    valid = folds == 3
    prior = x[valid].clone()
    prior[:, :, 16:] = 0
    result = {}
    original = []
    previous = []
    current = []
    masks = []
    targets = []
    fallback = 0
    for (a, v), b, hold in zip(rows, records(root / "rows.jsonl"), valid.tolist(), strict=True):
        if (
            any(a[k] != b[k] for k in ("game", "ply", "x", "kind", "actions"))
            or a["scores"][0] != b["scores"][0]
        ):
            raise ValueError("unmatched source")
        check(v, b["boards"], a["boards"][0])
        fallback += b["fallback"]
        if not hold:
            continue
        real = a["boards"][0]
        original.append(pattern(real))
        previous.extend(pattern(z) for z in a["boards"][1:])
        current.extend(pattern(z) for z in b["boards"][1:])
        e = Evidence(v.history)
        masks.append([t in e.location and len(e.options[t]) > 1 for t in ORIGINS])
        targets.append([[-s[t] - 1 for t in ORIGINS] for s in (a["boards"][1:] + b["boards"][1:])])
    mask = torch.tensor(masks)
    draws = torch.tensor(targets)
    truth = y[valid]
    hits = (draws == truth[:, None, :]).float()
    for name, vals in (("032", hits[:, :2]), ("033", hits[:, 2:])):
        result[name] = float(vals.mean(1)[mask].mean())
    for name, features in (("without_history", prior), ("with_history", x[valid])):
        rank, _ = model(features)
        result[name] = float((rank.argmax(2) == truth)[mask].float().mean())
    return dict(
        verified=len(rows),
        valid=len(original),
        ambiguous=int(mask.sum()),
        fallback=fallback,
        real=rates(original),
        old=rates(previous),
        new=rates(current),
        accuracy=result,
    )


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2))
