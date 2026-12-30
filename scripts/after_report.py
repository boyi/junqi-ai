"""Compare frozen single-decision deviations. No repeated decisions or 092 override."""

import argparse
from pathlib import Path

import torch

from junqi.search.after_score import pick, restore, values
from junqi.training.storage import records
from scripts.fit_after import pairs


def metrics(scores, target):
    """Signs and MSE refer to score differences, not the outcome of one move."""
    if scores.shape != (3, len(target), 2) or target.shape != (len(target), 2):
        raise ValueError("expected three paired predictions per decision")
    # Use the exact deployment rule for a single proposed change.
    selected = torch.tensor(
        [pick(0, [1], row) for row in scores.transpose(0, 1)], dtype=torch.bool
    )
    diff = target[:, 1] - target[:, 0]
    delta = scores.mean(0).diff(dim=1).squeeze(1)
    return {
        "delta_mse": float((delta - diff).square().mean()),
        "correct_sign_on_changes": int((diff * delta > 0).sum()),
        "selected": int(selected.sum()),
        "better": int((diff[selected] > 0).sum()),
        "worse": int((diff[selected] < 0).sum()),
        "net_points": float(diff[selected].sum()),
    }


@torch.no_grad()
def run(features, labels, models):
    torch.set_num_threads(1)
    x, y = pairs(features, labels, [])
    diff = y[:, 1] - y[:, 0]
    print(
        "forks",
        len(x),
        "layouts",
        len({r["n"] for r in records(labels)}),
        "changed results",
        int((diff != 0).sum()),
        "zero delta mse",
        float(diff.square().mean()),
        "take every candidate net points",
        float(diff.sum()),
    )
    for path in models:
        scores = torch.stack([values(net, x) for net in restore(path)])
        print(path, metrics(scores, y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    run(**vars(p.parse_args()))
