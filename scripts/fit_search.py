"""Fit matched heads to search and fast labels. Validate only on search returns."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch

from junqi.models.contest import Contest, mix
from junqi.models.formation import restore_into
from junqi.training.branches import finish
from junqi.training.storage import records, save
from scripts import search_targets
from scripts.search_labels import replay_line, verify_proposal


def check(row, split, model):
    """Verify from the observer and referee separately, before fitting."""
    v, board, moves, sims = verify_proposal(row, split, model)
    if row["mine"] is not (board[moves[0][1]] == -11):
        raise ValueError("incorrect mine label")
    for move, line, score in zip(moves, row["lines"], row["scores"], strict=True):
        replay_line(board, v, move, line)
        if line["score"] != score:
            raise ValueError("score does not match line")
    if finish(model, sims) != row["fast"]:
        raise ValueError("incorrect fast continuation")


def tensors(rows):
    def delta(key):
        return torch.tensor([r[key][1] - r[key][0] for r in rows], dtype=torch.float32)

    return (
        torch.tensor([r["x"] for r in rows], dtype=torch.float32),
        torch.tensor([r["p"] for r in rows], dtype=torch.float32),
        torch.tensor([r["mine"] for r in rows], dtype=torch.bool),
        delta("fast"),
        delta("scores"),
    )


@torch.no_grad()
def refit(base, x, mine, y):
    """Replace only the last linear layer. Fold standardization into its weights."""
    model = deepcopy(base).eval().requires_grad_(False)
    hidden = model.net[:2](x).double()
    for idx in (0, 1):
        h, t = hidden[mine == idx], y[mine == idx].double()
        if len(t) < 2:
            raise ValueError("need both kinds of target")
        mean = h.mean(0)
        scale = h.std(0, unbiased=False).clamp_min(1e-4)
        z = (h - mean) / scale
        penalty = 0.5 * len(z) * torch.eye(z.shape[1], dtype=z.dtype)
        w = torch.linalg.solve(z.T @ z + penalty, z.T @ (t - t.mean())) / scale
        head = model.net[2]
        head.weight[idx].copy_(w)
        head.bias[idx].copy_(t.mean() - mean @ w)
    return restore_into(Contest(), model.state_dict())


def describe(gains, mask):
    return {"count": int(mask.sum()), "gain": float(gains[mask].sum())}


def compare(search, fast, target):
    # The two policies see the same hidden army, so the statistic is paired.
    gap = ((search > 0).float() - (fast > 0).float()) * target
    rng = torch.Generator().manual_seed(56081)
    ids = torch.randint(len(gap), (10000, len(gap)), generator=rng)
    lo, hi = torch.quantile(gap[ids].mean(1), torch.tensor([0.025, 0.975]))
    return {
        "different": int(((search > 0) != (fast > 0)).sum()),
        "gain": float(gap.sum()),
        "mean": float(gap.mean()),
        "ci": [float(lo), float(hi)],
    }


def matched_counts(pred, target):
    """Diagnostic only. Rank by public scores before looking at the outcomes."""
    counts = {
        int((g > 0).sum()) for name, g in pred.items() if name in ("fast", "search")
    }
    order = {k: g.argsort(descending=True, stable=True) for k, g in pred.items()}
    return {
        str(n): {
            "random_expectation": float(target.double().mean() * n),
            "gain": {k: float(target[idx[:n]].sum()) for k, idx in order.items()},
        }
        for n in sorted(counts)
    }


@torch.no_grad()
def evaluate(models, valid):
    x, p, mine, fast, target = valid
    pred = {k: mix(m(x), p) for k, m in models.items()}
    report = {}
    for group, mask in (
        ("all", torch.ones_like(mine)),
        ("mine", mine),
        ("other", ~mine),
    ):
        y, f = target[mask], fast[mask]
        both = (y != 0) & (f != 0)
        result = {
            "n": len(y),
            "fast_always": float(f.sum()),
            "always": float(y.sum()),
            "both": int(both.sum()),
            "opposite": int((y * f < 0).sum()),
        }
        for key, gains in pred.items():
            v = gains[mask]
            result[key] = {
                "mse": float((v - y).square().mean()),
                "chosen": describe(y, v > 0),
                "strict": describe(y, v > 0.05),
                "unchanged": describe(y, v <= 0),
            }
        report[group] = result
    report["difference"] = compare(pred["search"], pred["fast"], target)
    report["matched_counts"] = matched_counts(pred, target)
    return report


def verify(row, split):
    check(row, split, search_targets.actor)


def load_split(path, split, pool):
    rows = list(records(path))
    if not rows or len({r["game"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate game set")
    for _ in pool.map(verify, rows, [split] * len(rows)):
        pass
    return tensors(rows)


def run(data, control, encoder, out, workers=4):
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        workers, initializer=search_targets.initialize, initargs=(control,)
    ) as pool:
        train = load_split(data / "train.jsonl", "train", pool)
        valid = load_split(data / "valid.jsonl", "valid", pool)
    x, _, mine, fast, search = train
    base = restore_into(
        Contest(), torch.load(encoder, map_location="cpu", weights_only=True)
    )
    models = {
        "original": base,
        "fast": refit(base, x, mine, fast),
        "search": refit(base, x, mine, search),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name in ("fast", "search"):
        save(out / f"{name}.pt", models[name].state_dict())
    print(
        json.dumps(
            {"training": len(x), "mines": int(mine.sum()), **evaluate(models, valid)},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "control", "encoder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
