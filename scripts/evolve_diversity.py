"""Compare parent ancestry and actual action agreement on common private views."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from junqi.envs.game import bucket, replay
from junqi.models.policy import encode
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.evolve import ARMS, SIZE, load, unpack


def ancestry(rows, parents):
    # Follow the primary network, excluding placement and scalar prior transfers.
    for row in rows:
        key = row["parent"]
        root, age = parents.get(key, (key, 0))
        parents[row["path"]] = (root, age + 1)
    current = [parents[r["path"]] for r in rows]
    counts = Counter(root for root, _ in current)
    return dict(
        origins=len(counts), largest=max(counts.values()), mean_updates=mean(n for _, n in current)
    )


def common_views(path):
    views = []
    for i, r in enumerate(records(path)):
        if i >= 512:
            break
        b = r["initial"]
        if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
            raise ValueError("test games only")
        replay(r)
        ply = len(r["events"]) // 2
        views.append(decision(r, ply))
    if not views:
        raise ValueError("no games")
    data = encode(views, informed=True)
    return data.select(data.mask.sum(1) > 1)


def disagreement(choices):
    n = len(choices)
    if n < 2 or not choices.shape[1]:
        raise ValueError("need multiple actors and observations")
    unequal = (choices[:, None, :] != choices[None, :, :]).sum().item()
    return unequal / (n * (n - 1) * choices.shape[1])


@torch.no_grad()
def prior_swap(models, views):
    # Read-only intervention on the same observations, with paired lineage IDs.
    swaps = {"rl": [], "evo": []}
    for control, variant in zip(models["rl"], models["evo"], strict=True):
        a, b = control.prior.clone(), variant.prior.clone()
        try:
            control.prior.copy_(b)
            variant.prior.copy_(a)
            swaps["rl"].append(control(views).argmax(1))
            swaps["evo"].append(variant(views).argmax(1))
        finally:
            control.prior.copy_(a)
            variant.prior.copy_(b)
    return {k: disagreement(torch.stack(v)) for k, v in swaps.items()}


@torch.no_grad()
def run(root, games, stop, swap_prior=False):
    torch.set_num_threads(1)
    views = common_views(games)
    parents = {}
    for g in range(1, stop + 1):
        rows = json.loads((root / f"g{g:02}.json").read_text())["rows"]
        report = dict(generation=g, views=len(views.mask))
        models = {}
        for arm in ARMS:
            group = [r for r in rows if r["arm"] == arm]
            if len(group) != SIZE:
                raise ValueError("missing cohort")
            stats = ancestry(group, parents)
            choices = []
            models[arm] = []
            for r in group:
                actor, _, _ = unpack(load(root / r["path"])["state"])
                models[arm].append(actor)
                choices.append(actor(views).argmax(1))
            report[arm] = dict(stats, disagree=disagreement(torch.stack(choices)))
        if swap_prior:
            if not json.loads((root / "config.json").read_text()).get("strategy"):
                raise ValueError("prior swaps require paired strategy lineages")
            report["cross"] = prior_swap(models, views)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("games", type=Path)
    parser.add_argument("--stop", type=int, default=10)
    parser.add_argument("--swap-prior", action="store_true")
    run(**vars(parser.parse_args()))
