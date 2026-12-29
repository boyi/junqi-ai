"""Hold fixed the 065S search and compare only the final value estimates."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.bounds_data import check_parent
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

MODES = ("plain", "limit", "mixture")
DUELS = {name: (name, "base") for name in ("spatial", *MODES)}


def build(spatial, out, mode, weights=None):
    payload = load(spatial)
    if "bounds066" in payload:
        raise ValueError("expected the original 065S")
    params = {"mode": mode}
    if weights is not None:
        params["state"] = load(weights)
    payload["bounds066"] = params
    Search(payload)
    with out.open("xb") as stream:
        torch.save(payload, stream)


def setup(base, spatial, plain, limit, mixture, reference):
    global players, saved
    torch.set_num_threads(1)
    check_parent(base, spatial)
    parent = load(spatial)
    paths = {
        "base": base,
        "spatial": spatial,
        "plain": plain,
        "limit": limit,
        "mixture": mixture,
    }
    for mode in MODES:
        model = load(paths[mode])
        params = model.pop("bounds066", {})
        if (
            not isinstance(params, dict)
            or params.get("mode") != mode
            or not identical(model, parent)
        ):
            raise ValueError("expected only the final value comparison to change")
    players = {k: load_actor(path) for k, path in paths.items()}
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "spatial", *MODES, "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1161601)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        DUELS,
        setup,
        (a.base, a.spatial, a.plain, a.limit, a.mixture, a.reference),
        group,
    )
