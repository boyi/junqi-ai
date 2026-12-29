"""Compare reply models on the same 066 evaluator and 061 reference."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

MODES = ("prior", "majority", "average")
DUELS = {name: (name, "base") for name in ("original", *MODES)}


def build(original, out, mode, state):
    payload = load(original)
    if "recapture067" in payload:
        raise ValueError("expected the unmodified 066")
    params = {"mode": mode}
    if mode != "prior":
        params["state"] = state
    payload["recapture067"] = params
    Search(payload)
    with out.open("xb") as stream:
        torch.save(payload, stream)


def setup(base, original, prior, majority, average, reference, robust=None):
    global players, saved
    torch.set_num_threads(1)
    parent = load(original)
    core = dict(parent)
    for key in ("contrast063", "tempo065", "bounds066"):
        core.pop(key, None)
    if "recapture067" in parent or not identical(core, load(base)):
        raise ValueError("expected 066 on the frozen 061 parent")
    paths = {
        "base": base,
        "original": original,
        "prior": prior,
        "majority": majority,
        "average": average,
    }
    if robust is not None:
        paths["robust"] = robust
    params = {}
    for mode in [k for k in paths if k not in ("base", "original")]:
        model = load(paths[mode])
        p = model.pop("recapture067", {})
        if (
            not isinstance(p, dict)
            or p.get("mode") != mode
            or not identical(model, parent)
        ):
            raise ValueError("expected only reply selection to change")
        params[mode] = p
    if not identical(params["majority"].get("state"), params["average"].get("state")):
        raise ValueError("expected identical recapture weights")
    if robust is not None and not identical(
        params["robust"].get("state"), params["average"].get("state")
    ):
        raise ValueError("robust comparison changed recapture weights")
    players = {k: load_actor(path) for k, path in paths.items()}
    saved = references(reference)


def confirmation(item):
    return swaps(
        item,
        players,
        saved,
        {k: (k, "base") for k in ("original", "average", "robust")},
    )


def group(item):
    return swaps(item, players, saved, DUELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "original", *MODES, "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--robust", type=Path, help="compare 066, 067 and the stress check instead"
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1261601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        {k: (k, "base") for k in ("original", "average", "robust")}
        if a.robust
        else DUELS,
        setup,
        (a.base, a.original, a.prior, a.majority, a.average, a.reference, a.robust),
        confirmation if a.robust else group,
    )
