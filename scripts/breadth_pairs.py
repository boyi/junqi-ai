"""Complete fixed-opening swaps for within-group reply selection."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, schedule

DUELS = {k: (k, "base") for k in ("average", "ranked", "learned")}


def build(parent, out, mode, state=None):
    payload = load(parent)
    if "breadth068" in payload:
        raise ValueError("unexpected breadth model")
    payload["breadth068"] = {"mode": mode}
    if state is not None:
        payload["breadth068"]["state"] = state
    Search(payload)
    with out.open("xb") as f:
        torch.save(payload, f)


def setup(base, average, ranked, learned, reference=None, guarded=None, stable=None):
    global players, saved
    torch.set_num_threads(1)
    parent = load(average)
    core = dict(parent)
    for key in ("contrast063", "tempo065", "bounds066", "recapture067"):
        core.pop(key, None)
    if (
        not identical(core, load(base))
        or "breadth068" in parent
        or parent.get("recapture067", {}).get("mode") != "average"
    ):
        raise ValueError("expected 067 on frozen 061")
    for path, mode in [(ranked, "prior"), (learned, "learned")]:
        payload = load(path)
        cfg = payload.pop("breadth068", {})
        if (
            not isinstance(cfg, dict)
            or cfg.get("mode") != mode
            or not identical(payload, parent)
        ):
            raise ValueError("expected only reply breadth to change")
    players = {
        name: load_actor(path)
        for name, path in zip(
            ("base", *DUELS), (base, average, ranked, learned), strict=True
        )
    }
    for name, checkpoint in (("guarded", guarded), ("stable", stable)):
        if checkpoint is None:
            continue
        payload = load(checkpoint)
        cfg = payload.get("breadth068")
        if not isinstance(cfg, dict) or cfg.get("mode") != name:
            raise ValueError(f"expected the {name} 068 policy")
        cfg["mode"] = "learned"
        if not identical(payload, load(learned)):
            raise ValueError("risk comparison changed the learner")
        players[name] = load_actor(checkpoint)
    saved = references(reference)


def group(item):
    duels = dict(DUELS)
    if "guarded" in players:
        duels["guarded"] = ("guarded", "base")
    if "stable" in players:
        duels["stable"] = ("stable", "base")
    return swaps(item, players, saved, duels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "average", "ranked", "learned", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=1361601)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--guarded", type=Path)
    p.add_argument("--stable", type=Path)
    args = p.parse_args()
    duels = dict(DUELS)
    if args.guarded is not None:
        duels["guarded"] = ("guarded", "base")
    if args.stable is not None:
        duels["stable"] = ("stable", "base")
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        duels,
        setup,
        (
            args.base,
            args.average,
            args.ranked,
            args.learned,
            args.reference,
            args.guarded,
            args.stable,
        ),
        group,
    )
