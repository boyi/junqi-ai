"""Three paired comparisons on identical, previously unused formations."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.pursuit import accept, propose, verify
from junqi.search.tree import Search
from scripts.search_arena import identical, play, schedule
from scripts.teach_probe import best

DUELS = {"roll": ("roll", "base"), "rush": ("rush", "base"), "direct": ("roll", "rush")}


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def build(control, network, out):
    raw = load(control)
    state = load(network)
    if "pursuit059" in raw or "extend059" in raw:
        raise ValueError("expected original 058S")
    for name, mode in [("059", True), ("059P", False)]:
        payload = dict(raw, pursuit059=state, extend059=mode)
        Search(payload)
        with (out / (name + ".pt")).open("xb") as f:
            torch.save(payload, f)


def initialize(base, roll, rush):
    global actor, model
    torch.set_num_threads(1)
    actor = load_actor(base)
    if not actor.search.protect_ties or actor.search.pursuit is not None:
        raise ValueError("expected unmodified 058S")
    raw = load(base)
    params = None
    for src, mode in [(roll, True), (rush, False)]:
        d = load(src)
        model = Search(d).pursuit
        if model is None or d.pop("extend059") is not mode:
            raise ValueError("wrong mode")
        state = d.pop("pursuit059")
        if not identical(d, raw) or (
            params is not None and not identical(params, state)
        ):
            raise ValueError("different parameters")
        params = state


def proposals(actor, model, v, dist):
    original = best(v, dist)
    chosen = dict.fromkeys(("base", "roll", "rush"), original)
    plan = propose(model, v, dist)
    if plan:
        check = verify(model, actor, v, plan)
        if accept(plan, None):
            chosen["rush"] = plan["moves"][1]
        if accept(plan, check):
            chosen["roll"] = plan["moves"][1]
        plan["check"] = check
    return chosen, plan


def swaps(item, duels, evaluate):
    """Reuse only identical masked observations on the same starting board."""
    offset, board = item
    policy = lru_cache(maxsize=2048)(evaluate)

    result = {}
    for duel, (new, old) in duels.items():

        def choose(role, v, new=new, old=old):
            return policy(v)[new if role == "new" else old]

        result[duel] = [
            play(
                offset + 2 * side + first + 1,
                board,
                first,
                ("new", "old")[:: 1 - 2 * side],
                choose,
            )
            for side in (0, 1)
            for first in (0, 1)
        ]
    return result


def group(item):
    def evaluate(v):
        return proposals(actor, model, v, probabilities(actor, v))[0]

    return swaps(item, DUELS, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "roll", "rush", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=881601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    schedule(
        a.out,
        a.seed,
        a.blocks,
        a.workers,
        DUELS,
        initialize,
        (a.base, a.roll, a.rush),
        group,
    )
