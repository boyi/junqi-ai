"""Play complete swaps using cached 061 decisions only on unchanged prefixes."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.models.pursuit import routes
from junqi.search.tree import Search
from junqi.training.storage import records
from scripts.pursuit_pairs import load
from scripts.search_arena import identical, play, schedule
from scripts.teach_probe import best

DUELS = {"main": ("candidate", "base"), "direct": ("direct", "base")}


def build(base, weights, out, *, direct=False):
    payload = load(base)
    if "commitment062" in payload or "direct062" in payload:
        raise ValueError("expected unmodified 061")
    payload["commitment062"] = load(weights)
    payload["direct062"] = direct
    Search(payload)
    with out.open("xb") as f:
        torch.save(payload, f)


def setup(base, candidate, direct, reference):
    global players, saved
    torch.set_num_threads(1)
    for path, flag in ((candidate, False), (direct, True)):
        data = load(path)
        if (
            data.pop("direct062", None) is not flag
            or "commitment062" not in data
            or not identical(
                load(base), {k: v for k, v in data.items() if k != "commitment062"}
            )
        ):
            raise ValueError("expected only one additional paired head")
    players = {
        k: load_actor(v)
        for k, v in {"base": base, "candidate": candidate, "direct": direct}.items()
    }
    saved = references(reference)


def references(reference):
    saved = {}
    if reference is not None:
        for path in sorted(reference.glob("*/*.jsonl")):
            for r in records(path):
                replay(r)
                key = tuple(r["initial"]), r["first"]
                if key in saved or r["players"] != ["base", "base"]:
                    raise ValueError("invalid reference")
                saved[key] = r
    return saved


def swaps(item, models, reference, duels=DUELS, *, eligible=None):
    offset, board = item

    @lru_cache(maxsize=4096)
    def predict(name, v):
        return best(v, probabilities(models[name], v))

    def single(name, side, first):
        # Only the referee reads the stored moves. Reuse ends immediately
        # when a prefix changes, even if a later board looks identical.
        r = reference.get((tuple(board), first))
        shared = r is not None

        def choose(role, v):
            nonlocal shared
            player = name if role == "new" else "base"
            if not shared:
                return predict(player, v)
            t = len(v.history)
            e = r["events"][t]
            original = rotate(e[1:3], e[0])
            if player == "base":
                return original
            if eligible is None:
                possible = original in routes(v)
            else:
                possible = eligible(player, v, original)
            if not possible:
                return original
            if predict("base", v) != original:
                raise ValueError("reference decision did not reproduce")
            m = predict(player, v)
            shared = m == original
            return m

        row = play(
            offset + 2 * side + first + 1,
            board,
            first,
            ("new", "old")[:: 1 - 2 * side],
            choose,
        )
        if shared and row["events"] != r["events"]:
            raise ValueError("inconsistent prefix")
        return row

    return {
        tag: [single(name, side, first) for side in (0, 1) for first in (0, 1)]
        for tag, (name, _) in duels.items()
    }


def group(item):
    return swaps(item, players, saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "candidate", "direct", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=971601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    schedule(
        args.out,
        args.seed,
        args.blocks,
        args.workers,
        DUELS,
        setup,
        (args.base, args.candidate, args.direct, args.reference),
        group,
    )
