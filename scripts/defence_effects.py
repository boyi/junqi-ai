"""Separate a defence at first divergence from the effects of later decisions."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi._engine import raids
from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.training.branches import decision, finish as rollout
from junqi.training.paired import branches
from scripts.compare_moves import finish
from scripts.verify_containment import load_pair, read_run, scores


@torch.no_grad()
def independent(actor, v, moves, seed, count=32, *, relay=False):
    """Use new matched armies after both moves are committed."""
    search = raids
    if relay:
        from junqi._engine import relays

        search = relays
    e = Evidence(v.history)
    sampler = Sampler(e, actor.search.distribution(e, v.history).tolist())
    rng = Random(seed)
    layouts, risks = [], []
    for _ in range(count):
        guess = sampler.draw(rng)
        b = opening(v)
        for t, r in guess.items():
            b[t] = -r
        current = list(v.board)
        for cell, t in e.at.items():
            current[cell] = -guess[t]
        risks.append(search(current, v.quiet, moves))
        layouts.append(b)
    points = rollout(actor, branches(v, moves, layouts))
    return dict(
        risks=[sum(x) / count for x in zip(*risks, strict=True)],
        score=[sum(points[i::2]) / count for i in (0, 1)],
    )


def effects(candidate, base, games, row, seed):
    n = row["game"]
    game, other = games[n - 1], games[(n - 1) ^ 1]
    k = row["ply"] - 1
    side = game["players"].index("a")
    moves = [tuple(a) for a in row["moves"]]
    v = decision(game, k)
    if (game["events"][:k] != other["events"][:k] or v != decision(other, k)
            or game["events"][k][0] != side
            or moves != [rotate(r["events"][k][1:3], side) for r in [other, game]]):
        raise ValueError("expected the first divergence of a verified pair")
    result = independent(base, v, moves, seed, relay=candidate.search.relay)
    # Both observed scores are from the perspective of the acting side.
    a, b = scores([game, other])
    if a + b - 1 != row["delta"]:
        raise ValueError("paired result mismatch")
    result["observed"] = [1 - b, a]
    if abs(row["delta"]) == 1 or (candidate.search.relay and row["delta"]):
        initial = game["initial"]
        if side:
            initial = [-i for i in initial[::-1]]
        # Change just the first action under each fixed pair of later policies.
        result["continued"] = [
            [1 - b, finish(initial, v, moves[1], (base, candidate))],
            [finish(initial, v, moves[0], (candidate, base)), a],
        ]
    return dict(folder=row["folder"], game=n, ply=k + 1, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True, help="verified paired comparison")
    p.add_argument("--switch", choices=["defences", "relay", "balanced", "pooled", "forcing", "attack", "follow", "blockade"],
                   default="defences")
    p.add_argument("--seed", type=int, default=371600)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, args.switch)
    folder = None
    for i, row in enumerate(json.loads(args.summary.read_text())["changes"]):
        if folder != row["folder"]:
            folder = row["folder"]
            games, _ = read_run(Path(folder), "b")
        print(json.dumps(effects(new, old, games, row, args.seed + i)), flush=True)
