"""Diagnose a camp detour followed by an engineer attack on the next own turn."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.route import detour, follow
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.contest_replay import play_out
from scripts.formation_twins import swap_mine
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def offers(rows):
    """Take the first such proposal per board on the candidate side only."""
    for offset in range(0, len(rows), 4):
        for row in rows[offset : offset + 4]:
            side = row["players"].index("new")
            for t, e in enumerate(row["events"]):
                if e[0] != side:
                    continue
                first = rotate(e[1:3], side)
                if first[1] >= 10:
                    continue
                v = decision(row, t)
                other = detour(v, first)
                if other:
                    yield row, t, first, other
                    break
            else:
                continue
            break


def init(model, route=None):
    global actor, challenger
    torch.set_num_threads(1)
    actor = load_actor(model)
    challenger = load_actor(route) if route else None


def probe(actor, row, t, first, other, challenger=None):
    v = decision(row, t)
    if best(v, invariant(actor, v, Random(55836 + t))) != first:
        raise ValueError("changed direct move")
    if (
        challenger is not None
        and best(v, invariant(challenger, v, Random(35480 + t))) != other
    ):
        raise ValueError("changed camp choice")
    j = first[1]
    side = row["events"][t][0]
    b = row["initial"] if not side else [-r for r in reversed(row["initial"])]
    worlds = []
    for board in [b, swap_mine(b, v, j)]:
        if board is None:
            continue
        sim = Simulation(board, v.history)
        if sim.decision() != v or detour(sim.decision(), first) != other:
            raise ValueError("changed detour")
        direct, route = [play_out(board, v, m, actor) for m in (first, other)]
        followup = None
        if len(route["events"]) > 2:
            sim.move(other)
            sim.move(rotate(route["events"][1][1:3], 1))
            turn = sim.decision()
            proposed = tuple(route["events"][2][1:3])
            info = follow(actor.search, turn, other[1], j, proposed)
            if (
                info is not None
                and challenger is not None
                and best(turn, invariant(challenger, turn, Random(37230 + t)))
                != info.move
            ):
                raise ValueError("changed engineer commitment")
            if info is not None:
                if best(turn, invariant(actor, turn, Random(9572 + t))) != proposed:
                    raise ValueError("changed follow-up")
                line = play_out(board, turn, info.move, actor)
                followup = {
                    "events": route["events"][:2] + line["events"],
                    "score": line["score"],
                }
        worlds.append(
            {"mine": board[j] == -11, "direct": direct, "camp": route, "plan": followup}
        )
    return {
        "game": row["game"],
        "t": t,
        "first": first,
        "other": other,
        "worlds": worlds,
    }


def job(path):
    rows = list(records(path))
    events = list(changes(rows))
    if challenger is None:
        return [probe(actor, *x) for x in offers(rows)]
    return [
        {**x, **probe(actor, rows[x["game"] - 1], x["t"], *x["ms"], challenger)}
        for x in events
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--challenger", type=Path, help="check all first divergences of 055R vs 055"
    )
    args = p.parse_args()
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.model, args.challenger)
    ) as pool:
        for path, items in zip(args.paths, pool.map(job, args.paths), strict=True):
            for row in items:
                print(
                    json.dumps({"group": path.parent.name, "file": path.name, **row}),
                    flush=True,
                )
