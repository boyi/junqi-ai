"""Reproduce paired divergences before the referee supplies any hidden board."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.search.habits import Habit
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_probe import probe
from scripts.engineer_pairs import finish
from scripts.formation_twins import swap_mine
from scripts.habit_audit import score
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def changes(rows):
    """Match by fixed board and initiative. Report the mover's change in score."""
    if len(rows) != 32:
        raise ValueError("expected 8 complete swap groups")
    for offset in range(0, 32, 4):
        group = rows[offset : offset + 4]
        for k, r in enumerate(group):
            replay(r)
            if (
                r["initial"] != group[0]["initial"]
                or r["game"] != offset + k + 1
                or r["players"] != ["new", "old"][:: 1 - 2 * (k // 2)]
                or r["first"] != k % 2
            ):
                raise ValueError("invalid swap group")
        for a, b in zip(group[:2], group[2:], strict=True):
            if a["events"] == b["events"]:
                continue
            t = next(
                i for i, (x, y) in enumerate(zip(a["events"], b["events"])) if x != y
            )
            p = a["events"][t][0]
            old, new = (a, b) if p else (b, a)
            if decision(old, t) != decision(new, t):
                raise ValueError("pre-move information differs")
            yield {
                "t": t,
                "p": p,
                "game": new["game"],
                "ms": [rotate(r["events"][t][1:3], p) for r in (old, new)],
                "delta": score(new, p) - score(old, p),
            }


@torch.no_grad()
def fork(incumbent, old, new, r, t, moves):
    v = decision(r, t)
    rng = Random(75318 + t)
    distributions = [invariant(m, v, rng) for m in (old, new)]
    selected = [best(v, d) for d in distributions]
    if selected != list(map(tuple, moves)):
        raise ValueError("first divergence did not reproduce")
    if new.search.keep_mobile:
        from junqi.search.headquarters import candidates
        from junqi.search.rescue import Defence

        if new.search.conditional_rear:
            raise ValueError("use isolated headquarters check")
        first, other = selected
        proof = Defence(v)
        pool = candidates(v, first, proof)
        if other not in pool:
            raise ValueError("unexpected headquarters change")
        report = {
            "band": [],
            "batch": 0,
            "alternatives": len(pool),
            "possible": sorted(proof.guard.known.get(first[1], ())),
        }
    else:
        report = probe(incumbent, new, v, Habit(), 3 if new.search.confirm_rear else 1)
        if report is None:
            raise ValueError("unrelated change")
        first, other = report["actions"]
        trial = report["trials"]
        decisions = (trial[0]["053"], all(x["054"] for x in trial))
        if selected != [other if passed else first for passed in decisions]:
            raise ValueError("changed action inconsistent with band")
    # Only the offline referee constructs a second army. Both continuations
    # use the same frozen 053 on BOTH sides from the next turn onwards.
    p = r["events"][t][0]
    initial = r["initial"] if not p else [-x for x in r["initial"][::-1]]
    alternate = swap_mine(initial, v, first[1]) if v.board[first[1]] == -13 else None
    worlds = []
    for board in (initial, alternate):
        if board is None:
            continue
        sim = Simulation(board, v.history)
        if sim.decision() != v:
            raise ValueError("different public history")
        if (
            board is alternate
            and [probabilities(actor, sim.decision()) for actor in (old, new)]
            != distributions
        ):
            raise ValueError("hidden swap affected action scores")
        lines = [finish(board, v, move, old, old) for move in selected]
        worlds.append({"b": board, "lines": lines})
    return {
        "first": first,
        "band": report["band"],
        "batch": report["batch"],
        "worlds": worlds,
        "alternatives": report.get("alternatives"),
        "possible": report.get("possible"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("incumbent", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = [load_actor(x) for x in (args.incumbent, args.old, args.new)]
    for path in args.paths:
        rows = list(records(path))
        for event in changes(rows):
            details = fork(*models, rows[event["game"] - 1], event["t"], event["ms"])
            print(
                json.dumps(
                    dict(group=path.parent.name, file=path.name, **event, **details)
                ),
                flush=True,
            )
