"""Test an actual third move on the exact same openings as cost_stress."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import advance140, attack_cost, paired_reserve
from scripts import cost_stress as stress
from scripts import reexposure_games as games
from scripts import reexposure_match as trial
from scripts.branch_audit import unchanged


@torch.no_grad()
def run(index, *, key):
    r = stress.cases()[key]
    args = stress.inputs(r)
    v = reconstruct(*args)
    base = games.ev.web.player
    agent = attack_cost.Player(base)
    move, state = agent.step(*args)
    if state != advance140.State() or move in (tuple(r["old"]), tuple(r["new"])):
        raise ValueError("no third move at this fork")
    _, _, f, h = args
    b = paired_reserve.sample(
        base.actor, base.base.nets, v, seed=stress.SEED, count=stress.DRAWS
    )[index]
    trial.verify_choice(agent, unchanged(v, b, f, h), None, (move, state))
    line, y = stress.play(base, b, f, h, move)
    return {
        "case": key,
        "index": index,
        "move": move,
        "score": y,
        "flag": line[-1][0] == 0 and line[-1][3] == 4,
        "trade": len(line) > 1 and line[1][3] == 3,
    }


def report(path, key):
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != stress.DRAWS or any(
        r["case"] != key or r["index"] != i or r["move"] != rows[0]["move"]
        for i, r in enumerate(rows)
    ):
        raise ValueError("missing or mismatched arms")
    print(
        key,
        rows[0]["move"],
        {k: sum(r[k] for r in rows) for k in ("score", "flag", "trade")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("key", choices=stress.cases())
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    games.write(
        args.output, args.workers, partial(run, key=args.key), range(stress.DRAWS)
    )
    report(args.output, args.key)
