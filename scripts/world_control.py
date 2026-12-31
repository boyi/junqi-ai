"""Find every possible first change from 119 on complete 124 records."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup
from junqi.models.reserve import OPENING, speculative
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts.flag_probe_trial import play


def candidates(player, own, first, events):
    """Superset of divergences. Before the first actual change, a 124 deadline
    is either unset or expired. A veto consumes the offer immediately.
    """
    memory = Memory(own, 0, first)
    possible = {}
    for t, e in enumerate(events[:OPENING]):
        if e[0] == 0:
            v = memory.decision()
            if any(speculative(v, m) for m in v.actions):
                p = neural_prior(player.actor, v)
                old = v.actions[p.index(max(p))]
                if old != tuple(e[1:3]) and player.propose(v, old, None)[0] == tuple(
                    e[1:3]
                ):
                    possible[t] = old
        memory.push(e)
    return possible


@torch.no_grad()
def compare(row):
    player = search.reserve.player
    b, first, h = row["board"], row["first"], row["events"]
    possible = candidates(player, private_setup(b, 0), first, h)
    result = {k: row[k] for k in ("n", "name", "first")}
    result.update(score=row["score"], checked=bool(possible))
    if not possible:
        return result
    a = play(player.base, b, first, 0)
    if a != play(player.base, b, first, 1):
        raise ValueError("119 changed with seat")
    line, score = a
    if line == h:
        if score != row["score"]:
            raise ValueError("incorrect control")
    else:
        k = next(i for i, (u, v) in enumerate(zip(h, line)) if u != v)
        if possible.get(k) != tuple(line[k][1:3]):
            raise ValueError("unknown first change")
        result.update(events=line, score=score)
    return result


def validate(row, old, base):
    if any(row[k] != old[k] for k in ("n", "name", "first")):
        raise ValueError("wrong 119 pairing")
    b, first, h = row["board"], row["first"], row["events"]
    possible = candidates(base, private_setup(b, 0), first, h)
    if old["checked"] != bool(possible):
        raise ValueError("119 screening mismatch")
    if "events" not in old:
        if old["score"] != row["score"]:
            raise ValueError("unchanged game scored differently")
        return old["score"]
    line = old["events"]
    game = fit.replay(b, first, line)
    if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != old["score"]:
        raise ValueError("invalid 119 result")
    k = next((i for i, (u, v) in enumerate(zip(h, line)) if u != v), None)
    if k is None or possible.get(k) != tuple(line[k][1:3]):
        raise ValueError("incorrect divergence")
    return old["score"]


def run(source, output, workers):
    with (
        source.open() as f,
        output.open("x") as g,
        ProcessPoolExecutor(workers, initializer=search.setup) as pool,
    ):
        for i, row in enumerate(pool.map(compare, map(json.loads, f)), 1):
            print(json.dumps(row, separators=(",", ":")), file=g, flush=True)
            if row["checked"]:
                print(i, "events" in row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
