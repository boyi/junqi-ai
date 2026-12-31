"""Controlled, rank-balanced stress. These are not frequency-weighted games."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from junqi.envs.game import private_setup, reconstruct
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.priority import decide
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import priority_trial as trial
from scripts.after_rows import grouped
from scripts.contact_trial import reference
from scripts.engineer_pairs import finish
from scripts.search_labels import replay_line

RANKS = (2, 9, 10)


def triples(v, j):
    """Keep every other token fixed except an unmoved donor for each swap."""
    e = Evidence(v.history, stable_sampling=True)
    if not set(RANKS) <= supported(e)[j]:
        return []
    target = e.at[j]
    sampler = Sampler(e, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(105)
    out = []
    for _ in range(32):
        board = opening(v)
        for i, r in sampler.draw(rng, fixed={target: 2}).items():
            board[i] = -r
        group = [board]
        for rank in RANKS[1:]:
            donor = next(
                (
                    x
                    for x in sorted(e.at)
                    if not v.moved[x]
                    and e.at[x] == x
                    and board[x] == -rank
                    and 2 in e.options[x]
                ),
                None,
            )
            if donor is None:
                break
            b = board.copy()
            b[donor], b[target] = b[target], b[donor]
            group.append(b)
        if len(group) != 3 or group in out:
            continue
        for rank, b in zip(RANKS, group, strict=True):
            s = Simulation(b, v.history)
            if s.decision() != v or s.game.get_global_state()[0][j] != -rank:
                raise ValueError("swap changed public history or requested rank")
        out.append(group)
        if len(out) == 2:
            return out
    return []


def cases(sources, archive, limit):
    count = 0
    for (n, row), rec in zip(grouped(sources), records(archive), strict=True):
        if row["key"] != rec["key"]:
            raise ValueError("mismatched layout")
        for root in rec["roots"]:
            f, p, t = (root[k] for k in ("first", "side", "t"))
            r = row["pair"][f]
            events = reference(r, p, None, None)[0]
            b = r["initial"] if not p else [-x for x in r["initial"][::-1]]
            v = reconstruct(private_setup(b, 0), 0, p ^ f, events[:t])
            if events[t][:3] != [0, *root["old"]]:
                raise ValueError("wrong reference")
            groups = triples(v, root["old"][1])
            if not groups:
                continue
            for k, group in enumerate(groups):
                for rank, army in zip(RANKS, group, strict=True):
                    yield n + 1, k, rank, v, army, root
            count += 1
            if count >= limit:
                return
            break
    raise ValueError("insufficient distinct layouts")


def play(job):
    n, k, rank, v, army, root = job
    actor = trial.agent.actor
    u = Simulation(army, v.history).decision()
    old, result = decide(actor, trial.nets, u, False)
    proposal, moves, _ = result
    if (
        u != v
        or list(old) != root["old"]
        or json.loads(json.dumps([proposal._asdict(), moves]))
        != [root["pick"], root["moves"]]
    ):
        raise ValueError("decision changed across matched worlds")
    lines = []
    for move in (old, proposal.move):
        line = finish(army, v, move, actor, actor)
        replay_line(army, v, move, line)
        lines.append(line)
    return {"layout": n, "sample": k, "rank": rank, "lines": lines}


def run(base, weights, sources, archive, output, workers, limit):
    jobs = list(cases(sources, archive, limit))
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base, weights)
    ) as pool:
        for case in pool.map(play, jobs):
            append(output, [case])
            print(
                case["layout"],
                case["sample"],
                case["rank"],
                *[line["score"] for line in case["lines"]],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "weights", "archive", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=6)
    run(**vars(p.parse_args()))
