"""Collect missing senior/engineer comparisons on training boards only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import BASES
from junqi.search.advantage import features, shortlist
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts import distill_teacher
from scripts.distill_replay import opportunities
from scripts.probe_train import twins
from scripts.rescue_replay import finish


def augment(v, actions):
    """Preserve move order. Never select a pair by its result or the target rank."""
    for i, m in enumerate(actions):
        if m[1] in BASES:
            continue
        options = dict(opportunities(v, m)).get("engineer")
        if options:
            if actions[1 - i] in options:
                return m, actions[1 - i], True
            return m, min(options), False
    return None


def fingerprint(board):
    other = [-x for x in reversed(board)]
    return sha256(bytes(x + 12 for x in min(board, other))).hexdigest()


def jobs(data, samples):
    reserved = set()
    for k in "abc":
        for r in records(samples / f"{k}.jsonl"):
            if r["board"] in reserved:
                raise ValueError("overlapping original samples")
            reserved.add(r["board"])
    for key in "ab":
        for game, row in distill_teacher.games(
            data / key / "games.jsonl", samples / f"{key}.jsonl"
        ):
            if all(m[1] >= 10 for m in row["actions"]):
                continue
            v, board = distill_teacher.prefix(game, row)
            result = augment(v, tuple(map(tuple, row["actions"])))
            if result is None:
                continue
            move, alt, paired = result
            item = {
                "group": key,
                **{k: row[k] for k in ("game", "board", "ply", "actions")},
                "pair": [move, alt],
                "paired": paired,
            }
            # Keep the original and its hypothetical variant together. Never
            # reuse a validation board, even in a different orientation.
            worlds = None
            if not paired:
                rng = Random(55431 + row["game"])
                trial = twins(board, v, move[1], rng)
                if trial:
                    ids = [fingerprint(b) for b in trial]
                    if len(set(ids)) == 2 and set(ids) & reserved == {row["board"]}:
                        reserved.update(ids)
                        item["boards"] = ids
                        worlds = trial
            yield v, item, worlds


@torch.no_grad()
def evaluate(job):
    v, item, worlds = job
    base, teacher = distill_teacher.base, distill_teacher.search
    ev = Evidence(v.history)
    g = Guard(v, ev)
    dist = probabilities(base, v)
    if shortlist(v, g, dist) != tuple(map(tuple, item["actions"])):
        raise ValueError("original candidate pair was not reproduced")
    pair = item["pair"]
    proof = Defence(v, g)
    item["safe"] = (
        set(pair) <= choices(v, guard=g)
        and not proof.check(pair, 3, False)
        and not proof.alternatives(pair[1])
    )
    if not item["safe"] or worlds is None:
        return item
    pred = base.search.distribution(ev, v.history).tolist()
    x = features(base, v, ev, pred, dist, pair)
    if x is None:
        return item
    # A single feature vector for both worlds. The referee may change the
    # result, but cannot change the observation, distribution or initial pair.
    outcomes = []
    for i, b in enumerate(worlds):
        other = Simulation(b, v.history).decision()
        if other != v or probabilities(base, other) != dist:
            raise ValueError("substitution changed the public prefix")
        if (b[pair[0][1]] == -11) != bool(i):
            raise ValueError("expected non-mine then mine")
        outcomes.append(
            [finish(b, other, m, teacher, teacher, 1)["score"] for m in pair]
        )
    return dict(item, x=x, scores=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("base", "teacher", "data", "samples"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        args.workers,
        initializer=distill_teacher.init,
        initargs=(args.base, args.teacher),
    ) as pool:
        for sample in pool.map(evaluate, jobs(args.data, args.samples)):
            print(json.dumps(sample), flush=True)
