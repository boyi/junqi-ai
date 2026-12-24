"""Test whether an opponent can exploit a history of revealed formations."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from math import exp
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi.duel import paired_ci
from junqi.envs.game import replay
from junqi.models.belief import possibilities
from junqi.models.informed import COUNTS, PRIOR, exchange
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.training.games import Table, play
from junqi.training.storage import append, version
from scripts.layout_league import sample_half


class Remember:
    """Only reweight legal attack scores. Never override the original action mask."""

    def __init__(self, history):
        self.counts = [Counter(column) for column in zip(*history, strict=True)]

    def refine(self, actor, v, prior):
        at = Evidence(v.history).at
        known = possibilities(v.history)
        weights = dict(zip(PRIOR, actor.prior.tolist(), strict=True))
        scores = prior.copy()
        for k, (i, j) in enumerate(v.actions):
            if not prior[k] or v.board[j] != -13:
                continue
            ranks = tuple(sorted(known[j]))
            if len(ranks) < 2:
                continue
            # Opponent starts at the top, in reverse order of its canonical half.
            counts = self.counts[29 - at[j]]
            mass = [counts[r] + COUNTS[r] for r in ranks]
            old = exchange(v.board[i], ranks)
            outcomes = [exchange(v.board[i], (r,)) for r in ranks]
            delta = 0
            for index, key in enumerate(("remove", "survive")):
                estimate = sum(m * o[index] for m, o in zip(mass, outcomes)) / sum(mass)
                delta += weights[key] * (estimate - old[index])
            scores[k] *= exp(delta)
        total = sum(scores)
        return [s / total for s in scores]


def run(out, pairs, seed):
    if pairs < 1:
        raise ValueError("positive pair count required")
    torch.set_num_threads(1)
    actor = load_actor("junqi/web/informed.pt")
    out.mkdir(parents=True, exist_ok=False)
    rng = Random(seed)
    for name, pool in [("screen", ("screen",)), ("mixed", ("screen", "advanced", "fortress", "random"))]:
        changes = []
        for offset in range(0, pairs, 16):
            # Use one independent history per block of up to 16 paired openings.
            opponent = deepcopy(actor)
            opponent.search = Remember([sample_half(rng, "train", pool) for _ in range(100)])
            tables = []
            for n in range(offset, min(offset + 16, pairs)):
                target = sample_half(rng, "test", pool)
                challenger = sample_half(rng, "test", ("screen",))
                board = [-x for x in target[::-1]] + challenger
                for first in (0, 1):
                    for condition in ("fixed", "familiar"):
                        tables.append(Table(len(changes) * 4 + len(tables) + 1,
                                            board.copy(), first, (condition, "fixed")))
            play(tables, {"fixed": actor, "familiar": opponent}, rng)
            for table in tables:
                replay(table.record())
            append(out / f"{name}.jsonl", [t.record() for t in tables])
            for i in range(0, len(tables), 4):
                group = tables[i:i + 4]
                if any(t.initial != group[0].initial for t in group):
                    raise ValueError("opening mismatch")
                scores = [0.5 if t.result[0] == 2 else int(t.result[0] == 0) for t in group]
                changes.append([mean(scores[::2]), mean(scores[1::2])])
        diffs = [b - a for a, b in changes]
        blocks = [mean(diffs[i:i + 16]) for i in range(0, pairs, 16)]
        row = dict(name=name, seed=seed, pairs=pairs, code=version(),
                   baseline=mean(a for a, b in changes), familiar=mean(b for a, b in changes),
                   gain=mean(diffs), improved=sum(d > 0 for d in diffs), worse=sum(d < 0 for d in diffs))
        if pairs % 16 == 0 and len(blocks) > 1:
            # paired_ci averages adjacent entries first. Give each history block
            # one bootstrap unit by repeating its mean twice.
            row["interval"] = paired_ci([x for x in blocks for _ in range(2)], seed)
        append(out / "summary.jsonl", [row])
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=426001)
    run(**vars(parser.parse_args()))
