"""Same public advance, either a bomb or a regiment commander in disguise."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import strike
from junqi.search import advance140, paired_reserve
from junqi.search import strike as policy
from junqi.search.evidence import Evidence
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.early_resolve import Start

# Batch, game, side, prefix length. Deliberately selected examples.
CASES = (("172", 10, 1, 10), ("173", 72, 0, 9), ("177", 69, 1, 7))


def variants(v, j, draws, count):
    """Swap only the advancing token and an untouched, compatible bomb reserve."""
    ev = Evidence(v.history)
    token = ev.at[j]
    if not {5, 10} <= ev.options[token]:
        raise ValueError("cannot imitate this advance")
    result = []
    seen = set()
    for b in draws:
        if b[token] != -10:
            continue
        for x, r in enumerate(b[:30]):
            if (
                r == -5
                and ev.at.get(x) == x
                and ev.steps[x] == 0
                and 10 in ev.options[x]
            ):
                other = b.copy()
                other[token], other[x] = other[x], other[token]
                if tuple(b) not in seen and tuple(other) not in seen:
                    seen.update((tuple(b), tuple(other)))
                    result.append((b, other))
                break
        if len(result) == count:
            return result
    raise ValueError("not enough unique compatible pairs")


def read(path, key):
    group, n, s, k = key
    records = list(games.stream(path))
    g = match.role(records[n - 1], s)
    if g["game"] != n or g["group"] != group:
        raise ValueError("wrong source")
    # Do not pass the reference enemy, selected action, score or suffix to the study.
    return private_setup(g["board"], 0), g["first"], g["events"][:k]


@torch.no_grad()
def prepare(paths):
    base = games.ev.web.player
    candidate = policy.Player(base, strike.Model.load())
    for case, path in zip(CASES, paths, strict=True):
        own, f, h = read(path, case)
        v = reconstruct(own, 0, f, h)
        old, oldstate = base.step(own, 0, f, h)
        new, state = candidate.step(own, 0, f, h)
        if (
            oldstate != advance140.State()
            or state != policy.State(changed=True)
            or old[1] != new[1]
            or old == new
            or v.board[old[0]] != 10
        ):
            raise ValueError("expected an isolated change of attacker")
        pool = paired_reserve.sample(
            base.actor, base.base.nets, v, count=64, seed=17810
        )
        for t, pair in enumerate(variants(v, old[1], pool, 4)):
            for rank, b in zip((10, 5), pair, strict=True):
                inputs = list(unchanged(v, b, f, h))
                if len(inputs) != 2:
                    raise ValueError("missing seat")
                for player, m, post in ((base, old, oldstate), (candidate, new, state)):
                    match.verify_choice(player, inputs, None, (m, post))
                yield case, t, rank, b, f, h, (old, new)


def run(job):
    case, t, rank, b, f, h, actions = job
    answers = []
    for m in actions:

        def players(move=m):
            return tuple(Start(games.ev.web.player, h, move) for _ in range(2))

        line, y, *_ = games.verified(b, f, players)
        if line[: len(h)] != h or line[len(h)][:3] != [0, *m]:
            raise ValueError("wrong fork")
        answers.append({"score": y, "tail": line[len(h) :]})
    return {"case": case, "pair": t, "rank": rank, "answers": answers}


def report(rows):
    expected = [(c, t, r) for c in CASES for t in range(4) for r in (10, 5)]
    if [(tuple(g["case"]), g["pair"], g["rank"]) for g in rows] != expected:
        raise ValueError("unexpected pairing")
    for rank in (10, 5):
        scores = [
            tuple(a["score"] for a in g["answers"]) for g in rows if g["rank"] == rank
        ]
        print(
            "rank",
            rank,
            "scores",
            scores,
            "totals",
            list(map(sum, zip(*scores, strict=True))),
            Counter(scores),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    jobs = list(prepare(a.paths))
    games.write(a.output, a.workers, run, jobs)
    with a.output.open() as data:
        report(list(map(json.loads, data)))
