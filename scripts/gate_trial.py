"""Test 122 from the same paired 119/121 prefix, in both physical seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.training.storage import records
from scripts import formation_eval as arena
from scripts.flag_probe_trial import play
from scripts.gate_race import Player


def prefix(row):
    a, b = row["games"]
    k = row["k"]
    if (
        not 0 < k < min(len(a["events"]), len(b["events"]))
        or a["events"][:k] != b["events"][:k]
    ):
        raise ValueError("mismatched public prefix")
    for g in (a, b):
        game = Game(row["board"], row["first"])
        for e in g["events"]:
            if game.step(tuple(e[1:3])) != e:
                raise ValueError("event mismatch")
        if not game.is_terminal() or (1 + game.get_rewards()[0]) / 2 != g["score"]:
            raise ValueError("terminal mismatch")
    return a["events"][:k]


def verify(row, whole, player):
    public = prefix(row)

    def run(seat):
        return play(
            player, row["board"], row["first"], seat, prefix=[] if whole else public
        )

    events, score = run(0)
    if (events, score) != run(1):
        raise ValueError("rotation changed the game")
    if events[: row["k"]] != public:
        raise ValueError("policy diverged before the intervention")
    outcome = {"events": events, "score": score}
    if outcome not in row["games"]:
        raise ValueError("unexpected third line")
    return outcome


def trial(job):
    row, whole = job
    out = verify(row, whole, Player(arena.player))
    return {**row, "games": [*row["games"], out]}


def summarize(rows):
    """Post-game comparison only. One branch per observation, even in hindsight."""
    by_view = {}
    branch = {}
    total = [0.0, 0.0, 0.0]
    for row in rows:
        a, b, c = row["games"]
        if c not in (a, b):
            raise ValueError("unexpected third line")
        public = prefix({**row, "games": [a, b]})
        v = reconstruct(private_setup(row["board"], 0), 0, row["first"], public)
        if a != b and branch.setdefault(v, c == b) != (c == b):
            raise ValueError("different branches under one observation")
        scores = by_view.setdefault(v, [0.0, 0.0])
        for i, g in enumerate((a, b, c)):
            total[i] += g["score"]
            if i < 2:
                scores[i] += g["score"]
    return {
        "views": len(by_view),
        "points": total,
        "best_fixed_per_view": sum(max(pair) for pair in by_view.values()),
    }


def run(output, source, workers, whole):
    jobs = ((r, whole) for r in records(source))
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.setup119) as pool,
    ):
        for r in pool.map(trial, jobs):
            a, b, c = r["games"]
            print(
                r["n"],
                r["name"],
                r["first"],
                r["k"],
                a["score"],
                b["score"],
                c["score"],
                a != b,
                a != c,
                flush=True,
            )
            print(json.dumps(r), file=f, flush=True)
    print(json.dumps(summarize(records(output))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--whole", action="store_true")
    run(**vars(p.parse_args()))
