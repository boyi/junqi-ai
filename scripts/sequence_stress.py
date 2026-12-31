"""Resample the hidden setup for one fixed decision, then play both lines to completion."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random

from junqi.envs.game import reconstruct
from junqi.search import confirmed_trade, counter, recall, sequence
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import contact_trial as trial
from scripts import siege_trial as base061
from scripts.check_draws import choose
from scripts.recall_trial import verify
from scripts.search_labels import replay_line


def panel(v, j, ranks, rng, used, repeats):
    """Draw distinct completions by rank. Keep every original rank slot in the draw."""
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    for rank in ranks:
        for _ in range(repeats):
            for _ in range(256):
                board = opening(v)
                for origin, k in sampler.draw(rng, fixed={ev.at[j]: rank}).items():
                    board[origin] = -k
                if tuple(board) in used:
                    continue
                try:
                    s = Simulation(board, v.history)
                except ValueError:
                    continue
                if s.game.is_terminal() or s.decision() != v:
                    continue
                if s.game.get_global_state()[0][j] != -rank:
                    raise ValueError("wrong sampled rank")
                used.add(tuple(board))
                yield rank, board
                break
            else:
                raise ValueError("cannot complete assigned rank")


def jobs(cases, seed):
    rng = Random(seed)
    ids = set()
    for row in cases:
        n = row["n"]
        if (
            n in ids
            or set(row) != {"n", "mode", "own", "events"}
            or any(x < 0 for x in row["own"])
        ):
            raise ValueError("expected a unique masked position")
        ids.add(n)
        events = row["events"]
        v = reconstruct(row["own"], 0, events[0][0], events)
        if row["mode"] == "trade":
            policy = partial(confirmed_trade.decide, base061.actor)
            pair = policy(v, counter.EMPTY)
            verify(v, counter.EMPTY, pair, policy=policy)
            ref, act = pair
            if act.kind != "trade":
                raise ValueError("expected a confirmed trade")
            j = act.move[1]
            ranks = sorted(Defence(v).guard.known[j])
            used = set()
            repeats = 8
        elif row["mode"] == "sequence":
            ref, act, pick = trial.decide(v, counter.EMPTY)
            verify(v, counter.EMPTY, (ref, act, pick), policy=trial.decide)
            if not pick:
                raise ValueError("expected a changed reply")
            j = ref.move[1]
            ranks = pick.ranks
            used = {tuple(z) for z in sequence.hypotheses(base061.actor, v, j, ranks)}
            repeats = 3
        else:
            raise ValueError("unexpected policy")
        if (
            ref.move == act.move
            or ref.state != counter.EMPTY
            or act.state != counter.EMPTY
        ):
            raise ValueError("expected an isolated substitution")
        for rank, board in panel(v, j, ranks, rng, used, repeats):
            yield n, rank, v, board, ref.move, act.move


def play(v, board, move):
    s = Simulation(board, v.history)
    if s.decision() != v:
        raise ValueError("different decision")
    s.move(move)
    state = counter.EMPTY
    while not s.game.is_terminal():
        if s.game.current_player():
            s.move(choose(base061.actor, s.decision()))
        else:
            _, q, _ = recall.decide(base061.actor, s.decision(), state)
            s.move(q.move)
            state = q.state
    return {
        "score": (1 + s.game.get_rewards()[0]) / 2,
        "events": [list(e) for e in s.prefix],
    }


def play_pair(item):
    n, rank, v, board, m, q = item
    return {
        "n": n,
        "rank": rank,
        "b": board,
        "lines": [play(v, board, x) for x in (m, q)],
    }


def run(base, weights, source, output, seed, workers, check):
    trial.setup(base, weights, "sequence")
    cases = json.loads(source.read_text())
    if not cases:
        raise ValueError("empty panel")
    items = list(jobs(cases, seed))
    if not check:
        output.touch(exist_ok=False)
        with ProcessPoolExecutor(
            workers, initializer=base061.setup, initargs=(base,)
        ) as pool:
            for z in pool.map(play_pair, items):
                append(output, [z])
    c = Counter()
    for (n, r, v, b, m, q), z in zip(items, records(output), strict=True):
        if (n, r, b) != (z["n"], z["rank"], z["b"]):
            raise ValueError("different panel")
        for k, (move, line) in enumerate(zip((m, q), z["lines"], strict=True)):
            replay_line(b, v, move, line)
            c[n, r, k] += line["score"]
            c[n, "total", k] += line["score"]
        c[n, "n"] += 1
    for row in cases:
        n = row["n"]
        print(
            n,
            c[n, "n"],
            [
                [r, c[n, r, 0], c[n, r, 1]]
                for r in [*range(2, 10), "total"]
                if (n, r, 0) in c
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=998210)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--check",
        action="store_true",
        help="redraw the panel and replay archived moves",
    )
    run(**vars(p.parse_args()))
