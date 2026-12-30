"""Rank-stratified sensitivity test of the two replies from the rail-camp case."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from junqi.envs.game import reconstruct, rotate
from junqi.search import counter, recall
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import contact_trial as trial97
from scripts import siege_trial as trial
from scripts.check_draws import choose
from scripts.recall_trial import verify
from scripts.search_labels import replay_line


def root():
    row = json.loads(Path("tests/rail_camp.json").read_text())
    return reconstruct(row["own"], 0, row["events"][0][0], row["events"])


def draw(v, extra=False):
    d = Defence(v)
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(471097 if extra else 471096)
    seen = {tuple(b) for b, _ in recall.survey(v, 46, d.guard.known[46])}
    if extra:
        seen.update(tuple(b) for _, b in draw(v))
    for rank in sorted(d.guard.known[46]):
        for _ in range(12 if extra else 4):
            for _ in range(128):
                b = opening(v)
                for t, r in sampler.draw(rng, fixed={ev.at[46]: rank}).items():
                    b[t] = -r
                if tuple(b) in seen:
                    continue
                try:
                    s = Simulation(b, v.history)
                except ValueError:
                    continue
                if s.game.is_terminal() or s.decision() != v:
                    continue
                if s.game.get_global_state()[0][46] != -rank:
                    raise ValueError("incorrect assignment")
                yield rank, b
                seen.add(tuple(b))
                break
            else:
                raise ArithmeticError("incomplete rank stratum")


def approach(v, j):
    events = [[*e[:4], *e[5:]] for e in v.history] + [
        [0, 54, 53, 0, -1, -1],
        [1, 46, j, 0, -1, -1],
    ]
    return reconstruct(opening(v), 0, v.history[0][0], events)


def pair(item):
    rank, b = item
    v = root()
    state = counter.State(2)
    lines = []
    for cell in (52, 51):
        s = Simulation(b, v.history)
        s.move((54, 53))
        s.move(rotate((46, cell), 1))
        u = s.decision()
        ref, q, pick = trial97.decide(u, state)
        if (
            u != approach(v, cell)
            or ref.move != (53, cell)
            or q.move != ((53, 52) if cell == 52 else (48, 52))
            or q.state != counter.State(1)
        ):
            raise ValueError("inconsistent decision in a compatible world")
        if cell == 52:
            continue
        # Force the same approach in both games. The two players then play to completion.
        first = ref.move
        s = Simulation(b, u.history)
        while True:
            s.move(ref.move)
            if s.game.is_terminal():
                break
            s.move(choose(trial.actor, s.decision()))
            if s.game.is_terminal():
                break
            _, ref, _ = recall.decide(trial.actor, s.decision(), ref.state)
        lines.append({"events": s.prefix, "score": (1 + s.game.get_rewards()[0]) / 2})
        _, line = trial97.finish(b, u, first, state, pick)
        lines.append(line)
    return {"rank": rank, "b": b, "lines": lines}


def report(path):
    counts = Counter()
    v = root()
    u = approach(v, 51)
    for (rank, b), row in zip(draw(v, True), records(path), strict=True):
        if (rank, b) != (row["rank"], row["b"]) or Simulation(
            b, u.history
        ).decision() != u:
            raise ValueError("wrong sample")
        for k, (m, l) in enumerate(
            zip([(53, 51), (48, 52)], row["lines"], strict=True)
        ):
            replay_line(b, u, m, l)
            counts[rank, k, l["score"]] += 1
            counts["all", k, l["score"]] += 1
        a, c = row["lines"]
        counts["delta", c["score"] - a["score"]] += 1
    for r in (2, 3, 4, 5, 6, 7, 10, "all"):
        print(
            r, "096/097 WDL", [[counts[r, k, s] for s in (1, 0.5, 0)] for k in (0, 1)]
        )
    print("delta", {d: counts["delta", d] for d in (-1, -0.5, 0, 0.5, 1)})


def run(base, weights, output, workers, check):
    trial97.setup(base, weights, "track")
    for j in (51, 52):
        v = approach(root(), j)
        state = counter.State(2)
        verify(v, state, trial97.decide(v, state), policy=trial97.decide)
    if not check:
        output.touch(exist_ok=False)
        with ProcessPoolExecutor(
            workers, initializer=trial97.setup, initargs=(base, weights, "track")
        ) as pool:
            for row in pool.map(pair, draw(root(), True)):
                append(output, [row])
    report(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
