"""Four isolated series on the same eight boards, rotating both sides and initiative."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.habits import Habit, record
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.safe_pairs import openings

GROUPS = (
    "web",
    "scatter",
    "six",
    "free",
    "web-scatter",
    "scatter-web",
    "web",
    "scatter",
)


def deal_series(group, index, seed):
    rng = Random(seed)
    result = []
    kinds = group.split("-")
    for name in kinds:
        boards = list(
            openings(rng, index, name == "web", name == "scatter", name == "free")
        )
        result.extend(boards[: 8 // len(kinds)])
    return result


def schedule(seed, rounds):
    for i in range(8 * rounds):
        name = GROUPS[i % 8]
        yield (
            name,
            GROUPS[: i % 8].count(name) + (i // 8) * GROUPS.count(name),
            seed + i,
        )


def init(candidate, old):
    global actors
    torch.set_num_threads(1)
    actors = {"old": load_actor(old)}
    # A separate model per lane so a prior cannot migrate between colors
    # or between contemporaneous games on the same board.
    for lane in range(4):
        actors[str(lane)] = load_actor(candidate)
        if not hasattr(actors[str(lane)].search, "habit"):
            raise ValueError("expected an adaptive model")


def learn(search, row, side):
    return record(
        search.formation,
        search.habit,
        private_setup(row["initial"], side),
        side,
        row["first"],
        row["events"],
    )


def series(boards, players):
    for lane in range(4):
        players[str(lane)].search.habit = Habit()
    rows = []
    for j, b in enumerate(boards):
        tables = []
        for seat in range(4):
            lane = seat ^ (j % 4)
            names = (str(lane), "old")[:: 1 - 2 * (seat // 2)]
            tables.append(Table(4 * j + seat + 1, b.copy(), seat % 2, names))
        play(tables, players, Random(0))
        for seat, table in enumerate(tables):
            side = seat // 2
            lane = table.players[side]
            search = players[lane].search
            row = table.record()
            replay(row)
            row["players"] = ("new", "old")[:: 1 - 2 * side]
            row.update(lane=int(lane), prior=search.habit.rate)
            search.habit = learn(search, row, side)
            row["next"] = search.habit.rate
            rows.append(row)
    return rows


def run(job):
    folder, group, i, seed = job
    rows = series(deal_series(group, i, seed), actors)
    path = folder / group / f"{i:03}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    append(temp, rows)
    temp.rename(path)
    return str(path)


def evaluate(candidate, old, output, seed, rounds, workers):
    if min(rounds, workers) < 1:
        raise ValueError("positive round and worker counts required")
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(output, *job) for job in schedule(seed, rounds)]
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(candidate, old)
    ) as pool:
        for path in pool.map(run, jobs):
            print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate", type=Path)
    p.add_argument(
        "old", type=Path, help="use candidate here for the no-history control"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=714301)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--workers", type=int, default=6)
    evaluate(**vars(p.parse_args()))
