"""Ask the frozen search what to do after a student has taken us off its line."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from junqi.models.entry_replies import advance
from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.fit_entry_replies import examples
from scripts.pursuit_pairs import load
from scripts.sampling_replay import observe
from scripts.search_arena import identical


def setup(base, student):
    global expert, learner
    torch.set_num_threads(1)
    payload = load(student)
    if (
        "contrast063" not in payload
        or "entry_replies064" not in payload
        or payload["entry_replies064"]["local"]
        or not identical(
            {
                k: v
                for k, v in payload.items()
                if k not in ("contrast063", "entry_replies064")
            },
            load(base),
        )
    ):
        raise ValueError("expected 064 over a frozen 061")
    expert = load_actor(base)
    learner = load_actor(student)


def initial(row):
    v = observe(row["view"])
    if len(row["moves"]) != 2 or row["moves"][0] == row["moves"][1]:
        raise ValueError("expected two different moves")
    for draw in row["draws"]:
        b = draw["army"] + row["view"]["own"]
        for move, line in zip(row["moves"], draw["lines"], strict=True):
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("changed observation")
            s.move(tuple(move))
            if tuple(line[0]) != s.prefix[0]:
                raise ValueError("wrong entry")
            yield s, tuple(map(tuple, line))


@torch.no_grad()
def corrections(row, base, student, valid):
    # This checks split, exact draws, legal actions, battles and terminal prefixes.
    list(examples(base, row, valid))
    pairs = list(initial(row))
    sims = [s for s, _ in pairs]
    labels = [[] for _ in pairs]

    @lru_cache(maxsize=96)
    def ask(view):
        return choose(base, view)

    for ply in (2, 3, 4):
        for (sim, old), answers in zip(pairs, labels, strict=True):
            if sim.game.is_terminal():
                continue
            if sim.prefix != old[: ply - 1]:
                answers.append(ask(sim.decision()))
            else:
                answers.append(None)
        if ply < 4:
            advance(student, student.search.entry_replies, sims)
    return {"key": row["key"], "lines": [s.prefix for s in sims], "labels": labels}


def extra(row, annotations):
    """Read corrections alongside the source row already checked by examples()."""
    if annotations["key"] != row["key"]:
        raise ValueError("misaligned labels")
    for index, ((sim, teacher), line, labels) in enumerate(
        zip(initial(row), annotations["lines"], annotations["labels"], strict=True)
    ):
        if not line or tuple(line[0]) != sim.prefix[0]:
            raise ValueError("different first move")
        n = 1
        for ply in (2, 3, 4):
            if sim.game.is_terminal():
                break
            v = sim.decision()
            if ply - 2 >= len(labels):
                raise ValueError("missing answer")
            answer = labels[ply - 2]
            if (answer is None) != (sim.prefix == teacher[: ply - 1]):
                raise ValueError("missing or redundant correction")
            if answer is not None:
                yield v, v.actions.index(tuple(answer)), ply, index % 2
            if ply < 4:
                from junqi.envs.game import rotate

                if n >= len(line):
                    raise ValueError("missing student move")
                e = line[n]
                sim.move(rotate(e[1:3], e[0]))
                if sim.prefix[-1] != tuple(e):
                    raise ValueError("changed student event")
                n += 1
        if len(line) != n or len(labels) != n - int(sim.game.is_terminal()):
            raise ValueError("wrong trajectory length")


def job(args):
    row, valid = args
    return corrections(row, expert, learner, valid)


def run(base, student, folder, out, workers):
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, student)
    ) as pool:
        for name in ("valid", "train"):
            count = 0
            with (out / (name + ".jsonl")).open("x") as f:
                rows = records(folder / (name + ".jsonl"))
                labels = pool.map(job, ((row, name == "valid") for row in rows))
                for k, annotation in enumerate(labels, 1):
                    count += sum(
                        a is not None for group in annotation["labels"] for a in group
                    )
                    print(
                        json.dumps(annotation, separators=(",", ":")),
                        file=f,
                        flush=True,
                    )
                    if not k % 20:
                        print(name, k, count, flush=True)
            print(name, "complete", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "student", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
