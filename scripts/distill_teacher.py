"""Label the two replies after each 044 candidate with masked, full 039 search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.search.advantage import shortlist
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.probe_train import training
from scripts.teach_probe import teacher


def init(root, expert):
    global base, search
    torch.set_num_threads(1)
    base, search = map(load_actor, (root, expert))
    for model, extended in ((base, True), (search, False)):
        s = model.search
        if (
            s.counter != 1
            or s.extend != extended
            or s.probe
            or s.mobility
            or s.advantage
            or s.field
        ):
            raise ValueError("expected extended 039 and original 039")


def games(path, pairs):
    data = list(records(path))
    index = {r["game"]: r for r in data}
    if len(index) != len(data):
        raise ValueError("duplicate game number")
    seen = set()
    for r in records(pairs):
        if r["board"] in seen:
            raise ValueError("same layout twice")
        seen.add(r["board"])
        yield index[r["game"]], r
    if not seen:
        raise ValueError("empty sample")


def prefix(game, row):
    t = row["ply"] - 1
    if (
        game["game"] != row["game"]
        or not 0 <= t < len(game["events"])
        or not training(game["initial"])
    ):
        raise ValueError("expected matching training game")
    replay(game)
    b = game["initial"]
    rotated = [-x for x in b[::-1]]
    if sha256(bytes(x + 12 for x in min(b, rotated))).hexdigest() != row["board"]:
        raise ValueError("layout mismatch")
    return decision(game, t), rotated if game["events"][t][0] else b


def branch(v, layout, action):
    sim = Simulation(layout, v.history)
    if sim.decision() != v:
        raise ValueError("invalid player observation")
    sim.move(tuple(action))
    return sim


@torch.no_grad()
def annotate(job):
    game, row = job
    v, b = prefix(game, row)
    pair = shortlist(v, Guard(v, Evidence(v.history)), probabilities(base, v))
    if pair != tuple(map(tuple, row["actions"])):
        raise ValueError("candidate mismatch")
    traces = []
    for move in pair:
        sim = branch(v, b, move)
        trace = []
        for _ in range(2):
            if sim.game.is_terminal():
                break
            fast, full = teacher(search, sim.decision())
            trace.append([fast, full])
            sim.move(full)
        traces.append(trace)
    return {
        "game": row["game"],
        "board": row["board"],
        "ply": row["ply"],
        "actions": pair,
        "trace": traces,
    }


def run(root, expert, data, folder, workers):
    paths = [folder / f"teacher-{g}.jsonl" for g in "abc"]
    if any(p.exists() for p in paths):
        raise ValueError("expected fresh outputs")
    seen = set()
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(root, expert)
    ) as pool:
        for group, output in zip("abc", paths, strict=True):
            jobs = list(games(data / group / "games.jsonl", folder / f"{group}.jsonl"))
            ids = {r["board"] for _, r in jobs}
            if ids & seen:
                raise ValueError("overlapping layout splits")
            seen.update(ids)
            for i, r in enumerate(pool.map(annotate, jobs, chunksize=16), 1):
                append(output, [r])
                if i % 512 == 0 or i == len(jobs):
                    print(group, i, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "expert", "data", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
