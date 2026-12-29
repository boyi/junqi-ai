"""One-time intervention at the *second* decision in a preexisting paired branch."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.intent import public_child
from junqi.search.rescue import Defence
from junqi.training.storage import append, records
from scripts.engineer_pairs import finish
from scripts.fit_intent import event
from scripts.intent_rows import contexts
from scripts.safe_replay import invariant
from scripts.search_labels import replay_line
from scripts.teach_probe import best


def tasks(folder, split):
    games = {}
    labels = (x for x in records(folder / (split + ".jsonl")) if not x["blocked"])
    for job, x in zip(contexts(folder, split), labels, strict=True):
        key, v, _, m, j = job
        if x["key"] != key or x["target"] != j or tuple(x["move"]) != m:
            raise ValueError("wrong branch")
        events = x["line"]["events"]
        if event(v, m, j, events) != 1:
            continue
        name, i, f, _ = key
        if name not in games:
            games[name] = list(records(folder / (name + ".jsonl")))
        b = games[name][i]["pair"][f]["initial"]
        if x["side"]:
            b = [-r for r in reversed(b)]
        u = public_child(v, m, tuple(events[1]))
        yield key, u, j, b, {"score": x["line"]["score"], "events": events[2:]}


def setup(root):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(root / "061.pt")


def intervened(u, j):
    prior = dict(zip(u.actions, neural_prior(actor, u), strict=True))
    moves = [(a, b) for a, b in u.actions if b == j and u.board[a] == 1]
    candidate = max(moves, key=prior.__getitem__)
    proof = Defence(u)
    g = proof.guard
    allowed = (
        not g.danger
        and not g.forced
        and candidate in g.allowed
        and bool(proof.check([candidate], 2, True))
    )
    return candidate, allowed


def compare(job):
    (key, u, j, b, base), saved = job
    old = best(u, invariant(actor, u, Random(85074 + len(u.history))))
    m, eligible = intervened(u, j)
    if m == old:
        raise ValueError("expected a diversion")
    replay_line(b, u, old, base)
    line = finish(b, u, m, actor, actor) if saved is None else saved["line"]
    replay_line(b, u, m, line)
    out = {
        "key": key,
        "target": j,
        "old": old,
        "move": m,
        "safe": eligible,
        "base": base["score"],
        "line": line,
    }
    if saved is not None and json.loads(json.dumps(out)) != saved:
        raise ValueError("changed commitment contrast")
    return out


def run(root, folder, split, output, workers, verify):
    if verify:
        jobs = zip(tasks(folder, split), records(output), strict=True)
    else:
        output.touch(exist_ok=False)
        jobs = ((task, None) for task in tasks(folder, split))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for x in pool.map(compare, jobs):
            if not verify:
                append(output, [x])
    rows = list(records(output))
    for label, keep in [("all", rows), ("protected", [x for x in rows if x["safe"]])]:
        delta = [x["line"]["score"] - x["base"] for x in keep]
        print(
            split,
            label,
            len(delta),
            sum(x > 0 for x in delta),
            sum(x < 0 for x in delta),
            sum(delta),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("fit", "valid"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
