"""One change at a time in the original self-play match, with both sides masked."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, bucket, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.shelter import candidates, proposal
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_labels import replay_line
from scripts.staging_data import canonical


def decisions(row):
    players = [
        Memory(private_setup(row["initial"], p), p, row["first"]) for p in (0, 1)
    ]
    for t, e in enumerate(row["events"]):
        p = e[0]
        yield t, p, players[p].decision(), rotate(e[1:3], p)
        for h in players:
            h.push(e)


def jobs(source):
    seen = set()
    for part, size, first in [("train", 448, 256), ("valid", 192, 128)]:
        rows = list(records(source / (part + ".jsonl")))
        if len(rows) != size:
            raise ValueError("expected archived 058S and 060 games")
        allowed = range(8) if part == "train" else (8,)
        for j, r in enumerate(rows):
            b = r["initial"]
            k = canonical(b)
            if (
                k in seen
                or bucket(b[30:]) not in allowed
                or bucket([-a for a in b[:30][::-1]]) not in allowed
            ):
                raise ValueError("duplicate or misplaced opening")
            seen.add(k)
            replay(r)
            yield part, j, "058S" if j < first else "060", r


def setup(folder):
    global models
    torch.set_num_threads(1)
    models = {n: load_actor(folder / (n + ".pt")) for n in ("058S", "060", "061")}


def paired(item):
    part, j, name, row = item
    teacher = models[name]
    result = []
    last = [-4, -4]
    for t, p, v, m in decisions(row):
        if t - last[p] < 4:
            continue
        options = candidates(v, m)
        if not options:
            continue
        if choose(teacher, v) != m:
            raise ValueError("archived decision does not match its policy")
        plan = proposal(v, m, neural_prior(models["061"], v), options)
        last[p] = t
        # Only the referee and scorer access the army and the result.
        b = row["initial"] if not p else [-x for x in row["initial"][::-1]]
        other = plan["moves"][1]
        line = finish(b, v, other, teacher, teacher)
        replay_line(b, v, other, line)
        result.append(
            {
                "t": t,
                "plan": plan,
                "branch": line,
                "delta": line["score"] - score(row, p),
            }
        )
    return part, {"index": j, "model": name, "examples": result}


def run(source, folder, out, workers):
    todo = list(jobs(source))
    out.mkdir()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,)) as pool:
        for part, r in pool.map(paired, todo):
            append(out / (part + ".jsonl"), [r])
            print(part, r["index"], len(r["examples"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "folder", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
