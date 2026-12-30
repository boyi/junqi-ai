"""Build paired rewards. Only the referee gets the recorded opposing setup."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.matched import starts
from junqi.training.branches import finish
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.crossed_pairs import identity
from scripts.deadline_pairs import inputs
from scripts.hq_model import compare


def contexts(row):
    """Read chronological masked views for both players in both starts."""
    board = row["pair"][0]["initial"]
    for f, game in enumerate(row["pair"]):
        if f > 1 or game["first"] != f or board != game["initial"]:
            raise ValueError("unpaired start")
        replay(game)
        memories = [Memory(private_setup(board, p), p, f) for p in (0, 1)]
        for t, event in enumerate(game["events"]):
            p = event[0]
            mem = memories[p]
            if all(mem.board[h] == -13 for h in rotate((1, 3), p)):
                v = mem.decision()
                if any(j in (1, 3) for _, j in v.actions):
                    yield f, t, p, v, rotate(event[1:3], p)
            for m in memories:
                m.push(event)
    if len(row["pair"]) != 2:
        raise ValueError("missing opposite initiative")


def flag_pair(v, b, attack, other):
    """Swap just the two still-unidentified, immobile HQ occupants.

    Return attack and alternative in the hit world, followed by the same
    two actions in the miss world. A reconstructed prefix must match both.
    """
    alt = list(b)
    alt[1], alt[3] = alt[3], alt[1]
    h = attack[1]
    if h not in (1, 3) or (b[h] == -12) == (alt[h] == -12):
        raise ValueError("expected one flag")
    hit = b[h] == -12
    worlds = (b, alt) if hit else (alt, b)
    return hit, list(starts(v, attack, other, worlds))


def setup(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)


def generate(job):
    i, row = job
    rows = []
    sims = []
    for f, t, p, v, recorded in contexts(row):
        old = choose(actor, v)
        if old != recorded:
            raise ValueError("not a 061 control")
        offer = compare(actor, v, old)
        if offer is None:
            continue
        b = row["pair"][f]["initial"]
        if p:
            b = [-x for x in reversed(b)]
        hit, branches = flag_pair(v, b, offer.attack, offer.other)
        sims.extend(branches)
        rows.append(
            {"key": [i, f, t, p], "old": old, "offer": offer._asdict(), "hit": hit}
        )
    rewards = finish(actor, sims)
    for k, item in enumerate(rows):
        values = rewards[4 * k : 4 * k + 4]
        if len(values) != 4 or values[0] != 1:
            raise ValueError("invalid terminal labels")
        item["scores"] = values
    return rows


def distinct(folder, groups):
    seen = set()
    for group in groups:
        for row in inputs(folder / (group + ".jsonl")):
            b = row["pair"][0]["initial"]
            for half in (b[30:], [-r for r in b[:30][::-1]]):
                key = identity(half)
                if key in seen:
                    raise ValueError("reused or reflected army across groups")
                seen.add(key)


def build(model, folder, groups, workers):
    distinct(folder, groups)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(model,)) as pool:
        for group in groups:
            output = folder / (group + ".hq")
            output.touch(exist_ok=False)
            source = records(folder / (group + ".jsonl"))
            total = 0
            for i, batch in enumerate(pool.map(generate, enumerate(source, 1)), 1):
                if batch:
                    append(output, batch)
                    total += len(batch)
                if i % 64 == 0:
                    print(group, i, total, flush=True)
            print("done", group, total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    build(**vars(args))
