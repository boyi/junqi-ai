"""Evaluate both beliefs on the same prefixes, using hidden ranks only as labels."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import torch

from junqi._engine import formation
from junqi.envs.game import Memory, arrange, bucket, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.joint import Joint, LAYOUTS
from junqi.training.games import Table, play
from junqi.training.storage import records


@torch.no_grad()
def predictions(search, history):
    e = Evidence(history)
    raw = search.ranks(torch.tensor([e.features()]))[0].softmax(-1)
    joint = Joint(e, raw, search.joint)
    layouts = [LAYOUTS[k] for k in joint.ids]
    flags = {row[0] for row in layouts}
    if len(flags) == 2:
        # Score left vs right once per decision. Normalize independent HQ probabilities.
        a, b = raw[1, 11].item(), raw[3, 11].item()
        yield "flag", 1, a / (a + b) if a + b else 0.5, joint.rows[1][11]
    for i in range(10):
        if i in e.location and len({i in row[1:] for row in layouts}) == 2:
            yield "mine", i, raw[i, 10].item(), joint.rows[i][10]


def displaced(rng):
    """Move one guard mine in a screen opening, then split by the final layout."""
    while True:
        half = formation(rng.getrandbits(64), 0)[30:]
        arrange(half, "screen", rng)
        src = rng.choice([i for i in range(20, 30) if half[i] == 11])
        dst = rng.choice([i for i in range(20, 30) if i not in (26, 28) and half[i] <= 10])
        half[src], half[dst] = half[dst], half[src]
        if bucket(half) == 9:
            return half


def stress():
    rng = Random(261007)
    policy = load_actor(Path(__file__).resolve().parents[1] / "junqi/web/informed.pt")
    for offset in range(0, 128, 32):
        tables = []
        for i in range(offset, offset + 32):
            b = [-x for x in reversed(displaced(rng))] + displaced(rng)
            tables.append(Table(i + 1, b, i % 2, ("a", "a")))
        play(tables, {"a": policy}, rng)
        yield from (t.record() for t in tables)


def score(search, games):
    rows = {"mine": [], "flag": []}
    n = 0
    for rec in games:
        b = rec["initial"]
        if bucket(b[30:]) != 9 or bucket([-x for x in b[:30][::-1]]) != 9:
            raise ValueError("test games required")
        replay(rec)
        memories = [Memory(private_setup(b, p), p, rec["first"]) for p in (0, 1)]
        n += 1
        for ply, event in enumerate(rec["events"]):
            if ply % 7 == 0:
                p = event[0]
                for label, i, old, new in predictions(search, memories[p].history):
                    rank = abs(b[59 - i if p else i])
                    rows[label].append((old, new, rank == (12 if label == "flag" else 11), n - 1))
            for m in memories:
                m.push(event)
    report = dict(games=n)
    for label, values in rows.items():
        row = dict(n=len(values))
        if values:
            data = np.array(values)
            errors = data[:, :2] - data[:, 2:3]
            row["brier"] = (errors**2).mean(0).tolist()
            # The same army is seen repeatedly. Resample whole games, keeping
            # both predictors' errors paired and the original per-query weighting.
            indices = data[:, 3].astype(int)
            delta = errors[:, 1] ** 2 - errors[:, 0] ** 2
            totals = np.bincount(indices, weights=delta, minlength=n)
            counts = np.bincount(indices, minlength=n)
            draws = np.random.default_rng(261008).integers(n, size=(5000, n))
            sizes = counts[draws].sum(1)
            changes = totals[draws].sum(1)[sizes > 0] / sizes[sizes > 0]
            row["delta95"] = np.quantile(changes, [0.025, 0.975]).tolist()
            if label == "flag":
                row["accuracy"] = ((data[:, :2] >= 0.5) == data[:, 2:3]).mean(0).tolist()
        report[label] = row
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", type=Path, help="paired duel replay.jsonl files")
    p.add_argument("--stress", action="store_true", help="simulate 128 displaced-mine openings")
    p.add_argument("--model", default="junqi/web/joint.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    if bool(args.files) == args.stress:
        p.error("supply paired replay files or --stress")
    games = (
        stress()
        if args.stress
        else (rec for path in args.files for rec in records(path) if rec["game"] % 2 == 1)
    )
    print(json.dumps(score(load_actor(args.model).search, games)))
