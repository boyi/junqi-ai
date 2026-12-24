"""Measure available variation, selection bias and paired opening interventions."""

import argparse
from pathlib import Path
from random import Random
import json
from statistics import mean
import torch
from junqi.envs.game import bucket, replay
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.joint_play import result
from scripts.scale_play import pool, half
from scripts.scale_eval import read
from scripts.eval_joint_play import select
from scripts.free_setup import Setup
from junqi.duel import paired_ci


def both(h):
    return h[1] == h[3] == 1


def shifted(h, rank, rng):
    front = [i for i in range(5 if rank == 1 else 10) if h[i] == rank]
    swaps = [(i, j) for i in front for j in range(10, 25) if 2 <= h[j] <= 7]
    rng.shuffle(swaps)
    for i, j in swaps:
        other = h.copy()
        other[i], other[j] = other[j], other[i]
        if bucket(other) == 9:
            return other
    return None


def matched(rng):
    while True:
        b = half(rng, "test", "screen")
        e = shifted(b, 1, rng)
        z = shifted(b, 10, rng)
        if e and z:
            return b, e, z


def skews(groups, opening):
    probs = opening(torch.tensor(groups)).softmax(-1)
    indicator = torch.tensor([[both(h) for h in group] for group in groups]).float()
    return dict(
        unavoidable=indicator.min(1).values.mean().item(),
        uniform=indicator.mean().item(),
        learned=(indicator * probs).sum(1).mean().item(),
        entropy=(-(probs * probs.log()).sum(1)).mean().item(),
    )


@torch.no_grad()
def run(base, out, pairs, seed, models):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    actor, opening, _ = read(base)
    out.mkdir(parents=True, exist_ok=False)
    setups = {}
    samples = [matched(rng) for _ in range(pairs)]
    for i, name in enumerate(("standard", "engineer", "bomb")):
        setups[name] = [r[i] for r in samples]
    groups = [pool(rng, "test") for _ in samples]
    setups["selected"] = select(groups, opening, [rng.random() for _ in groups])
    opponents = select(
        [pool(rng, "test") for _ in samples], opening, [rng.random() for _ in groups]
    )
    for path in models:
        if path.stem in setups:
            raise ValueError("duplicate model name")
        model = Setup()
        model.load_state_dict(torch.load(path, weights_only=True))
        setups[path.stem] = model.sample(pairs, "test")[1]
    report = {"pool": skews(groups, opening)}
    scores = {}
    for name, halves in setups.items():
        values = []
        for offset in range(0, pairs, 16):
            tables = []
            for j in range(offset, min(offset + 16, pairs)):
                board = [-x for x in opponents[j][::-1]] + halves[j]
                for first in (0, 1):
                    tables.append(Table(2 * j + first + 1, board.copy(), first, ("fixed", "fixed")))
            play(tables, {"fixed": actor}, rng)
            for t in tables:
                replay(t.record())
                values.append((result(t, 0) + 1) / 2)
            append(out / f"{name}.jsonl", [t.record() for t in tables])
        scores[name] = values
        baseline = "standard" if name in ("engineer", "bomb", "standard") else "selected"
        differences = [a - b for a, b in zip(values, scores[baseline], strict=True)]
        report[name] = dict(
            score=mean(values),
            delta=mean(differences),
            interval=paired_ci(differences, seed),
            both=mean(both(h) for h in halves),
            two=mean(h[5:10].count(10) == 2 for h in halves),
            front=mean(h[:5].count(1) for h in halves),
        )
        print(name, report[name], flush=True)
    for name in ("engineer", "bomb"):
        x = opening(torch.tensor(list(zip(setups["standard"], setups[name])))).softmax(-1)
        report[name]["choice"] = x[:, 1].mean().item()
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=428003)
    run(**vars(parser.parse_args()))
