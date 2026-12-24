"""Cross the same formation pairs with alternative play policies."""

import argparse
from copy import deepcopy
from pathlib import Path
from random import Random
import json
from statistics import mean

import torch

from junqi.duel import paired_ci
from junqi.envs.game import bucket, replay
from junqi.training.games import Table, play
from junqi.training.storage import records, append
from scripts.bomb_policy import Reserve
from scripts.scale_eval import Proof, read
from scripts.joint_play import result
from scripts.front_audit import audit


@torch.no_grad()
def run(base, memory, source, out, mode, pairs=192):
    torch.set_num_threads(1)
    actor, _, _ = read(base)
    candidate = deepcopy(actor)
    candidate.search = Proof() if mode == "proof" else Reserve(memory, mode)
    out.mkdir(parents=True, exist_ok=False)
    changes = {}
    summary = {}
    opponents = None
    for name in ("selected", "64"):
        original = list(records(source / f"{name}.jsonl"))[: pairs * 2]
        if len(original) != pairs * 2:
            raise ValueError("incomplete input")
        enemy = [r["initial"][:30] for r in original]
        if opponents is not None and enemy != opponents:
            raise ValueError("opponent changed")
        opponents = enemy
        for i, r in enumerate(original):
            b = r["initial"]
            replay(r)
            if (
                r["first"] != i % 2
                or b != original[i - i % 2]["initial"]
                or bucket(b[30:]) != 9
                or bucket([-x for x in b[:30][::-1]]) != 9
            ):
                raise ValueError("invalid test pair")
        path = out / f"{name}.jsonl"
        scores = []
        for offset in range(0, len(original), 32):
            tables = [
                Table(r["game"], r["initial"], r["first"], (mode, "fixed"))
                for r in original[offset : offset + 32]
            ]
            play(tables, {mode: candidate, "fixed": actor}, Random(0))
            scores.extend((1 + result(t, 0)) / 2 for t in tables)
            append(path, [t.record() for t in tables])
        control = [0.5 if r["result"][0] == 2 else int(r["result"][0] == 0) for r in original]
        diff = [a - b for a, b in zip(scores, control, strict=True)]
        changes[name] = diff
        summary[name] = dict(
            control=mean(control),
            score=mean(scores),
            delta=mean(diff),
            interval=paired_ci(diff, 428005),
            audit=audit([path]),
        )
        print(name, summary[name], flush=True)
    interaction = [a - b for a, b in zip(changes["64"], changes["selected"], strict=True)]
    summary["interaction"] = dict(effect=mean(interaction), interval=paired_ci(interaction, 428005))
    (out / "report.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "memory", "source", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("mode", choices=("proof", "student", "reserve", "both"))
    run(**vars(parser.parse_args()))
