"""Evaluate expanded self-play, swapping policies independently of setups."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.eval_joint_play import select
from scripts.joint_play import Joint, Opening, candidates, result
from scripts.layout_memory import Remember
from scripts.scale_play import pool


class Proof:
    """Reuse 024's public proof search without loading a second policy."""

    def refine(self, actor, v, prior):
        guard = Guard(v, Evidence(v.history))
        wins, losses, _ = terminal_moves(v, guard)
        if not wins:
            _, line = prove(v, guard.known)
            wins = set(line)
        legal = set(v.actions)
        safe = legal - losses
        choices = wins or (guard.forced & safe) or safe or legal
        if v.actions[prior.index(max(prior))] in choices:
            return prior
        move = max((i for i, m in enumerate(v.actions) if m in choices), key=prior.__getitem__)
        return [float(i == move) for i in range(len(prior))]


def read(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    actor, opening = Joint(), Opening()
    actor.load_state_dict(data["actor"])
    opening.load_state_dict(data["opening"])
    return actor, opening, data


def metrics(values, seed):
    blocks = np.array(values).reshape(-1, 32).mean(axis=1)
    rng = np.random.default_rng(seed)
    samples = rng.choice(blocks, (5000, len(blocks))).mean(axis=1)
    return dict(score=mean(values), interval=np.quantile(samples, [0.025, 0.975]).tolist())


def report(scores, seed):
    summary = {
        k: dict(**metrics(v, seed), win=v.count(1), draw=v.count(0.5), loss=v.count(0))
        for k, v in scores.items()
    }
    # In the swap game the new policy plays black. Score from its perspective.
    summary["policy"] = metrics(
        [(a + 1 - b) / 2 for a, b in zip(scores["direct"], scores["swap"], strict=True)], seed
    )
    for name in ("same_opening", "proof", "familiar"):
        summary[name + "_delta"] = metrics(
            [b - a for a, b in zip(scores["direct"], scores[name], strict=True)], seed
        )
    return summary


@torch.no_grad()
def evaluate(initial, path, out, seed, pairs):
    if pairs < 32 or pairs % 16:
        raise ValueError("need complete history blocks")
    torch.set_num_threads(1)
    rng = Random(seed)
    old, original, _ = read(initial)
    actor, opening, data = read(path)
    if data["initial"] != sha256(initial.read_bytes()).hexdigest():
        raise ValueError("wrong baseline")
    proof = deepcopy(actor)
    proof.search = Proof()
    out.mkdir(parents=True, exist_ok=False)
    scores = {name: [] for name in ("direct", "swap", "same_opening", "proof", "familiar")}
    formations = Counter()
    for offset in range(0, pairs, 16):
        past = [pool(rng, "train") for _ in range(100)]
        familiar = deepcopy(old)
        familiar.search = Remember(select(past, opening, [rng.random() for _ in past]))
        models = dict(old=old, new=actor, proof=proof, familiar=familiar)
        groups = [pool(rng, "test") for _ in range(16)]
        draws = [rng.random() for _ in groups]
        ours = select(groups, opening, draws)
        legacy = select([candidates(rng, "test") for _ in groups], original, draws)
        theirs = select(
            [candidates(rng, "test") for _ in groups], original, [rng.random() for _ in groups]
        )
        for h in ours:
            f = h.index(12)
            formations["left"] += int(f == 26)
            formations["three_mines"] += int(all(h[j] == 11 for j in (f - 1, f + 1, f - 5)))
            formations["engineers"] += int(h[1] == h[3] == 1)
        for name, players in [
            ("direct", ("new", "old")),
            ("swap", ("old", "new")),
            ("same_opening", ("new", "old")),
            ("proof", ("proof", "old")),
            ("familiar", ("new", "familiar")),
        ]:
            tables = []
            for a, b in zip(legacy if name == "same_opening" else ours, theirs, strict=True):
                board = [-x for x in b[::-1]] + a
                for first in (0, 1):
                    tables.append(Table(2 * offset + len(tables) + 1, board.copy(), first, players))
            play(tables, models, rng)
            for t in tables:
                replay(t.record())
                scores[name].append((result(t, 0) + 1) / 2)
            append(out / f"{name}.jsonl", [t.record() for t in tables])
        print(offset + 16, flush=True)
    stats = dict(
        seed=seed,
        pairs=pairs,
        training_seed=data["seed"],
        step=data["step"],
        formations=formations,
        results=report(scores, seed),
    )
    (out / "results.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=428101)
    parser.add_argument("--pairs", type=int, default=256)
    evaluate(**vars(parser.parse_args()))
