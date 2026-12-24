"""Hold the player fixed. Pair starts, never send layout labels to the player."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi.duel import paired_ci
from junqi.envs.game import LAYOUTS, deal, replay
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append, version


def pair(rng, a, b, index):
    board = deal(rng, "test", a, b)
    return [Table(2 * index + first + 1, board.copy(), first, ("fixed", "fixed"))
            for first in (0, 1)]


def evaluate(tables, seed):
    scores = []
    for left, right in zip(tables[::2], tables[1::2], strict=True):
        if left.initial != right.initial or (left.first, right.first) != (0, 1):
            raise ValueError("unpaired starts")
        for table in (left, right):
            replay(table.record())
            winner = table.result[0]
            scores.append(0.5 if winner == 2 else float(winner == 0))
    return dict(win=scores.count(1), draw=scores.count(0.5), loss=scores.count(0),
                score=mean(scores), interval=paired_ci(scores, seed),
                first=mean(scores[::2]), second=mean(scores[1::2]))


def sample_half(rng, split, names):
    return deal(rng, split, rng.choice(names), "random")[30:]


def predict(history):
    # Independent guesses, not a legal joint formation. Break ties by first occurrence.
    return [Counter(column).most_common(1)[0][0] for column in zip(*history, strict=True)]


def hits(guess, board):
    return sum(x == y and y != 0 for x, y in zip(guess, board, strict=True))


def familiarity(names, seed, repeats=50, size=100):
    rng = Random(seed)
    totals = {0: [], 10: [], 100: []}
    for _ in range(repeats):
        history = [sample_half(rng, "train", names) for _ in range(100)]
        generic = [sample_half(rng, "train", ("random",)) for _ in range(100)]
        future = [sample_half(rng, "test", names) for _ in range(size)]
        for n, group in totals.items():
            guess = predict(history[:n] if n else generic)
            group.append(mean(hits(guess, board) for board in future))
    return {n: mean(group) for n, group in totals.items()}


def run(path, out, pairs, seed):
    if pairs < 1:
        raise ValueError("positive pair count required")
    torch.set_num_threads(1)
    actor = load_actor(path)
    out.mkdir(parents=True, exist_ok=False)
    info = dict(code=version(), model=str(path), digest=sha256(path.read_bytes()).hexdigest(),
                pairs=pairs, seed=seed)
    (out / "config.json").write_text(json.dumps(info, indent=2))
    rng = Random(seed)
    for i, (a, b) in enumerate(combinations(LAYOUTS, 2)):
        tables = [t for j in range(pairs) for t in pair(rng, a, b, j)]
        for k in range(0, len(tables), 32):
            play(tables[k:k + 32], {"fixed": actor}, rng, sample=False)
        row = dict(red=a, black=b, **evaluate(tables, seed + i))
        append(out / f"{a}-{b}.jsonl", [t.record() for t in tables])
        append(out / "summary.jsonl", [row])
        print(a, b, row["score"], flush=True)
    pools = {name: (name,) for name in LAYOUTS}
    pools["mixed"] = ("screen", "advanced", "fortress", "random")
    stats = {name: familiarity(names, seed + 1000 + i) for i, (name, names) in enumerate(pools.items())}
    (out / "familiarity.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("junqi/web/informed.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=425001)
    run(**vars(parser.parse_args()))
