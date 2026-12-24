"""Audit saved formations, seats and scores before pooling fixed-seed runs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from junqi.envs.game import bucket, replay
from junqi.training.storage import records
from scripts.scale_eval import report, metrics
from scripts.scale_play import lineup

PLAYERS = dict(
    direct=["new", "old"],
    swap=["old", "new"],
    same_opening=["new", "old"],
    proof=["proof", "old"],
    familiar=["new", "familiar"],
)


def check(board, train=False):
    for h in (board[30:], [-x for x in board[:30][::-1]]):
        if bucket(h) not in (range(8) if train else [9]):
            raise ValueError("wrong formation split")


def training(folder):
    counts = Counter()
    for index, r in enumerate(records(folder / "games.jsonl")):
        check(r["initial"], True)
        if (
            r["game"] != index + 1
            or r["first"] != index // 2 % 2
            or tuple(r["players"]) != lineup(index // 32 + 1, index % 32)
        ):
            raise ValueError("unexpected schedule")
        replay(r)
        counts["games"] += 1
        counts["decisions"] += sum(r["players"][e[0]] == "current" for e in r["events"])
        counts[r["result"][1]] += 1
    progress = list(records(folder / "progress.jsonl"))
    if (
        not progress
        or counts["games"] != 32 * len(progress)
        or counts["decisions"] != progress[-1]["decisions"]
    ):
        raise ValueError("incomplete training")
    return counts


def panel(folder, seen):
    data = json.loads((folder / "results.json").read_text())
    scores = defaultdict(list)
    opponents = []
    previous = None
    inputs = [records(folder / f"{key}.jsonl") for key in PLAYERS]
    for i, group in enumerate(zip(*inputs, strict=True)):
        board = group[0]["initial"]
        for key, r in zip(PLAYERS, group, strict=True):
            check(r["initial"])
            if r["game"] != i + 1 or r["players"] != PLAYERS[key] or r["first"] != i % 2:
                raise ValueError("seat, start or index mismatch")
            if r["initial"][:30] != board[:30] or (key != "same_opening" and r["initial"] != board):
                raise ValueError("intervention changed control board")
            replay(r)
            winner = r["result"][0]
            scores[key].append(0.5 if winner == 2 else int(winner == 0))
        boards = [r["initial"] for r in group]
        if i % 2:
            if boards != previous:
                raise ValueError("opening changed when reversing initiative")
        else:
            previous = boards
            if tuple(board) in seen:
                raise ValueError("repeated opening")
            seen.add(tuple(board))
            opponents.append((board[:30], boards[2]))
    if (
        len(opponents) != data["pairs"]
        or len(scores["direct"]) != 2 * data["pairs"]
        or report(scores, data["seed"]) != data["results"]
    ):
        raise ValueError("invalid reported results")
    return scores, opponents, data


def aggregate(root):
    result = {}
    pooled = {}
    controls = {}
    for group, step in (("half", 128), ("test", 256)):
        seen = set()
        formations = Counter()
        scores = defaultdict(list)
        for name in "abc":
            values, boards, data = panel(root / f"{group}-{name}", seen)
            if data["step"] != step:
                raise ValueError("incorrect training length")
            key = data["training_seed"], data["seed"], boards
            if controls.setdefault(name, key) != key:
                raise ValueError("refit not paired")
            formations.update(data["formations"])
            for k, v in values.items():
                scores[k].extend(v)
        if (
            len({v[0] for v in controls.values()}) != 3
            or len({v[1] for v in controls.values()}) != 3
        ):
            raise ValueError("expected independent seeds")
        pooled[group] = scores["direct"]
        result[group] = dict(results=report(scores, 428200), formations=formations, pairs=len(seen))
    result["change"] = metrics(
        [b - a for a, b in zip(pooled["half"], pooled["test"], strict=True)], 428200
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if args.training:
        print(json.dumps({n: training(args.root / n) for n in "abc"}, indent=2))
    else:
        print(json.dumps(aggregate(args.root), indent=2))
