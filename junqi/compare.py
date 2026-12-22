"""Compare two policies against the same frozen opponent by paired bootstrap."""

import argparse
import json
from pathlib import Path

from junqi.duel import paired_ci
from junqi.training.storage import records


def compare(after, before):
    a, b = [json.loads((folder / "evaluation.json").read_text()) for folder in (after, before)]
    if any(a[k] != b[k] for k in ("seed", "split", "games", "b", "sample")):
        raise ValueError("expected same opponent, game count, draw and sampling protocol")

    def score(game):
        winner = game["result"][0]
        return 0.5 if winner == 2 else float(winner == (game["game"] - 1) % 2)

    diff = []
    for left, right in zip(
        records(after / "replay.jsonl"), records(before / "replay.jsonl"), strict=True
    ):
        if any(left[k] != right[k] for k in ("game", "initial", "first", "rules", "board")):
            raise ValueError("unpaired games")
        diff.append(score(left) - score(right))
    if len(diff) != a["games"]:
        raise ValueError("incomplete match")
    return dict(groups=len(diff) // 2, delta=sum(diff) / len(diff), ci95=paired_ci(diff, a["seed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("after", type=Path)
    parser.add_argument("before", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args()))))
