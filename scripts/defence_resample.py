"""Estimate how much of a selected defence's score survives independent draws."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.policy import encode
from junqi.search.defences import danger, features, sample
from junqi.search.evidence import Evidence
from junqi.training.branches import decision
from scripts.verify_containment import load_pair, read_run


@torch.no_grad()
def resample(candidate, v, moves, repeats=8):
    if repeats < 1 or len(moves) != 2 or moves[0] == moves[1]:
        raise ValueError("expected two distinct moves and a positive count")
    e = Evidence(v.history)
    search = candidate.search
    rows = search.distribution(e, v.history).tolist()
    prior = candidate(encode([v], informed=True)).softmax(1)[0].tolist()

    def gap(tag):
        boards = list(sample(v, e, rows, tag=tag))
        counts = danger(v, boards, moves)
        x = features(search.value, v, moves, prior, boards, counts)
        score = search.defences(x)
        return (score[1] - score[0]).tolist()

    # Keep both actions fixed. Reranking on fresh samples would perform a
    # second selection, instead of measuring bias from the first selection.
    return gap("defence"), [gap(f"resample-{i}") for i in range(repeats)]


def measure(candidate, game, row):
    k = row["ply"] - 1
    side = game["players"].index("a")
    moves = [tuple(m) for m in row["moves"]]
    if (k < 0 or game["events"][k][0] != side
            or rotate(game["events"][k][1:3], side) != moves[1]):
        raise ValueError("wrong move or seat")
    original, draws = resample(candidate, decision(game, k), moves)
    if abs(original[0] - row["gain"]) > 1e-5 or abs(original[1] + row["reduction"]) > 1e-5:
        raise ValueError("failed to reproduce original model estimates")
    return dict(
        folder=row["folder"], game=game["game"], ply=k + 1,
        original=original, draws=draws,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, _ = load_pair(args.candidate, args.base, "defences")
    folder = None
    for row in json.loads(args.summary.read_text())["changes"]:
        if folder != row["folder"]:
            folder = row["folder"]
            games, _ = read_run(Path(folder), "b")
        print(json.dumps(measure(new, games[row["game"] - 1], row)), flush=True)
