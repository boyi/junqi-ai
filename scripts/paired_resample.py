"""Measure how much of a selected move's gain survives resampling the hidden army."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean
from zlib import crc32

import torch

from junqi._engine import raids
from junqi.search.evidence import Evidence
from junqi.search.paired import WORLDS
from junqi.search.sampling import Sampler, opening
from junqi.training.branches import decision, finish
from junqi.training.paired import branches
from scripts.verify_containment import divergence, load_pair, read_run


@torch.no_grad()
def probe(actor, v, moves, rng, samples, checks):
    """Repeat the eight rollout draws, then use independent matched pairs."""
    if not 1 <= samples <= checks or len(set(moves)) != 2 or len(moves) != 2:
        raise ValueError("expected two distinct actions and 1 <= samples <= checks")
    e = Evidence(v.history)
    sampler = Sampler(e, actor.search.distribution(e, v.history).tolist())
    own = opening(v)
    # Repeat the draw order used by features(), without using the recorded
    # enemy or its responses. Caller verifies the risks against the original.
    original = Random(crc32(str((v.board, v.history, "paired")).encode()))
    boards, risks = [], []
    for i in range(WORLDS + checks):
        guess = sampler.draw(original if i < WORLDS else rng)
        current = list(v.board)
        for x, token in e.at.items():
            current[x] = -guess[token]
        risks.append(raids(current, v.quiet, moves))
        if i < WORLDS + samples:
            b = own.copy()
            for t, rank in guess.items():
                b[t] = -rank
            boards.append(b)

    # Both players use the same frozen rollout actor as in label generation.
    results = finish(actor, branches(v, moves, boards))
    scores = list(zip(results[::2], results[1::2], strict=True))

    def averages(rows):
        return [mean(col) for col in zip(*rows, strict=True)]

    return dict(
        original=averages(scores[:WORLDS]), independent=averages(scores[WORLDS:]),
        original_risk=averages(risks[:WORLDS]), independent_risk=averages(risks[WORLDS:]),
    )


def measure(folders, candidate, base, seed, samples, checks):
    rng = Random(seed)
    rows, openings, versions = [], set(), set()
    for folder in folders:
        games, code = read_run(folder, "b")
        versions.add(code)
        for x, y in zip(games[::2], games[1::2], strict=True):
            board = tuple(x["initial"])
            if board in openings or len(versions) != 1:
                raise ValueError("reused opening or mixed versions")
            openings.add(board)
            if x["events"] == y["events"]:
                continue
            switch = "confirm" if candidate.search.confirm else "paired"
            info = divergence(x, y, candidate, base, switch)
            v = decision(x, info["ply"] - 1)
            result = probe(base, v, info["moves"], rng, samples, checks)
            if result["original_risk"] != info["threats"]:
                raise ValueError("failed to reproduce original sampler")
            rows.append(dict(folder=str(folder), **info, **result))
    if not rows:
        raise ValueError("no differing actions")
    summary = {
        key: mean(r[key][1] - r[key][0] for r in rows)
        for key in ("scores", "original", "independent")
    }
    return dict(
        seed=seed, samples=samples, checks=checks, code=versions.pop(),
        decisions=len(rows), mean_gaps=summary, rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--switch", choices=("paired", "confirm"), default="paired")
    p.add_argument("--seed", type=int, default=351512)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--checks", type=int, default=512)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, args.switch)
    print(json.dumps(measure(args.folders, new, old, args.seed, args.samples, args.checks)))
