"""Score masked mine predictions at actual high-officer contacts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.inventory import fit
from junqi.search.last_contact import RacePlayer
from junqi.search.mine_risk import potential
from junqi.search.paired_reply import check
from junqi.search.sampling import token_support
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.flag_probe_trial import prefixes


@torch.no_grad()
def predict(search, v, move):
    check(v)
    if not potential(v, move):
        return None
    ev = Evidence(v.history, stable_sampling=True)
    support = token_support(ev)
    j = move[1]
    if ev.at[j] != j:
        raise ValueError("unmoved target changed origin")
    possible = support[j]
    if 11 not in possible or 12 in possible or len(possible) == 1:
        return None
    prior = search.distribution(ev, v.history)
    i = ORIGINS.index(j)
    out = []
    for matrix in (prior, posterior(search, v, ev, prior)):
        rows = matrix.tolist()
        total = sum(rows[i][r - 1] for r in sorted(possible))
        if total <= 0:
            raise ValueError("zero feasible mass")
        out.extend((rows[i][10] / total, fit(rows, support)[i, 10]))
    return out


def score(search, board, first, events, sides):
    memories = {p: Memory(private_setup(board, p), p, first) for p in sides}
    for age, event in enumerate(events):
        p, i, j = event[:3]
        if p in memories:
            m = memories[p]
            move = rotate((i, j), p)
            if move[1] < 10 and 7 <= m.board[i] <= 9 and m.board[j] == -13:
                estimates = predict(search, m.decision(), move)
                if estimates is not None:
                    # Unmoved enemy, so the referee can score using the opening.
                    yield age, int(abs(board[j]) == 11), estimates
        for m in memories.values():
            m.push(event)


def games(paths, layers):
    if layers:
        jobs = zip(grouped(paths), *(records(p) for p in layers[:-1]), strict=True)
        for job, baseline in zip(jobs, records(layers[-1]), strict=True):
            for _, (board, first, line, _, stop) in prefixes(job, baseline):
                yield board, first, line[:stop], (0,)
    else:
        for path in paths:
            for row in records(path):
                replay(row)
                yield row["initial"], row["first"], row["events"], (0, 1)


def summary(rows):
    if not rows:
        return {"contacts": 0}
    _, labels, estimates = zip(*rows, strict=True)
    x = np.asarray(estimates)
    y = np.asarray(labels)[:, None]
    return {
        "contacts": len(rows),
        "mines": int(y.sum()),
        "mean": x.mean(0).round(5).tolist(),
        "brier": ((x - y) ** 2).mean(0).round(5).tolist(),
    }


def run(paths, layers=None):
    torch.set_num_threads(1)
    load()
    search = RacePlayer(*(ROOT / name for name in FILES)).actor.search
    rows = []
    n = 0
    for n, game in enumerate(games(paths, layers), 1):
        rows.extend(score(search, *game))
    if not n:
        raise ValueError("empty dataset")
    print(n, "games. Sequence, adjusted sequence, contact, adjusted contact")
    print("all", summary(rows))
    print("age >= 80", summary([r for r in rows if r[0] >= 80]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--layers",
        type=Path,
        nargs=6,
        metavar=("tempo", "parent", "balanced", "quiet", "finish", "attack"),
    )
    run(**vars(parser.parse_args()))
