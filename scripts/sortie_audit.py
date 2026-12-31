"""Replay changed and unchanged seats and count losses of the original officer."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.envs.game import CAMPS, private_setup, reconstruct
from junqi.models.policy import load_actor
from junqi.search import sortie, value_search
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.bomb_audit import branches
from scripts.exposure_rows import labels
from scripts.recall_trial import report
from scripts.sequence_audit import replay


def casualties(board, events, officer):
    b = list(board)
    lost = 0
    for p, i, j, k, *_ in events:
        if k == 3 or k == (1 if p else 2):
            cell = j if p else i
            lost += int(7 <= b[cell] <= 9)
            if cell == officer:
                officer = None
        if officer == i:
            officer = j
        if k == 3:
            b[j] = 0
        elif k in (0, 1, 4):
            b[j] = b[i]
        b[i] = 0
    return int(officer is None), lost


def metrics(board, events, score, src, cost):
    result = {0.0: 1, 0.5: 2, 1.0: 0}[score]
    lost, net = labels(board, events, result, cost)
    out = Counter(immediate=lost, net=net)
    for n in (2, 8, 16):
        target, total = casualties(board, events[: n + 1], src)
        out[f"original_{n}"] = target
        out[f"officers_{n}"] = total
    return out


def audit(base, source, parent, main, trial, mode, deep):
    actor = load_actor(base)
    cost = actor.search.material
    left, right = [], []
    old, new, edits = Counter(), Counter(), Counter()
    before, after = Counter(), Counter()
    for (_, row), a, b, r in zip(
        grouped([source]), records(parent), records(main), records(trial), strict=True
    ):
        first, last = [], []
        for (f, p), board, ref, alt, z in branches(row, a, b, r, mode):

            def check(line, board=board, turn=f ^ p):
                return replay(board, turn, line["events"], line["score"], [], deep)

            stats = check(ref)
            before.update(stats)
            after.update(check(alt) if alt else stats)
            first.append(ref["score"])
            last.append((alt or ref)["score"])
            if not alt:
                continue
            t = z["t"]
            v = reconstruct(private_setup(board, 0), 0, f ^ p, ref["events"][:t])
            m = tuple(z["old"])
            move = tuple(z["move"])
            if not sortie.candidate(v, m) or move not in sortie.options(
                actor, v, m, Defence(v)
            ):
                raise ValueError("invalid replacement")
            s = Simulation(board, v.history)
            if s.decision() != v:
                raise ValueError("invalid observation")
            state = s.game.get_global_state()[0]
            edits[z["mode"]] += 1
            edits["left_camp"] += int(m[0] in CAMPS)
            for out, line in [(old, ref), (new, alt)]:
                out.update(
                    metrics(state, line["events"][t:], line["score"], m[0], cost)
                )
        left.append(first)
        right.append(last)
    if not left:
        raise ValueError("empty contest")
    report(left, right, labels=("096", mode))
    d = np.asarray(right).mean(1) - np.asarray(left).mean(1)
    samples = np.random.default_rng(10172).choice(d, (20000, len(d))).mean(1)
    print(
        "paired difference pp",
        np.round(100 * np.array([d.mean(), *np.quantile(samples, [0.025, 0.975])]), 4),
    )
    print("096", before)
    print(mode, after)
    print("edits", edits)
    print("before", old)
    print("after", new)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "source", "parent", "main", "trial"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--mode", choices=sortie.MODES + value_search.MODES, default="horizon"
    )
    p.add_argument("--deep", action="store_true")
    audit(**vars(p.parse_args()))
