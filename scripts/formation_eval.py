"""Cross both initiatives with two physical seats. Referee-only ranks stay offline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import load, reverse
from junqi.duel import paired_ci
from junqi.formation_pool import WEB, mixture
from scripts import formation_arena as arena
from scripts.flag_probe_trial import play

RIVALS = (*WEB, "advanced", "random")


def scenarios(seed, count, pools, split):
    if (
        not isinstance(pools, dict)
        or not pools
        or {"web", "plain", "random", "rule", "current"}.intersection(pools)
        or count <= 0
        or count % 4
        or split not in ("test", "dev")
    ):
        raise ValueError("invalid comparison")
    methods = {"web": WEB, **{name: mixture(rows) for name, rows in pools.items()}}
    seen = set()
    history = {
        name: arena.sample(
            arena.stream(seed, ("memory", name)), arms, "train", 512, seen
        )
        for name, arms in methods.items()
    }
    rng = arena.stream(seed, "rival")
    rivals = [
        arena.sample(rng, [RIVALS[k % 4]], split, 1, seen)[0] for k in range(count)
    ]
    armies = {
        name: arena.sample(arena.stream(seed, ("eval", name)), arms, split, count, seen)
        for name, arms in methods.items()
    }
    return history, rivals, armies


def audit(history, armies):
    """Opening rank predictions use previous formations, never the new target."""
    h = np.asarray(history)
    mode = np.stack([(h == r).sum(0) for r in range(1, 13)]).argmax(0) + 1
    a = np.asarray(armies)
    flag = np.argmax(a == 12, axis=1)
    guards = np.take_along_axis(a, flag[:, None] + [-5, -1, 1], axis=1)
    return {
        "exact": (a == mode).sum(1).mean(),
        "front": (a[:, :5] == 1).sum(1).mean(),
        "support": (a[:, 5:10] == 10).sum(1).mean(),
        "ring": (guards == 11).all(1).mean(),
        "strong_wing": (a[:, [0, 4]] >= 6).any(1).mean(),
    }


def verify(a, b):
    winner, reason = a["result"]
    expected = winner ^ 1 if winner != 2 else 2
    if (
        b["first"] != 1 - a["first"]
        or b["players"] != a["players"][::-1]
        or b["initial"] != [-x for x in a["initial"][::-1]]
        or tuple(b["result"]) != (expected, reason)
        or [tuple(e) for e in a["events"]] != [reverse(e) for e in b["events"]]
    ):
        raise ValueError("rotation changed a game")


def opening_losses(board, events):
    """Referee-only diagnostic, after play. Count each piece at most once."""
    alive = board.copy()
    low = attacking = 0
    for side, i, j, outcome, _, _ in events[:40]:
        attack, defense = alive[i], alive[j]
        own, enemy = (defense, -attack) if side else (attack, -defense)
        if outcome == 3 and own == 10 and 1 <= enemy <= 5:
            low += 1
            attacking += int(side == 0)
        alive[i] = 0
        if outcome == 3:
            alive[j] = 0
        elif outcome != 2:
            alive[j] = attack
    return board.count(1) - alive.count(1), low, attacking


def fast_block(job):
    name, boards = job
    scores = []
    losses = []
    for reader in ("plain", name):
        games = arena.play_batch(boards, reader)
        swapped = arena.play_batch(boards, reader, True)
        for a, b in zip(games, swapped, strict=True):
            verify(a, b)
        scores.append([arena.points(a) for a in games])
        losses.append([opening_losses(a["initial"], a["events"]) for a in games])
    return name, scores, losses


def setup119():
    global player
    torch.set_num_threads(1)
    player = load()[1].player


def match(job):
    n, name, board, first = job
    line, score = play(player, board, first, 0)
    if play(player, board, first, 1) != (line, score):
        raise ValueError("119 changed after rotation")
    return {
        "n": n,
        "name": name,
        "board": board,
        "first": first,
        "events": line,
        "score": score,
    }


def boards(own, rivals):
    return [[-x for x in b[::-1]] + a for a, b in zip(own, rivals, strict=True)]


def summary(scores, seed, losses):
    for name, rows in scores.items():
        for label, s in rows.items():
            x = np.asarray(s)
            print("early", name, label, np.mean(losses[name][label], axis=0).round(5))
            diff = x - np.asarray(scores["web"][label])
            print(
                name,
                label,
                *[int((x == v).sum()) for v in (1, 0.5, 0)],
                round(x.mean(), 5),
                round(diff.mean(), 5),
                np.round(paired_ci(diff, seed), 5),
                flush=True,
            )


def run(pools, output, count, workers, seed, split, strong, base):
    cfg = json.loads(pools.read_text())
    history, rivals, armies = scenarios(seed, count, cfg, split)
    sets = {name: boards(own, rivals) for name, own in armies.items()}
    for name, own in armies.items():
        print(name, audit(history[name], own), flush=True)
    losses = {
        name: {label: [] for label in (("061",) if strong else ("plain", "familiar"))}
        for name in sets
    }
    if strong:
        jobs = (
            (n, name, group[n], first)
            for n in range(count)
            for name, group in sets.items()
            for first in (0, 1)
        )
        scores = {name: {"061": []} for name in sets}
        with (
            output.open("x") as out,
            ProcessPoolExecutor(workers, initializer=setup119) as pool,
        ):
            for row in pool.map(match, jobs):
                scores[row["name"]]["061"].append(row["score"])
                losses[row["name"]]["061"].append(
                    opening_losses(row["board"], row["events"])
                )
                print(json.dumps(row), file=out, flush=True)
    else:
        jobs = (
            (name, group[i : i + 32])
            for i in range(0, count, 32)
            for name, group in sets.items()
        )
        scores = {name: {"plain": [], "familiar": []} for name in sets}
        with (
            output.open("x") as out,
            ProcessPoolExecutor(
                workers, initializer=arena.setup, initargs=(base, history)
            ) as pool,
        ):
            for name, (plain, aware), (a, b) in pool.map(fast_block, jobs):
                losses[name]["plain"].extend(a)
                losses[name]["familiar"].extend(b)
                scores[name]["plain"].extend(plain)
                scores[name]["familiar"].extend(aware)
            json.dump(
                {
                    "seed": seed,
                    "split": split,
                    "config": cfg,
                    "scores": scores,
                    "losses": losses,
                },
                out,
            )
    summary(scores, seed, losses)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pools", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--strong", action="store_true")
    p.add_argument("--base", type=Path, default=Path("junqi/web/tactic061.pt"))
    run(**vars(p.parse_args()))
