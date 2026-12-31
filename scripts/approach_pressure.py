"""Verify the 112 four-turn cover against every first reply on resampled armies."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.search import approach
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.flank_trial import seats


def starts(row, tempo, parent, run):
    forks = {(g["first"], g["side"]): g for g in parent["games"]}
    games = {(g["first"], g["side"]): g for g in run["games"]}
    if len(games) != len(run["games"]):
        raise ValueError("duplicate game")
    for f, p, b, events, _, _ in seats(row, tempo):
        branch = games.pop((f, p), None)
        if not branch:
            continue
        before = forks.get((f, p))
        if before:
            events = events[: before["trace"][0]["t"]] + before["line"]["events"]
        t = branch["trace"][0]["t"]
        if events[t][:3] != [0, *branch["trace"][0]["old"]]:
            raise ValueError("invalid departure")
        events = events[:t] + branch["line"]["events"]
        for step in branch["trace"]:
            k = step["t"]
            if events[k][:3] != [0, *step["move"]]:
                raise ValueError("invalid recorded move")
            if step["depth"] == 4:
                yield reconstruct(private_setup(b, 0), 0, f ^ p, events[:k]), step
    if games:
        raise ValueError("invalid seat")


def examine(actor, v, step, balanced):
    a = choose(actor, v)
    q = approach.decide(actor, v, a, balanced=balanced)
    if (
        not isinstance(q.pending, approach.Cover)
        or list(a) != step["old"]
        or list(q.move) != step["move"]
        or list(q.threat) != step["threat"]
    ):
        raise ValueError("different intervention")
    cell = v.history[-1][2]
    ranks = Defence(v).guard.known[cell]
    samples = survey(v, cell, ranks)
    if len(samples) != 3 * len(ranks):
        raise ValueError("missing compatible armies")
    counts = Counter(roots=1, samples=len(samples))
    seen = {}
    for board, game in samples:
        game.move(q.move)
        if game.game.is_terminal():
            if game.game.get_rewards()[0] < 0:
                raise ArithmeticError("immediate loss")
            counts["terminal"] += 1
            continue
        for reply in game.game.get_legal_actions():
            counts["first"] += 1
            s = Simulation(board, v.history)
            s.move(q.move)
            s.move(rotate(reply, 1))
            if s.game.is_terminal():
                if s.game.get_rewards()[0] < 0:
                    raise ArithmeticError("lost to first reply")
                continue
            u = s.decision()
            if u not in seen:
                old = choose(actor, u)
                answer = approach.decide(actor, u, old, q.pending, balanced=balanced)
                masks = approach.project(q.pending, u)
                if not approach.held(u, masks, answer.move, 3):
                    raise ArithmeticError("missing three-turn continuation")
                if answer.pending.remaining != 2 or answer.pending.masks != masks:
                    raise ArithmeticError("inconsistent continuation")
                seen[u] = answer.move
                counts["views"] += 1
                counts["changed"] += int(answer.move != old)
            s.move(seen[u])
            if s.game.is_terminal():
                if s.game.get_rewards()[0] < 0:
                    raise ArithmeticError("lost after continuation")
                continue
            for attack in s.game.get_legal_actions():
                counts["second"] += 1
                if u.board[attack[1]] == 12:
                    raise ArithmeticError("flag can be taken")
                # Check blockade as well. The whole prefix restores the
                # no-combat clock before the referee tests the terminal state.
                z = Simulation(board, s.history)
                z.move(rotate(attack, 1))
                if z.game.is_terminal() and z.game.get_rewards()[0] < 0:
                    raise ArithmeticError("lost to second reply")
    return counts


def run(base, tempo, parent, trial, paths, balanced=False):
    torch.set_num_threads(1)
    actor = load_actor(base)
    counts = Counter()
    for (n, row), t, c, r in zip(
        grouped(paths), records(tempo), records(parent), records(trial), strict=True
    ):
        if any(z["n"] != n or z["key"] != row["key"] for z in (t, c, r)):
            raise ValueError("wrong layout")
        if r["games"]:
            for v, step in starts(row, t, c, r):
                counts.update(examine(actor, v, step, balanced))
                print(n + 1, step["t"] + 1, counts, flush=True)
    print("complete", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "tempo", "parent", "trial"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--balanced", action="store_true")
    run(**vars(p.parse_args()))
