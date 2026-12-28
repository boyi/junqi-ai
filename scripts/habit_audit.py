"""Rebuild series priors and first divergences from private setups and public events."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

import torch

from junqi.audit_tactics import inspect_game
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.army import transcript
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.habits import Habit
from junqi.search.rescue import Defence
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.habit_series import learn
from scripts.rescue_replay import screened
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def alternative(r, side):
    """Search for an indistinguishable *completed* game, favoring changed mines.

    Only the referee reconstructs alternative initial states. Require the
    same legal events, public combat outcomes, flag announcements and result.
    """
    obs = transcript(private_setup(r["initial"], side), side, r["first"], r["events"])
    options = Evidence(obs.history).options
    b = r["initial"]
    ranks = b[::-1] if side else [-x for x in b]
    candidates = [
        (i, j)
        for i, j in combinations(ORIGINS, 2)
        if ranks[i] != ranks[j] and ranks[i] in options[j] and ranks[j] in options[i]
    ]
    for i, j in sorted(candidates, key=lambda pair: all(ranks[k] != 11 for k in pair)):
        changed = b.copy()
        a, c = rotate((i, j), side)
        changed[a], changed[c] = b[c], b[a]
        other = dict(r, initial=changed)
        try:
            replay(other)
        except ValueError:
            continue
        return other, 11 in (ranks[i], ranks[j])
    return None


def choose(actor, v, rng):
    return best(v, invariant(actor, v, rng))


def score(row, side):
    return 0.5 if row["result"][0] == 2 else float(row["result"][0] == side)


def divergence(a, b, new, old, priors, rng):
    if a["events"] == b["events"]:
        return None
    t = next(i for i, (e, f) in enumerate(zip(a["events"], b["events"])) if e != f)
    side = a["events"][t][0]
    if a["players"][side] != "new":
        a, b = b, a
    v = decision(a, t)
    if v != decision(b, t):
        raise ValueError("different observations before first divergence")
    new.search.habit = priors[a["lane"]]
    moves = [choose(model, v, rng) for model in (old, new)]
    if moves != [rotate(r["events"][t][1:3], side) for r in (b, a)]:
        raise ValueError("could not reproduce both decisions")
    return {
        "games": [b["game"], a["game"]],
        "p": side,
        "t": t,
        "moves": moves,
        "prior": new.search.habit.rate,
        "before": score(b, side),
        "after": score(a, side),
    }


def inspect_alert(actor, v, m):
    def baseline(x):
        return actor.search.baseline_move(actor, x)

    proof = Defence(v)
    info = proof.alternatives(baseline(v), baseline)
    if info:
        depth, reason, held = info
        if depth == 1:
            held = proof.check(sorted(held), 2, True) or held
        if m in held and not held - proof.guard.hangs:
            return reason
    return "unresolved"


@torch.no_grad()
def audit(rows, new, old):
    if len(rows) != 32:
        raise ValueError("incomplete series")
    priors = [Habit() for _ in range(4)]
    stats = {k: Counter() for k in ("old", "new")}
    checks, danger, changes, alerts = Counter(), [], [], []
    rng = Random(71309)
    for j in range(8):
        board = rows[4 * j : 4 * j + 4]
        after = [None] * 4
        for seat, r in enumerate(board):
            side = r["players"].index("new")
            lane = seat ^ (j % 4)
            if (
                r["game"] != 4 * j + seat + 1
                or r["initial"] != board[0]["initial"]
                or r["first"] != seat % 2
                or side != seat // 2
                or lane != r["lane"]
            ):
                raise ValueError("incomplete color or initiative swap")
            new.search.habit = priors[lane]
            for player in ("new", "old"):
                stats[player].update(inspect_game(r, player, deep=True))
            turns = [i for i, e in enumerate(r["events"]) if e[0] == side]
            t = turns[len(turns) // 2]
            if choose(new, decision(r, t), rng) != rotate(r["events"][t][1:3], side):
                raise ValueError(f"masked midgame decision changed in game {r['game']}")
            checks["current"] += 1
            mem = Memory(private_setup(r["initial"], side), side, r["first"])
            for i, e in enumerate(r["events"]):
                if e[0] == side:
                    v = mem.decision()
                    m = rotate(e[1:3], side)
                    proof = Defence(v)
                    issue = screened(v, m, checks, proof)
                    if issue:
                        danger.append([r["game"], i, m, issue[0], sorted(issue[1])])
                    if (
                        m in proof.guard.hangs
                        and proof.guard.allowed - proof.guard.hangs
                    ):
                        alerts.append([r["game"], i, m, inspect_alert(new, v, m)])
                mem.push(e)
            after[lane] = learn(new.search, r, side)
            if (
                abs(r["prior"] - priors[lane].rate) > 1e-6
                or abs(r["next"] - after[lane].rate) > 1e-6
            ):
                raise ValueError("previous game state mismatch")
            other = alternative(r, side)
            if other:
                changed, mine = other
                if learn(new.search, changed, side) != after[lane]:
                    raise ValueError("a previous hidden piece changed today's prior")
                checks["previous"] += 1
                checks["previous_mine"] += int(mine)
        for first in (0, 1):
            x = divergence(board[first], board[first + 2], new, old, priors, rng)
            if x:
                changes.append(x)
        priors = after
    return {
        "stats": stats,
        "checks": checks,
        "danger": danger,
        "changes": changes,
        "alerts": alerts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    models = load_actor(args.candidate), load_actor(args.old)
    for path in args.paths:
        result = audit(list(records(path)), *models)
        print(
            json.dumps(dict(group=path.parent.name, file=path.name, **result)),
            flush=True,
        )
