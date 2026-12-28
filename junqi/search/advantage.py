"""Compare fixed moves by paired differences on common, masked continuations."""

from math import isfinite

import torch

from junqi._engine import counterattacks, raids
from junqi.envs.game import BASES, CAMPS
from junqi.search.balanced import assignments
from junqi.search.confirm import values
from junqi.search.evidence import ORIGINS
from junqi.search.paired import advance
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening

WORLDS = 8
# Columns 0–5 are public move attributes. The common samples give the raid
# rate (6), battle outcomes (7–9), senior vs mine/bomb (10–11), exchange
# estimates (12–14), four value predictions (15–18) and terminal reward (19).
WIDTH = 20
RAID = 6
PROPOSAL = "advantage"
CHECK = "advantage-check"


def shortlist(v, guard, dist):
    if guard.danger or guard.forced or v.quiet >= 24 or len(v.actions) < 2:
        return None
    i, j = sorted(range(len(dist)), key=lambda k: -dist[k])[:2]
    if dist[j] < 0.075 or dist[i] == dist[j]:
        return None
    actions = (v.actions[i], v.actions[j])
    if any(m[1] in BASES for m in actions):
        return None
    if not set(actions) <= choices(v, guard=guard):
        return None
    proof = Defence(v, guard)
    if proof.check(actions, 3, False):
        return None
    # Conservatively keep even a possible defence commitment. A switch is
    # never permitted to override a rescue on the preceding public prefix.
    if proof.alternatives(actions[1]):
        return None
    return actions


@torch.no_grad()
def features(actor, v, ev, pred, dist, actions, tag=PROPOSAL):
    """The caller supplies only a player's view and quantities derived from it."""
    from junqi.search.tree import Simulation

    try:
        draws = assignments(v, ev, pred, tag=tag, count=WORLDS)
    except ArithmeticError:
        # No complete quota-balanced batch, so keep the frozen choice.
        return None
    data = []
    for i, j in actions:
        rank = v.board[i]
        data.append(
            [
                dist[v.actions.index((i, j))],
                float(j in CAMPS),
                float(7 <= rank <= 9),
                float(rank == 1),
                float(rank == 10),
                float(j < 10),
            ]
            + [0.0] * (WIDTH - 6)
        )
    worlds, sims = [], []
    for ranks in draws:
        initial = opening(v)
        for token, rank in zip(ORIGINS, ranks, strict=True):
            initial[token] = -rank
        now = list(v.board)
        for cell, token in ev.at.items():
            now[cell] = initial[token]
        worlds.append(now)
        for row, m, risk in zip(
            data, actions, raids(now, v.quiet, actions), strict=True
        ):
            sim = Simulation(initial, v.history)
            sim.move(m)
            sims.append(sim)
            row[RAID] += risk / WORLDS
            result = sim.history[-1][3]
            if result:
                row[6 + result] += 1 / WORLDS
            row[10] += int(now[m[1]] == -11 and 7 <= v.board[m[0]] <= 9) / WORLDS
            row[11] += int(now[m[1]] == -10 and 7 <= v.board[m[0]] <= 9) / WORLDS
    costs = counterattacks(v.board, worlds, actions, actor.search.material)
    for row, (gain, local, full) in zip(data, costs, strict=True):
        row[12:15] = [gain, local, full]
    # Only the opponent reply and own follow-up have teacher labels.
    # All later moves and every value estimate use the original networks.
    replies = actor.search.replies
    for ply in range(1, 9):
        if ply > 1:
            advance(replies if replies is not None and ply <= 3 else actor, sims)
        if ply in (1, 2, 4, 8):
            idx = {1: 15, 2: 16, 4: 17, 8: 18}[ply]
            for k, score in enumerate(values(actor, sims)):
                data[k % 2][idx] += score / WORLDS
    for k, sim in enumerate(sims):
        if sim.game.is_terminal():
            data[k % 2][19] += sim.game.get_rewards()[0] / WORLDS
    return [b - a for a, b in zip(*data, strict=True)]


def model(coef, margin):
    if len(coef) != WIDTH or not all(isfinite(x) and abs(x) <= 4 for x in coef):
        raise ValueError("invalid advantage weights")
    if not 0 <= margin < 1:
        raise ValueError("invalid advantage margin")
    return tuple(coef), margin


def score(coef, x):
    return sum(w * f for w, f in zip(coef, x, strict=True))


def captures_commander(v, guard, move):
    """The bomb removes a proved commander and reveals the enemy flag."""
    i, j = move
    return v.board[i] == 10 and guard.known.get(j) == {9}


def skips_capture(v, guard, actions):
    return captures_commander(v, guard, actions[0]) and not captures_commander(
        v, guard, actions[1]
    )


def reconsider(actor, v, ev, pred, guard, dist, params, *, keep_capture=False):
    actions = shortlist(v, guard, dist)
    if not actions:
        return dist
    # Only preserve the incumbent's decision. Never generate a bomb attack
    # here or bypass a rescue, even with a unique supported target rank.
    if keep_capture and skips_capture(v, guard, actions):
        return dist
    coef, margin = params
    for tag in (PROPOSAL, CHECK):
        x = features(actor, v, ev, pred, dist, actions, tag)
        if x is None or x[RAID] > 0 or score(coef, x) <= margin:
            return dist
    out = list(dist)
    i, j = map(v.actions.index, actions)
    out[i], out[j] = out[j], out[i]
    return out
