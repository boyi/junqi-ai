"""Compare early bomb deployment against a safe waiting move, using only View."""

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models.contrast import worlds
from junqi.models.staging import LIMIT, Contact, features, outcomes, targets
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.pursuit import continue_games, screen
from junqi.search.tree import Simulation, estimates

MODES = ("paired", "risk", "withdraw")


def restore(payload):
    mode = payload["mode"]
    if mode not in MODES:
        raise ValueError("unknown bomb staging policy")
    if mode == "withdraw":
        if set(payload) != {"mode"}:
            raise ValueError("withdrawal uses only the frozen rank model")
        return mode, None
    net = Contact()
    net.load_state_dict(payload["model"])
    return mode, net.eval()


def eligible(mode, v, move):
    if mode == "withdraw":
        i, j = move
        return (
            len(v.history) < LIMIT
            and v.board[i] == 10
            and v.board[j] == -13
            and j not in BASES
        )
    return bool(targets(v, move))


def risk(prob):
    _, enemy, own, high, _ = prob
    low = enemy + own
    return low >= 0.20 and low - high >= 0.10


def alternatives(v, move, prior, *, withdraw):
    """Only play to an empty square. Require the bomb to be out of immediate reach."""
    g = Guard(v, Evidence(v.history))
    source = move[0]
    options = []
    for i, j in v.actions:
        if v.board[j] or j in BASES:
            continue
        if withdraw:
            if i != source:
                continue
            bomb = j
        else:
            if v.board[i] == 10:
                continue
            bomb = source
        if any(y == bomb for _, y in moves(after(g.possible, i, j), 1)):
            continue
        options.append((i, j))
    safe = screen(v, move, options) if options else set()
    return [
        v.actions[k]
        for k in sorted(range(len(v.actions)), key=lambda k: -prior[k])
        if v.actions[k] in safe
    ]


def margins(actor, v, actions):
    """Same 16 learned and 16 flat rank assignments for the two actions."""
    sims = []
    for _, initial in worlds(actor.search, v, tag="stage070"):
        for action in actions:
            s = Simulation(initial, v.history)
            if s.decision() != v:
                raise ValueError("staging sample changed the observation")
            s.move(action)
            sims.append(s)
    values = []
    for ply in range(2, 9):
        continue_games(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            x = list(estimates(actor.search, sims))
            values.append([b - a for a, b in zip(x[::2], x[1::2], strict=True)])
    return torch.tensor(values).reshape(2, 2, 16).mean(2).tolist()


def accept(values):
    return all((a + b) / 2 > 0.02 for a, b in zip(*values, strict=True))


def likelihood(actor, v, move):
    ev = Evidence(v.history)
    origin = ev.at[move[1]]
    return sum(
        -b[origin] <= 4
        for source, b in worlds(actor.search, v, tag="bomb069", count=32)
        if source == 0
    )


@torch.no_grad()
def report(actor, v, move, prior):
    mode, net = actor.search.staging
    if not eligible(mode, v, move):
        return None
    info = {"moves": [move], "use": False}
    try:
        if mode == "withdraw":
            n = likelihood(actor, v, move)
            info["count"] = n
            if n < 24:
                return info
        else:
            p = outcomes(net(features(actor.search, v, move)[None]))[0].tolist()
            info["prob"] = p
            if not risk(p):
                return info
        choices = alternatives(v, move, prior, withdraw=mode == "withdraw")
        if not choices:
            return info
        info["moves"].append(choices[0])
        if mode == "paired":
            info["values"] = margins(actor, v, info["moves"])
            if not accept(info["values"]):
                return info
    except ArithmeticError:
        info["unavailable"] = True
        return info
    info["use"] = True
    return info


def reconsider(actor, v, scores, prior):
    move = v.actions[scores.index(max(scores))]
    plan = report(actor, v, move, prior)
    if not plan or not plan["use"]:
        return scores
    return [float(m == plan["moves"][1]) for m in v.actions]
