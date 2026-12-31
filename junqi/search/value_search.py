"""Compare leaving, waiting and relocating in the player's information set."""

from typing import NamedTuple

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models import exposure, position_net, position_value
from junqi.search import bomb_plan, counter, recall, sortie
from junqi.search.conversion import arms
from junqi.search.evidence import Evidence
from junqi.search.paired import advance
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation

MODES = ("lines", "direct", "summary", "wait8")
DRAWS = 16
GAIN = 0.02
candidate = sortie.candidate


class Estimate(NamedTuple):
    risk: float
    net: float
    gain: tuple[float, ...]
    early: float
    late: float


class Change(NamedTuple):
    move: tuple[int, int]
    reason: str
    comparison: Estimate


def load(risk, weights):
    return exposure.load(risk), position_net.load(weights)


def leaf(nets, sims, size):
    """Only the root player's observation is visible to the value network."""
    features, indexes = [], []
    cache = {}
    value = torch.empty((len(nets), len(sims)))
    for k, s in enumerate(sims):
        if s.game.is_terminal():
            value[:, k] = (1 + s.game.get_rewards()[0]) / 2
        else:
            if s.game.current_player() != 1:
                raise ValueError("expected opponent to reply")
            if s.prefix not in cache:
                board, _, quiet = s.game.get_observation(0)
                cache[s.prefix] = len(features)
                features.append(position_value.features(board, s.history, quiet))
            indexes.append((k, cache[s.prefix]))
    if features:
        score, _ = position_net.predict(
            nets, torch.tensor(features, dtype=torch.float32)
        )
        dst, src = zip(*indexes, strict=True)
        value[:, list(dst)] = score[:, list(src)]
    return value.reshape(len(nets), -1, size).mean(1)


@torch.no_grad()
def forecast(actor, nets, v, moves):
    check(v)
    if not moves or any(m not in v.actions or v.board[m[1]] for m in moves):
        raise ValueError("expected legal quiet moves")
    ev = Evidence(v.history, stable_sampling=True)
    sims = []
    try:
        boards = list(arms(actor.search, v, ev, "position-102", DRAWS))
    except ArithmeticError:
        return
    if len(boards) != DRAWS:
        return
    for b in boards:
        for move in moves:
            s = Simulation(b, v.history)
            if s.game.is_terminal() or s.decision() != v:
                raise ValueError("inconsistent hypothetical observation")
            s.move(move)
            sims.append(s)
    values = []
    for ply in range(2, 14):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (5, 13):
            values.append(leaf(nets, sims, len(moves)))
    return tuple(values)


def choose(old, moves, scores, q):
    """Require agreement across training seeds and both search horizons."""
    early, late = (s[:, 1:] - s[:, :1] for s in scores)
    gains = (early + late) / 2
    mean = gains.mean(0)
    valid = (mean >= GAIN) & (gains.min(0).values > 0)
    valid &= (early.mean(0) > 0) & (late.mean(0) > 0)
    if not valid.any():
        return
    k = int(mean.masked_fill(~valid, -torch.inf).argmax())
    move = moves[k + 1]
    stats = Estimate(
        q.risk,
        q.net,
        tuple(gains[:, k].tolist()),
        float(early[:, k].mean()),
        float(late[:, k].mean()),
    )
    return Change(move, "wait" if move[0] != old[0] else "relocate", stats)


@torch.no_grad()
def consider(actor, v, old, models, modes):
    check(v)
    if not set(modes) <= set(MODES):
        raise ValueError("unknown value policy")
    risk, values = models
    first = sortie.consider(actor, v, old, risk, ["instant"]).get("instant")
    if not first:
        return {}
    out = {}
    q = first.comparison
    if "wait8" in modes and q.net <= sortie.MAX_RETURN:
        out["wait8"] = first
    moves = [old, *sortie.options(actor, v, old, Defence(v))]
    if moves[1] != first.move:
        raise ValueError("inconsistent safe alternatives")
    for mode in modes:
        if mode == "wait8":
            continue
        if mode == "lines":
            scores = forecast(actor, values["contact"], v, moves)
            if scores is None:
                continue
        else:
            nets = values["basic" if mode == "summary" else "contact"]
            x = torch.tensor(
                [position_value.encode(v, m) for m in moves], dtype=torch.float32
            )
            score, _ = position_net.predict(nets, x)
            scores = score, score
        pick = choose(old, moves, scores, q)
        if pick:
            out[mode] = pick
    return out


def decide(actor, models, v, state=bomb_plan.EMPTY, *, mode="lines"):
    check(v)
    _, ref, _ = recall.decide(actor, v, state.defence)
    if state == bomb_plan.EMPTY and ref.kind == "base":
        pick = consider(actor, v, ref.move, models, [mode]).get(mode)
        if pick:
            return ref, pick.move, bomb_plan.State(counter.EMPTY, True), pick
    return ref, ref.move, bomb_plan.State(ref.state, state.used), None


class PositionPlayer(recall.RecallPlayer):
    def __init__(self, base, risk, weights):
        super().__init__(base)
        self.models = load(risk, weights)

    def step(self, own, side, first, events, state=bomb_plan.EMPTY):
        v = reconstruct(own, side, first, events)
        _, move, nxt, _ = decide(self.actor, self.models, v, state)
        return rotate(move, side), nxt
