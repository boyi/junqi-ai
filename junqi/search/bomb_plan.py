"""Spend at most one intervention per seat. Keep 096's contingent defence."""

from typing import NamedTuple

import torch

from junqi._engine import moves
from junqi.envs.game import reconstruct, rotate
from junqi.models import reply_graph
from junqi.models.bomb_value import COLUMNS, Estimate, expectation, panel, predict
from junqi.search import counter, recall
from junqi.search.bomb_choice import Pair, offer
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.sampling import supported
from junqi.search.sequence import covered

MODES = ("conditioned", "public", "short", "graph")
MARGIN = 0.04


class State(NamedTuple):
    defence: counter.State = counter.EMPTY
    used: bool = False


EMPTY = State()


class Pick(NamedTuple):
    move: tuple[int, int]
    comparison: Estimate
    reason: str


def exposed(v, pair: Pair):
    """Veto a retreat exposing another valuable defender to the same enemy."""
    check(v)
    j = pair.bomb[1]
    a, b = pair.keep
    known = supported(Evidence(v.history))
    if b == j:
        return any(combat(v.board[a], r) == 2 for r in known[j])
    if not covered(v, pair.bomb, pair.keep, known):
        return True
    army = list(v.board)
    army[a], army[b] = 0, army[a]
    strongest = max((r for r in known[j] if 2 <= r <= 9), default=0)
    if not strongest:
        return False
    army[j] = -strongest
    for i, k in moves(army, 1):
        if i != j or not (army[k] == 1 or 5 <= army[k] < strongest):
            continue
        after = army.copy()
        after[k], after[i] = after[i], 0
        if not any(y == k and after[x] >= strongest for x, y in moves(after, 0)):
            return True
    return False


def choice(v, old, pair, x, weights, mode):
    if mode not in MODES:
        raise ValueError("bad variant")
    keep = old == pair.bomb
    if old not in pair:
        raise ValueError("need the reference move")
    if mode == "short":
        early, late = expectation(x)[-2:].tolist()
        score = Estimate((early + late) / 2, 0.0, early, late)
    else:
        score = predict(weights[mode], x)
    if (-score.gap if keep else score.gap) <= MARGIN + score.spread:
        return
    if keep and exposed(v, pair):
        return
    return Pick(pair.keep if keep else pair.bomb, score, "keep" if keep else "spend")


def consider(actor, v, old, weights, modes):
    pair = offer(actor, v, old)
    picks = {}
    if pair:
        panels = {}
        for mode in modes:
            graph = mode == "graph"
            if graph not in panels:
                model = weights["response"] if graph else None
                panels[graph] = panel(actor, v, pair, old, model)
            x = panels[graph]
            if x and (pick := choice(v, old, pair, x, weights, mode)):
                picks[mode] = pick
    return picks


def decide(actor, weights, v, state=EMPTY, *, mode="conditioned"):
    check(v)
    _, ref, _ = recall.decide(actor, v, state.defence)
    if state == EMPTY and ref.kind == "base":
        pick = consider(actor, v, ref.move, weights, [mode]).get(mode)
        if pick:
            return ref, pick.move, State(ref.state, True), pick
    return ref, ref.move, State(ref.state, state.used), None


def load(path, graph=None, response=None):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["columns"] != COLUMNS or set(state["models"]) != {"conditioned", "public"}:
        raise ValueError("incompatible value model")
    weights = state["models"]
    if (graph is None) != (response is None):
        raise ValueError("need both graph and response weights")
    if graph is not None:
        weights["graph"] = load(graph)["conditioned"]
        weights["response"] = reply_graph.load(response)
    return weights


class BombPlayer(recall.RecallPlayer):
    def __init__(self, path, weights, *, graph=None, response=None):
        super().__init__(path)
        self.weights = load(weights, graph, response)
        self.mode = "graph" if graph else "conditioned"

    def step(self, own, side, first, events, state=EMPTY):
        v = reconstruct(own, side, first, events)
        _, move, next_state, _ = decide(
            self.actor, self.weights, v, state, mode=self.mode
        )
        return rotate(move, side), next_state
