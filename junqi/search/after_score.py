"""Average the same afterstate network over matched, private-view simulations."""

import torch

from junqi.agents.inference import Player, probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.models.after_value import AfterValue, encode
from junqi.search import protected
from junqi.search.conversion import arms, candidates
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.protected import capture_safe
from junqi.search.tree import Simulation

WIDTH = 61


def options(v, old):
    result = candidates(v, old, screen=capture_safe, extended=True)
    return sorted(result[1]) if result else []


def observation(sim):
    """The action was ours. Never export the opponent's next private decision."""
    if sim.game.is_terminal():
        return [0.0] * WIDTH + [(1 + sim.game.get_rewards()[0]) / 2]
    b, _, q = sim.game.get_observation(0)
    return encode(b, sim.history, q) + [-1.0]


@torch.no_grad()
def draw(actor, v, actions):
    """One row per action, one column per sampled army. Identical observations share features."""
    check(v)
    if not actions or any(m not in v.actions for m in actions):
        raise ValueError("expected legal moves")
    ev = Evidence(v.history, stable_sampling=True)
    boards = [
        b
        for tag in ("convert", "convert-check")
        for b in arms(actor.search, v, ev, tag, 16)
    ]
    if len(boards) != 32:
        raise ValueError("incomplete draws")
    states = []
    for m in actions:
        cache = {}
        row = []
        for b in boards:
            s = Simulation(b, v.history)
            if s.game.is_terminal() or s.decision() != v:
                raise ValueError("inconsistent public prefix")
            s.move(m)
            key = s.prefix[0], s.game.result()
            if key not in cache:
                cache[key] = observation(s)
            row.append(cache[key])
        states.append(row)
    return torch.tensor(states, dtype=torch.float32)


def values(net, states):
    labels = states[..., -1]
    estimate = net.score(states[..., :-1])
    return torch.where(labels >= 0, labels, estimate).mean(-1)


def restore(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != "093":
        raise ValueError("wrong checkpoint")
    result = []
    for state in checkpoint["models"]:
        net = AfterValue(WIDTH)
        net.load_state_dict(state)
        result.append(net.eval())
    if len(result) != 3:
        raise ValueError("expected three seeds")
    return result


def pick(old, actions, predictions):
    """Keep a move only when all seeds agree and the mean gain clears 0.03."""
    delta = predictions[:, 1:] - predictions[:, :1]
    valid = (delta.min(0).values > 0) & (delta.mean(0) >= 0.03)
    if not valid.any():
        return old
    return actions[int(delta.mean(0).masked_fill(~valid, -torch.inf).argmax())]


@torch.no_grad()
def plans(actor, v, old, models):
    """Reuse 092 conversions. Use estimated values only for other certified captures."""
    result = {name: (old, None) for name in models}
    actions = options(v, old)
    if not actions:
        return result
    incumbent = protected.select(old, protected.reports(actor, v, old))
    if incumbent != old:
        return {name: (incumbent, "secure") for name in models}
    try:
        states = draw(actor, v, [old, *actions])
    except ArithmeticError:
        return result
    for name, nets in models.items():
        estimates = torch.stack([values(net, states) for net in nets])
        move = pick(old, actions, estimates)
        if move != old:
            index = actions.index(move) + 1
            result[name] = move, estimates[:, [0, index]].tolist()
    return result


class ValuePlayer(Player):
    def __init__(self, path, checkpoint):
        super().__init__(path)
        self.nets = restore(checkpoint)

    def distribution(self, own, side, first, events):
        v = reconstruct(own, side, first, events)
        prior = probabilities(self.actor, v)
        old = v.actions[prior.index(max(prior))]
        move, _ = plans(self.actor, v, old, {"value": self.nets})["value"]
        scores = prior if move == old else [float(m == move) for m in v.actions]
        return dict(zip((rotate(m, side) for m in v.actions), scores, strict=True))
