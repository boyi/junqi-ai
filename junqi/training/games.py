"""Synchronous complete games for training and paired evaluation."""

from collections import defaultdict
from dataclasses import dataclass, field

import torch

from junqi.agents.baselines import rule
from junqi.envs.game import BOARD, RULES, Memory, View, private_setup, rotate, view
from junqi.models.policy import encode


@dataclass
class Decision:
    view: View
    ply: int
    index: int
    logp: float
    value: float
    probs: list


@dataclass
class Table:
    game: int
    initial: list
    first: int
    players: tuple[str, str]
    events: list = field(default_factory=list)
    traces: tuple = field(default_factory=lambda: ([], []))
    result: tuple | None = None

    def record(self):
        return dict(
            game=self.game,
            rules=RULES,
            board=BOARD,
            initial=self.initial,
            first=self.first,
            players=self.players,
            events=self.events,
            result=self.result,
        )


def draw_opponent(rng, pool):
    u = rng.random()
    if u < 0.60:
        return "current"
    if u < 0.85:
        return rng.choice(pool[-4:]) if pool else "current"
    if u < 0.95:
        return rng.choice(pool[:-4]) if len(pool) > 4 else "current"
    return "rule"


@torch.no_grad()
def play(tables, actors, rng, device="cpu", critic=None, sample=False):
    """Only decisions labeled 'current' enter the learner's trajectories."""
    from junqi._engine import Batch

    env = Batch([(t.initial, t.first) for t in tables])
    memories = [[Memory(private_setup(t.initial, p), p, t.first) for p in (0, 1)] for t in tables]
    active = list(range(len(tables)))
    while active:
        choices, groups = {}, defaultdict(list)
        for i, (p, obs, actions) in zip(active, env.decisions(active)):
            t = tables[i]
            name = t.players[p]
            if name == "random":
                choices[i] = rng.choice(actions)
                continue
            hist = memories[i][p].history
            if name == "rule":
                v = view(p, obs, actions, hist[-2:])
                choices[i] = rotate(v.actions[rule(v)], p)
                continue
            history = actors[name].encoder.history is not None or actors[name].informed
            prefix = hist if history else hist[-12:] if actors[name].prior is not None else ()
            groups[name].append((i, p, view(p, obs, actions, prefix)))
        for name, group in groups.items():
            actor = actors[name]
            inputs = encode(
                [g[2] for g in group],
                actor.encoder.history is not None,
                tactical=actor.prior is not None,
                informed=actor.informed,
            ).on(device)
            logits = actor(inputs)
            probs = logits.softmax(1)
            if hasattr(actor, "search"):
                if name == "current" and critic is not None:
                    raise ValueError("search is a frozen opponent only")
                for j, (_, _, v) in enumerate(group):
                    prior = probs[j, : len(v.actions)]
                    prior[:] = prior.new_tensor(actor.search.refine(actor, v, prior.tolist()))
            if sample:
                selected = torch.multinomial(probs, 1).flatten()
            else:
                selected = probs.argmax(1) if hasattr(actor, "search") else logits.argmax(1)
            collect = name == "current" and critic is not None
            if collect:
                values = critic(inputs).tolist()
                logps = logits.log_softmax(1).gather(1, selected[:, None]).flatten().tolist()
                probs = probs.tolist()
            for j, ((i, p, v), k) in enumerate(zip(group, selected.tolist())):
                t = tables[i]
                choices[i] = rotate(v.actions[k], p)
                if collect:
                    t.traces[p].append(
                        Decision(
                            v, len(t.events), k, logps[j], values[j], probs[j][: len(v.actions)]
                        )
                    )
        results = env.step([(i, choices[i]) for i in active])
        for i, (event, result) in zip(active, results):
            tables[i].events.append(event)
            for m in memories[i]:
                m.push(event)
            tables[i].result = result
        active = [i for i in active if tables[i].result is None]
    return tables
