"""Confirm 151's ordinary rescues from the two direct afterstates."""

from dataclasses import dataclass

import torch

from junqi.search import settle

paired = settle.paired


def urgent(hits, count):
    """Stop as soon as no remaining reply can change the majority decision."""
    n = 0
    for k, hit in enumerate(hits, 1):
        n += int(hit)
        if 2 * n >= count:
            return True
        if 2 * (n + count - k) < count:
            return False
    raise ValueError("incomplete emergency screen")


def contacts(actor, v, q, boards):
    # When the direct test failed, only the reply to the old move matters.
    # Neither the simulated board nor the other move is available to the actor.
    step = paired.policy(actor)
    for b in boards:
        sim = settle.search.Simulation(b, v.history)
        if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
            raise ValueError("wrong root")
        sim.move(q.old)
        if sim.game.is_terminal():
            yield False
        else:
            m, _ = step(sim.decision(), 1, settle.search.DEPTH, False, q.extra)
            sim.move(m)
            yield settle.tempo.capture(sim.prefix[1], q.old[1])


@dataclass
class Direct:
    nets: object
    models: list
    seed: int = settle.search.SEED

    @torch.no_grad()
    def __call__(self, actor, v, q):
        before, after = settle.tempo.routes(v, q)
        if before < after:
            return False
        if settle.direct(self.models, v, q) <= 0:
            worlds = paired.sample(actor, self.nets, v, seed=self.seed)
            if len(worlds) != paired.COUNT:
                raise ValueError("missing emergency draws")
            if not urgent(contacts(actor, v, q, worlds), len(worlds)):
                return False
        return settle.tempo.Contact(self.nets, self.models, self.seed)(actor, v, q)
