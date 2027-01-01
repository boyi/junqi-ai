"""Play against 140, verify rotated trajectories and recheck masked decisions."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import process_time

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import front_cover as policy
from junqi.search.handoff import State
from scripts import cost_trial, handoff_trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match


def possible(base, model, own, f, h):
    mem = Memory(own, 0, f)
    for event in h:
        s, i, j = event[:3]
        if (
            not s
            and policy.eligible(mem.board, mem.moved, (i, j))
            and policy.offer(base, model, mem.decision(), (i, j))
        ):
            return True
        mem.push(event)
    return False


class Record(policy.Player):
    selected = None

    def change(self, v, q):
        if self.selected:
            raise ValueError("repeated intervention")
        self.selected = len(v.history), q
        return super().change(v, q)


@torch.no_grad()
def run(g, *, model):
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    info = {k: g[k] for k in cost_trial.KEYS}
    own = private_setup(b, 0)
    if not possible(base, model, own, f, h):
        return info
    line, y, agents, opposite = games.verified(
        b, f, lambda: (Record(base, model), base)
    )
    proposal = agents[0].selected
    if proposal != opposite[0].selected:
        raise ValueError("proposal changed across physical seats")
    if not proposal:
        if line != h:
            raise ValueError("spurious divergence")
        return dict(info, blocked=True)
    t, q = proposal
    if (
        line[:t] != h[:t]
        or tuple(h[t][1:3]) != q.attack
        or tuple(line[t][1:3]) != q.camp
    ):
        raise ValueError("different first fork")
    v = reconstruct(own, 0, f, h[:t])
    inputs = list(match.test_views(v, f, h[:t]))
    agent = policy.Player(base, model)
    start = process_time()
    match.verify_choice(agent, inputs, None, (q.camp, State(decided=True)))
    duration = process_time() - start
    if len(inputs) != 2 or q != policy.offer(base, model, v, q.attack):
        raise ValueError("wrong public input")
    return dict(
        info,
        edits=[(t, q.attack, q.camp)],
        suffix=line[t:],
        score=y,
        risk=q.risk,
        seconds=duration / 2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("heads", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    head = json.loads(a.heads.read_text())["full"]
    games.write(
        a.output, a.workers, partial(run, model=head), handoff_trial.source(a.paths)
    )
