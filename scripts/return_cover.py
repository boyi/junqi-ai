"""Independent diagnostic. Can a bomb prevent a fourth-reply loss to an exposed marshal?"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import approach, siege
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from scripts import formation_eval, return_eval
from scripts.assault_search import safe_replacement
from scripts.flag_probe_trial import choose, play


def protection(actor, v, old):
    """Require both a common losing line and a playable four-reply defence."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if not v.history or v.board[old[1]] or v.quiet >= 69 or 10 not in v.board:
        return None
    _, _, j, outcome, *_ = v.history[-1]
    if j < 30 or outcome not in (0, 1):
        return None
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or g.known.get(j) != {9}:
        return None
    if not d.check([old], 3, True) or not siege.prove(v, d, old, 4, False):
        return None
    options = [
        a
        for a in choices(v, guard=g) - g.hangs - {old}
        if v.board[a[0]] == 10 and not v.board[a[1]]
    ]
    prior = neural_prior(actor, v)
    for a in sorted(options, key=lambda x: (-prior[v.actions.index(x)], x)):
        if safe_replacement(v, old, a, d) and approach.held(v, d.masks, a, 4):
            return approach.Cover(v, a, tuple(d.masks), 3)
    return None


@dataclass(frozen=True)
class Pending:
    cover: approach.Cover


class Trial:
    """Keep 119's active plans. After a switch, play out the certificate exactly once."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor
        self.change = None

    @torch.no_grad()
    def step(self, own, side, first, events, state=None):
        if isinstance(state, Pending):
            v = reconstruct(own, side, first, events)
            choice = approach.resume(self.actor, v, choose(self.actor, v), state.cover)
            pending = Pending(choice.pending) if choice.pending else None
            return rotate(choice.move, side), pending
        move, post = self.base.step(own, side, first, events, state)
        if self.change is not None or state is not None or post is not None:
            return move, post
        v = reconstruct(own, side, first, events)
        old = rotate(move, side)
        if cover := protection(self.actor, v, old):
            self.change = (len(events) + 1, old, cover.move)
            return rotate(cover.move, side), Pending(cover)
        return move, post


def screen(actor, own, first, events):
    """Check all original proposals. Active commitments can only suppress a change."""
    mem = Memory(own, 0, first)
    eligible = []
    for i, e in enumerate(events, 1):
        if not e[0] and not e[3]:
            old = tuple(e[1:3])
            if plan := protection(actor, mem.decision(), old):
                eligible.append((i, old, plan.move))
        mem.push(e)
    return eligible


def compare(base, r, eligible):
    b, f, h = r["board"], r["first"], r["events"]
    runs = []
    for side in (0, 1):
        trial = Trial(base)
        line, score = play(trial, b, f, side)
        runs.append((trial.change, line, score))
    if runs[0] != runs[1]:
        raise ValueError("seat disagreement")
    change, line, score = runs[0]
    if change is None:
        if (line, score) != (h, r["score"]):
            raise ValueError("control changed")
        return None
    ply, old, new = change
    t = ply - 1
    if (
        change not in eligible
        or line[:t] != h[:t]
        or h[t][1:3] != list(old)
        or line[t][1:3] != list(new)
        or return_eval.result(b, f, line) != score
    ):
        raise ValueError("unexpected defensive change")
    return {"ply": ply, "old": old, "new": new, "events": line, "score": score}


@torch.no_grad()
def run(source, group, output):
    formation_eval.setup119()
    base = formation_eval.player
    data, version = return_eval.rows(source, group)
    if version != "119":
        raise ValueError("expected 119 controls")
    before, after = [], []
    checks = changes = 0
    with output.open("x") as out:
        for i, r in enumerate(data, 1):
            before.append(r["score"])
            after.append(r["score"])
            own = private_setup(r["board"], 0)
            eligible = screen(base.actor, own, r["first"], r["events"])
            if not eligible:
                continue
            checks += 1
            line = compare(base, r, eligible)
            if line:
                changes += 1
                after[-1] = line["score"]
            print(i, eligible, line and line["ply"], before[-1], after[-1], flush=True)
            print(
                json.dumps({"game": i, "eligible": eligible, "line": line}),
                file=out,
                flush=True,
            )
    print(
        group,
        len(data),
        checks,
        changes,
        sum(before),
        sum(after),
        return_eval.replan_eval.summary(after, before, 4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("group", choices=tuple(return_eval.SCHEDULE))
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
