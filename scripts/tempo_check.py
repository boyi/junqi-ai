"""Recheck the frozen one-retry policy against two opponents from the opening."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import regroup
from scripts import column_games, cost_trial, regroup_trial, riposte_trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.check_draws import choose


def frozen(path):
    head = json.loads(path.read_text())["full"]
    digest = sha256(json.dumps(head, sort_keys=True).encode()).hexdigest()
    if digest != "fd209d05c3ec1dbf0d8875448cd02cbefb3589293df9bc6a26f02c0d162c86a2":
        raise ValueError("changed risk model")
    return head


def source(paths, *, group=games.RECHECK):
    if len(paths) == 1:
        for g in games.stream(paths[0]):
            if g["group"] != group[0]:
                raise ValueError("expected the held-out schedule")
            for side in (0, 1):
                yield match.role(g, side)
    else:
        if group != games.RECHECK:
            raise ValueError("expected a single 171 schedule")
        for path, tag in zip(paths, match.OLD, strict=True):
            for g in column_games.source([path], True, (tag,)):
                yield match.role(g, 0)


class Legacy:
    """The 061 opponent from flag_probe_trial.play, using the same masked API."""

    def step(self, own, seat, first, events, pending):
        v = reconstruct(own, seat, first, events)
        return rotate(choose(games.ev.web.player.actor, v), seat), None


class Trace(regroup.Player):
    def __init__(self, base, head):
        super().__init__(base, head, "develop", True)
        self.decisions = []

    def first(self, v, q):
        a = super().first(v, q)
        self.decisions.append((len(v.history), q.attack, a))
        return a

    def retry(self, watch, v, m):
        a = super().retry(watch, v, m)
        self.decisions.append((len(v.history), m, a))
        return a


def audit(agent, own, first, control, line, decisions):
    """Replay the unmodified player on compatible private observations in both seats."""
    if not decisions:
        if control != line:
            raise ValueError("unlogged divergence")
        return
    if len(decisions) > 2:
        raise ValueError("too many interventions")
    t, old, move = decisions[0]
    if (
        line[:t] != control[:t]
        or tuple(control[t][1:3]) != old
        or (not move and line != control)
    ):
        raise ValueError("incorrect first fork")
    before = None
    for k, (p, attack, a) in enumerate(decisions):
        if line[p][0] or tuple(line[p][1:3]) != (a or attack):
            raise ValueError("incorrect played move")
        h = line[:p]
        v = reconstruct(own, 0, first, h)
        if k and (not before.watch or before.watch.due(v) != attack):
            raise ValueError("unrelated retry")
        watch = regroup.Watch(v, attack, a) if not k and a else None
        post = regroup.State(decided=True, watch=watch)
        regroup_trial.verify(agent, v, first, h, before, (a or attack, post))
        before = post


@torch.no_grad()
def run(g, *, head, opponent=None):
    info = {k: g[k] for k in cost_trial.KEYS}
    info["base"] = g["score"]
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    if not riposte_trial.possible(base, head, own, f, h):
        return info
    opp = (
        opponent
        if opponent is not None
        else (Legacy() if g["group"] in match.OLD else base)
    )
    line, score, players, opposite = games.verified(
        b, f, lambda: (Trace(base, head), opp)
    )
    choices = players[0].decisions
    if choices != opposite[0].decisions:
        raise ValueError("the seat changed the intervention")
    audit(regroup.Player(base, head, "develop", True), own, f, h, line, choices)
    if line == h:
        return dict(info, blocked=True)
    return dict(info, decisions=choices, suffix=line[choices[0][0] :], score=score)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("controls", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--press",
        dest="group",
        action="store_const",
        const=games.PRESS,
        default=games.RECHECK,
    )
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, head=frozen(a.model)),
        source(a.controls, group=a.group),
    )
