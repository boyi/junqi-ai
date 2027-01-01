"""Was the attacking loss after an actual chase predictable and avoidable locally?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct
from junqi.search import chase_intent, pursuit, pursuit_trap
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from scripts.reexposure_audit import human


def evidence(v, action):
    i, j = action
    g = Guard(v, Evidence(v.history))
    outcomes = {combat(v.board[i], r) for r in g.known[j]}
    clean = [
        m
        for m in v.actions
        if m in g.allowed and not v.board[m[1]] and not conceded(g, m)
    ]
    alternatives = pursuit.screen(v, action, clean) if clean else set()
    return Counter(
        losses=1,
        certain=outcomes == {2},
        might_win=bool({1, 4} & outcomes),
        flag_possible=j in g.known and 12 in g.known[j],
        urgent=bool(g.danger or g.forced),
        officer=v.board[i] >= 5,
        against_pursuer=j == v.history[-1][2],
        quiet=bool(clean),
        screened=bool(alternatives),
    )


def review(player, b, f, h, m, reply):
    env = Game(b, f)
    for event in h:
        if env.step(tuple(event[1:3])) != event:
            raise ValueError("wrong prefix")
    e = env.step(m)
    if e[3]:
        raise ValueError("expected quiet move")
    if env.is_terminal() or tuple(reply[1:3]) not in env.get_legal_actions():
        return Counter()
    if env.step(tuple(reply[1:3])) != reply or env.is_terminal():
        return Counter()
    own = private_setup(b, 0)
    prefix = h + [e, reply]
    v = reconstruct(own, 0, f, prefix)
    a, _ = player.step(own, 0, f, prefix)
    stats = Counter(replayed=1)
    if env.step(a)[3] == 2:
        stats.update(evidence(v, a))
    return stats


@torch.no_grad()
def audit(base, items):
    players = {"base": base, "adaptive": chase_intent.Adaptive(base)}
    results = {name: Counter() for name in players}
    for b, f, h in items:
        own = private_setup(b, 0)
        for t, e in enumerate(h[:-1]):
            if e[0] or e[3] or h[t + 1][3]:
                continue
            v = reconstruct(own, 0, f, h[:t])
            old = tuple(e[1:3])
            if not pursuit_trap.prevent(base.actor, v, old):
                continue
            g = Guard(v, Evidence(v.history))
            if tuple(h[t + 1][1:3]) not in pursuit_trap.traps(g, old):
                continue
            for name, player in players.items():
                m, _ = player.step(own, 0, f, h[:t])
                if name == "base" and m != old:
                    raise ValueError("different reference")
                results[name].update(review(player, b, f, h[:t], m, h[t + 1]))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    opts = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(challenge140.load()[1].player, human(opts.folder))))
