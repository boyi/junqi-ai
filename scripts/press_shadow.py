"""Only report aggregate public follow-ups and masked proposals on the host."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import advance140, front_cover, press, riposte, tempo_cover
from scripts import reexposure_games as games
from scripts import regroup_trial, tempo_check
from scripts.reexposure_audit import human


def contact(h):
    """First senior attack for this seat. Never credit its successor on a cell."""
    if not h or h[0][0] or not h[0][3]:
        raise ValueError("expected an attack")
    out = Counter(attacks=1, won=int(h[0][3] == 1))
    if not out["won"]:
        return out
    spot = h[0][2]
    for s, i, j, c, *_ in h[1 : press.DEPTH]:
        if s and j == spot and c in (1, 3):
            return out
        if not s and i == spot:
            if c in (2, 3):
                return out
            if c in (1, 4):
                out["follow"] = 1
                return out
            spot = j
    return out


@torch.no_grad()
def scan(base, risk, model, own, first, h, *, shadow):
    mem = Memory(own, 0, first)
    counts = Counter()
    for t, event in enumerate(h):
        if not event[0]:
            v = mem.decision()
            if not counts["attacks"] and riposte.valid(v.board, tuple(event[1:3])):
                counts.update(contact(h[t:]))
            if shadow:
                prefix = h[:t]
                m, state = base.step(own, 0, first, prefix)
                if state == advance140.State() and front_cover.offer(base, risk, v, m):
                    counts["offers"] += 1
                    for key, agent in (
                        ("guard", tempo_cover.Player(base, risk)),
                        ("policy", press.Player(base, risk, model)),
                        ("initiative", press.Initiative(base, risk)),
                    ):
                        pair = agent.step(own, 0, first, prefix)
                        regroup_trial.verify(agent, v, first, prefix, None, pair)
                        counts[key] += pair[0] != m
        mem.push(event)
    return counts


def tally(base, risk, model, records):
    counts = Counter()
    for b, f, h in records:
        counts["games"] += 1
        for s, name in enumerate(("computer", "human")):
            board, first, path = games.orient(b, f, h, s)
            totals = scan(
                base, risk, model, private_setup(board, 0), first, path, shadow=not s
            )
            counts.update({name + "_" + k: v for k, v in totals.items()})
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    games.ev.web.player = base
    print(
        json.dumps(
            tally(
                base,
                tempo_check.frozen(a.policy),
                json.loads(a.model.read_text()),
                human(a.folder),
            ),
            sort_keys=True,
        )
    )
