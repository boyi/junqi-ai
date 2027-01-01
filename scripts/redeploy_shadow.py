"""Host-only checks. Only aggregate counters are reported for volunteer games."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import advance140, front_cover, interpose, paired_reserve, regroup
from scripts import cost_stress, redeploy_audit
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.reexposure_audit import human


class Resume:
    """Only replay the agreed public prefix. Both players start without plans."""

    def __init__(self, player, h):
        self.player = player
        self.prefix = tuple(rotate(tuple(e[1:3]), e[0]) for e in h)

    def step(self, own, side, first, events, pending):
        if len(events) < len(self.prefix):
            return rotate(self.prefix[len(events)], side), None
        return self.player.step(own, side, first, events, pending)


def stress(base, risk, v, f, h, q):
    boards = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16813)
    if len(boards) != 12:
        raise ValueError("missing substitutions")
    out = Counter()
    for b in boards:
        _, y = cost_stress.play(base, b, f, h, q.attack)
        out.update(draws=1, attack=y)
        for mode in ("camp", "develop"):

            def make(name=mode):
                return Resume(regroup.Player(base, risk, name), h), Resume(base, h)

            line, z, *_ = games.verified(b, f, make)
            if line[: len(h)] != h:
                raise ValueError("different public prefix")
            out[mode] += z
            out[mode + "_changes"] += tuple(line[len(h)][1:3]) != q.attack
            out[mode + "_improve"] += z > y
            out[mode + "_decline"] += z < y
    return out


@torch.no_grad()
def tally(base, risk, records, *, simulate=False):
    totals = Counter()
    for b, f, h in records:
        totals["games"] += 1
        for side, who in enumerate(("computer", "human")):
            board, first, path = games.orient(b, f, h, side)
            c = redeploy_audit.count({"board": board, "first": first, "events": path})
            for key, value in c.items():
                totals[who + "_" + key] += value
        own = private_setup(b, 0)
        mem = Memory(own, 0, f)
        for t, e in enumerate(h):
            if not e[0]:
                prefix = h[:t]
                v = mem.decision()
                m, post = base.step(own, 0, f, prefix)
                if post == advance140.State():
                    shelter = interpose.Shelter(base)
                    change = shelter.change(v, m)
                    if change:
                        totals["shelter"] += 1
                        totals["shelter_same"] += tuple(e[1:3]) == m
                        match.verify_choice(
                            shelter,
                            match.test_views(v, f, prefix),
                            None,
                            (change, post),
                        )
                    q = front_cover.offer(base, risk, v, m)
                    if q:
                        totals["risk"] += 1
                        for mode in ("camp", "develop"):
                            bot = regroup.Player(base, risk, mode)
                            answer = bot.step(own, 0, f, prefix)
                            match.verify_choice(
                                bot, match.test_views(v, f, prefix), None, answer
                            )
                            totals[mode + "_offered"] += answer[0] != m
                        if simulate:
                            totals.update(stress(base, risk, v, f, prefix, q))
            mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    player = challenge140.load()[1].player
    match.ev.web.player = player
    head = json.loads(a.policy.read_text())["full"]
    print(
        json.dumps(
            tally(player, head, human(a.folder), simulate=a.simulate), sort_keys=True
        )
    )
