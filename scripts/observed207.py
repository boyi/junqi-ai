"""Private replay only. Output aggregates, never the board or a human continuation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.clock207 import read
from junqi.models.flag_signal import draws
from junqi.search import race207 as policy
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def trial(base, nets, *args, gate=False):
    seat = args[1]
    before, state = base.step(*args)
    p = policy.Player(base, nets, gate=gate)
    after, post = p.step(*args)
    return rotate(before, seat), rotate(after, seat), state, post, p.change


class Resume:
    def __init__(self, bot, h, side):
        self.bot = bot
        self.h = h
        self.side = side

    def step(self, own, seat, f, h, state):
        if len(h) < len(self.h):
            item = self.h[len(h)]
            if item[0] != self.side:
                raise ValueError("different turn")
            return rotate(item[1:3], seat ^ self.side), None
        return self.bot.step(own, seat, f, h, state)


def outcomes(base, nets, b, f, h, v, moves):
    """Only machines act from this point. The human's later moves are unavailable."""
    seen = set()
    for a in [b, *draws(v, 6, 20700 + len(h))]:
        if tuple(a) in seen:
            continue
        group = "simulated_original" if not seen else "simulated_sample"
        seen.add(tuple(a))
        scores = []
        for change, move in enumerate(moves):

            def make(change=change):
                bot = policy.Player(base, nets) if change else base
                return Resume(bot, h, 0), Resume(base, h, 1)

            line, y, *_ = games.verified(a, f, make)
            if line[: len(h)] != h or tuple(line[len(h)][1:3]) != move:
                raise ValueError("inconsistent initial decision")
            scores.append(int(2 * y))
        yield f"{group}_{scores[0]}_{scores[1]}"
        if len(seen) == 3:
            break


def count(base, nets, b, f, h, *, simulate=False):
    own = private_setup(b, 0)
    mem = Memory(own, 0, f)
    a, t, line = games.orient(b, f, h, 1)
    totals = Counter(games=1)
    for k, e in enumerate(h):
        if not e[0]:
            totals["decisions"] += 1
            v = mem.decision()
            old = tuple(e[1:3])
            if policy.eligible(v, old):
                totals["recorded_quiet"] += 1
                if policy.choose(v, old, nets):
                    totals["recorded_offer"] += 1
            if any(policy.eligible(v, m) for m in v.actions):
                totals["eligible"] += 1
                result = trial(base, nets, own, 0, f, h[:k])
                if trial(base, nets, private_setup(a, 1), 1, t, line[:k]) != result:
                    raise ValueError("different private decision")
                if result[0] != result[1]:
                    totals["changed"] += 1
                    restricted = trial(base, nets, own, 0, f, h[:k], gate=True)
                    if (
                        trial(
                            base, nets, private_setup(a, 1), 1, t, line[:k], gate=True
                        )
                        != restricted
                    ):
                        raise ValueError("different gate decision")
                    if restricted[0] != restricted[1]:
                        if restricted != result or not policy.at_gate(v, restricted[1]):
                            raise ValueError("gate introduced a different move")
                        totals["gate"] += 1
                    if simulate:
                        totals.update(outcomes(base, nets, b, f, h[:k], v, result[:2]))
        mem.push(e)
    totals["affected"] = int(totals["changed"] > 0)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = challenge191.load()[1].player
    nets = read(args.weights)
    result = Counter()
    for b, f, h in human(args.folder):
        result.update(count(base, nets, b, f, h, simulate=args.simulate))
    print(json.dumps(result, sort_keys=True))
