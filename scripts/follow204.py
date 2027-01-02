"""Post-hoc test of refreshing the cover on the second move in example two."""

import argparse
from pathlib import Path

from junqi._engine import Game, coverage_status

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import bomb_cover204 as policy
from junqi.search.advance140 import State
from scripts.certificate204 import examples
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix


def case():
    (b, f, h), _, m, _ = list(examples())[1]
    game = Game(b, f)
    for e in h:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("bad prefix")
    # C1 takes J1 instead of playing the rush. The event is public.
    h = [*h, game.step(m), game.step((10, 45))]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    return b, f, h, v


def choices(v):
    d = policy.Defence(v)
    for m in v.actions:
        if v.board[m[1]]:
            continue
        if coverage_status(v.board, d.masks, v.quiet, m, 3, 65000) is not True:
            continue
        answers = policy.cover(d, m)
        if answers:
            yield policy.Plan(State(), v, m, answers)


class FixedMove(policy.Player):
    def __init__(self, plan):
        super().__init__(player())
        self.plan = plan

    def step(self, own, seat, first, h, pending):
        if len(h) == len(self.plan.root.history):
            if reconstruct(own, seat, first, h) != self.plan.root:
                raise ValueError("different information set")
            return rotate(self.plan.move, seat), self.plan
        return super().step(own, seat, first, h, pending)


def play(plan):
    b, f, h, _ = case()

    def match():
        return Prefix(FixedMove(plan), h, 0), Prefix(player(), h, 1)

    line, y, *_ = games.verified(b, f, match)
    if line[: len(h)] != h or line[len(h)][1:3] != list(plan.move):
        raise ValueError("wrong intervention")
    print(plan.move, len(plan.answers), y, len(line), ending(b, f, line), flush=True)
    return {"move": plan.move, "score": y, "events": line}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    plans = list(choices(case()[-1]))
    print([item.move for item in plans], flush=True)
    games.write(args.out, args.workers, play, plans)
