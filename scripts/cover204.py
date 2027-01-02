"""Full-game, two-seat replay of every game that can trigger the four-turn guard."""

import argparse
from pathlib import Path

from junqi.envs.game import rotate
from junqi.models.flag_signal import draws
from junqi.search import bomb_cover204 as policy
from scripts import archive204, fresh204
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


class Trace(policy.Player):
    def __init__(self):
        super().__init__(player())
        self.changes = []

    def step(self, own, seat, first, h, pending=None):
        m, post = super().step(own, seat, first, h, pending)
        if isinstance(post, policy.Plan):
            if rotate(m, seat) != post.move:
                raise ValueError("wrong committed move")
            self.changes.append((len(h), pending, post))
        return m, post


def check(k, pending, plan, b, f, line):
    v = plan.root
    for a in [b, *draws(v, 2, 20400 + k)]:
        for args in unchanged(v, a, f, line[:k]):
            m, state = policy.Player(player()).step(*args, pending)
            if rotate(m, args[1]) != plan.move or state != plan:
                raise ValueError("different decision or fallback in an identical view")


def run(job):
    key, b, f, h, y, triggers = job
    line, z, left, right = games.verified(b, f, lambda: (Trace(), player()))
    changes = left[0].changes
    if changes != right[0].changes:
        raise ValueError("different public defence after rotation")
    if not changes:
        if h != line or z != y:
            raise ValueError("unexplained change")
    else:
        k = changes[0][0]
        if k not in triggers or h[:k] != line[:k] or h[k] == line[k]:
            raise ValueError("wrong intervention")
    for change in changes:
        check(*change, b, f, line)
    data = [(k + 1, plan.move, len(plan.answers)) for k, _, plan in changes]
    print(key, triggers, y, z, data, len(line), ending(b, f, line), flush=True)
    return {"key": key, "before": y, "score": z, "changes": data, "events": line}


def select(source):
    total = trials = 0
    for job in source:
        _, b, f, h, _ = job
        total += 1
        times = []
        for k, v, old in archive204.decisions(b, f, h):
            if policy.screening(v, old):
                trials += 1
                if policy.danger(v, old):
                    times.append(k)
        if times:
            yield (*job, times)
    print("perspectives", total, "screened", trials, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    source = (
        archive204.sources(args.source)
        if args.archive
        else (job for job, _ in fresh204.read(args.source))
    )
    games.write(args.out, args.workers, run, list(select(source)))
