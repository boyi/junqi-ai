"""Compare exit decisions with 181, an unconditional guard and the referee."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import encircle, mine_guard, unblock
from scripts import mine_guard_rival, route_variants, unblock_scan
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged
from scripts.reexposure_match import verify_choice
from scripts.replan_eval import summary


def candidate(unconditional, cls=unblock.Player):
    return cls(encircle.Player(games.ev.web.player), unconditional=unconditional)


class Observed(unblock.Player):
    def __init__(self, base, **kw):
        super().__init__(base, **kw)
        self.starts = []
        self.before = None

    def entry(self, v, old):
        pool = super().entry(v, old)
        if pool and unblock.vacates(v, old):
            self.before = old
        return pool

    def step(self, own, seat, first, h, pending=None):
        self.before = None
        m, post = super().step(own, seat, first, h, pending)
        if self.before is not None:
            if not isinstance(post, mine_guard.Pending) or post.move != rotate(m, seat):
                raise ValueError("missing plan")
            self.starts.append((len(h), self.before, pending, post))
        return m, post


def signals(g, indices):
    own = private_setup(g["board"], 0)
    h = g["events"]
    for k in indices:
        v = reconstruct(own, 0, g["first"], h[:k])
        old = tuple(h[k][1:3])
        if not unblock.choices(v, old):
            raise ValueError("not a possible intervention")
        accept, votes = unblock.read(games.ev.web.player.actor, v, full=True)
        if unblock.read(games.ev.web.player.actor, v)[0] != accept:
            raise ValueError("shortcut changed decision")
        yield {"ply": k, "accept": accept, "votes": vars(votes) if votes else None}


def verify(g, start, unconditional):
    k, old, before, post = start
    v = post.root
    if post.move not in unblock.choices(v, old):
        raise ValueError("uncovered defence")
    player = candidate(unconditional)
    for b in route_variants.draws(v, 12, 18201):
        inputs = list(unchanged(v, b, g["first"], g["events"][:k]))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        verify_choice(player, inputs, before, (post.move, post))


@torch.no_grad()
def run(row, *, split, unconditional):
    result = {"key": row["key"], "base": row["base"], "score": row["base"]}
    if "game" not in row:
        return result
    g = row["game"]
    b, f, h = g["board"], g["first"], g["events"]
    if not unconditional:
        result["signals"] = list(signals(g, row["opportunities"]))
        if not any(item["accept"] for item in result["signals"]):
            return result
    other = games.ev.web.player if split == "past" else mine_guard_rival.Rival()
    if g["proof"]:
        base = mine_guard.Player(encircle.Player(games.ev.web.player), recheck=True)
        h, y, *_ = games.verified(b, f, lambda: (base, other))
        if y != row["base"]:
            raise ValueError("failed 181 control")
        g = dict(g, events=h)
    line, score, a, z = games.verified(
        b, f, lambda: (candidate(unconditional, Observed), other)
    )
    if a[0].starts != z[0].starts:
        raise ValueError("different plan on opposite seat")
    if not a[0].starts:
        if line != h or score != row["base"]:
            raise ValueError("different game before any intervention")
        return result
    first = a[0].starts[0]
    k, old, _, post = first
    if (
        k not in row["opportunities"]
        or line[:k] != h[:k]
        or tuple(h[k][1:3]) != old
        or tuple(line[k][1:3]) == old
    ):
        raise ValueError("wrong divergence")
    if not unconditional and not any(
        item["ply"] == k and item["accept"] for item in result["signals"]
    ):
        raise ValueError("missing evidence")
    verify(g, first, unconditional)
    # Only the referee can label the actual arriving rank, after both games.
    game = Game(b, f)
    for e in h[:k]:
        game.step(tuple(e[1:3]))
    arrival = h[k - 1][2]
    gate = post.root.board.index(12) - 5
    return dict(
        result,
        score=score,
        ply=k,
        old=old,
        new=post.move,
        engineer=game.get_global_state()[0][arrival] == -1,
        breach=k + 1 < len(h) and h[k + 1][1:4] == [arrival, gate, 1],
        count=len(a[0].starts),
        suffix=line[k:],
    )


def report(rows, split):
    unblock_scan.validate(rows, split)
    changed = [r for r in rows if "ply" in r]
    print(
        len(rows),
        "roles",
        len(changed),
        "changed",
        sum(r["count"] for r in changed),
        "times",
    )
    for r in changed:
        print(*r["key"], r["ply"], r["engineer"], r["breach"], r["base"], r["score"])
    print(
        summary(
            [r["score"] for r in rows],
            [r["base"] for r in rows],
            8 if split == "past" else 4,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("past", "rival", "fresh"))
    p.add_argument("scan", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--unconditional", action="store_true")
    a = p.parse_args()
    with a.scan.open() as f:
        rows = list(map(json.loads, f))
    unblock_scan.validate(rows, a.split)
    fn = partial(run, split=a.split, unconditional=a.unconditional)
    games.write(a.output, a.workers, fn, rows)
    with a.output.open() as f:
        report(list(map(json.loads, f)), a.split)
