"""Compare 181 with 180, replacing one player at a time against frozen 140."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search import encircle
from junqi.search import mine_guard as mg
from scripts import encircle_scan, encircle_trial, route_variants
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged

BATCHES = {
    "past": encircle_trial.BATCHES["past"] + games.ENCIRCLE,
    "fresh": games.MINE_GUARD,
}


def roles(paths, split):
    for name, path in zip(BATCHES[split], paths, strict=True):
        for g in games.stream(path):
            if g["group"] != name:
                raise ValueError("batch mismatch")
            for side in (0, 1):
                yield match.role(g, side)


def screen(own, first, h, *, all_arrivals=False):
    """Overestimate triggers. Commitments can suppress, never create the first one."""
    mem = Memory(own, 0, first)
    for k, e in enumerate(h):
        m = tuple(e[1:3])
        if (
            k
            and not e[0]
            and not e[3]
            and mg.exposed(mem.board, m, mem.quiet, h[k - 1][2])
            and mg.options(mem.decision(), m, all_arrivals=all_arrivals)
        ):
            return True
        mem.push(e)
    return False


class Observed(mg.Player):
    def __init__(self, base, all_arrivals, recheck):
        super().__init__(base, all_arrivals=all_arrivals, recheck=recheck)
        self.entries = []
        self.duties = 0
        self.extensions = []

    def step(self, own, seat, first, h, pending=None):
        m, post = super().step(own, seat, first, h, pending)
        if isinstance(pending, mg.Pending):
            self.duties += 1
            if pending.depth == 1 and isinstance(post, mg.Pending):
                self.extensions.append((len(h), pending, post))
        elif isinstance(post, mg.Pending):
            if post.depth != 2 or rotate(m, seat) != post.move:
                raise ValueError("bad commitment")
            self.entries.append((len(h), pending, post))
        return m, post


def verify(base, g, entry, all_arrivals, recheck):
    k, before, post = entry
    v = post.root
    old = tuple(g["events"][k][1:3])
    d = mg.alarm(v, old, all_arrivals=all_arrivals)
    if d is None or post.move not in mg.options(v, old, all_arrivals=all_arrivals):
        raise ValueError("no public danger or defence")
    first = g["first"]
    player = mg.Player(base, all_arrivals=all_arrivals, recheck=recheck)
    for b in route_variants.draws(v, 12, 18101):
        inputs = list(unchanged(v, b, first, g["events"][:k]))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        match.verify_choice(player, inputs, before, (post.move, post))


@torch.no_grad()
def run(g, *, all_arrivals=False, opponent=None, recheck=False):
    other = games.ev.web.player if opponent is None else opponent
    base = encircle.Player(games.ev.web.player)
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    row = {"key": [g[k] for k in ("group", "game", "side", "first")], "ref": g["score"]}
    potential = screen(own, f, h, all_arrivals=all_arrivals)
    if encircle_scan.first_plan(own, f, h):
        h, y, *_ = games.verified(b, f, lambda: (base, other))
        if y != 1:
            raise ValueError("180 proof failed")
        g = dict(g, events=h, score=y)
        row["proof"] = True
    row["base"] = row["score"] = g["score"]
    if not potential:
        return row
    row["screen"] = True
    line, score, a, z = games.verified(
        b, f, lambda: (Observed(base, all_arrivals, recheck), other)
    )
    if a[0].entries != z[0].entries or a[0].duties != z[0].duties:
        raise ValueError("seat changed plan")
    if not a[0].entries:
        if line != h or score != row["base"]:
            raise ValueError("unexplained divergence")
        return row
    k, _before, post = a[0].entries[0]
    if line[:k] != h[:k] or line[k][1:3] == h[k][1:3]:
        raise ValueError("different prefix")
    verify(base, g, a[0].entries[0], all_arrivals, recheck)
    if a[0].extensions != z[0].extensions:
        raise ValueError("seat changed recheck")
    if a[0].extensions:
        p, duty, renewed = a[0].extensions[0]
        player = mg.Player(base, all_arrivals=all_arrivals, recheck=recheck)
        for army in route_variants.draws(renewed.root, 12, 18102):
            inputs = unchanged(renewed.root, army, f, line[:p])
            match.verify_choice(player, inputs, duty, (renewed.move, renewed))
        row.update(extension=p, renewals=len(a[0].extensions))
    # Inspect the actual rank only after all decisions and checks.
    arb = games.Game(b, f)
    for e in h[:k]:
        arb.step(tuple(e[1:3]))
    arrival = h[k - 1][2]
    gate = post.root.board.index(12) - 5
    return dict(
        row,
        ply=k,
        old=h[k][1:3],
        new=list(post.move),
        entries=len(a[0].entries),
        duties=a[0].duties,
        engineer=arb.get_global_state()[0][arrival] == -1,
        old_breach=k + 1 < len(h) and h[k + 1][1:4] == [arrival, gate, 1],
        score=score,
        length=len(line),
        suffix=line[k:],
    )


def report(rows):
    changes = [r for r in rows if "ply" in r]
    print(
        len(rows),
        "roles",
        sum(bool(r.get("screen")) for r in rows),
        "screened",
        len(changes),
        "changed",
        sum(r["entries"] for r in changes),
        "entries",
    )
    print("results", Counter((r["engineer"], r["base"], r["score"]) for r in changes))
    print("breach", Counter((r["old_breach"], r["base"], r["score"]) for r in changes))
    print(
        "gain by initiative",
        [sum(r["score"] - r["base"] for r in rows if r["key"][3] == s) for s in (0, 1)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=BATCHES)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--all-arrivals", action="store_true")
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, all_arrivals=a.all_arrivals),
        roles(a.paths, a.split),
    )
    with a.output.open() as stream:
        report(list(map(json.loads, stream)))
