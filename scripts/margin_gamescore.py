"""Force the alternative at the one eligible turn. Score each full search arm once."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import margin
from scripts import margin_scan as scan

ev = scan.ev


class Alternative(margin.RescuePlayer):
    offer = None

    def select(self, v, q):
        if self.offer is not None:
            raise ValueError("multiple interventions")
        self.offer = (len(v.history), q)
        return super().select(v, q)


def lost(v, h):
    """Did the opponent take one of our colonels to generals without immediate recapture?"""
    if len(h) < 2:
        return False
    _, i, j, *_ = h[0]
    side, _, y, o, *_ = h[1]
    rank = v.board[i] if y == j else v.board[y]
    return bool(
        side == 1
        and o == 1
        and 5 <= rank <= 8
        and not (len(h) > 2 and h[2][2] == y and h[2][3] in (1, 3))
    )


@torch.no_grad()
def run_game(g):
    r = scan.scan(g)
    r["base"] = g["score"]
    s = r["offer"]
    if not s:
        return r
    b, f, h = g["board"], g["first"], g["events"]
    a = Alternative(ev.web.player)
    c = Alternative(ev.web.player)
    line, y = ev.arena.play(a, b, f, 0)
    if (
        ev.arena.play(c, b, f, 1) != (line, y)
        or c.offer != a.offer
        or ev.arena.result(b, f, line) != y
    ):
        raise ValueError("seat changed result")
    if not a.offer:
        if line != h:
            raise ValueError("unexpected move with pending plan")
        r["blocked"] = True
        return r
    t, q = a.offer
    if (
        line[:t] != s["prefix"]
        or line[t][1:3] != s["new"]
        or h[t][1:3] != s["old"]
        or list(q.new) != s["new"]
        or list(q.old) != s["old"]
    ):
        raise ValueError("unexpected prefix")
    v = reconstruct(s["own"], 0, f, s["prefix"])
    return dict(
        **r, other=y, liability=[lost(v, h[t:]), lost(v, line[t:])], suffix=line[t:]
    )


def run(source, output, workers, historical):
    groups = scan.schedule.data.TEST if historical else scan.schedule.TEST
    controls = scan.games.source([source], True, groups)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for i, r in enumerate(pool.map(run_game, controls), 1):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            if not i % 8:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--historical", action="store_true")
    run(**vars(p.parse_args()))
