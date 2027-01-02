"""140 self-play reference. Exchanging players is separate from checking seat symmetry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import bucket, private_setup
from scripts import active_eval as ev
from scripts import margin_games
from scripts.outlast_report import schedule

TEST = ("163",)
CONFIRM = ("163b",)
COST = ("164",)
CHASE = ("165",)
LAST = ("166",)
HANDOFF = ("167",)
CONTEST = ("167b",)
RIPOSTE = ("168",)
REGROUP = ("169",)
RECHECK = ("170",)
PRESS = ("171",)
REFLECT = ("172",)
VALUE = ("173",)
DISTILL = ("175",)
CAMP = ("176",)
LINEUP = ("177",)
STRIKE = ("178",)
ASSIGN = ("179",)
ENCIRCLE = ("180",)
MINE_GUARD = ("181",)
UNBLOCK = ("182",)
PREVENT = ("184",)
PREVENT_CONFIRM = ("184b",)
LATER = tuple((str(n),) for n in range(160, 164))


def flip(b):
    return [-r for r in reversed(b)]


def orient(b, first, line, side):
    if not side:
        return b, first, line
    return flip(b), 1 - first, [list(reverse(e)) for e in line]


def jobs(group=TEST):
    if group not in (
        TEST,
        CONFIRM,
        COST,
        CHASE,
        LAST,
        HANDOFF,
        CONTEST,
        RIPOSTE,
        REGROUP,
        RECHECK,
        PRESS,
        REFLECT,
        VALUE,
        DISTILL,
        CAMP,
        LINEUP,
        STRIKE,
        ASSIGN,
        ENCIRCLE,
        MINE_GUARD,
        UNBLOCK,
        PREVENT,
        PREVENT_CONFIRM,
    ):
        raise ValueError("unknown cohort")
    margin_games.layouts(
        *LATER,
        CONFIRM,
        COST,
        CHASE,
        LAST,
        HANDOFF,
        CONTEST,
        RIPOSTE,
        REGROUP,
        RECHECK,
        PRESS,
        REFLECT,
        VALUE,
        DISTILL,
        CAMP,
        LINEUP,
        STRIKE,
        ASSIGN,
        ENCIRCLE,
        MINE_GUARD,
        UNBLOCK,
        PREVENT,
        PREVENT_CONFIRM,
    )
    for g, n, b, f in schedule(group):
        if any(bucket(h) != 9 for h in (b[30:], flip(b)[30:])):
            raise ValueError("not held out")
        yield g, n, b, f


@torch.no_grad()
def game(players, board, first):
    """No referee object, hidden identities or opposing plans reach a policy."""
    env = Game(board, first)
    own = [private_setup(board, side) for side in (0, 1)]
    pending = [None, None]
    h = []
    while not env.is_terminal():
        s = env.current_player()
        m, pending[s] = players[s].step(own[s], s, first, h, pending[s])
        h.append(env.step(m))
    return h, (env.get_rewards()[0] + 1) / 2


def verified(board, first, make):
    players = make()
    line, y = game(players, board, first)
    b, f, h = orient(board, first, line, 1)
    opposite = make()
    if game(opposite[::-1], b, f) != (h, 1 - y):
        raise ValueError("seat changed play")
    if ev.arena.result(board, first, line) != y:
        raise ValueError("bad score")
    return line, y, players, opposite


def reference(job):
    name, n, b, f = job
    h, y, *_ = verified(b, f, lambda: (ev.web.player, ev.web.player))
    return {"group": name, "game": n, "board": b, "first": f, "events": h, "score": y}


def stream(path):
    with path.open() as src:
        group = (json.loads(src.readline())["group"],)
        src.seek(0)
        for job, g in zip(jobs(group), map(json.loads, src), strict=True):
            _, _, b, f = job
            if (g["group"], g["game"], g["board"], g["first"]) != job:
                raise ValueError("different opening")
            if ev.arena.result(b, f, g["events"]) != g["score"]:
                raise ValueError("wrong result")
            yield g


def write(path, workers, fn, schedule):
    with (
        path.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for count, row in enumerate(pool.map(fn, schedule), 1):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if count % 4 == 0:
                print(count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument("--confirm", dest="group", action="store_const", const=CONFIRM)
    cohort.add_argument("--cost", dest="group", action="store_const", const=COST)
    cohort.add_argument("--chase", dest="group", action="store_const", const=CHASE)
    cohort.add_argument("--last", dest="group", action="store_const", const=LAST)
    cohort.add_argument("--handoff", dest="group", action="store_const", const=HANDOFF)
    cohort.add_argument("--contest", dest="group", action="store_const", const=CONTEST)
    cohort.add_argument("--riposte", dest="group", action="store_const", const=RIPOSTE)
    cohort.add_argument("--regroup", dest="group", action="store_const", const=REGROUP)
    cohort.add_argument("--recheck", dest="group", action="store_const", const=RECHECK)
    cohort.add_argument("--press", dest="group", action="store_const", const=PRESS)
    cohort.add_argument("--reflect", dest="group", action="store_const", const=REFLECT)
    cohort.add_argument("--value", dest="group", action="store_const", const=VALUE)
    cohort.add_argument("--distill", dest="group", action="store_const", const=DISTILL)
    cohort.add_argument("--lineup", dest="group", action="store_const", const=LINEUP)
    cohort.add_argument("--strike", dest="group", action="store_const", const=STRIKE)
    cohort.add_argument("--assign", dest="group", action="store_const", const=ASSIGN)
    cohort.add_argument(
        "--encircle", dest="group", action="store_const", const=ENCIRCLE
    )
    cohort.add_argument(
        "--mine-guard", dest="group", action="store_const", const=MINE_GUARD
    )
    p.set_defaults(group=TEST)
    args = p.parse_args()
    write(args.output, args.workers, reference, jobs(args.group))
