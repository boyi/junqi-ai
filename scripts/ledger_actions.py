"""Is short-horizon crash bias already present on the same searched positions?"""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import ledger
from junqi.search.evidence import combat
from scripts import column_games, ledger_eval


def result(v, m, other):
    i, j = m
    if m not in v.actions:
        raise ValueError("illegal proposal")
    if not v.board[j]:
        return 0
    if other.board[j] <= 0:
        raise ValueError("missing enemy")
    return combat(v.board[i], other.board[j])


@torch.no_grad()
def replay(base, g, proxy):
    own = private_setup(g["board"], 0)
    a = Memory(own, 0, g["first"])
    b = Memory(own[::-1], 1, g["first"] ^ 1)
    referee = Memory(private_setup(g["board"], 1), 1, g["first"])
    counts = Counter()
    for t, e in enumerate(g["events"]):
        if not e[0] and t >= 8 and a.quiet < 60:
            v = a.decision()
            if v != b.decision():
                raise ValueError("different observations")
            prior = ledger.choices(base.actor, [v])[0]
            student = ledger.choices(base.actor.search.replies, [v])[0]
            fresh = ledger.choices(proxy, [v])[0]
            actual = tuple(e[1:3])
            counts["new_match"] += fresh == actual
            counts["student_match"] += student == actual
            counts["positions"] += 1
            counts["match"] += prior == actual
            # Only the scorer may see the other side's resources.
            if result(v, actual, referee) != e[3]:
                raise ValueError("different result")
            for name, m in (
                ("played", actual),
                ("prior", prior),
                ("student", student),
                ("new", fresh),
            ):
                i, j = m
                if 5 <= v.board[i] <= 9 and v.board[j] == -13:
                    o = result(v, m, referee)
                    counts[name + "_attacks"] += 1
                    counts[name + "_failed"] += o == 2
                    counts[name + "_traded"] += o == 3
        a.push(e)
        b.push(reverse(e))
        referee.push(e)
    return counts


def run(archive, group, student):
    ledger_eval.ev.web.setup()
    base = ledger_eval.ev.web.player
    proxy = ledger.student(base, student)
    controls = column_games.source([archive], True, (group,))
    print(sum((replay(base, g, proxy) for g in controls), Counter()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--group", choices=("160", "161", "162"), required=True)
    p.add_argument("--student", type=Path, required=True)
    run(**vars(p.parse_args()))
