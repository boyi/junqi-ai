"""Post-hoc paired finishes for the two engineer diversions, from identical prefixes."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import gift210, timing210
from scripts import branches209, duel210
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix


def run(job):
    n, b, f, h, old, new, paths = job
    nets = duel210.weights(*paths)
    k = len(h)
    row = {"draw": n, "ply": k + 1}
    for mode, move in (("base", old), ("route", new)):

        def make(mode=mode):
            agent = (
                player()
                if mode == "base"
                else timing210.Player(player(), nets, "route")
            )
            return Prefix(agent, h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[:k] != h or tuple(line[k][1:3]) != move:
            raise ValueError("unexpected branch")
        row[mode] = y
        if mode == "route":
            row["reply"] = line[k + 1 : k + 3]
    vetoes = []
    root = reconstruct(private_setup(b, 0), 0, f, h)
    for args in branches209.unchanged(root, b, f, h):
        agent = gift210.Player(player(), nets)
        raw, post = agent.step(*args)
        if agent.trial.record is None or agent.trial.record[:2] != (k, old):
            raise ValueError("proposal changed")
        if agent.veto:
            if (raw, post) != player().step(*args):
                raise ValueError("veto lost the reference plan")
        elif gift210.rotate(raw, args[1]) != new:
            raise ValueError("different selection")
        vetoes.append(agent.veto)
    if vetoes[0] != vetoes[1]:
        raise ValueError("different veto")
    row["veto"] = vetoes[0]
    print(k + 1, n, row["base"], row["route"], vetoes[0], flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    jobs = list(branches209.jobs((a.old, a.new), a.cases))
    games.write(a.out, a.workers, run, jobs)
