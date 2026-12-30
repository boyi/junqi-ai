"""Revisit hanging-piece warnings using only evidence available on the turn."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.training.storage import records
from scripts.deadline_pairs import inputs


def explain(v, m):
    check(v)
    if m not in v.actions:
        raise ValueError("illegal action")
    if v.board[m[1]] or v.board[m[0]] >= 9 or v.quiet >= 69:
        return
    guard = Guard(v, Evidence(v.history))
    if m not in guard.hangs or not guard.allowed - guard.hangs:
        return
    defence = Defence(v, guard)
    for depth in (1, 2, 3):
        if not defence.check([m], depth, True):
            break
        others = [a for a in v.actions if a != m]
        if len(defence.check(others, depth, False)) == len(others):
            return f"only_defence_{depth}"
    return "unresolved"


def follow(r, p, g):
    own = private_setup(r["initial"], p)
    mem = Memory(own, p, r["first"])
    end = g["changes"][0]["t"] if g else len(r["events"])
    for e in r["events"][:end]:
        if e[0] == p:
            yield mem.decision(), rotate(e[1:3], p)
        mem.push(e)
    if g:
        for e in g["line"]["events"]:
            side, i, j, outcome, red, black = e
            if not side:
                yield mem.decision(), (i, j)
            flags = (
                [59 - z if z >= 0 else -1 for z in (black, red)] if p else [red, black]
            )
            mem.push([p ^ side, *rotate((i, j), p), outcome, *flags])


def run(source, archive, mode):
    counts = Counter()
    for r, out in zip(inputs(source), records(archive), strict=True):
        if r["key"] != out["key"] or out.get("policy") != "093":
            raise ValueError("invalid reference")
        branches = {
            (g["first"], g["side"]): g for g in out["games"] if g["mode"] == mode
        }
        for f, game in enumerate(r["pair"]):
            for p in (0, 1):
                for v, m in follow(game, p, branches.get((f, p))):
                    counts["decisions"] += 1
                    why = explain(v, m)
                    if why:
                        counts[why] += 1
    print(mode, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--mode", choices=["paired", "plain", "061"], default="paired")
    run(**vars(parser.parse_args()))
