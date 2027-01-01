"""Check a forward retreat on historical controls and fresh paired openings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import Memory, private_setup
from junqi.search import forward_camp as policy
from scripts import camp_prefix, early_fit, rail_case, reflection_reserve
from scripts import reexposure_games as games
from scripts.replan_eval import summary

ARCHIVE = (*early_fit.COHORTS, "172", "173", "175")


def source(paths, fresh):
    groups = games.CAMP if fresh else ARCHIVE
    read = camp_prefix.stream if fresh else games.stream
    for group, path in zip(groups, paths, strict=True):
        for g in read(path):
            if g["group"] != group:
                raise ValueError("wrong cohort")
            for s in (0, 1):
                b, f, h = games.orient(g["board"], g["first"], g["events"], s)
                score = None if fresh else (1 - g["score"] if s else g["score"])
                yield [group, g["game"], s, f], b, f, h, score


def trace(board, first, line, start, bomb):
    """Referee only. Follow these exact two pieces for eight plies from the fork."""
    env = Game(board, first)
    rear = bomb + 5
    result = {}
    for k, e in enumerate(line[: start + 8]):
        s, i, j, c, *_ = e
        if k >= start:
            b = env.get_global_state()[0]
            if k == start:
                if b[bomb] != 10 or b[rear] not in (7, 8, 9):
                    raise ValueError("wrong fork")
                result["rank"] = b[rear]
            a, t = (j, i) if s else (i, j)
            if a == bomb:
                if c == 3:
                    result.update(bomb=k + 1, active=not s, trade=-b[t])
                    bomb = None
                elif not s:
                    bomb = j
            if a == rear:
                if c == 3 or c == (1 if s else 2):
                    result["lost"] = k + 1
                    rear = None
                elif not s:
                    rear = j
        if env.step((i, j)) != e:
            raise ValueError("wrong replay")
    if not result:
        raise ValueError("missing fork")
    return result


def triggers(search, own, f, h):
    # Dropping plan constraints can only add candidate first changes.
    mem = Memory(own, 0, f)
    for k, e in enumerate(h[: policy.LIMIT]):
        s, i, j, *_ = e
        if (
            not s
            and mem.board[i] == 10
            and mem.board[j] == -13
            and policy.alternative(search, mem.decision(), (i, j))
        ):
            yield k
        mem.push(e)


@torch.no_grad()
def run(job):
    key, b, f, h, score = job
    base = games.ev.web.player
    own = private_setup(b, 0)
    hits = list(triggers(base.actor.search, own, f, h))
    if not hits:
        return {"key": key, "delta": 0.0}
    if score is None:
        control, score, *_ = games.verified(b, f, lambda: (base, base))
        if control[: policy.LIMIT] != h:
            raise ValueError("changed control")
    else:
        control = h
    player = policy.Player(base)
    line, y, *_ = games.verified(b, f, lambda: (player, base))
    changes = reflection_reserve.audit(player, own, f, line)
    if not changes:
        if line != control or y != score:
            raise ValueError("unreported change")
        return {"key": key, "delta": 0.0, "blocked": hits}
    k, old, _new = changes[0]
    if k not in hits or line[:k] != control[:k] or tuple(control[k][1:3]) != old:
        raise ValueError("different fork")
    return {
        "key": key,
        "delta": y - score,
        "base": score,
        "score": y,
        "changes": changes,
        "old": trace(b, f, control, k, old[0]),
        "new": trace(b, f, line, k, old[0]),
    }


def report(rows, fresh):
    if len(rows) != (1024 if fresh else 6144):
        raise ValueError("incomplete run")
    active = [r for r in rows if "changes" in r]
    print(
        "all",
        len(rows),
        "blocked",
        sum("blocked" in r for r in rows),
        "changed",
        len(active),
        "moves",
        sum(len(r["changes"]) for r in active),
    )
    print("delta", summary([r["delta"] for r in rows], [0.0] * len(rows), 8))
    print("outcomes", Counter((r["base"], r["score"]) for r in active))
    for name in ("old", "new"):
        print(name, rail_case.metrics((r[name], r["changes"][0][0]) for r in active))
    for group in games.CAMP if fresh else ARCHIVE:
        sub = [r for r in active if r["key"][0] == group]
        print(group, len(sub), sum(r["delta"] for r in sub))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("archive", "fresh"))
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    fresh = a.group == "fresh"
    if (
        policy.LIMIT != camp_prefix.LIMIT
        or policy.LIMIT != reflection_reserve.policy.LIMIT
    ):
        raise ValueError("inconsistent horizon")
    games.write(a.output, a.workers, run, source(a.paths, fresh))
    with a.output.open() as data:
        report(list(map(json.loads, data)), fresh)
