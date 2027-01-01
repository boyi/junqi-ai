"""Do the estimated odds justify passing up this bomb target? Evaluation only."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import BASES, Memory, private_setup
from junqi.search import last_bomb as bomb
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from scripts import last_audit
from scripts import reexposure_match as match


def opportunity(own, first, events):
    mem = Memory(own, 0, first)
    for e in events:
        side, i, j = e[:3]
        b = mem.board
        if not side and b[j] == -13 and j not in BASES and bomb.last(b, i):
            v = mem.decision()
            if bomb.highest(v.board) < 9 and -12 not in v.board:
                g = Guard(v, Evidence(v.history))
                if not (g.danger or g.forced or g.probes):
                    return v, (i, j)
        mem.push(e)


@torch.no_grad()
def predict(base, v, m):
    check(v)
    if m not in v.actions or not bomb.last(v.board, m[0]):
        raise ValueError("not a legal last-bomb move")
    e = Evidence(v.history)
    x = m[1]
    targets = Guard(v, e).known[x]
    worlds = bomb.paired_reserve.sample(
        base.actor, base.base.nets, v, count=bomb.SAMPLES, seed=16601
    )
    if len(worlds) != bomb.SAMPLES:
        raise ValueError("wrong number of predictions")
    top = bomb.highest(v.board)
    return {
        "top": top,
        "marshal": sum(w[e.at[x]] == -9 for w in worlds) / bomb.SAMPLES,
        "equal": (9 in targets) / len(targets),
        "miss": sum(bomb.missed(w, e.at, x, top) for w in worlds) / bomb.SAMPLES,
        "moved": v.moved[x],
        "certain": len(targets) == 1,
    }


def cases(paths):
    seen = set()
    for path in paths:
        for g, _ in match.source([path]):
            key = g["group"], g["game"], g["side"]
            if key in seen:
                raise ValueError("duplicate reference")
            seen.add(key)
            b, f, h = g["board"], g["first"], g["events"]
            root = opportunity(private_setup(b, 0), f, h)
            if not root:
                continue
            v, m = root
            forecast = predict(match.ev.web.player, v, m)
            # Only now join the forecasts with the referee's labels.
            r = last_audit.depletion(b, f, h)
            if not r or r["t"] != len(v.history) or r["top"] != forecast["top"]:
                raise ValueError("unaligned opportunity")
            yield dict(
                forecast,
                is_marshal=r["victim"] == 9,
                missed=r["unmatched"] and not r["top"] < r["victim"] <= 9,
            )


def scores(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    result = {
        "n": n,
        "actual": sum(r["is_marshal"] for r in rows),
        "misses": sum(r["missed"] for r in rows),
    }
    for key, label in (
        ("marshal", "is_marshal"),
        ("equal", "is_marshal"),
        ("miss", "missed"),
    ):
        result[key] = round(sum(r[key] for r in rows), 2)
        result[key + "_brier"] = round(
            sum((r[key] - r[label]) ** 2 for r in rows) / n, 4
        )
    return result


def report(rows):
    return {
        "all": scores(rows),
        "moved": scores([r for r in rows if r["moved"]]),
        "stationary": scores([r for r in rows if not r["moved"]]),
        "uncertain": scores([r for r in rows if not r["certain"]]),
        "likely_marshal": scores(
            [r for r in rows if not r["certain"] and r["marshal"] >= 0.5]
        ),
        "low": scores([r for r in rows if r["miss"] < 0.25]),
        "medium": scores([r for r in rows if 0.25 <= r["miss"] < 0.5]),
        "high": scores([r for r in rows if r["miss"] >= 0.5]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    match.ev.web.setup()
    print(json.dumps(report(list(cases(args.paths))), sort_keys=True))
