"""Diagnostic only. Compare inferred ranks with later referee observations."""

import argparse
import json
from math import fsum
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import paired_reply, riposte
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from scripts import forward_camp as trial


@torch.no_grad()
def forecast(search, v, m):
    paired_reply.check(v)
    i, j = m
    x = next(k for k in range(j - 5, 4, -5) if v.board[k])
    ev = Evidence(v.history, stable_sampling=True)
    belief = riposte.belief(search, v, ev, supported(ev))
    small = fsum(w for r, w in belief[j].items() if r <= 6)
    threat = fsum(w for r, w in belief[x].items() if v.board[i + 5] <= r <= 10)
    return x, small, threat


def measure(search, job, row):
    key, b, f, h, score = job
    if key != row["key"]:
        raise ValueError("misaligned role")
    if "changes" not in row:
        return
    k, m, _ = row["changes"][0]
    i, j = m
    if h[k][:4] != [0, i, j, 3] or (score is not None and score != row["base"]):
        raise ValueError("wrong control")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    x, small, threat = forecast(search, v, m)
    # Read identities only after prediction, never to decide an action.
    env = Game(b, f)
    for e in h[:k]:
        if env.step(tuple(e[1:3])) != e:
            raise ValueError("wrong history")
    board = env.get_global_state()[0]
    old = row["old"]
    if small < 0.75 or -board[j] != old["trade"] or board[i + 5] != old["rank"]:
        raise ValueError("mismatched trade")
    return {
        "key": key,
        "small": small,
        "actual_small": old["trade"] <= 6,
        "threat": threat,
        "actual_threat": old["rank"] <= -board[x] <= 10,
        "immediate": old.get("lost") == k + 2,
        "old_loss": "lost" in old,
        "new_loss": "lost" in row["new"],
        "delta": row["delta"],
    }


def replay(job, row):
    """Recheck a published fresh example and explain its first eight plies."""
    key, b, f, h, _ = job
    base = trial.games.ev.web.player
    k = row["changes"][0][0]
    for name, player in (("base", base), ("score", trial.policy.Player(base))):

        def pair(player=player):
            return player, base

        line, y, *_ = trial.games.verified(b, f, pair)
        if (
            y != row[name]
            or line[:k] != h[:k]
            or (name == "base" and line[: trial.policy.LIMIT] != h)
        ):
            raise ValueError("example changed")
        env = Game(b, f)
        print("example", key, name, y, len(line), line[-1])
        for ply, e in enumerate(line[: k + 8]):
            _, i, j, *_ = e
            if ply >= k:
                board = env.get_global_state()[0]
                print(ply + 1, e, board[i], board[j])
            if env.step((i, j)) != e:
                raise ValueError("example replay mismatch")


def report(rows):
    print("changed", len(rows))
    for name in ("small", "threat"):
        print(
            name,
            "expected",
            fsum(r[name] for r in rows),
            "observed",
            sum(r["actual_" + name] for r in rows),
        )
    for key in ("actual_small", "actual_threat", "immediate", "old_loss", "new_loss"):
        for flag in (True, False):
            sub = [r for r in rows if r[key] == flag]
            print(key, flag, len(sub), "delta", sum(r["delta"] for r in sub))
    for r in rows:
        if r["delta"]:
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("archive", "fresh"))
    p.add_argument("result", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument(
        "--examples", action="store_true", help="Replay three fresh cases in full"
    )
    a = p.parse_args()
    if a.examples and a.group != "fresh":
        p.error("examples require fresh openings")
    trial.games.ev.web.setup()
    search = trial.games.ev.web.player.actor.search
    jobs = trial.source(a.paths, a.group == "fresh")
    wanted = {(174, 0), (184, 0), (200, 1)} if a.examples else set()
    rows = []
    with a.result.open() as data:
        for job, r in zip(jobs, map(json.loads, data), strict=True):
            item = measure(search, job, r)
            if item:
                rows.append(item)
                role = tuple(item["key"][1:3])
                if role in wanted:
                    replay(job, r)
                    wanted.remove(role)
    if wanted:
        raise ValueError("missing example")
    report(rows)
