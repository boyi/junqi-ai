"""Recheck branches and score by opponent block. Identities are post-game only."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.models import strike
from junqi.search import strike as policy
from junqi.search import strike_elsewhere
from scripts import reexposure_games as games
from scripts import strike_trial as trial
from scripts.replan_eval import summary


def trace(b, f, line, score, k, bomb):
    """Follow the *same* reserve bomb, even if it moves or the cell refills."""
    env = Game(b, f)
    result = {}
    counts = Counter()
    for t, e in enumerate(line):
        s, i, j, c, *_ = e
        board = env.get_global_state()[0]
        x, z = (j, i) if s else (i, j)
        r, a = board[x], -board[z]
        if t == k:
            if s or board[bomb] != 10 or a <= 0:
                raise ValueError("not an attacking fork")
            result.update(attacker=r, target=a, fight=c)
        if t >= k and x == bomb:
            if r != 10:
                raise ValueError("lost track of bomb")
            if c:
                result.update(spent=t + 1, active=not s, trade=a)
                bomb = None
            elif not s:
                bomb = j
        if t < strike.LIMIT and c:
            counts["lost_engineer"] += r == 1 and c in (3, 1 if s else 2)
            counts["bomb"] += r == 10 and c == 3
            counts["low"] += r == 10 and c == 3 and not s and a <= 6
        if env.step((i, j)) != e:
            raise ValueError("wrong event")
    if not result or not env.is_terminal() or (env.get_rewards()[0] + 1) / 2 != score:
        raise ValueError("incorrect terminal")
    return dict(result, counts=counts, end=env.result(), length=len(line))


def check(g, r, search, model, player=None, elsewhere=False):
    if r.get("elsewhere", False) != elsewhere:
        raise ValueError("different policy")
    key = [g[k] for k in ("group", "game", "side", "first")]
    if r["key"] != key or r["base"] != g["score"]:
        raise ValueError("unmatched control")
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    proposals = list(trial.offers(search, model, own, f, h, elsewhere))
    if proposals and player is not None:
        expected = trial.audit(player, own, f, h, proposals)
        actual = (r["ply"], r["kind"]) if "ply" in r else None
        if expected != actual:
            raise ValueError("incorrect intervention window or plan")
    if "ply" not in r:
        if (
            r["score"] != g["score"]
            or bool(proposals) != r.get("blocked", False)
            or "suffix" in r
            or "kind" in r
        ):
            raise ValueError("unreported change")
        return
    k = r["ply"]
    if r.get("blocked") or k >= len(h) or not r.get("suffix"):
        raise ValueError("invalid intervention")
    old = tuple(h[k][1:3])
    new = tuple(r["suffix"][0][1:3])
    if (k, new, r["kind"]) not in proposals:
        raise ValueError("wrong choice")
    v = reconstruct(own, 0, f, h[:k])
    table = strike.targets(search, v, old)
    p = model.predict(table[old[1]])
    if elsewhere:
        raw = strike_elsewhere.propose(search, v, old, sum(table[old[1]][1][:6]))
        estimate = next(
            score
            for score, _, _, x, y in strike_elsewhere.assess(search, v, old)
            if new == (x, y)
        )
    else:
        raw = policy.propose(v, old, {j: prob for j, (_, prob) in table.items()})
        estimate = sum(model.predict(table[new[1]])[6:9])
    line = h[:k] + r["suffix"]
    return {
        "key": key,
        "ply": k,
        "old": old,
        "new": new,
        "kind": r["kind"],
        "raw_same": raw == (new, r["kind"]),
        "estimate": [round(x, 4) for x in (sum(p[:6]), p[9], estimate)],
        "delta": r["score"] - r["base"],
        "before": trace(b, f, h, r["base"], k, old[0]),
        "after": trace(b, f, line, r["score"], k, old[0]),
    }


def stats(items):
    diff = [r["delta"] for r in items]
    print(
        len(items),
        "delta",
        sum(diff),
        "gain",
        sum(x > 0 for x in diff),
        "loss",
        sum(x < 0 for x in diff),
    )
    for mode in ("before", "after"):
        ds = [r[mode] for r in items]
        print(
            mode,
            dict(sum((t["counts"] for t in ds), Counter())),
            "targets",
            Counter(t["target"] for t in ds),
            "attacker",
            Counter(t["attacker"] for t in ds),
            "bomb traded for",
            Counter(t.get("trade") for t in ds),
        )
    print(
        "outcomes",
        Counter((r["before"]["end"][0], r["after"]["end"][0]) for r in items),
    )


def report(rows, details):
    print("all", len(rows), "blocked", sum(r.get("blocked", False) for r in rows))
    print("score", summary([r["score"] for r in rows], [r["base"] for r in rows], 8))
    stats(details)
    print(
        "by group",
        {
            name: sum(r["delta"] for r in details if r["key"][0] == name)
            for name in sorted({r["key"][0] for r in rows})
        },
    )
    print(
        "by initiative",
        [sum(r["delta"] for r in details if r["key"][3] == f) for f in (0, 1)],
    )
    for kind in ("defuse", "capture", "retarget", "elsewhere"):
        active = [r for r in details if r["kind"] == kind]
        if active:
            print(kind)
            stats(active)
            if kind == "defuse":
                print("true bomb, using engineer, already proposed, delta")
                print(
                    Counter(
                        (
                            r["before"]["target"] == 10,
                            r["after"]["attacker"] == 1,
                            r["raw_same"],
                            r["delta"],
                        )
                        for r in active
                    )
                )
    for r in details:
        print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=trial.strike_rows.SPLITS)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--elsewhere", action="store_true")
    args = p.parse_args()
    games.ev.web.setup()
    base = games.ev.web.player
    with args.trial.open() as data:
        rows = list(map(json.loads, data))
    player = policy.Player(base, trial.model(), args.elsewhere) if args.verify else None
    result = []
    for g, r in zip(trial.roles(args.paths, args.split), rows, strict=True):
        item = check(g, r, base.actor.search, trial.model(), player, args.elsewhere)
        if item:
            result.append(item)
    report(rows, result)
