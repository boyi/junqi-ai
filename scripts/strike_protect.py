"""One opportunity per role. Verify protection at the fork and replay every veto."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import strike as policy
from junqi.search import strike_elsewhere
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import strike_trial as trial
from scripts.replan_eval import summary


def validate(job):
    g, r = job
    key = [g[k] for k in ("group", "game", "side", "first")]
    if key != r["key"] or not r.get("elsewhere") or r["base"] != g["score"]:
        raise ValueError("wrong attack record")
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    base = games.ev.web.player
    weights = trial.model()
    possible = list(trial.offers(base.actor.search, weights, own, f, h, True))
    row = {"key": key, "base": r["base"], "attack": r["score"], "score": r["score"]}
    if not possible:
        if "ply" in r or r["score"] != r["base"]:
            raise ValueError("missing offer")
        return row
    ordinary = policy.Player(base, weights, elsewhere=True)
    first = trial.audit(ordinary, own, f, h, possible)
    if not first:
        if "ply" in r or r["score"] != r["base"] or not r.get("blocked"):
            raise ValueError("missed plan")
        return row
    k, kind = first
    old = tuple(h[k][1:3])
    new = next(a for t, a, _ in possible if k == t)
    if (r["ply"], r["kind"], r["suffix"][0][1:3]) != (k, kind, list(new)):
        raise ValueError("wrong first change")
    if games.ev.arena.result(b, f, h[:k] + r["suffix"]) != r["score"]:
        raise ValueError("wrong suffix score")
    v = reconstruct(own, 0, f, h[:k])
    threats = sorted(strike_elsewhere.conceded(v, old, new))
    player = policy.Player(base, weights, elsewhere=True, protect=True)
    # An accepted change requires empty 140 state on entry and exit.
    expect = (
        (old, policy.State(declined=True))
        if threats
        else (new, policy.State(changed=True))
    )
    inputs = list(match.test_views(v, f, h[:k]))
    if len(inputs) != 2:
        raise ValueError("missing rotation")
    match.verify_choice(player, inputs, policy.State(), expect)
    if threats:
        line, score, *_ = games.verified(b, f, lambda: (player, base))
        if line != h or score != r["base"]:
            raise ValueError("veto failed to restore the original match")
        return dict(row, score=score, threats=threats)
    # Identical first change and same post-state as the already mirrored
    # elsewhere run. Both delegate every subsequent move to 140.
    return row


def jobs(split, path, paths):
    with path.open() as data:
        yield from zip(trial.roles(paths, split), map(json.loads, data), strict=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("past", "fresh"))
    p.add_argument("output", type=Path)
    p.add_argument("attack", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    games.write(
        args.output, args.workers, validate, jobs(args.split, args.attack, args.paths)
    )
    with args.output.open() as data:
        rows = list(map(json.loads, data))
    for r in rows:
        if "threats" in r:
            print(r)
    for key in ("base", "attack"):
        print(key, summary([r["score"] for r in rows], [r[key] for r in rows], 8))
