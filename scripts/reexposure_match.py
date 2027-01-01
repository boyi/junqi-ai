"""Compare one rescue and a one-turn recheck, against 140 and archived 061."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, paired_reserve, reexposure
from scripts import column_games, margin_scan, raid_eval, rank_controls
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

OLD = ("158", "159", "160", "161", "162")
ev = games.ev


def role(g, side):
    b, f, h = games.orient(g["board"], g["first"], g["events"], side)
    return {
        "group": g["group"],
        "game": g["game"],
        "side": side,
        "board": b,
        "first": f,
        "events": h,
        "score": 1 - g["score"] if side else g["score"],
    }


def source(paths):
    if len(paths) == 1:
        for g in games.stream(paths[0]):
            for side in (0, 1):
                yield role(g, side), None
        return
    if len(paths) != 2 * len(OLD):
        raise ValueError("expected 163 controls or five 061 pairs")
    for tag, b, r in zip(OLD, paths[::2], paths[1::2], strict=True):
        with r.open() as src:
            for g, row in zip(
                column_games.source([b], True, (tag,)),
                map(json.loads, src),
                strict=True,
            ):
                yield role(g, 0), row


def play(g, mode):
    base = ev.web.player

    def pair():
        return reexposure.Player(base, mode=mode), base

    b, f = g["board"], g["first"]
    if g["group"] in OLD:
        return rank_controls.play(pair()[0], b, f)
    line, y, *_ = games.verified(b, f, pair)
    return line, y


def test_views(v, f, h):
    base = ev.web.player
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16301)
    if len(worlds) != 12:
        raise ValueError("missing substitutions")
    for k, b in enumerate(worlds):
        for args in unchanged(v, b, f, h):
            if not k:
                yield args


def verify_choice(player, inputs, before, expected):
    for args in inputs:
        m, s = player.step(*args, before)
        if (rotate(m, args[1]), s) != expected:
            raise ValueError("substitution changed move or plan")


def decide(own, f, h, before, mode):
    player = reexposure.Player(ev.web.player, mode=mode)
    v = reconstruct(own, 0, f, h)
    expected = player.step(own, 0, f, h, before)
    verify_choice(player, test_views(v, f, h), before, expected)
    return expected


@torch.no_grad()
def compare(job):
    g, r = job
    base = ev.web.player
    info = {k: g[k] for k in ("group", "game", "side", "first")}
    info["base"] = g["score"]
    f = g["first"]
    if r is None:
        s = margin_scan.scan(g)["offer"]
        if not s:
            return info
        line, y = play(g, "once")
        if line == g["events"]:
            return dict(info, blocked=True)
    else:
        a = raid_eval.record((g, r))
        if "other" not in a:
            return dict(info, blocked=True) if a.get("blocked") else info
        s = r["offer"]
        line, y = s["prefix"] + r["suffix"], r["other"]
    h, own = s["prefix"], s["own"]
    t = len(h)
    if line[:t] != h or line[t][1:3] != s["new"] or own != private_setup(g["board"], 0):
        raise ValueError("wrong divergence")
    m, post = decide(own, f, h, None, "all")
    if list(m) != s["new"] or not post.follow:
        raise ValueError("missing first intervention")
    info.update(ply=t, once=y, line=line[t:])
    if len(line) <= t + 2:
        return info
    h = line[: t + 2]
    raw = tuple(line[t + 2][1:3])
    v = reconstruct(own, 0, f, h)
    same = reexposure.exposed_mover(base.actor, v, raw, m)
    info["exposed"] = same
    # The only divergence allowed is at the very next friendly move.
    new, z = decide(own, f, h, post, "all")
    if z.follow or not z.spent:
        raise ValueError("recheck must expire")
    focused, z2 = decide(own, f, h, post, "mover")
    if focused != (new if same else raw) or z2 != z:
        raise ValueError("different follow-up")
    if new == raw:
        return info
    if z.base != advance140.State():
        raise ValueError("pending plan was interrupted")
    follow, score = play(g, "all")
    if follow[: t + 2] != h or tuple(follow[t + 2][1:3]) != new:
        raise ValueError("different second intervention")
    return dict(info, again=score, tail=follow[t + 2 :])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    games.write(args.output, args.workers, compare, source(args.paths))
