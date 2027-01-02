"""Find a public exchange before inspecting its result. Replay both physical seats."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import gate_trade
from scripts import reexposure_games as games
from scripts import strike_rows
from scripts.branch_audit import unchanged


def screen(own, first, line):
    mem = Memory(own, 0, first)
    gate = own.index(12) - 5
    for k, event in enumerate(line):
        side, i, j = event[:3]
        if (
            side == 0
            and mem.board[j] == -13
            and mem.board[gate] == 11
            and gate_trade.alternatives(mem.decision(), (i, j))
        ):
            return k
        mem.push(event)


def jobs(records):
    for r in records:
        for seat in (0, 1):
            b, f, h = games.orient(r["board"], r["first"], r["events"], seat)
            t = screen(private_setup(b, 0), f, h)
            if t is not None:
                y = 1 - r["score"] if seat else r["score"]
                yield (r["group"], r["game"], seat), b, f, h, y, t


@torch.no_grad()
def compare(job, base, other, accept=None, selector=gate_trade.propose):
    key, b, f, h, y, t = job

    def make():
        return gate_trade.Player(base(), accept, selector), other()

    line, z, a, w = games.verified(b, f, make)
    trial = a[0].trial
    if trial != w[0].trial:
        raise ValueError("asymmetric offer")
    row = {"key": key, "screen": t, "base": y, "score": z}
    if not trial:
        if (line, z) != (h, y):
            raise ValueError("unexpected divergence")
        return row
    v, old, offer, pending, _post, take = trial
    k = len(v.history)
    if k < t or line[:k] != h[:k] or h[k][:3] != [0, *old]:
        raise ValueError("different public prefix")
    if take:
        if line[k][:3] != [0, *offer.move] or not z and len(line) <= k + 4:
            raise ValueError("wrong choice or broken cover")
    elif (line, z) != (h, y):
        raise ValueError("unexpected change after veto")
    for army in (b, *draws(v, 4, 19713)):
        for args in unchanged(v, army, f, h[:k]):
            player = make()[0]
            move, after = player.step(*args, pending)
            if player.trial != trial or rotate(move, args[1]) != (
                offer.move if take else old
            ):
                raise ValueError("used hidden information")
            if take and (after.promise.root, after.promise.move) != (v, offer.move):
                raise ValueError("wrong continuation")
    row.update(k=k, old=old, offer=asdict(offer), take=take, tail=line[k:])
    return row


@torch.no_grad()
def audit(job, row, actor, select):
    key, b, f, h, y, t = job
    if tuple(row["key"]) != key or row["screen"] != t or row["base"] != y:
        raise ValueError("mismatched controls")
    if "k" not in row:
        if any(q in row for q in ("offer", "tail", "take", "old")) or row["score"] != y:
            raise ValueError("unexplained change")
        return
    k = row["k"]
    if not t <= k < len(h) or h[k][:3] != [0, *row["old"]] or row["take"] is not True:
        raise ValueError("different decision")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    old = tuple(row["old"])
    a = select(actor, v, old)
    if not a or json.loads(json.dumps(asdict(a))) != row["offer"]:
        raise ValueError("different alternative")
    line = h[:k] + row["tail"]
    if (
        len(line) <= k
        or line[k][:3] != [0, *a.move]
        or games.ev.arena.result(b, f, line) != row["score"]
    ):
        raise ValueError("invalid terminal branch")
    return v, old, a


def legacy(job):
    def player():
        return games.ev.web.player

    return compare(job, player, player)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "past"])
    p.add_argument("output", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, legacy, jobs(strike_rows.source(a.files, a.split)))
