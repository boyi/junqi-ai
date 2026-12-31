"""Replay emergency defences from the opening and vary a public prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search.flag_deadline import Player, escape
from scripts import partition_report as report
from scripts.route_variants import Resume, public

pe = report.pe
arena = pe.arena


def scan(actor, own, first, h):
    a = Memory(own, 0, first)
    b = Memory(own[::-1], 1, 1 - first)
    c = Counter()
    expected = None
    for t, e in enumerate(h):
        if not e[0]:
            v = a.decision()
            if v != b.decision():
                raise ValueError("different view")
            if v.quiet == 69:
                c["opportunities"] += 1
                c["contacts"] += bool(e[3])
                old = tuple(e[1:3])
                change = escape(actor, v, old)
                if change and expected is None:
                    expected = (t, old, change)
        a.push(e)
        b.push(reverse(e))
    return c, expected


def both(version, b, first, h, expected, *, states=None):
    """Replay from scratch or from restored prefix states in the masked view."""
    t, old, option = expected
    prefix = h[:t]
    v = reconstruct(private_setup(b, 0), 0, first, prefix)
    if v.quiet != 69 or v.board[option.move[1]] != 0:
        raise ValueError("invalid deadline")
    runs = []
    for seat in (0, 1):
        seat_lines = []
        for mode in ("base", "single", "joint"):
            p = pe.controller(version)
            if mode != "base":
                p = Player(p, single=mode == "single")
            actual = p if states is None else Resume(p, states[seat], t)
            line, score = arena.play(
                actual, b, first, seat, prefix=[] if states is None else prefix
            )
            if line[:t] != prefix or score != report.score(
                {"board": b, "first": first}, line
            ):
                raise ValueError("prefix or referee disagrees")
            if mode == "joint" and not option.backed():
                if (
                    p.offer != expected
                    or p.change
                    or (score, line[t:]) != seat_lines[0]
                ):
                    raise ValueError("veto changed play")
            elif mode != "base":
                if (
                    p.change != expected
                    or tuple(line[t][1:3]) != option.move
                    or line[t][3]
                    or len(line) != t + 1
                    or score < 0.5
                ):
                    raise ValueError("failed to end safely")
            elif tuple(line[t][1:3]) != old or (states is None and line != h):
                raise ValueError("different original play")
            seat_lines.append((score, line[t:]))
        if seat_lines[2] != seat_lines[int(option.backed())]:
            raise ValueError("unexpected result under joint check")
        runs.append(seat_lines)
    if runs[0] != runs[1]:
        raise ValueError("different physical seats")
    return runs[0]


def restore(version, v, first, seat):
    player = Player(pe.controller(version))
    h = public(v)
    own = private_setup(report.ck.opening(v), 0)
    if seat:
        h = [list(reverse(e)) for e in h]
        own = own[::-1]
    state = None
    for k in range(first, len(h), 2):
        move, state = player.step(own, seat, first ^ seat, h[:k], state)
        if player.offer or move != tuple(h[k][1:3]):
            raise ValueError("prior policy changed")
    return state


def variants(version, r, expected, *, handoff=False):
    t, old, option = expected
    d = option.danger
    h = r["events"][:t]
    v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h)
    states = (
        [None, None]
        if handoff
        else [restore(version, v, r["first"], s) for s in (0, 1)]
    )
    out = []
    for rank in d.support:
        b = report.ck.draw(v, d, rank, 13300 + rank)
        original, single, chosen = both(
            version, b, r["first"], h, expected, states=states
        )
        if rank in d.ranks:
            # The opponent need not recognise the flag in actual play.
            s = report.ck.position(v)
            fixed = report.ck.State(
                s.board, {**s.known, d.cell: frozenset({rank})}, s.quiet
            )
            plan = report.ck.refute(fixed, old, remaining=1)
            if not plan:
                raise ValueError("missing flag attack")
            x, y = (report.ck.exercise(b, v, old, plan, seat) for seat in (0, 1))
            if len(x) != 1 or x != y or x[0][-1][3] != 4:
                raise ValueError("different flag capture")
        out.append(
            {"assumed": rank, "base": original, "single": single, "quiet": chosen}
        )
        print("sample", rank, original[0], chosen[0], flush=True)
    return out


@torch.no_grad()
def run(runs, output):
    arena.search.setup()
    summary = {}
    cases = []
    for g, (version, rows) in pe.ev.datasets(runs).items():
        stats = Counter(games=len(rows))
        actor = pe.controller(version).actor
        for i, r in enumerate(rows, 1):
            b = r["board"]
            c, expected = scan(actor, private_setup(b, 0), r["first"], r["events"])
            stats.update(c)
            if expected:
                print(g, i, expected, flush=True)
                before, single, after = both(
                    version, b, r["first"], r["events"], expected
                )
                if before[0] != r["score"]:
                    raise ValueError("incorrect base score")
                stats["single"] += 1
                stats["changed"] += expected[2].backed()
                stats["gain"] += after[0] - before[0]
                cases.append(
                    {
                        "group": g,
                        "game": i,
                        "at": expected[0],
                        "base": before,
                        "single": single,
                        "quiet": after,
                        "variants": variants(version, r, expected),
                    }
                )
        summary[g] = stats
        print(g, stats, flush=True)
    with output.open("x") as f:
        json.dump({"summary": summary, "cases": cases}, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
