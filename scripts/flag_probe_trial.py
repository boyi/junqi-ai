"""Screen saved 114 controls and play every potential change from the opening."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search.flag_probe import ProbePlayer, start
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.breakthrough_trial import controls
from scripts.check_draws import choose


def play(player, board, first, seat, *, prefix=()):
    """Replay an optional public prefix, then start with no pending plan."""
    initial = [-r for r in reversed(board)] if seat else board
    game = Game(initial, first ^ seat)
    own = private_setup(initial, seat)
    opp = private_setup(initial, 1 - seat)
    pending = None
    events = []
    line = []
    while not game.is_terminal():
        if len(line) < len(prefix):
            move = rotate(tuple(prefix[len(line)][1:3]), seat)
        elif game.current_player() == seat:
            move, pending = player.step(own, seat, first ^ seat, events, pending)
        else:
            v = reconstruct(opp, 1 - seat, first ^ seat, events)
            move = rotate(choose(player.actor, v), 1 - seat)
        event = game.step(move)
        events.append(event)
        p, i, j, o, x, y = event
        if seat:
            x, y = [59 - u if u >= 0 else -1 for u in (y, x)]
        line.append([p ^ seat, *rotate((i, j), seat), o, x, y])
        if len(line) <= len(prefix) and line[-1] != list(prefix[len(line) - 1]):
            raise ValueError("incompatible public history")
    if len(line) < len(prefix):
        raise ValueError("prefix continues after termination")
    return line, (game.get_rewards()[seat] + 1) / 2


def compare(base, player, b, first, line, score, at):
    if play(base, b, first, 0) != (line, score):
        raise ValueError("recorded control mismatch")
    result = play(player, b, first, 0)
    if result != play(player, b, first, 1):
        raise ValueError("rotation changed the game")
    events, after = result
    if events[:at] != line[:at]:
        raise ValueError("screen missed an earlier change")
    if events == line:
        return None
    return len(line), len(events), score, after


def prefixes(job, baseline):
    """Yield controls with the cutoff before any 113/114 commitment."""
    n, row = job[0]
    if baseline["n"] != n or baseline["key"] != row["key"]:
        raise ValueError("unpaired layout")
    active = {}
    for g in baseline["games"]:
        if g["mode"] == 1:
            if (g["first"], g["side"]) in active:
                raise ValueError("repeated branch")
            active[g["first"], g["side"]] = g
    for f, p, b, line, score, stop in controls(job):
        if score != baseline["before"][2 * p + f]:
            raise ValueError("wrong 113 control")
        g = active.pop((f, p), None)
        if g is not None:
            t = g["t"]
            if not 0 <= t < stop or line[t][:3] != [0, *g["old"]]:
                raise ValueError("wrong 114 fork")
            stop = t
            line = line[:t] + g["line"]["events"]
            score = g["line"]["score"]
        yield (n + 1, 2 * p + f), (b, f ^ p, line, score, stop)
    if active:
        raise ValueError("unknown 114 seat")


def screen(job, baseline, counts, *, contact=None):
    """The initial filter is a superset of the policy trigger.

    Stop at the first committed winning plan. ProbePlayer never overrides
    these plans, including on the final move of a continuation.
    """
    for label, (b, first, line, score, stop) in prefixes(job, baseline):
        counts["games"] += 1
        mem = Memory(private_setup(b, 0), 0, first)
        for k, event in enumerate(line[:stop]):
            turn, i, j = event[:3]
            if (
                contact is not None
                and not turn
                and (mem.board[j] == -13 or -12 in mem.board)
                and contact(mem.decision(), (i, j))
            ):
                counts["contacts"] += 1
                yield label, (b, first, line, score, k)
                break
            if not turn and mem.board[i] == 9 and j < 10 and not mem.board[j]:
                v = mem.decision()
                if any(
                    y in (1, 3) and v.board[y] == -13 and v.board[x] < 9
                    for x, y in v.actions
                ):
                    counts["probes"] += 1
                    if start(v, (i, j)):
                        counts["candidates"] += 1
                        yield label, (b, first, line, score, k)
                        break
            mem.push(event)


def run(paths, tempo, parent, balanced, quiet, finish, attack):
    torch.set_num_threads(1)
    _, base = load()
    player = ProbePlayer(*(ROOT / name for name in FILES))
    jobs = zip(
        grouped(paths),
        *(records(p) for p in (tempo, parent, balanced, quiet, finish)),
        strict=True,
    )
    counts = Counter()
    for job, baseline in zip(jobs, records(attack), strict=True):
        for label, args in screen(job, baseline, counts):
            result = compare(base.player, player, *args)
            if result is not None:
                counts["changed"] += 1
                counts["delta"] += result[-1] - result[-2]
                print(label, args[-1] + 1, result, flush=True)
    if not counts["games"]:
        raise ValueError("empty controls")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tempo", "parent", "balanced", "quiet", "finish", "attack"):
        parser.add_argument(name, type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    run(**vars(parser.parse_args()))
