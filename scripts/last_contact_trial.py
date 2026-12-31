"""Screen 114 histories, then replay possible last-piece or engineer divergences both ways."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.search.flag_probe import ProbePlayer
from junqi.search.last_contact import MobilePlayer, RacePlayer
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.flag_probe_trial import play, screen


def compare(base, player, board, first, line, score, at):
    before = play(base, board, first, 0)
    if play(base, board, first, 1) != before:
        raise ValueError("baseline rotation changed the game")
    after = play(player, board, first, 0)
    if play(player, board, first, 1) != after:
        raise ValueError("candidate rotation changed the game")
    a, s = before
    b, t = after
    if a[:at] != line[:at] or b[:at] != line[:at]:
        raise ValueError("missed an earlier change")
    if a == line and s != score:
        raise ValueError("recorded score mismatch")
    if a == b:
        if s != t:
            raise ValueError("identical game with different scores")
        return None
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if k is None:
        raise ValueError("inconsistent terminal length")
    if a[k][0] or b[k][0]:
        raise ValueError("opponent diverged first")
    return k + 1, a[k][1:3], b[k][1:3], len(a), len(b), s, t


def run(
    paths,
    tempo,
    parent,
    balanced,
    quiet,
    finish,
    attack,
    race_only=False,
    entry=False,
    gate=False,
    choice=None,
):
    torch.set_num_threads(1)
    load()  # Require the frozen weights.
    if choice is not None:
        from junqi.search.choice_attack import ChoicePlayer
        from junqi.search.engineer_race import GatePlayer

        before, cls = GatePlayer, ChoicePlayer
    elif gate:
        from junqi.search.engineer_race import GatePlayer

        before, cls = RacePlayer, GatePlayer
    elif entry:
        from junqi.search.engineer_entry import EntryPlayer

        before, cls = RacePlayer, EntryPlayer
    else:
        before, cls = ProbePlayer, RacePlayer if race_only else MobilePlayer
    base = before(*(ROOT / name for name in FILES))
    kwargs = {"choice": choice} if choice is not None else {}
    player = cls(*(ROOT / name for name in FILES), **kwargs)

    def contact(v, old):
        return player.proposal(v, old) is not None

    jobs = zip(
        grouped(paths),
        *(records(p) for p in (tempo, parent, balanced, quiet, finish)),
        strict=True,
    )
    counts = Counter()
    for job, baseline in zip(jobs, records(attack), strict=True):
        for label, args in screen(job, baseline, counts, contact=contact):
            result = compare(base, player, *args)
            if result is not None:
                counts["changed"] += 1
                counts["delta"] += result[-1] - result[-2]
                print(label, result, flush=True)
    if not counts["games"]:
        raise ValueError("empty controls")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tempo", "parent", "balanced", "quiet", "finish", "attack"):
        parser.add_argument(name, type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--race-only", action="store_true")
    group.add_argument(
        "--entry", action="store_true", help="compare 117 with staging alone"
    )
    group.add_argument("--gate", action="store_true", help="compare 117 with full 118")
    group.add_argument(
        "--choice", type=Path, help="compare 118 with the specified 119 placement net"
    )
    run(**vars(parser.parse_args()))
