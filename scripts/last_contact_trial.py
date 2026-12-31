"""Screen 114 histories, then replay possible 116/117 divergences both ways."""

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
        raise ValueError("116 rotation changed the game")
    after = play(player, board, first, 0)
    if play(player, board, first, 1) != after:
        raise ValueError("117 rotation changed the game")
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


def run(paths, tempo, parent, balanced, quiet, finish, attack, race_only=False):
    torch.set_num_threads(1)
    load()  # Require the frozen weights.
    base = ProbePlayer(*(ROOT / name for name in FILES))
    cls = RacePlayer if race_only else MobilePlayer
    player = cls(*(ROOT / name for name in FILES))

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
    parser.add_argument("--race-only", action="store_true")
    run(**vars(parser.parse_args()))
