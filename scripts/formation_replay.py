"""Compare 119 with the offline relief plan, preserving the exact public prefix."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.challenge119 import reverse
from scripts import formation_eval as arena
from scripts.after_rows import grouped
from scripts.flag_probe_trial import play
from scripts.formation_rescue import Trial, openings


def old_games(paths):
    for n, group in grouped(paths):
        for rec in group["pair"]:
            b, e = rec["initial"], rec["events"]
            for side in (0, 1):
                board = [-x for x in b[::-1]] if side else b
                events = [list(reverse(x)) for x in e] if side else e
                yield {
                    "n": n,
                    "name": str(side),
                    "first": rec["first"] ^ side,
                    "board": board,
                    "events": events,
                }


def cases(rows, archive, allow_contested):
    for row in rows:
        b, f, line = row["board"], row["first"], row["events"]
        for k, _ in openings(b, f, line, allow_contested=allow_contested):
            # Older 061 games only supply positions. Newly logged 119 games
            # must instead agree all the way from the opening.
            yield row, k, archive, allow_contested
            if not archive:
                break


def compare(job):
    row, k, archive, allow_contested = job
    b, f, line = row["board"], row["first"], row["events"]
    prefix = line[:k] if archive else []
    result = []
    for player in (arena.player, Trial(arena.player, allow_contested=allow_contested)):
        outcome = play(player, b, f, 0, prefix=prefix)
        if outcome != play(player, b, f, 1, prefix=prefix):
            raise ValueError("seat changed the replay")
        moves, score = outcome
        if moves[:k] != line[:k]:
            raise ValueError("changed before the first proposed rescue")
        result.append({"events": moves, "score": score})
    if not archive and result[0] != {"events": line, "score": row["score"]}:
        raise ValueError("119 control changed")
    return {
        "n": row["n"],
        "name": row["name"],
        "first": f,
        "board": b,
        "k": k,
        "games": result,
    }


def run(paths, output, workers, archive, allow_contested):
    if archive:
        rows = old_games(paths)
    else:
        if len(paths) != 1:
            raise ValueError("expected one strong arena output")
        rows = map(json.loads, paths[0].read_text().splitlines())
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.setup119) as pool,
    ):
        for r in pool.map(compare, cases(rows, archive, allow_contested)):
            a, b = r["games"]
            print(
                r["n"],
                r["name"],
                r["first"],
                r["k"],
                a["score"],
                b["score"],
                a != b,
                flush=True,
            )
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--allow-contested", action="store_true")
    run(**vars(p.parse_args()))
