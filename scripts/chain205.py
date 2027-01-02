"""Recreate the discovery game from the opening, without replayed actions."""

import json

from junqi.search.reserve204 import Reserve
from junqi.search.tempo205 import Player
from scripts import fresh202, fresh204, study205
from scripts.fresh198 import games, player
from scripts.last192 import ending


def run():
    _, army, first = list(fresh202.openings(fresh204.SEED))[60]
    b, f, _ = games.orient(army, first, [], 1)

    def original():
        return player(), player()

    def recapture():
        return Reserve(player()), player()

    def combined():
        return Reserve(Player(player())), player()

    results = {}
    for name, make in (
        ("control", original),
        ("reserve", recapture),
        ("combined", combined),
    ):
        line, score, side, opposite = games.verified(b, f, make)
        if name != "control" and side[0].trial != opposite[0].trial:
            raise ValueError("different recapture after rotation")
        results[name] = {"line": line, "score": score, "ending": ending(b, f, line)}
        print(name, len(line), score, results[name]["ending"], flush=True)
    for a, c in (("control", "reserve"), ("reserve", "combined")):
        left, right = results[a]["line"], results[c]["line"]
        k = next(i for i, (m, n) in enumerate(zip(left, right)) if m != n)
        print(a, c, k + 1, left[k][1:3], right[k][1:3])
    _, _, sample = study205.case()
    if results["reserve"]["line"][:125] != sample[:125]:
        raise ValueError("failed to reproduce the discovery game")
    return results


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    games.ev.web.setup()
    with args.out.open("x") as out:
        json.dump(run(), out, separators=(",", ":"))
