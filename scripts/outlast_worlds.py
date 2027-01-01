"""Condition on the same quiet reply, then vary hidden deployments."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast
from junqi.search.evidence import Evidence
from junqi.search.rival_draws import draws
from scripts.outlast_eval import ev
from scripts.relief_worlds import play, unchanged


def compare(game, pair):
    n, first, t = game["game"], game["first"], pair["at"]
    own = private_setup(game["board"], 0)
    prefix = game["events"][:t] + pair["suffix"][:2]
    v = reconstruct(own, 0, first, prefix)
    actor = ev.web.player.actor
    old, post = ev.web.player.step(own, 0, first, prefix)
    move = outlast.follow(actor, v, old, False)
    # The two continuations rejoin 140 with empty state after this move.
    if (
        post != outlast.State()
        or pair["offer"]["extra"]
        or pair["suffix"][2][1:3] != list(move)
        or move == old
    ):
        raise ValueError("expected a final adjustment")
    remaining = sorted(Evidence(v.history).at.values())
    patterns = set()
    scores = Counter()
    for i, b in enumerate(draws(actor.search, v, 16)):
        patterns.add(tuple(b[k] for k in remaining))
        for args in unchanged(v, b, first, prefix):
            if outlast.follow(actor, reconstruct(*args), old, False) != move:
                raise ValueError("different continuation")
        scores[
            tuple(play((n, i, b, first, prefix, m))["score"] for m in (old, move))
        ] += 1
    print(n, old, move, len(patterns), scores, flush=True)


def run(source, pairs):
    ev.web.setup()
    done = []
    with source.open() as a, pairs.open() as b:
        for g, p in zip(map(json.loads, a), map(json.loads, b), strict=True):
            if g["group"] != p["group"] or g["game"] != p["game"]:
                raise ValueError("mixed games")
            if g["group"] == "149" and g["game"] in (95, 127):
                compare(g, p)
                done.append(g["game"])
    if done != [95, 127]:
        raise ValueError("missing example")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("pairs", type=Path)
    run(**vars(parser.parse_args()))
