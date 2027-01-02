"""Check a proposed change in paired compatible worlds before using it."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.models import flag_signal
from junqi.models import headquarters as hq
from junqi.search.matched import fast
from scripts import flag_signal_fit as fit
from scripts import flag_signal_rows, hq_model
from scripts.flag_location_rows import games, swap
from scripts.route_variants import draws

DRAWS = 8


def load():
    return json.loads(Path("configs/signal187.json").read_text())


def support(p, left, right):
    # Require the advantage to survive shrinking the flag estimate to 50:50.
    return min((left + right) / 2, p * left + (1 - p) * right)


@torch.no_grad()
def proposal(actor, model, v, old):
    offer = hq_model.compare(actor, v, old)
    if offer is None:
        return None
    mode = model["mode"]
    r = {"signal": flag_signal.inverse(actor, v), "x": hq.inputs(actor.search, v)}
    p = fit.probability(model, r, mode)
    new = fit.decide(model, old, offer, p, model["margin"])
    if new == old:
        return None
    boards = []
    for b in draws(v, DRAWS, 18702):
        left = b if b[1] == -12 else swap(b)
        boards.extend((left, swap(left)))
    scores = fast(actor, v, old, new, boards)
    gains = [sum(z - y for y, z in scores[i::2]) / DRAWS for i in (0, 1)]
    return {
        "old": old,
        "new": new,
        "p": p,
        "gains": gains,
        "accepted": support(p, *gains) > model["margin"],
    }


def screen(g, *, model):
    v, old = flag_signal_rows.opportunity(g)
    plan = proposal(games.ev.web.player.actor, model, v, old)
    return {"key": g["key"], "plan": plan}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with a.games.open() as src:
        jobs = [
            g
            for g in map(json.loads, src)
            if g["key"][0] in ("test", "archive", "confirm")
            and flag_signal_rows.opportunity(g)
        ]
    games.write(a.output, a.workers, partial(screen, model=load()), jobs)
