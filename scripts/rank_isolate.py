"""At each changed result insert the new comparator exactly once, with old plans."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advantage
from scripts import rank_audit as audit
from scripts import rank_games as games
from scripts import rank_mine

ev = games.ev


class Insert:
    def __init__(self, t, state):
        self.t = t
        self.state = state
        self.actor = ev.web.player.actor

    def step(self, own, seat, first, h, state):
        if len(h) == self.t:
            return games.candidate.step(own, seat, first, h, self.state)
        return ev.web.player.step(own, seat, first, h, state)


def margins(v):
    base = ev.web.player.actor
    data = rank_mine.context(base, v)
    if data:
        e, p, g, dist = data
        actions = advantage.shortlist(v, g, dist)
        if actions:
            scores = []
            for tag in (advantage.PROPOSAL, advantage.CHECK):
                x = advantage.features(base, v, e, p, dist, actions, tag)
                if x is None:
                    return None
                scores.append(
                    [
                        round(advantage.score(a.search.advantage[0], x), 6)
                        for a in (base, games.candidate.actor)
                    ]
                )
            return {"pair": actions, "scores": scores}
    return None


@torch.no_grad()
def replay(pair):
    g, r = pair
    b, f = g["board"], g["first"]
    t = next(i for i, (x, y) in enumerate(zip(g["events"], r["events"])) if x != y)
    prefix = g["events"][:t]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, prefix)
    state = audit.pending(ev.web.player, own, f, prefix)
    player = Insert(t, state)
    line, y = ev.arena.play(player, b, f, 0, prefix=prefix)
    if (
        ev.arena.play(player, b, f, 1, prefix=prefix) != (line, y)
        or ev.arena.result(b, f, line) != y
    ):
        raise ValueError("different seats or trajectory")
    same = line[t] == r["events"][t]
    return {
        "game": g["game"],
        "at": t,
        "same": same,
        "movers": rank_mine.mobile(v.board, 0),
        "before": g["events"][t : t + 3],
        "after": line[t : t + 3],
        "rank": margins(v),
        "scores": [g["score"], y, r["score"]],
        "end": [len(g["events"]), len(line), len(r["events"])],
    }


def run(source, alternative, weights, workers):
    pairs = [
        (g, r)
        for g, r in audit.checked(source, alternative)
        if g["score"] != r["score"]
    ]
    with ProcessPoolExecutor(
        workers, initializer=games.setup, initargs=(weights, "net")
    ) as pool:
        for report in pool.map(replay, pairs):
            print(json.dumps(report), flush=True)
    print("done", len(pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "alternative", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
