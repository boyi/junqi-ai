"""Score predicted opponent moves after quiet play, publishing aggregates only."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch

from junqi import challenge114, challenge140
from junqi.agents.inference import neural_prior
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.search import paired_reserve as paired

STATIC = ("uniform", "prior", "fast", "searched", "blend")


MODES = (*STATIC, "smooth", "adaptive")


def mix(u, s, alpha):
    return Counter({k: (1 - alpha) * u[k] + alpha * s[k] for k in u.keys() | s.keys()})


def attacks(dist, board):
    return sum(x for k, x in dist.items() if k and board[k[1]] > 0)


@dataclass
class Adapt:
    """Fit one convex weight online per match, with a unit prior at 0.5."""

    numerator: float = 0.5
    denominator: float = 1.0

    @property
    def weight(self):
        return max(0.0, min(1.0, self.numerator / self.denominator))

    def observe(self, u, s, actual, board):
        # Minimise squared errors on both the reply distribution and combat.
        for k in sorted(u.keys() | s.keys()):
            delta = s[k] - u[k]
            self.numerator += delta * (int(k == actual) - u[k])
            self.denominator += delta * delta
        attack = attacks(u, board)
        delta = attacks(s, board) - attack
        self.numerator += delta * (int(board[actual[1]] > 0) - attack)
        self.denominator += delta * delta


def add(dist, key, mass):
    dist[key] += mass / paired.COUNT


@torch.no_grad()
def forecast(base, v, move):
    if move not in v.actions or v.board[move[1]]:
        raise ValueError("expected a quiet move")
    actor = base.actor
    result = {name: Counter() for name in STATIC}
    for b in paired.sample(actor, base.base.nets, v):
        game = paired.Simulation(b, v.history)
        game.move(move)
        if game.game.is_terminal():
            for dist in result.values():
                add(dist, (), 1)
            continue
        u = game.decision()
        prior = neural_prior(actor, u)
        searched = actor.search.refine(actor, u, prior.copy())
        for m, p in zip(u.actions, prior, strict=True):
            key = rotate(m, 1)
            add(result["uniform"], key, 1 / len(prior))
            add(result["prior"], key, p)
            add(result["blend"], key, p / 2)
        best = rotate(u.actions[searched.index(max(searched))], 1)
        add(result["searched"], best, 1)
        add(result["blend"], best, 0.5)
        add(result["fast"], rotate(u.actions[prior.index(max(prior))], 1), 1)
    return result


def metrics(dist, actual, board):
    if (
        not dist
        or min(dist.values()) < 0
        or not math.isclose(sum(dist.values()), 1, abs_tol=1e-5)
    ):
        raise ValueError("invalid response mass")
    p = dist[actual]
    score = 1 - 2 * p + sum(x * x for x in dist.values())
    hit = actual == min(dist, key=lambda k: (-dist[k], k))
    combat = attacks(dist, board)
    return (
        score,
        int(p > 0),
        int(hit),
        p,
        combat,
        (combat - int(board[actual[1]] > 0)) ** 2,
    )


def setup():
    global player
    torch.set_num_threads(1)
    player = challenge140.load()[1].player


def evaluate(match):
    own, first, h = match
    view = Memory(own, 0, first)
    other = Memory(own[::-1], 1, 1 - first)
    totals = Counter()
    adapt = Adapt()
    for t, e in enumerate(h):
        if e[0] or e[3] or t + 1 == len(h):
            view.push(e)
            other.push(reverse(e))
            continue
        v = view.decision()
        if v != other.decision():
            raise ValueError("different observations")
        forecasts = forecast(player, v, tuple(e[1:3]))
        view.push(e)
        other.push(reverse(e))
        u, s = forecasts["uniform"], forecasts["searched"]
        forecasts["smooth"] = mix(u, s, 0.5)
        forecasts["adaptive"] = mix(u, s, adapt.weight)
        # Look up the realised reply only after the forecasts are closed.
        actual = tuple(h[t + 1][1:3])
        adapt.observe(u, s, actual, view.board)
        totals["n"] += 1
        totals["combat"] += int(view.board[actual[1]] > 0)
        for mode in MODES:
            for i, x in enumerate(metrics(forecasts[mode], actual, view.board)):
                totals[mode, i] += x
    return totals


def controls(path, offset):
    with path.open() as f:
        for i, g in enumerate(
            islice(map(json.loads, f), offset, offset + 8), offset + 1
        ):
            if (g["group"], g["game"]) != ("150", i):
                raise ValueError("wrong machine controls")
            yield private_setup(g["board"], 0), g["first"], g["events"]


def verified114(folder):
    """Referee-only, on the server. Do not send the full record to a player."""
    trial = challenge114.load()[1]
    expected = (1, "94442e86097b08df", challenge114.TAG, trial.digest)
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        if (
            "result" not in r
            or tuple(r.get(k) for k in ("consent", "code", "model", "weights"))
            != expected
        ):
            continue
        replay(r)
        yield r


def volunteered(folder, *, scored=False):
    for r in verified114(folder):
        side = 1 - r["side"]
        own = private_setup(r["initial"], side)
        h = r["events"]
        sample = (
            own[::-1] if side else own,
            r["first"] ^ side,
            list(map(reverse, h)) if side else h,
        )
        if scored:
            if r["players"][1 - side] != "human" or r["players"][side] != "a":
                raise ValueError("wrong human seat")
            winner = r["result"][0]
            sample += (0.5 if winner == 2 else float(winner == side),)
        yield sample


def run(machine, volunteers, workers, offset=0):
    if offset and not machine:
        raise ValueError("offset applies only to machine controls")
    torch.set_num_threads(1)
    inputs = list(controls(machine, offset) if machine else volunteered(volunteers))
    if not inputs or (machine and len(inputs) != 8):
        raise ValueError("incomplete cohort")
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        rows = list(pool.map(evaluate, inputs))
    all_moves = sum(rows, Counter())
    n = all_moves["n"]
    if not n:
        raise ValueError("no quiet moves")
    print("games / replies / attacks", len(rows), n, all_moves["combat"])
    print("Brier, covered, top, mass, attack rate, attack Brier, per-game Brier")
    for name in MODES:
        mean = [x[name, 0] / x["n"] for x in rows if x["n"]]
        print(
            name,
            *[
                int(all_moves[name, i])
                if i in (1, 2)
                else round(all_moves[name, i] / n, 5)
                for i in range(6)
            ],
            round(sum(mean) / len(mean), 5),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--machine", type=Path)
    kind.add_argument("--volunteers", type=Path)
    parser.add_argument("--offset", type=int, choices=(0, 8), default=0)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
