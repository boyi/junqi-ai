"""Screen checked 124 controls, then run both complete policies in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.regroup import features, offer, repeat, switch
from junqi.search.rescue import Defence
from scripts import reserve_search as reserve
from scripts.assault_search import safe_replacement
from scripts.flag_probe_trial import play


@dataclass(frozen=True)
class State:
    base: object = None
    used: bool = False
    staged: bool = False


def proposal(actor, v, old):
    if not repeat(v, old):
        return None
    prior = neural_prior(actor, v)
    pair = offer(v, old, prior)
    if pair is None:
        return None
    k, guard = pair
    new = v.actions[k]
    if not safe_replacement(v, old, new, Defence(v, guard)):
        return None
    return {
        "t": len(v.history),
        "moves": [old, new],
        "x": features(v, prior, old, k, guard),
    }


class Trial:
    """One offer per game. The model never sees either terminal line."""

    def __init__(self, base, net=None, *, mode="always"):
        self.mode = mode
        self.base = base
        self.actor = base.actor
        self.net = net
        self.trace = []

    def step(self, own, side, first, events, pending=None):
        s = pending or State()
        move, b = self.base.step(own, side, first, events, s.base)
        if s.used:
            return move, State(b, True)
        v = reconstruct(own, side, first, events)
        old = rotate(move, side)
        active = (
            s.base is not None and s.base.inner is not None
        ) or b.inner is not None
        if not active:
            d = proposal(self.actor, v, old)
            if d:
                d["staged"] = s.staged
                self.trace.append(d)
                if switch(self.mode, self.net, d["x"], s.staged):
                    move = rotate(d["moves"][1], side)
                return move, State(b, True)
        staged = (
            (s.base is None or s.base.until is None)
            and b.until is not None
            and b.until > len(events)
            and v.board[old[0]] == 10
            and not v.board[old[1]]
        )
        return move, State(b, False, staged)


def scan(row, actor):
    board, first = row["board"], row["first"]
    mem = Memory(private_setup(board, 0), 0, first)
    game = Game(board, first)
    proposals = {}
    for t, e in enumerate(row["events"]):
        p, i, j = e[:3]
        if p == 0 and mem.board[i] == 10 and not mem.board[j]:
            d = proposal(actor, mem.decision(), (i, j))
            if d:
                proposals[t] = d
        if game.step((i, j)) != e:
            raise ValueError("control event mismatch")
        mem.push(e)
    if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != row["score"]:
        raise ValueError("bad control result")
    return proposals


def setup():
    reserve.setup(Path("configs/reserve124.json"), False)


@torch.no_grad()
def compare(row, *, verified=False):
    base = reserve.player
    possible = scan(row, base.actor)
    result = {k: row[k] for k in ("n", "name", "first", "score")}
    result.update(after=row["score"], possible=len(possible))
    if not possible:
        return result
    board, first = row["board"], row["first"]
    ref = row["events"], row["score"]
    runs = []
    for seat in (0, 1):
        if not verified and play(base, board, first, seat) != ref:
            raise ValueError("124 changed")
        trial = Trial(base)
        line, score = play(trial, board, first, seat)
        runs.append((line, score, trial.trace))
    if runs[0] != runs[1]:
        raise ValueError("rotation changed decision")
    line, score, trace = runs[0]
    if not trace:
        if (line, score) != ref:
            raise ValueError("unexplained change")
        return result
    (d,) = trace
    t = d["t"]
    if (
        possible.get(t) != {k: d[k] for k in ("t", "moves", "x")}
        or line[:t] != ref[0][:t]
        or tuple(line[t][1:3]) != d["moves"][1]
    ):
        raise ValueError("wrong divergence")
    result.update(case=d, line=line, after=score)
    return result


def controls(original, changes):
    with original.open() as f, changes.open() as g:
        for row, r in zip(map(json.loads, f), map(json.loads, g), strict=True):
            if any(row[k] != r[k] for k in ("n", "name", "first", "score")):
                raise ValueError("wrong 124 control")
            yield dict(row, events=r.get("line", row["events"]), score=r["after"])


def run(original, changes, output, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup) as pool,
    ):
        for r in pool.map(compare, controls(original, changes)):
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("changes", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
