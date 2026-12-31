"""Audit the searched 119 controls and rerun every possible change in both seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.reserve import OPENING, defer, restore, speculative
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from scripts import formation_eval
from scripts.assault_search import safe_replacement
from scripts.flag_probe_trial import play


@dataclass(frozen=True)
class Pending:
    inner: object = None
    until: int | None = None


class Trial:
    def __init__(self, base, net, *, broad=False):
        self.mode = "learned" if broad else "unseen"
        self.base = base
        self.net = net
        self.actor = base.actor

    def propose(self, v, old, until):
        if not speculative(v, old):
            return None, until
        p = neural_prior(self.actor, v)
        if v.actions[p.index(max(p))] != old:
            return None, until
        fresh = until is None
        k, until = defer(v, p, self.net, self.mode, until)
        if k is None:
            return None, until
        new = safe_replacement(v, old, v.actions[k], Defence(v))
        # A veto consumes the initial offer without arming a later deferral.
        if fresh and new is None:
            until = len(v.history)
        return new, until

    def step(self, own, side, first, events, pending=None):
        state = pending or Pending()
        move, inner = self.base.step(own, side, first, events, state.inner)
        if state.inner is not None or inner is not None:
            return move, Pending(inner, state.until)
        v = reconstruct(own, side, first, events)
        alt, until = self.propose(v, rotate(move, side), state.until)
        return (rotate(alt, side) if alt else move), Pending(None, until)


def scan(row, player):
    """Superset of first divergences. Ignore plan vetoes, allow a fresh option."""
    board, first = row["board"], row["first"]
    mem = Memory(private_setup(board, 0), 0, first)
    game = Game(board, first)
    candidates = {}
    contacts = []
    alive = board.copy()
    for t, event in enumerate(row["events"]):
        p, i, j, o = event[:4]
        if t < OPENING and p == 0 and mem.board[i] == 10 and mem.board[j] < 0:
            v = mem.decision()
            e = Evidence(v.history)
            token = e.at[j]
            key = "ate" if e.kills[token] else "moved" if e.steps[token] else "still"
            new, until = player.propose(v, (i, j), None)
            contacts.append([t, key, -alive[j], until])
            if new:
                candidates[t] = new
        if game.step((i, j)) != event:
            raise ValueError("invalid control")
        if o != 2:
            alive[j] = 0 if o == 3 else alive[i]
        alive[i] = 0
        mem.push(event)
    if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != row["score"]:
        raise ValueError("invalid control score")
    return contacts, candidates


def setup(net, broad):
    global player
    formation_eval.setup119()
    player = Trial(
        formation_eval.player, restore(json.loads(net.read_text())), broad=broad
    )


@torch.no_grad()
def compare(row):
    contacts, options = scan(row, player)
    result = {k: row[k] for k in ("n", "name", "first", "score")}
    result.update(contacts=contacts, possible=len(options), after=row["score"])
    if not options:
        return result
    board, first = row["board"], row["first"]
    ref = row["events"], row["score"]
    if any(play(player.base, board, first, seat) != ref for seat in (0, 1)):
        raise ValueError("119 control did not reproduce")
    line, score = play(player, board, first, 0)
    if play(player, board, first, 1) != (line, score):
        raise ValueError("changed after swapping sides")
    if line != ref[0]:
        t = next(k for k, (a, b) in enumerate(zip(ref[0], line)) if a != b)
        if options.get(t) != tuple(line[t][1:3]):
            raise ValueError("unscreened divergence")
        result.update(t=t, after=score, line=line)
    return result


def run(net, source, output, workers, broad):
    with (
        source.open() as f,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(net, broad)) as pool,
    ):
        for r in pool.map(compare, map(json.loads, f)):
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--net", type=Path, default=Path("configs/reserve124.json"))
    p.add_argument("--broad", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
