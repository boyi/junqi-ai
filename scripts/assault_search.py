"""Check whether the fast policy's lessons transfer to the searched 119 player."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.assault import attack, choose, restore
from junqi.search.blockade import analyze
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from scripts import formation_eval
from scripts.flag_probe_trial import play


def proposal(base, net, v, old, direct):
    """Never override an unrelated searched move or a known flag tactic."""
    if not attack(v, old):
        return None
    if direct is not None and v.moved[old[1]]:
        return None
    p = neural_prior(base.actor, v)
    if v.actions[p.index(max(p))] != old:
        return None
    k, _ = choose(v, p, base.nets, net)
    new = v.actions[k]
    if new == old:
        return None
    defence = Defence(v)
    guard = defence.guard
    if direct is not None and (
        11 not in guard.known[old[1]] or choose(v, p, base.nets, direct)[0] != k
    ):
        return None
    return safe_replacement(v, old, new, defence)


def safe_replacement(v, old, new, defence):
    guard = defence.guard
    if (
        guard.probes
        or guard.danger
        or guard.forced
        or new not in choices(v, guard=guard)
    ):
        return None
    if analyze(v, old).can_win or analyze(v, new).can_lose:
        return None
    if defence.check([new], 3, False):
        return None
    for depth in (1, 2, 3):
        if defence.check([old], depth, True) and not defence.check([new], depth, True):
            return None
    return new


@dataclass(frozen=True)
class Used:
    inner: object


class Trial:
    """Keep the base plans. Only the single-model diagnostic passes direct=None."""

    def __init__(self, base, net, direct):
        self.base = base
        self.actor = base.actor
        self.net = net
        self.direct = direct

    def step(self, own, side, first, events, pending=None):
        used = isinstance(pending, Used)
        move, state = self.base.step(
            own, side, first, events, pending.inner if used else pending
        )
        if used:
            return move, Used(state)
        if pending is not None or state is not None:
            return move, state
        v = reconstruct(own, side, first, events)
        new = proposal(self.base, self.net, v, rotate(move, side), self.direct)
        return (rotate(new, side), Used(None)) if new else (move, state)


def scan(row, player):
    """Screen 119 controls before rerunning all possible changes from the opening."""
    board, first = row["board"], row["first"]
    mem = Memory(private_setup(board, 0), 0, first)
    game = Game(board, first)
    options = {}
    attacks = 0
    for t, event in enumerate(row["events"]):
        p, i, j = event[:3]
        if p == 0 and j < 10:
            v = mem.decision()
            if attack(v, (i, j)):
                attacks += 1
                m = proposal(player.base, player.net, v, (i, j), player.direct)
                if m:
                    options[t] = m
        if game.step((i, j)) != event:
            raise ValueError("bad control event")
        mem.push(event)
    if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != row["score"]:
        raise ValueError("bad control result")
    return attacks, options


def setup(path, direct):
    global player
    formation_eval.setup119()
    second = restore(json.loads(direct.read_text())) if direct else None
    player = Trial(formation_eval.player, restore(json.loads(path.read_text())), second)


@torch.no_grad()
def compare(row):
    attacks, options = scan(row, player)
    result = {k: row[k] for k in ("n", "name", "first", "score")}
    result.update(attacks=attacks, possible=len(options), after=row["score"])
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


def run(net, source, output, workers, direct):
    with (
        source.open() as f,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(net, direct)) as pool,
    ):
        for r in pool.map(compare, map(json.loads, f)):
            print(json.dumps(r), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--direct",
        type=Path,
        default=Path("configs/assault123-direct.json"),
        help="require a possible mine and agreement with this return-only model",
    )
    modes.add_argument(
        "--single",
        dest="direct",
        action="store_const",
        const=None,
        help="diagnostic only: disable both the mine check and the second model",
    )
    run(**vars(p.parse_args()))
