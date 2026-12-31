"""Search trial with a single private intention lasting exactly one opposing reply."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import regroup
from junqi.models import regroup_value as value
from junqi.models.replan import Intention, features, options
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts.assault_search import safe_replacement
from scripts.flag_probe_trial import play


@dataclass(frozen=True)
class State:
    inner: object = None
    used: bool = False
    plan: Intention | None = None


def proposal(actor, v, old, plan, backup=False):
    d = options(actor, v, old, plan)
    if d is None:
        return None
    defence = Defence(v)
    j = old[1]
    if plan is not None and v.board[j] < 0:
        ev = Evidence(v.history)
        # Do not abandon an available exchange against a proven attacker.
        if ev.kills[ev.at[j]] or min(defence.guard.known[j]) >= 7:
            return None
    if safe_replacement(v, old, d["moves"][1], defence):
        return d
    if backup and plan is not None:
        prior = neural_prior(actor, v)
        remaining = prior.copy()
        k = v.actions.index(d["moves"][1])
        for _ in range(2):
            remaining[k] = 0
            if not (pair := regroup.other(v, remaining)):
                break
            k, guard = pair
            new = v.actions[k]
            if safe_replacement(v, old, new, defence):
                x = features(v, prior, old, k, guard, second=True)
                return {"t": d["t"], "moves": [old, new], "x": x}
    return None


def use(d, selector):
    if isinstance(selector, bool):
        return selector
    if isinstance(selector, value.Value):
        return selector.prefer([row[: regroup.WIDTH] for row in d["x"]])
    return selector.prefer(d["x"])


class Trial:
    """Pass the returned state, starting with None. Trace is write-only for play."""

    def __init__(self, base, root, reply, backup=False):
        self.backup = backup
        self.base = base
        self.actor = base.actor
        self.root = root
        self.reply = reply
        self.trace = []

    @torch.no_grad()
    def step(self, own, side, first, events, pending=None):
        s = State() if pending is None else pending
        if not isinstance(s, State):
            raise TypeError("invalid replan state")
        move, b = self.base.step(own, side, first, events, s.inner)
        default = State(b, s.used)
        if (
            (s.used and s.plan is None)
            or b.inner is not None
            or (s.inner is not None and s.inner.inner is not None)
        ):
            return move, default
        v = reconstruct(own, side, first, events)
        d = proposal(self.actor, v, rotate(move, side), s.plan, self.backup)
        if not d:
            return move, default
        self.trace.append(d)
        change = use(d, self.reply if s.plan is not None else self.root)
        plan = Intention(d["t"], *d["moves"]) if change and not s.used else None
        if change:
            move = rotate(d["moves"][1], side)
        return move, State(b, True, plan)


def scan(actor, r, backup=False):
    """Rebuild both decision inputs from their respective public prefixes."""
    if not (d := r.get("case")):
        if "line" in r or r["after"] != r["score"]:
            raise ValueError("unexpected second line")
        game = fit.replay(r["board"], r["first"], r["events"])
        if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != r["score"]:
            raise ValueError("bad control")
        return None, None
    own = private_setup(r["board"], 0)
    first = r["first"]
    t = d["t"]
    a, b = r["events"], r["line"]
    x = fit.public_case(actor, r["board"], first, a[:t], d)
    fit.reward(r["board"], first, a[:t], d["moves"], [(a, r["score"]), (b, r["after"])])
    root = proposal(
        actor, reconstruct(own, 0, first, a[:t]), tuple(d["moves"][0]), None
    )
    if (
        not root
        or [row[: regroup.WIDTH] for row in root["x"]] != x
        or list(map(list, root["moves"])) != d["moves"]
    ):
        raise ValueError("first choice changed")
    if len(b) <= t + 2:
        return root, None
    v = reconstruct(own, 0, first, b[: t + 2])
    plan = Intention(t, *root["moves"])
    return root, proposal(actor, v, tuple(b[t + 2][1:3]), plan, backup)


def rotated(base, row, selectors, backup=False):
    records = []
    for seat in (0, 1):
        trial = Trial(base, *selectors, backup=backup)
        line, score = play(trial, row["board"], row["first"], seat)
        records.append((line, score, trial.trace))
    if records[0] != records[1]:
        raise ValueError("rotation changed play or decision inputs")
    return records[0]


@torch.no_grad()
def compare(job, backup=False):
    i, r = job
    base = search.reserve.player
    root, reply = scan(base.actor, r, backup)
    result = {
        "i": i,
        "backup": backup,
        "root": root,
        "reply": None,
        "points": r["after"],
        "possible": bool(reply),
    }
    if reply is None:
        return result
    line, score, trace = rotated(base, r, (True, True), backup)
    if trace == [root]:
        if (line, score) != (r["line"], r["after"]):
            raise ValueError("unexplained plan change")
        return result
    t = reply["t"]
    if (
        trace != [root, reply]
        or line[:t] != r["line"][:t]
        or tuple(line[t][1:3]) != reply["moves"][1]
    ):
        raise ValueError("unmatched second choice")
    result.update(reply=reply, points=score, events=line)
    return result


def run(source, output, workers, backup=False):
    with (
        source.open() as f,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=search.setup) as pool,
    ):
        for result in pool.map(
            partial(compare, backup=backup), enumerate(map(json.loads, f), 1)
        ):
            print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
            if result["possible"]:
                print(result["i"], bool(result["reply"]), result["points"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--backup", action="store_true")
    run(**vars(p.parse_args()))
