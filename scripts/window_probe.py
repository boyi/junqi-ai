"""Exploratory attack against 061 when the flag is still ambiguous."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.flag_window import windows
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from junqi.web.service import BUNDLED
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.search_labels import replay_line
from scripts.teach_probe import best
from scripts.window_audit import prove, worlds
from scripts.window_finish import ADJACENT


def probe(v, old):
    """A positioning move, never a commitment to attack a particular hidden HQ."""
    check(v)
    if old not in v.actions:
        raise ValueError("invalid proposal")
    if v.board[old[1]] or v.quiet >= 68 or v.board[1] != -13 or v.board[3] != -13:
        return old
    options = [m for m in v.actions if m[1] in ADJACENT and not v.board[m[1]]]
    if not options:
        return old
    hits = windows(v, options)
    if hits.get(old) or not any(hits.values()):
        return old
    g = Guard(v, Evidence(v.history))
    if (
        g.probes
        or g.forced
        or terminal_moves(v, g)[0]
        or not all(12 in g.known[h] for h in (1, 3))
    ):
        return old
    candidates = [m for m in options if hits[m] and m in g.allowed]
    if not candidates:
        return old
    safe = Defence(v, g).check(candidates, 2, True)
    return min(safe, key=lambda m: (-len(hits[m]), m), default=old)


def setup():
    global actor
    torch.set_num_threads(1)
    actor = load_actor(BUNDLED["TACTIC-061"])


def check_move(v, old, m):
    scores = probabilities(actor, v)
    if best(v, scores) != old:
        raise ValueError("could not reproduce baseline")
    hits = windows(v, [m])[m]
    replies = []
    for flag, b in worlds(v, 891001 + len(v.history)):
        u = Simulation(b, v.history).decision()
        if u != v or probabilities(actor, u) != scores or probe(u, old) != m:
            raise ValueError("hidden substitution changed decision")
        replies.append([flag, prove(u, b, flag, m) if flag in hits else None])
    if [h for h, _ in replies] != [1, 3] or not hits:
        raise ValueError("expected conditional attack with both HQs feasible")
    return {"t": len(v.history), "base": old, "move": m, "replies": replies}


def finish(b, v, old, m):
    log = [check_move(v, old, m)]
    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("prefix mismatch")
    sim.move(m)
    while not sim.game.is_terminal():
        u = sim.decision()
        check(u)
        action = choose(actor, u)
        if sim.game.current_player() == 0:
            new = probe(u, action)
            if new != action:
                log.append(check_move(u, action, new))
                action = new
        sim.move(action)
    line = {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}
    replay_line(b, v, m, line)
    return log, line


def contest(row):
    games = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        done = set()
        for t, e in enumerate(r["events"]):
            p = e[0]
            if p not in done and not e[3]:
                v = mem[p].decision()
                old = rotate(e[1:3], p)
                m = probe(v, old)
                if m != old:
                    if v != decision(r, t):
                        raise ValueError("memory mismatch")
                    done.add(p)
                    b = r["initial"] if not p else [-x for x in reversed(r["initial"])]
                    changes, line = finish(b, v, old, m)
                    games.append(
                        {
                            "first": f,
                            "side": p,
                            "base": score(r, p),
                            "line": line,
                            "changes": changes,
                        }
                    )
            for a in mem:
                a.push(e)
    return {"key": row["key"], "games": games}


def run(source, target, workers, verify):
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        played = pool.map(contest, inputs(source))
        if verify:
            for a, b in zip(played, records(target), strict=True):
                if json.loads(json.dumps(a)) != b:
                    raise ValueError("different game")
        else:
            target.touch(exist_ok=False)
            for result in played:
                append(target, [result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    run(a.source, a.target, a.workers, a.verify)
