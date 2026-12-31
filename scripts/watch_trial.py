"""Compare the two-turn watch with its frozen single-step control."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models.locator import load
from junqi.search import watch
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.bomb_audit import branches
from scripts.check_draws import choose
from scripts.commander_audit import window
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def continuation(policy, v, b, z, line):
    s = Simulation(b, v.history)
    if s.decision() != v:
        raise ValueError("different decision")
    state = watch.EMPTY
    trace = []
    prefix = True
    while not s.game.is_terminal():
        if s.game.current_player():
            m = choose(agent.actor, s.decision())
        else:
            u = s.decision()
            result = policy(u, state)
            ref, m, nxt, pick = result
            if not s.prefix and (
                m != tuple(z["move"]) or ref.move != tuple(z["old"]) or not pick
            ):
                raise ValueError("cannot reproduce the original departure")
            if pick:
                verify(u, state, result, policy=policy)
                if s.prefix:
                    prefix = False
                    trace.append(
                        {
                            "offset": len(s.prefix),
                            "old": ref.move,
                            "move": m,
                            "score": pick.comparison._asdict(),
                        }
                    )
            state = nxt
        s.move(m)
        if prefix and (
            len(s.prefix) > len(line) or list(s.prefix[-1]) != line[len(s.prefix) - 1]
        ):
            raise ValueError("baseline diverged without a watch intervention")
    actual = [list(e) for e in s.prefix]
    if not trace and line != actual:
        raise ValueError("unaccounted change")
    return trace, {"events": actual, "score": (1 + s.game.get_rewards()[0]) / 2}


def run(base, weights, sources, parent, main, trial, output, check):
    agent.setup(base)
    policy = partial(watch.decide, agent.actor, load(weights)["track"])
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    old, new = Counter(), Counter()
    edits = 0
    points = [[], [], []]
    for (_, row), p, q, t in zip(
        grouped(sources), records(parent), records(main), records(trial), strict=True
    ):
        scores = {}
        games = []
        for (f, side), b, ref, alt, z in branches(row, p, q, t, "track"):
            if alt is None:
                scores[f, side] = (ref["score"],) * 3
                continue
            at = z["t"]
            v = reconstruct(private_setup(b, 0), 0, f ^ side, ref["events"][:at])
            before = alt["events"][at:]
            trace, line = continuation(policy, v, b, z, before)
            replay_line(b, v, tuple(z["move"]), line)
            scores[f, side] = ref["score"], alt["score"], line["score"]
            root = Simulation(b, v.history).game.get_global_state()[0]
            old.update(window(root, before, tuple(z["old"])))
            new.update(window(root, line["events"], tuple(z["old"])))
            if trace:
                edits += 1
                games.append({"first": f, "side": side, "trace": trace, "line": line})
        group = {"key": row["key"], "games": games}
        if check:
            if json.loads(json.dumps(group)) != next(expected, None):
                raise ValueError("different watch game")
        else:
            append(output, [group])
        for j, s in enumerate(points):
            s.append([scores[f, i][j] for i in (0, 1) for f in (0, 1)])
    if check and next(expected, None) is not None:
        raise ValueError("extra watch game")
    print("additional changes", edits)
    print("track six", old)
    print("watch six", new)
    for i, label in enumerate(("096", "track")):
        report(points[i], points[2], labels=(label, "watch"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
