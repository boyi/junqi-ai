"""Offline comparison before positional filters. Never used to play live games."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.priority import candidates
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.training.storage import append, records
from scripts import priority_trial as trial
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def offer(v, old):
    pool = candidates(trial.agent.actor, trial.nets, v, old)
    if not pool:
        return
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or terminal_moves(v, g)[0] or prove(v, g.known)[1]:
        return
    m = max(sorted(pool), key=pool.get)
    safe = choices(v, guard=g) - g.losses - g.hangs - g.waste
    reason = "permitted"
    if m not in safe or old not in safe:
        reason = "filter"
    elif not d.check([m], 3, True):
        reason = "defence"
    return (
        m,
        pool[m],
        reason,
        bool(d.check([m], 2, True)),
        m in g.losses,
        m in g.hangs,
        m in g.waste,
    )


def policy(v, _):
    old = choose(trial.agent.actor, v)
    return old, offer(v, old)


def contest(row):
    games = []
    for f, r in enumerate(row["pair"]):
        seen = set()
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in range(2)]
        for t, e in enumerate(r["events"]):
            p, i, j, *_ = e
            if (
                p not in seen
                and t
                and r["events"][t - 1][2:4] == [j, 0]
                and 7 <= mem[p].board[i] <= 9
            ):
                v = mem[p].decision()
                old = rotate((i, j), p)
                out = offer(v, old)
                if out:
                    if policy(v, None) != (old, out):
                        raise ValueError("unexpected reference")
                    verify(v, None, (old, out), policy=policy)
                    b = r["initial"] if not p else [-x for x in r["initial"][::-1]]
                    line = finish(b, v, out[0], trial.agent.actor, trial.agent.actor)
                    replay_line(b, v, out[0], line)
                    games.append(
                        {
                            "first": f,
                            "side": p,
                            "t": t,
                            "mode": "direct",
                            "old": old,
                            "pick": {"move": out[0]},
                            "decision": out,
                            "line": line,
                        }
                    )
                    seen.add(p)
            for u in mem:
                u.push(e)
    return {"key": row["key"], "games": games}


def run(base, weights, sources, output, workers, check):
    rows = [row for _, row in grouped(sources)]
    if not rows:
        raise ValueError("empty trial")
    if check:
        saved = iter(records(output))
    else:
        output.touch(exist_ok=False)
    before, after = [], []
    reasons = Counter()
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base, weights)
    ) as pool:
        for row, rec in zip(rows, pool.map(contest, rows), strict=True):
            if check:
                if next(saved, None) != json.loads(json.dumps(rec)):
                    raise ValueError("recomputed game differs")
            else:
                append(output, [rec])
            for g in rec["games"]:
                delta = g["line"]["score"] - score(row["pair"][g["first"]], g["side"])
                reasons[g["decision"][2], delta] += 1
            before.append(scores(row, rec, "061"))
            after.append(scores(row, rec, "direct"))
    if check and next(saved, None) is not None:
        raise ValueError("extra games")
    print("changed", sum(reasons.values()), dict(reasons))
    report(before, after, labels=("061", "direct"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "weights"):
        p.add_argument(arg, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
