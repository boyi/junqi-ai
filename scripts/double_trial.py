"""Independent secondary test of protection against losing two senior officers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import bomb_plan, double_loss
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.bomb_trial import available
from scripts.contact_trial import index, reference
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line
from scripts.sequence_stress import play


def contest(item, *, strict=False):
    (_, row), prev, main = item
    a, b = index(row, prev), index(row, main)
    if any(g["mode"] != "095" for g in a.values()):
        raise ValueError("wrong parent")
    before, after, games = [], [], []
    policy = partial(double_loss.decide, agent.actor, strict=strict)
    for p in (0, 1):
        for f, r in enumerate(row["pair"]):
            k = f, p
            events, pts, trace = reference(r, p, a.get(k), b.get(k))
            before.append(pts)
            board = [-x for x in r["initial"][::-1]] if p else r["initial"]
            mem = Memory(private_setup(board, 0), 0, f ^ p)
            for t, e in enumerate(events):
                if 10 not in mem.board:
                    break
                old = tuple(e[1:3])
                if not e[0] and available(trace, t) and double_loss.candidate(mem, old):
                    v = mem.decision()
                    alert = double_loss.assess(agent.actor, v, old, strict=strict)
                    if alert:
                        result = policy(v, bomb_plan.EMPTY)
                        if (
                            result[0].move != old
                            or result[3] != alert
                            or result[1] != alert.move
                        ):
                            raise ValueError("could not reproduce threat")
                        verify(v, bomb_plan.EMPTY, result, policy=policy)
                        line = play(v, board, alert.move)
                        replay_line(board, v, alert.move, line)
                        games.append(
                            {
                                "first": f,
                                "side": p,
                                "base": pts,
                                "trace": [
                                    {
                                        "t": t,
                                        "mode": "spend",
                                        "old": old,
                                        "move": alert.move,
                                        "ranks": alert.ranks,
                                        "second": alert.second,
                                        "comparison": {"margin": alert.margin},
                                    }
                                ],
                                "line": line,
                            }
                        )
                        pts = line["score"]
                        break
                mem.push(e)
            after.append(pts)
    return (
        {"key": row["key"], "variants": {"strict" if strict else "double": games}},
        before,
        after,
    )


def run(base, sources, parent, main, output, workers, check, strict=False):
    mode = "strict" if strict else "double"
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    items = zip(grouped(sources), records(parent), records(main), strict=True)
    before, after = [], []
    edits = 0
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for out, a, b in pool.map(partial(contest, strict=strict), items):
            if check:
                if json.loads(json.dumps(out)) != next(expected, None):
                    raise ValueError("invalid trial")
            else:
                append(output, [out])
            before.append(a)
            after.append(b)
            edits += len(out["variants"][mode])
    if check and next(expected, None) is not None:
        raise ValueError("extra trial")
    print("edits", edits)
    report(before, after, labels=("096", mode))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--strict",
        action="store_true",
        help="require a positive immediate exchange as well",
    )
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
