"""One changed decision per seat against an unchanged 061, both starts and colours."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.priority import load
from junqi.search import priority
from junqi.training.storage import append, records
from scripts import arsenal_games as agent
from scripts.after_rows import grouped
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(base, weights):
    global nets
    agent.setup(base)
    nets = load(weights)


def contest(row):
    games = []
    roots = []
    for f, r in enumerate(row["pair"]):
        seen = set()
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, e in enumerate(r["events"]):
            p, i, j, *_ = e
            if (
                p in seen
                or not t
                or r["events"][t - 1][2:4] != [j, 0]
                or not 7 <= mem[p].board[i] <= 9
            ):
                for m in mem:
                    m.push(e)
                continue
            v = mem[p].decision()
            old = rotate((i, j), p)
            out = priority.reconsider(agent.actor, nets, v, old)
            if out:
                expected = (old, out)
                policy = partial(priority.decide, agent.actor, nets)
                if policy(v, False) != expected:
                    raise ValueError("reference or decision mismatch")
                verify(v, False, expected, policy=policy)
                # Spend one reconsideration per seat even on vetoes or unchanged search.
                seen.add(p)
                proposal, moves, cuts = out
                roots.append(
                    {
                        "first": f,
                        "side": p,
                        "t": t,
                        "old": old,
                        "pick": proposal._asdict(),
                        "moves": moves,
                        "cuts": cuts,
                    }
                )
                if proposal.move in moves.values():
                    b = r["initial"]
                    if p:
                        b = [-x for x in b[::-1]]
                    line = finish(b, v, proposal.move, agent.actor, agent.actor)
                    replay_line(b, v, proposal.move, line)
                    for mode, move in moves.items():
                        if move != old:
                            games.append(
                                {
                                    "first": f,
                                    "side": p,
                                    "t": t,
                                    "mode": mode,
                                    "old": old,
                                    "pick": proposal._asdict(),
                                    "line": line,
                                }
                            )
            for m in mem:
                m.push(e)
    return {"key": row["key"], "roots": roots, "games": games}


def stats(row, out, counters):
    if out["key"] != row["key"]:
        raise ValueError("layout mismatch")
    s = counters["roots"]
    for root in out["roots"]:
        s["n"] += 1
        s["veto"] += bool(root["pick"]["warning"])
        s["outside"] += bool(root["cuts"]) and not root["cuts"][0][0]
        s["no_cut"] += not root["cuts"]
    for g in out["games"]:
        s = counters[g["mode"]]
        s["changed"] += 1
        r = row["pair"][g["first"]]
        s["gain"] += g["line"]["score"] - score(r, g["side"])


def run(base, weights, sources, output, workers, check):
    archive = iter(records(output)) if check else None
    if not check:
        output.touch(exist_ok=False)
    points = {k: [] for k in ("061", *priority.MODES)}
    counters = {k: Counter() for k in priority.MODES}
    counters["roots"] = Counter()
    rows = [row for _, row in grouped(sources)]
    if not rows:
        raise ValueError("empty match")
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, weights)
    ) as pool:
        for n, (row, out) in enumerate(
            zip(rows, pool.map(contest, rows), strict=True), 1
        ):
            if check:
                if next(archive, None) != json.loads(json.dumps(out)):
                    raise ValueError("recomputed game differs")
            else:
                append(output, [out])
            stats(row, out, counters)
            for k, values in points.items():
                values.append(scores(row, out, k))
            if n % 16 == 0:
                print(n, flush=True)
    if check and next(archive, None) is not None:
        raise ValueError("extra results")
    print("roots", dict(counters["roots"]))
    for k in priority.MODES:
        print(k, dict(counters[k]))
        report(points["061"], points[k], labels=("061", k))
    report(points["slot"], points["learned"], labels=("slot", "learned"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "weights"):
        p.add_argument(arg, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
