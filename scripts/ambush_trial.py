"""One changed decision per seat against an unchanged 061, both starts and colours."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.ambush_net import load
from junqi.search import ambush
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
    for f, r in enumerate(row["pair"]):
        seen = set()
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, e in enumerate(r["events"]):
            p, i, j, *_ = e
            pending = [m for m in ambush.MODES if (p, m) not in seen]
            if (
                t
                and r["events"][t - 1][2:4] == [j, 0]
                and 7 <= mem[p].board[i] <= 9
                and pending
            ):
                v = mem[p].decision()
                old = rotate((i, j), p)
                picks = ambush.consider(agent.actor, nets, v, old, pending)
                lines = {}
                for mode, pick in picks.items():
                    policy = partial(ambush.decide, agent.actor, nets, mode=mode)
                    expected = policy(v, False)
                    if expected != (old, pick):
                        raise ValueError("reference or decision mismatch")
                    verify(v, False, expected, policy=policy)
                    # Only after deciding is the true formation given to the referee.
                    b = r["initial"]
                    if p:
                        b = [-x for x in b[::-1]]
                    if pick.move not in lines:
                        lines[pick.move] = finish(
                            b, v, pick.move, agent.actor, agent.actor
                        )
                    line = lines[pick.move]
                    replay_line(b, v, pick.move, line)
                    seen.add((p, mode))
                    games.append(
                        {
                            "first": f,
                            "side": p,
                            "t": t,
                            "mode": mode,
                            "old": old,
                            "pick": pick._asdict(),
                            "line": line,
                        }
                    )
            for m in mem:
                m.push(e)
    return {"key": row["key"], "games": games}


def casualty(events):
    if events[0][3] in (2, 3):
        return True
    return len(events) > 1 and events[1][2] == events[0][2] and events[1][3] in (1, 3)


def stats(row, out, counters):
    if out["key"] != row["key"]:
        raise ValueError("layout mismatch")
    for g in out["games"]:
        r = row["pair"][g["first"]]
        t = g["t"]
        mode = g["mode"]
        s = counters[mode]
        s["changed"] += 1
        before = r["events"][t:]
        s["relief" if g["pick"]["alternative"] is not None else "shelter"] += 1
        s["senior_lost_on_contact"] += before[0][3] in (2, 3)
        s["senior_lost_on_reply"] += before[0][3] == 1 and casualty(before)
        s["substitute_lost"] += casualty(g["line"]["events"])
        s["gain"] += g["line"]["score"] - score(r, g["side"])


def run(base, weights, sources, output, workers, check):
    archive = iter(records(output)) if check else None
    if not check:
        output.touch(exist_ok=False)
    points = {k: [] for k in ("061", *ambush.MODES)}
    counters = {k: Counter() for k in ambush.MODES}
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
    for k in ambush.MODES:
        print(k, dict(counters[k]))
        report(points["061"], points[k], labels=("061", k))
    report(points["prior"], points["joint"], labels=("prior", "joint"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "weights"):
        p.add_argument(arg, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
