"""One changed decision per seat against an unchanged 061, both starts and colours."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.feint_net import load
from junqi.search import feint
from junqi.training.storage import append, records
from scripts import arsenal_games as agent
from scripts.after_rows import grouped
from scripts.engineer_pairs import finish
from scripts.feint_rows import results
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
            p, i, j, k, *_ = e
            pending = [m for m in feint.MODES if (p, m) not in seen]
            if not k and pending:
                v = mem[p].decision()
                old = rotate((i, j), p)
                picks = feint.consider(agent.actor, nets, v, old, pending)
                lines = {}
                for mode, pick in picks.items():
                    policy = partial(feint.decide, agent.actor, nets, mode=mode)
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


def stats(row, out, counters):
    if out["key"] != row["key"]:
        raise ValueError("layout mismatch")
    for g in out["games"]:
        r = row["pair"][g["first"]]
        t = g["t"]
        mode = g["mode"]
        s = counters[mode]
        s["changed"] += 1
        for name, ev in (("before", r["events"][t:]), ("after", g["line"]["events"])):
            fight, loss = results(ev, 0) if len(ev) > 1 else (0, 0)
            s[name + "_fight"] += fight
            s[name + "_lost"] += loss
        s["gain"] += g["line"]["score"] - score(r, g["side"])


def run(base, weights, sources, output, workers, check):
    archive = iter(records(output)) if check else None
    if not check:
        output.touch(exist_ok=False)
    points = {k: [] for k in ("061", *feint.MODES)}
    counters = {k: Counter() for k in feint.MODES}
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
    for k in feint.MODES:
        print(k, dict(counters[k]))
        report(points["061"], points[k], labels=("061", k))
    report(points["plain"], points["joint"], labels=("plain", "joint"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "weights"):
        p.add_argument(arg, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
