"""Compare two orders with identical budgets against 113's recorded seats."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models.policy import load_actor
from junqi.search import breakthrough as bt
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.finish_trial import play, scores, seats
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(base, model, retry):
    global actor, weights, recover
    recover = retry
    torch.set_num_threads(1)
    actor = load_actor(base)
    weights = bt.load(model)


def controls(job):
    (n, row), t, c, b, q, trial = job
    if any(n != r["n"] or row["key"] != r["key"] for r in (t, c, b, q, trial)):
        raise ValueError("wrong layout")
    pending = {}
    for g in trial["games"]:
        if g["mode"] == 0:
            continue
        key = (g["first"], g["side"])
        if g["mode"] != 1 or key in pending:
            raise ValueError("incorrect 113 branch")
        pending[key] = g
    for f, p, board, events, score in seats(row, t, c, b, q):
        if score != trial["before"][p * 2 + f]:
            raise ValueError("wrong 112C score")
        g = pending.pop((f, p), None)
        stop = len(events)
        if g:
            stop = g["t"]
            if not 0 <= stop < len(events) or events[stop][:3] != [0, *g["old"]]:
                raise ValueError("wrong 113 fork")
            mem = Memory(private_setup(board, 0), 0, f ^ p)
            for e in events[:stop]:
                mem.push(e)
            replay_line(board, mem.decision(), tuple(g["move"]), g["line"])
            score = g["line"]["score"]
            if score != 1:
                raise ValueError("expected winning attack")
            events = events[:stop] + g["line"]["events"]
        # Once the baseline commits to a 113 attack, the player must follow
        # it. Only the earlier prefix is eligible for another intervention.
        yield f, p, board, events, score, stop
    if pending:
        raise ValueError("unknown 113 seat")


def run_seats(job):
    n, row = job[0]
    before = [None] * 4
    games = []
    counts = [0, 0]
    for f, p, board, events, score, stop in controls(job):
        before[2 * p + f] = score
        found = set()
        mem = Memory(private_setup(board, 0), 0, f ^ p)
        for k, e in enumerate(events[:stop]):
            if not e[0] and bt.eligible(mem.board):
                v = mem.decision()
                if bt.opportunity(v):
                    old = tuple(e[1:3])
                    for mode, w in enumerate((None, weights)):
                        if mode in found:
                            continue
                        counts[mode] += 1
                        plan = bt.start(v, old, w, retry=recover)
                        if plan is None:
                            continue
                        found.add(mode)
                        verify(
                            v,
                            old,
                            plan,
                            policy=lambda u, a, w=w: bt.start(u, a, w, retry=recover),
                        )
                        line = play(board, v, plan, opponent=actor)
                        changed = next(
                            (
                                j
                                for j, x in enumerate(line["events"])
                                if k + j >= len(events) or tuple(events[k + j]) != x
                            ),
                            None,
                        )
                        if changed is None:
                            if k + len(line["events"]) != len(events) or score != 1:
                                raise ValueError("wrong baseline terminal")
                        elif changed % 2:
                            raise ValueError("opponent deviated before our move")
                        games.append(
                            {
                                "first": f,
                                "side": p,
                                "mode": mode,
                                "t": k,
                                "old": old,
                                "move": plan.move,
                                "depth": plan.remaining + 1,
                                "inferred": -12 not in v.board,
                                "changed": changed,
                                "line": line,
                            }
                        )
                    if len(found) == 2:
                        break
            mem.push(e)
    return {
        "n": n,
        "key": row["key"],
        "before": before,
        "counts": counts,
        "games": games,
    }


def run(
    base,
    model,
    tempo,
    parent,
    balanced,
    quiet,
    finish,
    out,
    paths,
    workers,
    check,
    retry=False,
):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    jobs = zip(
        grouped(paths),
        *(records(p) for p in (tempo, parent, balanced, quiet, finish)),
        strict=True,
    )
    before = []
    after = [[], []]
    proofs = [0, 0]
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, model, retry)
    ) as pool:
        for z in pool.map(run_seats, jobs, chunksize=4):
            if check:
                if next(expected, None) != json.loads(json.dumps(z)):
                    raise ValueError("changed evaluation")
            else:
                append(out, [z])
            before.append(z["before"])
            for mode in (0, 1):
                after[mode].append(scores(z, mode))
            for g in z["games"]:
                proofs[g["mode"]] += 1
            if len(before) % 64 == 0:
                print(len(before), proofs, flush=True)
    if not before or check and next(expected, None) is not None:
        raise ValueError("incorrect length")
    for pts, name in zip(after, ("fixed", "114B" if retry else "114"), strict=True):
        report(before, pts, labels=("113", name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in (
        "base",
        "model",
        "tempo",
        "parent",
        "balanced",
        "quiet",
        "finish",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
