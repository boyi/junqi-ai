"""Re-score both matched continuations of the first 105 probe on each seat."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.counterplay import MODES as SCREENS
from junqi.search.counterplay import screen
from junqi.search.response import MODES, ResponsePlayer, consider, decide, select
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.contact_trial import reference
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def setup(base, ranking, weights):
    global player
    torch.set_num_threads(1)
    player = ResponsePlayer(base, ranking, weights)


def double(events):
    return int(
        len(events) > 1
        and events[0][3] == 2
        and events[1][1] == events[0][2]
        and events[1][3] == 1
    )


def guarded(v, pair):
    return select(v, *pair)


def contest(job, *, protect=False, counterplay=False):
    n, row, out = job
    if out["key"] != row["key"]:
        raise ValueError("wrong layout")
    games = {(g["first"], g["side"]): g for g in out["games"]}
    if len(games) != len(out["games"]):
        raise ValueError("duplicate seat")
    policy = partial(decide, player.actor, player.rankers, player.nets)
    roots = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in range(2)]
        seen = set()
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
                q = consider(player.actor, player.rankers, player.nets, v, old)
                if q:
                    seen.add(p)
                    if policy(v, False) != (old, q):
                        raise ValueError("incorrect reference")
                    verify(v, False, (old, q), policy=policy)
                    # Compare with the referee only after fixing all decisions.
                    modes = [k for k in MODES if q.allow(k)]
                    extra = {}
                    if protect or counterplay:
                        picked = select(v, old, q)
                        verify(v, (old, q), picked, policy=guarded)
                        if picked == q.move:
                            modes.append("protected")
                    if counterplay:
                        routes = screen(v, (old, q))
                        verify(v, (old, q), routes, policy=screen)
                        if (routes is not None) != ("protected" in modes):
                            raise ValueError("inconsistent 106 decision")
                        if routes is not None:
                            modes.extend(k for k in SCREENS if routes.allow(k))
                            extra["routes"] = routes._asdict()
                    g = games.pop((f, p), None)
                    if (
                        not g
                        or g["mode"] != "direct"
                        or g["t"] != t
                        or tuple(g["old"]) != old
                        or tuple(g["pick"]["move"]) != q.move
                    ):
                        raise ValueError("probe mismatch")
                    b = r["initial"] if not p else [-a for a in r["initial"][::-1]]
                    ev, pts, _ = reference(r, p, None, None)
                    replay_line(b, v, old, {"events": ev[t:], "score": pts})
                    replay_line(b, v, q.move, g["line"])
                    roots.append(
                        {
                            "first": f,
                            "side": p,
                            "t": t,
                            "old": old,
                            "proposal": q._asdict(),
                            **extra,
                            "modes": modes,
                            "double": [double(ev[t:]), double(g["line"]["events"])],
                            "scores": [pts, g["line"]["score"]],
                        }
                    )
            for seat in mem:
                seat.push(e)
    if games:
        raise ValueError("unreproduced proposal")
    return {"layout": n, "key": row["key"], "roots": roots}


def run(
    base,
    ranking,
    weights,
    sources,
    probes,
    output,
    workers,
    protect=False,
    counterplay=False,
):
    archive = chain.from_iterable(records(p) for p in probes)
    jobs = [
        (n, row, out) for (n, row), out in zip(grouped(sources), archive, strict=True)
    ]
    if not jobs:
        raise ValueError("no layouts")
    output.touch(exist_ok=False)
    modes = (*MODES, "protected") if protect or counterplay else MODES
    if counterplay:
        modes += SCREENS
    points = {k: [] for k in ("061", *modes)}
    total = {k: Counter() for k in modes}
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, ranking, weights)
    ) as pool:
        for (_, row, _), rec in zip(
            jobs,
            pool.map(partial(contest, protect=protect, counterplay=counterplay), jobs),
            strict=True,
        ):
            append(output, [rec])
            for k, values in points.items():
                values.append(scores(row, {"games": []}, k))
            for a in rec["roots"]:
                for k in a["modes"]:
                    points[k][-1][2 * a["side"] + a["first"]] = a["scores"][1]
                    total[k].update(
                        changed=1, before=a["double"][0], after=a["double"][1]
                    )
    for k in modes:
        print(k, dict(total[k]))
        report(points["061"], points[k], labels=("061", k))
    if counterplay:
        report(points["protected"], points["strict"], labels=("protected", "strict"))
    report(points["relative"], points["learned"], labels=("relative", "learned"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "ranking", "weights", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--probes", type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--protect", action="store_true", help="also report the forced-loss veto"
    )
    p.add_argument(
        "--counterplay",
        action="store_true",
        help="also compare the protected baseline and reply screens",
    )
    run(**vars(p.parse_args()))
