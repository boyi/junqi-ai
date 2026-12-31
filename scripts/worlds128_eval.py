"""Use the same paired games to compare observed and belief-averaged labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.models import regroup_value as model
from scripts import continuation_eval as ev
from scripts import fit_continuation as fit
from scripts import regroup_eval as fast
from scripts import regroup_search as search
from scripts import replan_eval, world_control
from scripts import reserve_arena as arena
from scripts import world_games as worlds

MODEL = Path("configs/worlds128.json")
SIZES = {126: 24, 127: 32, 128: 32}


def readers(path=MODEL):
    state = json.loads(path.read_text())
    if (state["seed"], state["draws"]) != (worlds.SEED, worlds.DRAWS):
        raise ValueError("unexpected sampling scheme")
    old = json.loads(model.MODEL.read_text())
    if (
        not state["first"]["count"]
        == state["mean"]["count"]
        == state["behavior"]["count"]
        == old["count"]
    ):
        raise ValueError("different training set size")
    net = model.encoder()
    return {
        "126": model.Value(old, net=net),
        "single": model.Value(state["first"], net=net),
        "fast": model.Value(state["mean"], "fast", net=net),
        "guard": model.Value(state["mean"], guarded=True, net=net),
        "128": model.Value(state["mean"], net=net),
        "behavior": model.Value(state["behavior"], net=net),
    }


def select(heads, pair):
    return {
        "124": False,
        **{
            name: pair is not None and head.prefer(pair) for name, head in heads.items()
        },
    }


def checked(row, actor):
    """Only expose reconstructed features to the policy. Independently audit returns."""
    options = search.scan(row, actor)
    if row["possible"] != len(options):
        raise ValueError("wrong number of candidate turns")
    if not (d := row.get("case")):
        game = fit.replay(row["board"], row["first"], row["events"])
        if (
            not game.is_terminal()
            or "line" in row
            or (game.get_rewards()[0] + 1) / 2 != row["score"]
            or row["score"] != row["after"]
        ):
            raise ValueError("invalid no-change line")
        return None
    if d["t"] not in options:
        raise ValueError("unavailable candidate turn")
    args = row["board"], row["first"], row["events"][: d["t"]]
    pair = fit.public_case(actor, *args, d)
    fit.reward(
        *args, d["moves"], [(row["events"], row["score"]), (row["line"], row["after"])]
    )
    return pair


def report(rows, choices, width):
    scores = ev.score(rows, choices)
    for name, a in scores.items():
        print(
            name,
            sum(c[name] for c in choices),
            [int((a == p).sum()) for p in (1, 0.5, 0)],
            float(a.sum()),
            replan_eval.summary(a, scores["124"], width),
        )
    for name in ("126", "single", "fast", "behavior"):
        print(
            "128 vs",
            name,
            replan_eval.summary(scores["128"], scores[name], width),
            flush=True,
        )


def fast_cases(rows):
    """The 125 test cache has both initiatives and was generated from both seats."""
    fast.validate(rows)
    groups = arena.blocks("test", 8192, 12504)
    jobs = (job for block in groups for job in block for _ in (0, 1))
    for r, (n, families, b) in zip(rows, jobs, strict=True):
        a, c = [q[0] for q in r["outcomes"]]
        if (
            r["n"] != n
            or tuple(r["families"]) != families
            or r["setup"] != arena.fingerprint(b)
            or a not in (0, 0.5, 1)
            or c not in (0, 0.5, 1)
            or (not r["case"] and a != c)
        ):
            raise ValueError("wrong cached opening or scores")
        yield {"score": a, "after": c, "case": r["case"]}


def schedule(rows, version):
    if len(rows) != 4 * SIZES[version]:
        raise ValueError("incomplete or extended evaluation schedule")
    jobs = ev.fresh.schedule(ev.POOLS, 4501000 + version, SIZES[version])
    return ev.validate(rows, jobs)


def live(job):
    i, r, chosen, path = job
    head = readers(path)["128"]
    with torch.no_grad():
        ev.verify_live(r, head, chosen)
    return i


@torch.no_grad()
def run(path, weights, version, verify, all_offers, workers, control=None):
    heads = readers(weights)
    with path.open() as f:
        rows = list(map(json.loads, f))
    if version == 125:
        if verify or all_offers or control:
            raise ValueError("live verification requires searched games")
        games = list(fast_cases(rows))
        choices = [select(heads, d["x"] if (d := r["case"]) else None) for r in games]
        report(games, choices, 2)
        return
    schedule(rows, version)
    search.setup()
    choices = []
    selected = set(verify)
    for i, r in enumerate(rows, 1):
        pair = checked(r, search.reserve.player.actor)
        c = select(heads, pair)
        choices.append(c)
        if all_offers and r["possible"]:
            selected.add(i)
        if pair is not None:
            print(
                "case",
                i,
                r["score"],
                r["after"],
                c["126"],
                c["128"],
                *(round(v, 5) for v in heads["128"].score(pair)),
            )
    report(rows, choices, 4)
    if control:
        with control.open() as f:
            old = np.array(
                [
                    world_control.validate(r, a, search.reserve.player)
                    for r, a in zip(rows, map(json.loads, f), strict=True)
                ]
            )
        print("119", [int((old == v).sum()) for v in (1, 0.5, 0)], float(old.sum()))
        for name, points in ev.score(rows, choices).items():
            if name in ("124", "126", "128"):
                print(name, "vs 119", replan_eval.summary(points, old, 4), flush=True)

    if selected:
        if min(selected) < 1 or max(selected) > len(rows):
            raise ValueError("unknown game")
        jobs = [
            (i, rows[i - 1], choices[i - 1]["128"], weights) for i in sorted(selected)
        ]
        with ProcessPoolExecutor(workers, initializer=search.setup) as pool:
            for i in pool.map(live, jobs):
                print("verified", i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--control", type=Path)
    p.add_argument("--weights", type=Path, default=MODEL)
    p.add_argument("--version", type=int, choices=[125, *SIZES], default=128)
    p.add_argument("--verify", type=int, nargs="*", default=[])
    p.add_argument("--all-offers", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
