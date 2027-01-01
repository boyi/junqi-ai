"""Retrospective opening check prompted by 154. Keep the first player fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, rotate
from scripts import rank_games as games
from scripts import rank_history, rank_mine

ev = games.ev
CENTER = (32, 27)


def opening(own):
    answers = []
    for p in (ev.web.player, games.candidate):
        move, z = p.step(own, 0, 0, [], None)
        raw, back = p.step(own[::-1], 1, 1, [], None)
        if rotate(raw, 1) != move or back != z:
            raise ValueError("inconsistent opening")
        answers.append((move, z))
    return answers


@torch.no_grad()
def screen(g):
    own = private_setup(g["board"], 0)
    (a, z), (b, state) = opening(own)
    if list(a) != g["events"][0][1:3]:
        raise ValueError("unexpected old move")
    return a, b, (a, z) != (b, state)


@torch.no_grad()
def insert(item):
    g, b = item
    h, y = games.controls.play(rank_history.Once(0), g["board"], 0)
    if h[0][1:3] != list(b):
        raise ValueError("incorrect insertion")
    return {
        "group": g["group"],
        "game": g["game"],
        "scores": [g["score"], y],
        "moves": [g["events"][0][1:3], b],
        "reveal": [any(e[4] >= 0 for e in line[:2]) for line in (g["events"], h)],
    }


def run(paths, weights, workers):
    material = [
        g
        for g in rank_mine.source(paths, "past")
        if g["first"] == 0 and private_setup(g["board"], 0)[32] == 9
    ]
    with ProcessPoolExecutor(
        workers, initializer=games.setup, initargs=(weights, "net")
    ) as pool:
        results = list(pool.map(screen, material))
        jobs = [
            (g, b)
            for g, (a, b, changed) in zip(material, results, strict=True)
            if changed and CENTER in (a, b)
        ]
        print(
            "openings",
            len(material),
            sum(a == CENTER for a, _, _ in results),
            sum(b == CENTER for _, b, _ in results),
            "replay",
            len(jobs),
            flush=True,
        )
        for r in pool.map(insert, jobs):
            print(json.dumps(r), flush=True)
        print("done", len(jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
