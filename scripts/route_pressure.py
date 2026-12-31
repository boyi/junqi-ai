"""Evaluate screened handoffs, restarting the base policy with no pending plan."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.search import route_attack as route
from scripts import route_cases, route_check, terminal_finish
from scripts.route_eval import MODES, arena


def player(mode):
    base, _ = arena.controller("119")
    if mode == "base":
        return base
    if mode == "single":
        return terminal_finish.Trial(base)
    if mode not in ("route", "loose"):
        raise ValueError("unexpected strategy")
    return route.Player(base, precise=mode == "route")


def branch(mode, board, first, h):
    pair = []
    for seat in (0, 1):
        p = player(mode)
        line, score = arena.play(p, board, first, seat, prefix=h)
        if (
            line[: len(h)] != h
            or score != arena.result(board, first, line)
            or len(line) <= len(h)
        ):
            raise ValueError("wrong handoff prefix or terminal result")
        proof = getattr(p, "proof", None)
        if proof:
            if score != 1 or len(line) > len(proof.root.history) + 2 * proof.depth - 1:
                raise ValueError("attack did not convert")
            if seat == 0:
                route_check.verify(proof, precise=mode == "route")
        change = getattr(p, "change", None)
        if change and (score != 1 or len(line) > change[0] + 3):
            raise ValueError("failed one-step conversion")
        pair.append((line, score, proof, change))
    if pair[0] != pair[1]:
        raise ValueError("handoff differs after rotation")
    return {
        "suffix": line[len(h) :],
        "score": score,
        "start": len(proof.root.history) if proof else change[0] if change else None,
        "depth": proof.depth if proof else None,
    }


@torch.no_grad()
def compare(job):
    entry, args = job
    results = {m: branch(m, *args) for m in ("base", *MODES)}
    return {**entry, "results": results}


def run(source, seed, count, index, output, workers):
    arena.search.setup()
    todo = list(route_cases.cases(source, seed, count, index))
    print("handoffs", len(todo), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, result in enumerate(pool.map(compare, todo), 1):
            print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
            print(
                n,
                result["index"],
                result["depths"],
                [(d["score"], len(d["suffix"])) for d in result["results"].values()],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    route_cases.inputs(p)
    p.add_argument("index", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
