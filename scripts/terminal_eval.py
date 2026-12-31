"""Compute and verify paired terminal estimates independently of recorded results."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import return_audit as audit
from scripts import return_eval as arena
from scripts import terminal_choice as policy


@dataclass
class Case:
    group: str
    game: int
    version: str
    own: list
    first: int
    history: list

    @property
    def key(self):
        return self.group, self.game


def datasets(runs):
    seen = set()
    groups = {}
    for group, source, branches in runs:
        if group in groups or group not in (*arena.SCHEDULE, "126", "127", "128"):
            raise ValueError("unexpected group")
        data, version = arena.rows(Path(source), group)
        with Path(branches).open() as f:
            results = audit.validate(data, version, map(json.loads, f))
        for r in data:
            for half in arena.ev.games.halves(r["board"]):
                key = arena.ev.identity(half)
                if key in seen:
                    raise ValueError("cross-group layout overlap")
        seen.update(
            arena.ev.identity(half)
            for r in data
            for half in arena.ev.games.halves(r["board"])
        )
        groups[group] = (version, data, results)
    return groups


def cases(groups):
    for group, (version, data, results) in groups.items():
        for i, d in results.items():
            if "early" in d:
                o = audit.unpack(d["early"]["offer"])
                r = data[i - 1]
                # No original opponent, recorded action, outcome or future moves.
                case = Case(
                    group,
                    i,
                    version,
                    private_setup(r["board"], 0),
                    r["first"],
                    r["events"][: o.ply - 1],
                )
                yield case, replace(o, counts=None)


def play_prefix(case, seat, record=None, *, seeds=policy.SEEDS):
    base, head = arena.controller(case.version)
    rule = arena.plan.Trial(base, "early", head)
    own = case.own[::-1] if seat else case.own
    first = case.first ^ seat
    h = list(map(reverse, case.history)) if seat else case.history
    state = None
    for t in range(case.first, len(h), 2):
        m, state = rule.step(own, seat, first, h[:t], state)
        if rule.offer is not None or m != tuple(h[t][1:3]):
            raise ValueError("earlier change or incompatible control")
    start = perf_counter()
    m, post = rule.step(own, seat, first, h, state)
    if not rule.offer or rotate(m, seat) != rule.offer.new:
        raise ValueError("missing first alternative")
    ballot = policy.evaluate(
        rule, own, seat, first, h, post, seeds=seeds, record=record
    )
    return rule.offer, ballot, perf_counter() - start


def verify_line(case, offer, board, paths, scores):
    if len(paths) != 4:
        raise ValueError("incomplete terminal quartet")
    for j, (line, score) in enumerate(zip(paths, scores, strict=True)):
        move = offer.new if j % 2 else offer.old
        if not line or tuple(line[0][1:3]) != move:
            raise ValueError("wrong fork")
        full = case.history + list(map(list, line))
        if arena.result(board, case.first, full) != score:
            raise ValueError("incorrect terminal reward")


@torch.no_grad()
def compare(case):
    runs, times = [], []
    for seat in (0, 1):
        logs = []

        def save(board, paths, scores, logs=logs):
            logs.append((board, paths, scores))

        offer, ballot, elapsed = play_prefix(case, seat, save)
        times.append(elapsed)
        for (board, paths, scores), row in zip(logs, ballot.rows, strict=True):
            if scores != row:
                raise ValueError("award mismatch")
            verify_line(case, offer, board, paths, scores)
        runs.append((offer, ballot, logs))
    if runs[0] != runs[1]:
        raise ValueError("seat-dependent decision, world or trajectory")
    return case.key, offer, ballot, [p for _, p, _ in logs], times


def checked(case, offer, entry):
    if (entry["group"], entry["game"]) != case.key or entry["ply"] != offer.ply:
        raise ValueError("wrong position")
    ballot = policy.Ballot(tuple(map(tuple, entry["scores"])))
    v = reconstruct(case.own, 0, case.first, case.history)
    base, _ = arena.controller(case.version)
    try:
        boards = [
            b
            for seed in policy.SEEDS
            for b in arena.plan.armies(
                base if case.version == "119" else base.base, v, seed=seed
            )
        ]
    except (ValueError, ArithmeticError):
        boards = []
    for b, lines, scores in zip(boards, entry["paths"], ballot.rows, strict=True):
        verify_line(case, offer, b, lines, scores)
    return ballot


def load(groups, path):
    work = {c.key: (c, o) for c, o in cases(groups)}
    rows = {}
    with path.open() as f:
        for entry in map(json.loads, f):
            key = entry["group"], entry["game"]
            if key not in work or key in rows:
                raise ValueError("unexpected or repeated decision")
            rows[key] = (checked(*work[key], entry), entry)
    if rows.keys() != work.keys():
        raise ValueError("incomplete evaluation")
    return rows


@torch.no_grad()
def run(output, runs, workers):
    arena.search.setup()
    groups = datasets(runs)
    todo = list(cases(groups))
    print("decisions", len(todo), flush=True)
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool,
    ):
        for n, ((case, expected), (key, offer, ballot, paths, times)) in enumerate(
            zip(todo, pool.map(compare, (c for c, _ in todo)), strict=True), 1
        ):
            if key != case.key or expected != offer:
                raise ValueError("alternative changed")
            record = {
                "group": case.group,
                "game": case.game,
                "ply": offer.ply,
                "scores": ballot.rows,
                "paths": paths,
                "seconds": times,
            }
            print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
            print(
                n,
                key,
                offer.ply,
                ballot.margins(),
                ballot.accept(),
                [round(t, 2) for t in times],
                flush=True,
            )


def inputs(p):
    p.add_argument(
        "--run",
        dest="runs",
        action="append",
        nargs=3,
        required=True,
        metavar=("GROUP", "CONTROLS", "BRANCHES"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    inputs(p)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
