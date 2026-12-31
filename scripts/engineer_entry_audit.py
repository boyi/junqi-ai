"""Factual replay from the probe, plus fresh continuations of the mine decision."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import reconstruct
from junqi.search.balanced import assignments
from junqi.search.engineer_entry import EntryPlayer, estimates
from junqi.search.engineer_race import GatePlayer
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.last_contact import RacePlayer
from junqi.search.sampling import opening
from scripts.flag_probe_audit import armies, position
from scripts.flag_probe_trial import play
from scripts.last_contact_audit import FIXTURES


def prefix(ply=110):
    # The rest of the public game is intentionally outside this observation.
    row = json.loads(FIXTURES.read_text())[1]
    events = row["events"][: ply - 1]
    return reconstruct([0] * 30 + row["own"], 0, events[0][0], events), events


def setup(handoff=False):
    global players
    torch.set_num_threads(1)
    load()
    base = EntryPlayer if handoff else RacePlayer
    players = [cls(*(ROOT / p for p in FILES)) for cls in (base, GatePlayer)]


def replay(player, board, history):
    first = history[0][0]
    line, score = play(player, board, first, 0, prefix=history)
    if play(player, board, first, 1, prefix=history) != (line, score):
        raise ValueError("rotation changed the continuation")
    return line, score


def original(base, candidate):
    # The 27th deterministic completion of the 49-ply probe fixture.
    board = next(islice(armies(position()), 26, None))
    _, history = prefix()
    a, old = replay(base, board, history[:49])
    b, new = replay(candidate, board, history[:49])
    if a[:109] != history or b[:109] != history:
        raise ValueError("diverged before the contact")
    return a[109:], old, b[109:], new


def sampled(v, search, tags=(11855, 11856)):
    ev = Evidence(v.history, stable_sampling=True)
    seq, contact = estimates(search, v, ev)
    for source, rows in (("sequence", seq), ("contact", contact)):
        for tag in tags:
            for ranks in assignments(v, ev, rows.tolist(), tag=tag, count=16):
                board = opening(v)
                for t, r in zip(ORIGINS, ranks, strict=True):
                    board[t] = -r
                yield source, board


def paired(job):
    source, board, history, moves = job
    scores = []
    for player, expected in zip(players, moves, strict=True):
        line, score = replay(player, board, history)
        if line[len(history)][1:3] != expected:
            raise ValueError("hidden formation changed the first choice")
        scores.append(score)
    return (source, *scores)


def run(workers, opening_case=False, handoff=False):
    setup(handoff)
    if opening_case or handoff:
        # The 187th and 1256th extra layouts. Public prefix, side-specific setup only.
        row = json.loads((ROOT / "tests/engineer_views.json").read_text())[
            3 if handoff else 1
        ]
        h = row["events"]
        v = reconstruct([0] * 30 + row["own"], 0, h[0][0], h)
        moves = ([11, 6], [52, 6] if handoff else [55, 50])
    else:
        before, s, after, t = original(*players)
        print(
            "probe",
            before[0][1:3],
            109 + len(before),
            s,
            after[0][1:3],
            109 + len(after),
            t,
            flush=True,
        )
        v, h = prefix()
        moves = ([11, 6], [57, 52])
    search = players[0].actor.search
    boards = list(sampled(v, search))
    decision = {tuple(b) for _, b in sampled(v, search, (1181, 1182))}
    distinct = {tuple(b) for _, b in boards}
    print(
        "distinct",
        len(distinct),
        "also in staging reference",
        len(distinct & decision),
        flush=True,
    )
    jobs = ((source, b, h, moves) for source, b in boards)
    counts = Counter()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(handoff,)) as pool:
        for n, result in enumerate(pool.map(paired, jobs), 1):
            counts[result] += 1
            if n % 16 == 0:
                print(n, counts, flush=True)
    if counts.total() != 64:
        raise ValueError("incomplete paired sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--opening-case", action="store_true")
    group.add_argument("--handoff", action="store_true")
    run(**vars(parser.parse_args()))
