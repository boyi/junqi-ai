"""Conditional 116/117 continuations against 061 from the same public history."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.flag_probe import ProbePlayer
from junqi.search.last_contact import MobilePlayer, RacePlayer
from junqi.search.tempo import draw
from scripts.breakthrough_audit import cases, formations
from scripts.flag_probe_trial import play
from scripts.last_contact_audit import FIXTURES
from scripts.last_contact_race import pairs


def setup(race_only=False):
    global players
    torch.set_num_threads(1)
    load()
    candidate = RacePlayer if race_only else MobilePlayer
    players = [
        cls(*(ROOT / path for path in FILES)) for cls in (ProbePlayer, candidate)
    ]


def paired(job):
    board, prefix, proposals = job
    first = prefix[0][0]
    scores = []
    for player, expected in zip(players, proposals, strict=True):
        events, score = play(player, board, first, 0, prefix=prefix)
        if events[len(prefix)][1:3] != expected:
            raise ValueError("first choice changed with the hidden formation")
        if play(player, board, first, 1, prefix=prefix) != (events, score):
            raise ValueError("rotation changed the game")
        scores.append(score)
    return tuple(scores)


@torch.no_grad()
def sampled(v, source):
    """Sample on the public prefix only. Never change the decision model."""
    torch.set_num_threads(1)
    _, service = load()
    search = service.player.actor.search
    ev = Evidence(v.history, stable_sampling=True)
    rows = search.distribution(ev, v.history)
    if source == "contact":
        rows = posterior(search, v, ev, rows)
    for seed in (11866, 11867):
        yield from draw(v, ev, rows.tolist(), seed)


def run(workers, race, source, race_only=False):
    v, old = list(cases(FIXTURES))[2 if race else 0]
    if race:
        boards = (initial for _, _, initial, _ in pairs(v))
        new, size = [9, 4], 47
    else:
        boards = (initial for initial, _ in formations(v))
        new, size = [34, 38], 664
    if race_only and not race:
        new = list(old)
    if source != "enumerate":
        boards, size = sampled(v, source), 32
    public = [list(e[:4] + e[5:]) for e in v.history]
    jobs = ((initial, public, (list(old), new)) for initial in boards)
    counts = Counter()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(race_only,)) as pool:
        for n, result in enumerate(pool.map(paired, jobs), 1):
            counts[result] += 1
            if n % 32 == 0:
                print(n, counts, flush=True)
    if counts.total() != size:
        raise ValueError("incomplete formation set")
    print(counts.total(), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--race", action="store_true")
    parser.add_argument(
        "--source", choices=("enumerate", "sequence", "contact"), default="enumerate"
    )
    parser.add_argument(
        "--race-only",
        action="store_true",
        help="compare the conservative player with 116",
    )
    run(**vars(parser.parse_args()))
