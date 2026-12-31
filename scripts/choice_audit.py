"""Matched continuations of a disagreement, resampled from two different beliefs."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO

import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import reconstruct
from junqi.models import choice_belief
from junqi.search.choice_attack import ChoicePlayer
from junqi.search.engineer_entry import estimates
from junqi.search.engineer_race import GatePlayer
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from scripts.engineer_entry_audit import replay

FIXTURES = ROOT / "tests/choice_views.json"
WEIGHTS = ROOT / "experiments/choice119.pt"
CONTROL = WEIGHTS.with_name("choice119-control.pt")


def frozen(path):
    """Read the same checkpoint bytes that were checked against the manifest."""
    entries = (ROOT / "configs/choice119.sha256").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in entries)}
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected[path.relative_to(ROOT).as_posix()]:
        raise ValueError("unexpected 119 checkpoint")
    return BytesIO(data)


def setup():
    global players
    torch.set_num_threads(1)
    load()
    args = tuple(ROOT / name for name in FILES)
    players = GatePlayer(*args), ChoicePlayer(*args, choice=frozen(WEIGHTS))


def paired(job):
    source, board, history, expected = job
    scores = []
    for player, move in zip(players, expected, strict=True):
        line, score = replay(player, board, history)
        if line[len(history)][1:3] != list(move):
            raise ValueError("hidden formation changed the initial decision")
        scores.append(score)
    return source, *scores


def jobs(count):
    # Layout #5459. Condition only on the observation before ply 27.
    row = json.loads(FIXTURES.read_text())[1]
    h = row["events"]
    v = reconstruct([0] * 30 + row["own"], 0, h[0][0], h)
    old = tuple(row["old"])
    proposal = players[1].proposal(v, old)
    if old != (11, 5) or proposal is None or proposal.move != (33, 5):
        raise ValueError("no longer the same disagreement")
    ev = Evidence(v.history, stable_sampling=True)
    rows = estimates(players[0].actor.search, v, ev)
    samplers = [Sampler(ev, table.tolist()) for table in rows]
    control = choice_belief.load(frozen(CONTROL))
    full = players[1].nets
    decision, draws = set(), []
    for name, nets in (("ablation", control), ("119", full)):
        q = choice_belief.distribution(nets, v.history).tolist()
        for sampler in samplers:
            if name == "119":
                decision.update(
                    tuple(b) for b in complete(v, sampler, q, seed=1191, count=24)
                )
            for board in complete(v, sampler, q, seed=11977, count=count):
                draws.append((name, board, h, (old, proposal.move)))
    seen = {tuple(b) for _, b, _, _ in draws}
    print(
        "distinct", len(seen), "also used by policy", len(seen & decision), flush=True
    )
    return draws


def run(count, workers):
    setup()
    work = jobs(count)
    pairs = Counter()
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        for n, result in enumerate(pool.map(paired, work), 1):
            pairs[result] += 1
            if n % 8 == 0 or n == len(work):
                print(n, pairs, flush=True)
    if pairs.total() != 4 * count:
        raise ValueError("incomplete sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
