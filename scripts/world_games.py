"""Sample compatible private armies without taking an enemy setup as input."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models.choice_belief import distribution
from junqi.models.engagement import posterior
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler
from scripts import continuation_games as games
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts import regroup_transfer as transfer

DRAWS = 4
SEED = 12801


def positions(path):
    with path.open() as f:
        for r in map(json.loads, f):
            if r["case"]:
                yield (r["n"], r["board"][30:], r["first"], r["prefix"], r["case"])


@torch.no_grad()
def sample(base, v, *, count=DRAWS, flat=False):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    net = base.actor.search
    probs = (
        [[1.0] * 12 for _ in range(25)]
        if flat
        else posterior(net, v, ev, net.distribution(ev, v.history)).tolist()
    )
    layout = distribution(base.base.nets, v.history)
    boards = complete(v, Sampler(ev, probs), layout.tolist(), seed=SEED, count=count)
    if len(set(map(tuple, boards))) != count:
        raise ValueError("repeated sample")
    return boards


def resume(base, own, first, prefix, case, seat):
    """Recover the pending state using only archived public moves up to the fork."""
    side = first ^ seat
    setup = own[::-1] if seat else own
    history = [reverse(e) if seat else tuple(e) for e in prefix]
    trial = search.Trial(base)
    state = None
    for t in range(first, len(prefix) + 1, 2):
        action, state = trial.step(setup, seat, side, history[:t], state)
        expected = prefix[t][1:3] if t < len(prefix) else case["moves"][1]
        if rotate(action, seat) != tuple(expected):
            raise ValueError("prefix or move changed")
    if json.loads(json.dumps(trial.trace)) != [case] or state.base.inner is not None:
        raise ValueError("unexpected decision or plan")
    return state.base


@torch.no_grad()
def collect(job, seat=0):
    n, half, first, prefix, d = job
    base = search.reserve.player
    own = [0] * 30 + half
    state = resume(base, own, first, prefix, d, seat)
    v = reconstruct(own, 0, first, prefix)
    records = []
    for board in sample(base, v):
        args = (board, first, prefix, d["moves"])
        fast = games.branches(*args, seat=seat)
        searched = games.branches(*args, base, state, seat=seat)
        for lines in (fast, searched):
            fit.reward(*args, lines)
        records.append({"board": board, "fast": fast, "searched": searched})
    return {"n": n, "records": records}


@torch.no_grad()
def verify_rotation(source, output, verify):
    """Check all public prefixes, plus specified full branches in the opposite seat."""
    transfer.setup()
    base = search.reserve.player
    selected = set(verify)
    with output.open() as f:
        for i, (job, record) in enumerate(
            zip(positions(source), map(json.loads, f), strict=True), 1
        ):
            n, half, first, h, d = job
            own = [0] * 30 + half
            if n != record["n"] or resume(base, own, first, h, d, 0) != resume(
                base, own, first, h, d, 1
            ):
                raise ValueError("case or pending state changed")
            if i in selected:
                if record != json.loads(json.dumps(collect(job, seat=1))):
                    raise ValueError("rotated training trajectories differ")
                selected.remove(i)
                print("verified", i, n, flush=True)
    if selected:
        raise ValueError("unknown decision")


def run(source, output, workers, verify=None):
    if verify is not None:
        return verify_rotation(source, output, verify)
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=transfer.setup) as pool,
    ):
        for i, row in enumerate(pool.map(collect, positions(source)), 1):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            print(i, row["n"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--verify",
        type=int,
        nargs="+",
        help="audit existing output by 1-based decision number",
    )
    run(**vars(p.parse_args()))
