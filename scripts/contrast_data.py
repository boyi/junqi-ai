"""Cache masked paired forecasts before joining independent referee labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.models.contrast import event, rollout
from junqi.models.policy import load_actor
from junqi.search.commitment import proposal
from junqi.search.pursuit import continue_games
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.commitment_selected import jobs
from scripts.search_labels import replay_line


def setup(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)
    search = actor.search
    if (
        search.engagement is None
        or search.commitment is not None
        or search.recheck_entry
        or search.contrast is not None
    ):
        raise ValueError("expected original 061")


def label(lines):
    return {
        "gain": lines[1]["score"] - lines[0]["score"],
        "reply": [event(line["events"]) for line in lines],
    }


@torch.no_grad()
def fast_label(actor, board, v, moves):
    sims = []
    for move in moves:
        s = Simulation(board, v.history)
        if s.decision() != v:
            raise ValueError("incompatible initial board")
        s.move(move)
        sims.append(s)
    for _ in range(2):
        continue_games(actor.search.replies, sims)
    while any(not s.game.is_terminal() for s in sims):
        continue_games(actor, sims)
    return label(
        [{"events": s.prefix, "score": (1 + s.game.get_rewards()[0]) / 2} for s in sims]
    )


@torch.no_grad()
def example(job):
    row, selected, valid = job
    b = row["initial"]
    allowed = [8] if valid else range(8)
    if not all(
        bucket(half) in allowed for half in (b[30:], [-i for i in b[:30][::-1]])
    ):
        raise ValueError("invalid split")
    t = selected["t"]
    p = row["events"][t][0]
    v = decision(row, t)
    moves = list(map(tuple, selected["ms"]))
    if moves[0] != choose(actor, v):
        raise ValueError("candidate does not match frozen decision")
    plan = proposal(actor, v, moves[0])
    if not plan or plan["moves"] != moves or p != selected["p"] or plan["x"][0] >= 0.8:
        raise ValueError("incompatible proposal")
    x = rollout(actor, v, moves)
    # No reference to the actual hidden army or to future results in rollout.
    if p:
        b = [-i for i in b[::-1]]
    for m, line in zip(moves, selected["lines"], strict=True):
        replay_line(b, v, m, line)
    return {
        "idx": selected["idx"],
        "t": t,
        "p": p,
        "x": x.tolist(),
        "full": label(selected["lines"]),
        "fast": fast_label(actor, b, v, moves),
    }


def join(folders, chosen, valid):
    entries = {}
    for row in records(chosen):
        i = row["idx"]
        if i in entries:
            raise ValueError("repeated opening")
        entries[i] = row
    for i, game, _ in jobs(folders, valid):
        if i in entries:
            yield game, entries.pop(i), valid
        if not entries:
            return
    if entries:
        raise ValueError("missing source game")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "selected", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--valid", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    with (
        a.out.open("x") as stream,
        ProcessPoolExecutor(a.workers, initializer=setup, initargs=(a.base,)) as pool,
    ):
        source = join(a.folders, a.selected, a.valid)
        for n, record in enumerate(pool.map(example, source), 1):
            print(json.dumps(record), file=stream, flush=True)
            if n % 16 == 0:
                print(n, flush=True)
