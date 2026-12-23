"""Compare fixed action values in held-out 004 continuations, before move selection."""

import argparse
import json
from pathlib import Path

import torch

from junqi._engine import raids
from junqi.models.policy import encode
from junqi.search import balanced
from junqi.search.defences import danger, features, predict, sample
from junqi.search.evidence import Evidence
from junqi.search.tree import Simulation
from junqi.training.branches import check_game, decision, finish
from junqi.training.paired import branches
from junqi.training.storage import records
from scripts.verify_containment import load_pair


@torch.no_grad()
def estimate(actor, v, moves):
    """Only private observations and the preselected action set enter here."""
    if not 2 <= len(moves) <= 6 or len(set(moves)) != len(moves) or not set(moves) <= set(v.actions):
        raise ValueError("expected distinct legal actions")
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    prior = actor(encode([v], informed=True)).softmax(1)[0].tolist()
    args = actor.search.value, v, moves, prior
    original = list(sample(v, e, rows))
    reference = features(*args, original, danger(v, original, moves))
    boards = list(balanced.sample(v, e, rows))
    alarms = danger(v, boards, moves)
    first = features(*args, boards, alarms)
    all_groups = features(*args, boards, alarms, pooled=True)
    net = actor.search.defences
    return reference, predict(net, first).tolist(), predict(net, all_groups).tolist()


def measure(actor, game, row):
    check_game(game)
    k = row["ply"]
    if game["game"] != row["game"] or not 0 <= k < len(game["events"]):
        raise ValueError("mismatched record")
    v = decision(game, k)
    moves = list(map(tuple, row["actions"]))
    reference, old, new = estimate(actor, v, moves)
    # After committing both predictions, reproduce the source features and
    # every score rather than trusting a possibly stale saved label file.
    torch.testing.assert_close(reference, torch.tensor(row["x"]), atol=1e-5, rtol=1e-5)
    initial = game["initial"]
    if game["first"] ^ (k % 2):
        initial = [-r for r in initial[::-1]]
    truth = Simulation(initial, v.history).game.get_global_state()[0]
    risk = raids(truth, v.quiet, moves)
    scores = finish(actor, branches(v, moves, [initial]))
    if scores != row["scores"] or risk != row["raids"]:
        raise ValueError("label mismatch")
    return dict(source=row["source"], game=game["game"], ply=k + 1,
                old=old, new=new, risk=risk, scores=scores)


def held_games(files, labels):
    sources = [list(records(file)) for file in files]
    seen = set()
    for row in records(labels):
        source, n = row["source"], row["game"]
        if (source, n) in seen or not 0 <= source < len(sources) or not 1 <= n <= len(sources[source]):
            raise ValueError("duplicate or unknown game")
        seen.add((source, n))
        yield sources[source][n - 1], row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("candidate", "base", "held"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--files", type=Path, nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, _ = load_pair(args.candidate, args.base, "pooled")
    for game, row in held_games(args.files, args.held):
        print(json.dumps(measure(new, game, row)), flush=True)
