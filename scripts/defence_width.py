"""Measure selection bias as the learned action scorer is applied more widely."""

import argparse
import json
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import encode
from junqi.search.defences import danger, features, options, rescore, sample
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.training.branches import check_game, decision, finish
from junqi.training.paired import branches
from junqi.training.storage import records
from scripts.verify_containment import load_pair


@torch.no_grad()
def select(candidate, base, v, subset):
    """No recorded outcome or feature from the training file enters selection."""
    e = Evidence(v.history)
    g = Guard(v, e)
    rows = base.search.distribution(e, v.history).tolist()
    by_token = dict(zip(ORIGINS, rows, strict=True))
    breaches = set()
    g.exposure(v, {i: by_token[t] for i, t in e.at.items()}, breaches=breaches)
    moves = options(v, g, breaches)
    ids = [moves.index(m) for m in subset]
    if len(set(ids)) != len(ids) or not 2 <= len(ids) <= 6:
        raise ValueError("invalid candidate subset")
    prior = base(encode([v], informed=True)).softmax(1)[0].tolist()
    boards = list(sample(v, e, rows))
    x = features(base.search.value, v, moves, prior, boards, danger(v, boards, moves))
    net = candidate.search.defences
    value = net(x)[:, 0]
    before = probabilities(base, v)
    after = rescore(net, base.search.value, v, prior, before, e, rows, g, breaches)
    # Compare the same net over the original subset and the full set.
    narrow = ids[int(value[ids].argmax())]
    wide = int(value.argmax())
    old = moves.index(v.actions[before.index(max(before))])
    new = moves.index(v.actions[after.index(max(after))])
    return moves, x, value, [narrow, wide, old, new]


def measure(candidate, base, games, row):
    game = games[row["source"]][row["game"] - 1]
    check_game(game)
    if game["game"] != row["game"]:
        raise ValueError("mismatched game")
    k = row["ply"]
    v = decision(game, k)
    subset = [tuple(m) for m in row["actions"]]
    moves, x, value, ids = select(candidate, base, v, subset)
    torch.testing.assert_close(x[[moves.index(m) for m in subset]], torch.tensor(row["x"]))
    chosen = [moves[i] for i in ids]
    # Only the teacher uses the actual training army. Compare unique moves
    # on the same layout and replay the labelled narrow choice as a check.
    initial = game["initial"]
    if game["first"] ^ (k % 2):
        initial = [-r for r in initial[::-1]]
    unique = list(dict.fromkeys(chosen))
    results = finish(base, branches(v, unique, [initial]))
    scores = [results[unique.index(m)] for m in chosen]
    if scores[0] != row["scores"][subset.index(chosen[0])]:
        raise ValueError("narrow continuation not reproduced")
    return dict(
        source=row["source"], game=game["game"], ply=k + 1, width=len(moves),
        actions=chosen, estimates=value[ids].tolist(), scores=scores,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--held", type=Path, required=True)
    p.add_argument("--files", type=Path, nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "defences")
    sources = [list(records(path)) for path in args.files]
    for label in records(args.held):
        print(json.dumps(measure(new, old, sources, label)), flush=True)
