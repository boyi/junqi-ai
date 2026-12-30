"""Offline paired targets for delayed 092 conversions, from a private prefix."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.conversion import arms
from junqi.search.evidence import Evidence
from junqi.search.matched import starts
from junqi.search.paired_reply import check
from junqi.search.protected import reports, select
from junqi.training.branches import finish as quick
from scripts.check_draws import choose
from scripts.engineer_pairs import finish


@torch.no_grad()
def samples(actor, v):
    """Use exactly the two batches that the offline policy compared."""
    check(v)
    old = choose(actor, v)
    rows = reports(actor, v, old)
    new = select(old, rows, press=True)
    if old == new or select(old, rows) != old:
        return
    ev = Evidence(v.history, stable_sampling=True)
    estimates = next(pair for pair in rows if pair[0].move == new)
    for tag, estimate in zip(("convert", "convert-check"), estimates, strict=True):
        boards = list(arms(actor.search, v, ev, tag, 16))
        scores = quick(actor, list(starts(v, old, new, boards)))
        if (sum(scores[::2]), sum(scores[1::2])) != (
            16 * estimate.old_score,
            16 * estimate.new_score,
        ):
            raise ValueError("quick rollout changed")
        for i, board in enumerate(boards):
            yield board, (old, new), scores[2 * i : 2 * i + 2]


def label(actor, v):
    """Only change the first move. Both sides then use frozen full 061 search."""
    pairs = []
    for board, actions, fast in samples(actor, v):
        full = [finish(board, v, m, actor, actor)["score"] for m in actions]
        pairs.append({"quick": fast, "full": full})
    if not pairs:
        return None
    if len(pairs) != 32:
        raise ValueError("incomplete paired comparison")
    return {"moves": actions, "pairs": pairs}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("prefix", type=Path, help="JSON with own, side, first and events")
    args = p.parse_args()
    torch.set_num_threads(1)
    view = reconstruct(**json.loads(args.prefix.read_text()))
    print(json.dumps(label(load_actor(args.checkpoint), view)))
