"""Enable independent confirmation on an 018 checkpoint and check masked examples."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.training.storage import save
from scripts.check_draws import choose
from scripts.verify_containment import load_pair, paired_decision


def build(base, proposed, output):
    if output.exists():
        raise FileExistsError(output)
    # Reject a different backbone, rollout actor or endgame configuration.
    load_pair(proposed, base, "paired")
    data = torch.load(proposed, map_location="cpu", weights_only=True)
    data.update(confirm=True, paired_margin=0.025)
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, data)


def prefix(case, side=0):
    """The fixtures contain neither the adversary's setup nor its future moves."""
    own = [0] * 30 + case["own"]
    first = case["first"] ^ side
    events = []
    for k, (i, j, outcome) in enumerate(case["steps"]):
        flags = case["flags"].get(str(k), [-1, -1])
        if side:
            flags = [59 - f if f >= 0 else -1 for f in reversed(flags)]
        events.append([first ^ (k % 2), *rotate((i, j), side), outcome, *flags])
    return reconstruct(own[::-1] if side else own, side, first, events)


def check(new, base, cases):
    results = {}
    for key, case in cases.items():
        v = prefix(case)
        if v != prefix(case, 1):
            raise ValueError("side-dependent observation")
        moves = [tuple(a) for a in case["moves"]]
        if choose(base, v) != moves[0]:
            raise ValueError(f"{key}: changed base decision")
        # Recompute the proposal and its independent check, including vetoes.
        info = paired_decision(new, base, v, moves, require_accept=False)
        check = info["confirmation"]
        expected = moves[int(case["accept"])]
        results[key] = dict(origin=case["origin"], action=choose(new, v), **info)
        if (
            check["accept"] != case["accept"] or check["reason"] != case["reason"]
            or results[key]["action"] != expected
        ):
            raise ValueError(f"{key}: confirmation regression")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, help="the four reference cases for the 1802 model")
    args = p.parse_args()
    torch.set_num_threads(1)
    build(args.base, args.paired, args.out)
    new, old = load_pair(args.out, args.base, "confirm")
    if args.cases:
        print(json.dumps(check(new, old, json.loads(args.cases.read_text())), indent=2))
