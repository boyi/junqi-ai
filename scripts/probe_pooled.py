"""Play two committed actions on the same newly sampled private formations."""

import argparse
import json
from pathlib import Path

import torch

from junqi.search.balanced import assignments
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.sampling import opening
from junqi.training.paired import branches
from scripts.confirm_candidate import prefix
from scripts.relay_replay import continuation
from scripts.trace_pooled import before_defence, trace
from scripts.teacher_races import play
from scripts.verify_containment import load_pair


def probe(candidate, base, case, count, *, teacher=False):
    v = prefix(case)
    if v != prefix(case, 1):
        raise ValueError("side-dependent observation")
    info = trace(before_defence(base), base, candidate, v)
    moves = info["moves"]
    if moves != list(map(tuple, case["moves"])) or info["rotated"] != list(map(tuple, case["rotated"])):
        raise ValueError("changed proposal or rotation")
    e = Evidence(v.history)
    rows = candidate.search.distribution(e, v.history).tolist()
    # No original opponent setup is needed, even for the post-move labels.
    for k, ranks in enumerate(assignments(v, e, rows, tag="pooled-probe", count=count)):
        b = opening(v)
        for t, r in zip(ORIGINS, ranks, strict=True):
            b[t] = -r
        if teacher:
            lines = []
            for move in moves:
                a, c = branches(v, [move], [b, b])
                control = play(candidate, a, False)
                lines.append(dict(control, intervention=play(candidate, c, True)))
        else:
            lines = [continuation(b, v, m, candidate, base) for m in moves]
        yield dict(origin=case["origin"], draw=k, moves=moves, lines=lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "cases"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--teacher", action="store_true", help="compare 004 with a three-turn attack intervention")
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "pooled")
    case = json.loads(args.cases.read_text())[args.case]
    for result in probe(new, old, case, args.count, teacher=args.teacher):
        print(json.dumps(result), flush=True)
