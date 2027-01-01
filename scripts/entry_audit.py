"""Enumerate every public response independently and audit proven replies."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import private_setup, reconstruct
from junqi.search import entry_follow as follow
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import opening, supported
from scripts import entry_pairs
from scripts import route_check as ck


def verify(plan):
    v = plan.root
    i, j = plan.move
    rank = v.board[i]
    e = Evidence(v.history)
    known = supported(e)
    s = ck.State(list(v.board), known, v.quiet)
    if (i, j) not in moves(s.board, 0) or v.quiet >= 68 or -12 not in v.board:
        raise ValueError("illegal premise")
    outs = list(ck.advance(s, (i, j)))
    event, q = next((m, r) for m, r in outs if m[2] in (0, 1))
    if plan.arrival != (0, *event, -1, -1) or plan.certain != (len(outs) == 1):
        raise ValueError("incorrect arrival")
    if event[2]:
        token = e.at.pop(j)
        e.options[token] = {r for r in known[j] if combat(rank, r) == 1}
        q.known = supported(e)
    own = opening(v)
    h = [*map(follow.event, v.history), plan.arrival]
    seen = set()
    count = Counter(attacks=1)
    for m, rs in ck.replies(q):
        for step, r in ck.advance(q, m, rs):
            count["responses"] += 1
            if r.board[j] == rank:
                if (j, v.board.index(-12)) not in moves(r.board, 0) or r.quiet >= 70:
                    raise ValueError("cannot take flag next")
                continue
            if m[1] != j or step[2] not in (1, 3):
                raise ValueError("unexplained disappearance")
            hit = (1, *step, v.board.index(12) if rank == 9 else -1, -1)
            if hit not in plan.counters:
                raise ValueError("missing public response")
            seen.add(hit)
            count["recaptures"] += 1
            tree = plan.counters[hit]
            if tree is not None:
                u = reconstruct(own, 0, h[0][0], [*h, hit])
                if tree.root != u or tuple(r.board) != u.board:
                    raise ValueError("wrong root after recapture")
                count.update(ck.verify(tree))
                count["proved"] += 1
    if seen != plan.counters.keys():
        raise ValueError("unreachable response")
    return count


def audit(source, pairs, seed):
    counts = Counter()
    data = entry_pairs.intent_plain.jobs(source, 2048, seed)
    lines = 0
    with pairs.open() as f:
        for (i, r), z in zip(data, map(json.loads, f), strict=True):
            if i != z["game"]:
                raise ValueError("different game")
            lines += 1
            if "at" not in z:
                continue
            h = r["events"]
            t = z["at"]
            b, first = r["initial"], r["first"]
            v = reconstruct(private_setup(b, 0), 0, first, h[:t])
            a = tuple(z["offer"]["attack"])
            plan = follow.inspect(v, a)
            if not plan:
                counts["excluded"] += 1
                continue
            counts.update(verify(plan))
            branch = z["suffix"] if z["quiet"] else h[t:]
            score = entry_pairs.ev.arena.result(b, first, h[:t] + branch)
            if (
                tuple(branch[0][1:3]) != a
                or entry_pairs.labels(branch, score) != z["direct"]
            ):
                raise ValueError("changed direct attack")
            counts["covered"] += int(plan.covered)
            counts["with_recapture"] += int(plan.covered and bool(plan.counters))
            if tuple(branch[0]) != plan.arrival:
                continue
            counts["arrived"] += 1
            if z["direct"][2]:
                reply = tuple(branch[1])
                counts["taken"] += 1
                proof = plan.counters[reply]
                if proof is None:
                    continue
                counts["actual_proof"] += 1
                if score < 1:
                    print(
                        "miss",
                        i,
                        t + 1,
                        score,
                        a,
                        reply,
                        proof.depth,
                        proof.choices[()],
                    )
                    counts["miss"] += 1
    if lines != 4096:
        raise ValueError("incomplete sample")
    print(source, pairs, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("pairs", type=Path, nargs="+")
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    for path in args.pairs:
        audit(args.source, path, args.seed)
